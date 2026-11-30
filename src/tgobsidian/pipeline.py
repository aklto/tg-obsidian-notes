"""Машина состояний: сообщение идёт от «получено» до «закоммичено».

Не знает ничего про Telegram: на входе идентификаторы и текст, на выходе ``Result``.

    RECEIVED -> TRANSCRIBED -> ENRICHED -> NOTED -> COMMITTED
                                              \\-> FAILED

В этой фазе сообщение из RECEIVED сразу переходит в NOTED: распознавание и обогащение
появятся позже и встанут в промежуток, не меняя остального.

Каждый переход записывается в Store до начала следующего шага, поэтому процесс,
убитый в любой точке, на старте берёт ``Store.pending()`` и продолжает с последнего
достигнутого состояния. Окна между шагами устроены так:

* до записи файла — состояние прежнее, повтор просто пишет заметку;
* файл записан, NOTED ещё нет — повтор находит свою заметку по ``tg_chat_id`` и
  ``tg_message_id`` во frontmatter и усыновляет её, второй файл не появляется;
* NOTED, коммита нет — повтор коммитит тот же файл;
* коммит сделан, пуша нет — ``commit_paths`` ничего не находит в индексе и возвращает
  текущий SHA, повторяется только пуш;
* пуш прошёл, COMMITTED ещё нет — то же самое, пуш без изменений.

COMMITTED ставится только после того, как коммит и пуш вернулись без ошибки, а они
невозможны без существующего файла. Заметка, пропавшая с диска в состоянии NOTED,
переводит сообщение в FAILED: молча писать её заново значило бы рисковать дублем.

Расхождение истории (``InvariantViolation``) останавливает конвейер: пуши в этом
процессе прекращаются, а сообщение остаётся в NOTED с записанной ошибкой. FAILED было
бы разрушительно: он не входит в ``pending()``, и после разбора расхождения человеком
заметка никогда бы не доехала. Так после устранения расхождения ``resume_all`` (он
сбрасывает остановку, перезапуск не нужен) коммитит её без особой обработки.
Любая другая ошибка git, включая ``PushFailed``, поправима: сообщение остаётся в
NOTED, счётчик попыток растёт.

Параллельный ``drive`` одного сообщения исключён устройством Store: соединение sqlite
привязано к потоку, а бот работает в одном процессе. Дубль заметки от повторного вызова
после сбоя исключает усыновление, а не замок.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from .config import Config
from .index import VaultIndex
from .notes import (
    NoteContent,
    note_filename,
    render_note,
    title_from_transcript,
    write_note,
)
from .store import Message, State, Store
from .vaultgit import GitError, InvariantViolation, VaultGit

log = logging.getLogger(__name__)

_LINKS_SECTION = re.compile(r"\n## Связанное\n((?:- \[\[.+?\]\]\n?)+)\Z")
_LINK_LINE = re.compile(r"^- \[\[(.+?)\]\]$", re.MULTILINE)


@dataclass(frozen=True)
class Result:
    note_rel: str | None
    state: State
    links: tuple[str, ...] = ()
    error: str | None = None
    halted: bool = False


class Pipeline:
    def __init__(
        self,
        cfg: Config,
        store: Store,
        index: VaultIndex,
        git: VaultGit,
        asr: object | None = None,
    ) -> None:
        self._cfg = cfg
        self._store = store
        self._index = index
        self._git = git
        self._asr = asr
        self._halted = False

    def submit_text(
        self,
        chat_id: int,
        message_id: int,
        text: str,
        *,
        forwarded_from: str | None = None,
    ) -> bool:
        """False — сообщение уже принято ранее, повторной заметки не будет."""
        return self._store.add_message(
            chat_id, message_id, transcript=text, forwarded_from=forwarded_from
        )

    def resume_all(self) -> list[Result]:
        """Периодический проход. Останов сбрасывается: расхождение мог разобрать человек.

        Если оно на месте, первое же сообщение снова поднимет ``_halted``, и git не
        будут дёргать на каждое следующее. Исключение одного сообщения не мешает остальным.
        """
        self._halted = False
        results: list[Result] = []
        for m in self._store.pending():
            try:
                results.append(self.drive(m.chat_id, m.message_id))
            except Exception:
                log.exception(
                    "не удалось обработать сообщение (%s, %s)", m.chat_id, m.message_id
                )
        return results

    def obsidian_uri(self, note_rel: str) -> str:
        vault = quote(self._cfg.vault_path.name, safe="")
        file_ = quote(note_rel, safe="")
        return f"obsidian://open?vault={vault}&file={file_}"

    def drive(self, chat_id: int, message_id: int) -> Result:
        msg = self._store.get(chat_id, message_id)
        if msg is None:
            return Result(note_rel=None, state=State.FAILED, error="сообщение неизвестно")
        if self._halted and msg.state not in (State.COMMITTED, State.FAILED):
            return Result(
                note_rel=msg.note_path,
                state=msg.state,
                error="пуши остановлены до разбора нарушения инварианта",
                halted=True,
            )

        links: tuple[str, ...] = ()
        if msg.state in (State.RECEIVED, State.TRANSCRIBED, State.ENRICHED):
            if not msg.transcript:
                return self._fail(msg, "нет транскрипта")
            try:
                msg, links = self._write(msg)
            except OSError as exc:
                return self._retry_later(msg, f"не удалось записать заметку: {exc}")
        elif msg.state is State.NOTED:
            links = self._links_in(msg.note_path)

        if msg.state is State.NOTED:
            msg = self._commit_and_push(msg)

        return Result(
            note_rel=msg.note_path,
            state=msg.state,
            links=links,
            error=msg.last_error,
            halted=self._halted and msg.state is State.NOTED,
        )

    def _fail(self, msg: Message, reason: str) -> Result:
        self._store.set_state(msg.chat_id, msg.message_id, State.FAILED, last_error=reason)
        return Result(note_rel=msg.note_path, state=State.FAILED, error=reason)

    def _retry_later(self, msg: Message, reason: str) -> Result:
        self._store.set_state(
            msg.chat_id,
            msg.message_id,
            msg.state,
            last_error=reason,
            attempts=msg.attempts + 1,
        )
        return Result(note_rel=msg.note_path, state=msg.state, error=reason)

    def _links_in(self, note_rel: str | None) -> tuple[str, ...]:
        if note_rel is None:
            return ()
        path = self._cfg.vault_path / note_rel
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return ()
        section = _LINKS_SECTION.search(text)
        return tuple(_LINK_LINE.findall(section.group(1))) if section else ()

    def _find_own_note(self, stem: str, msg: Message) -> Path | None:
        """Заметка этого сообщения, записанная до сбоя, но не отмеченная в Store."""
        directory = self._cfg.vault_path / self._cfg.inbox_dir
        marks = (f"tg_chat_id: {msg.chat_id}\n", f"tg_message_id: {msg.message_id}\n")
        for candidate in sorted(directory.glob(f"{stem}*.md")):
            try:
                text = candidate.read_text(encoding="utf-8")
            except OSError:
                continue
            if all(mark in text for mark in marks):
                return candidate
        return None

    def _write(self, msg: Message) -> tuple[Message, tuple[str, ...]]:
        transcript = msg.transcript or ""
        # Время берётся из строки приёма, а не из часов: у повтора то же имя файла.
        created = datetime.fromisoformat(msg.received_at).astimezone()
        title = title_from_transcript(transcript)
        filename = note_filename(created, title)

        existing = self._find_own_note(filename.removesuffix(".md"), msg)
        if existing is not None:
            rel = str(existing.relative_to(self._cfg.vault_path))
            digest = hashlib.sha256(existing.read_bytes()).hexdigest()
            links = self._links_in(rel)
        else:
            self._index.rebuild()
            mentions = self._index.find_mentions(transcript, limit=self._cfg.max_links_per_note)
            known, _unknown = self._index.validate_links(mentions)
            links = tuple(known[: self._cfg.max_links_per_note])
            content = NoteContent(
                title=title,
                body=transcript,
                created=created,
                tg_chat_id=msg.chat_id,
                tg_message_id=msg.message_id,
                lang="ru",
                links=links,
                asr=None,
                forwarded_from=msg.forwarded_from,
            )
            path, digest = write_note(
                self._cfg.vault_path, self._cfg.inbox_dir, filename, render_note(content)
            )
            rel = str(path.relative_to(self._cfg.vault_path))

        self._store.set_state(
            msg.chat_id,
            msg.message_id,
            State.NOTED,
            note_path=rel,
            note_hash=digest,
            last_error=None,
        )
        return self._reload(msg), links

    def _commit_and_push(self, msg: Message) -> Message:
        rel = msg.note_path
        if rel is None or not (self._cfg.vault_path / rel).is_file():
            self._fail(msg, f"заметка не найдена на диске: {rel}")
            return self._reload(msg)

        # InvariantViolation и PushFailed — подклассы GitError, поэтому порядок важен:
        # первым идёт остановка, вторым — общий повтор.
        try:
            self._git.fetch_and_fast_forward()
            self._git.commit_paths([rel], f"Add note: {rel}")
            self._git.push()
        except InvariantViolation as exc:
            self._halted = True
            self._store.set_state(
                msg.chat_id,
                msg.message_id,
                State.NOTED,
                last_error=str(exc),
                attempts=msg.attempts + 1,
            )
        except GitError as exc:
            self._store.set_state(
                msg.chat_id,
                msg.message_id,
                State.NOTED,
                last_error=str(exc),
                attempts=msg.attempts + 1,
            )
        else:
            self._store.set_state(msg.chat_id, msg.message_id, State.COMMITTED, last_error=None)
        return self._reload(msg)

    def _reload(self, msg: Message) -> Message:
        updated = self._store.get(msg.chat_id, msg.message_id)
        if updated is None:
            raise LookupError(f"сообщение ({msg.chat_id}, {msg.message_id}) пропало из Store")
        return updated
