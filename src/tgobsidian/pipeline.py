"""Машина состояний: сообщение идёт от «получено» до «закоммичено».

Не знает ничего про Telegram: на входе идентификаторы и текст, на выходе ``Result``.

    RECEIVED -> TRANSCRIBED -> ENRICHED -> NOTED -> COMMITTED
                                              \\-> FAILED

Текстовое сообщение из RECEIVED сразу переходит в NOTED. Голосовое сначала
распознаётся: удачный результат фиксируется в TRANSCRIBED до записи файла, поэтому
повторный ``drive`` не платит за распознавание второй раз. Сбой провайдера оставляет
сообщение в RECEIVED с пустым ``transcript``, и проход восстановления повторяет
попытку; после ``ASR_MAX_ATTEMPTS`` неудач в TRANSCRIBED пишется пустая строка, то
есть заметка с ``asr_failed: true``. Сообщение не теряется ни в одном из вариантов.
Запись сохраняется в момент приёма, раньше всего остального, в каталог вне vault:
в репозиторий заметок она не попадает ни при успехе, ни при сбое.
Обогащение встаёт между распознаванием и записью: одна попытка на сообщение,
ответ модели сохраняется в Store и переиспользуется повтором.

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
import json
import logging
import re
import shutil
import tempfile
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from .asr import Asr, AsrError
from .audio import AudioError, convert_to_wav16k, probe_duration
from .config import Config
from .enrich import Enricher, EnrichError, Enrichment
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

_AUDIO_SUFFIXES = frozenset(
    {".ogg", ".oga", ".opus", ".mp3", ".m4a", ".wav", ".flac", ".aac", ".webm"}
)
# Незнакомое расширение не переписывается в .ogg: имя не должно врать о содержимом.
_NEUTRAL_SUFFIX = ".bin"
# Язык подсказывается движку и записывается в заметку одним значением: Transcript.lang
# при подсказке повторяет её, а без подсказки равен "auto", что во frontmatter не годится.
_NOTE_LANG = "ru"
# Допуск плоский и не растёт с длиной записи. Он покрывает ровно то, что
# исправляет: округление длительности в контейнере и в данных Telegram — это
# абсолютные одна-две секунды, а не процент. Пропорциональная часть разрешала бы
# на сорокаминутной диктовке терять до 48 секунд речи, и заметка при этом
# читалась бы как целая. Ложный отказ стоит дёшево: он громкий, запись сохранена.
_DURATION_TOLERANCE_S = 3.0


# Сколько неудач подряд по одному сообщению проходит молча, прежде чем владельцу
# уходит отдельное уведомление. Проход восстановления идёт раз в минуту, поэтому
# 10 — это около десяти минут непрерывного отказа: мигнувшая сеть столько не живёт,
# а отозванный ключ или переименованный репозиторий обнаружатся в то же утро.
FAILURE_ALERT_AFTER = 10

# Сколько раз распознавание повторяется, прежде чем заметка пишется без расшифровки.
# Проход восстановления идёт раз в минуту, поэтому пять попыток — это пять минут
# терпения к 429, 5xx и мигнувшей сети (а с учётом повторов внутри SDK — до пятнадцати
# запросов). Дальше ждать бессмысленно: владелец получает заметку с сохранённой
# записью и честный ответ, а не тишину.
ASR_MAX_ATTEMPTS = 5

# Минимум свободного места, при котором запись заметки вообще начинается (раздел 9
# спецификации). Сама заметка — единицы килобайт, но на той же карте лежат объекты
# git, WAL базы, journald и промежуточный wav на десятки мегабайт, поэтому порог
# берётся с запасом на одно голосовое целиком. 200 МБ — это полпроцента свободного
# места на целевой карте, то есть он срабатывает, только когда она действительно
# кончилась, и никогда в нормальной работе.
MIN_FREE_BYTES = 200 * 1024 * 1024


# Символы, которые Obsidian называет ломающими ссылку ("# | ^ : %% [[ ]]"), плюс
# разделители путей, плюс те, что сама Obsidian не допускает в именах файлов
# ("? * " < >"). Имя концепта становится И текстом вики-ссылки, И именем файла.
# Следствие, которое надо знать: "C#" тоже отбрасывается. Это верно, а не досадно —
# [[C#]] в Obsidian означает ссылку на заголовок, то есть была бы битой ссылкой.
_CONCEPT_EXPLICIT = frozenset('[]/\\#|^:?*"<>')
_OBSIDIAN_COMMENT = "%%"


def _unprintable_char(ch: str) -> bool:
    """Управляющий, форматирующий, суррогат, неназначенный или нестандартный пробел.

    Категория C* — управляющие, форматирующие, суррогаты, неназначенные, приватные.
    Z* кроме обычного пробела — прочие пробелы и разделители строк и абзацев.

    Проверка по категориям, а не перечислением кодпоинтов: перечисление уже дважды
    оказалось неполным. Главный случай — одиночный суррогат. json.loads его
    принимает, а write_text бросает на нём UnicodeEncodeError, и это ValueError, а
    НЕ OSError: ни один except в конвейере его не ловит, сообщение выходит в широкий
    перехват resume_all и повторяется вечно без уведомления владельца. Второй
    случай — невидимые символы: нулевой пробел внутри "Redis" даёт файл,
    неотличимый на глаз от настоящего, то есть две заметки об одном и том же.
    """
    category = unicodedata.category(ch)
    return category.startswith("C") or (category.startswith("Z") and ch != " ")


def _unsafe_char(ch: str) -> bool:
    """То же плюс символы, недопустимые в имени файла и в тексте вики-ссылки.

    Разделение не косметическое: заголовок живёт в теле заметки, и «Что такое
    Redis?» в нём законен, а имя концепта становится И именем файла, И текстом
    ссылки, поэтому для него набор строже.
    """
    return ch in _CONCEPT_EXPLICIT or _unprintable_char(ch)


# Границы выбраны на глаз, а не измерением, и это безопасно: заголовок не участвует в
# имени файла, поэтому ошибка здесь косметическая. 3 отсекает «ок» и «да»; 80 — предел,
# при котором заголовок ещё читается одной строкой в списке файлов Obsidian.
_TITLE_MIN = 3
_TITLE_MAX = 80

# Больше пятидесяти имён в промпте — это уже десятки тысяч токенов на вызов, и
# модель начинает выбирать хуже, а не лучше.
_CANDIDATE_LIMIT = 50

# Имя заметки бота начинается с даты, и при сортировке по заголовку даты идут раньше
# любой буквы. Без этого признака содержательные заметки владельца вытесняются из
# шортлиста за пару дней работы.
# Заметки бота названы датой, и в шортлисте модели даты не должны вытеснять
# содержательные заголовки. Признак шире имени бота: ежедневные заметки Obsidian
# («2026-10-01») и всё, что начинается не с буквы, сортируется раньше букв и даёт
# тот же эффект, поэтому в хвост уходит любой такой заголовок.
# Метка сбоя обогащения живёт в самой колонке enrichment, а не выводится из её
# пустоты: пустота не отличает «пробовали и не вышло» от «не пробовали вовсе».
_ENRICH_FAILED_MARK = '{"failed": true}'


def _low_priority_title(title: str) -> bool:
    """Заголовок, который не должен занимать место содержательных в шортлисте."""
    head = title.lstrip()
    return not head[:1].isalpha()


# Концептов со временем становится много, а в промпт они уезжают целиком. Срез нужен
# такой же, как у кандидатов.
_CONCEPT_LIMIT = 50


class _DiskFullError(Exception):
    """Места действительно нет — в отличие от сбоя самой проверки.

    Нарочно не наследник ``OSError``: разница между «карта кончилась» и «каталог
    на миг недоступен» здесь определяет, станет ли сообщение необратимо
    отказанным или просто отложенным.
    """


@dataclass(frozen=True)
class Result:
    note_rel: str | None
    state: State
    links: tuple[str, ...] = ()
    error: str | None = None
    halted: bool = False
    asr_failed: bool = False
    # Обогащение испробовано и не удалось: заметка создана с детерминированными
    # заголовком и связями. Отдельный флаг, потому что иначе отличить это от
    # «модель не нашла связей» нельзя — last_error обнуляется переходом в NOTED.
    enrich_failed: bool = False
    # Распознавание не удалось, но попытки не исчерпаны: заметки ещё нет и ответ
    # обязан говорить «отложена», а не «не удалась».
    asr_deferred: bool = False
    # Места на диске не хватило: отдельный флаг, потому что ответ здесь особый, а
    # причина — внешняя и до вмешательства владельца не изменится.
    disk_full: bool = False
    chat_id: int = 0
    message_id: int = 0
    attempts: int = 0
    # Git недоступен для этого сообщения, значит недоступен и для остальных:
    # проход восстановления на этом месте прерывается.
    git_failed: bool = False
    # Владельцу пора сказать, что сообщение застряло. Выставляется ровно один раз
    # на сообщение, поэтому уведомление не может пойти по кругу.
    needs_alert: bool = False


def _asr_failed(msg: Message) -> bool:
    return bool(msg.audio_path) and not msg.transcript


def _needs_alert(msg: Message) -> bool:
    """Ровно на K-й неудаче подряд, и только на ней.

    Строгое равенство, а не «>=»: счётчик растёт на единицу за проход, поэтому
    уведомление уходит один раз и не превращается в поток сообщений каждую минуту.

    FAILED уведомляет всегда: это терминальное состояние, оно не входит в
    ``pending()``, значит сообщение сюда попадает ровно один раз и зацикливания нет.
    """
    if msg.state is State.FAILED:
        return True
    return msg.state is not State.COMMITTED and msg.attempts == FAILURE_ALERT_AFTER


class Pipeline:
    def __init__(
        self,
        cfg: Config,
        store: Store,
        index: VaultIndex,
        git: VaultGit,
        asr: Asr | None = None,
        enricher: Enricher | None = None,
    ) -> None:
        self._cfg = cfg
        self._store = store
        self._index = index
        self._git = git
        self._asr = asr
        self._enricher = enricher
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

    def submit_voice(self, chat_id: int, message_id: int, ogg_path: Path) -> bool:
        """Сохраняет запись вне vault и ставит сообщение в очередь.

        Копия делается раньше всего прочего и через временное имя: оборванное
        копирование не должно остаться файлом, который повторный приём примет за целый.
        Порядок обязателен: строка в базе появляется только после того, как запись
        лежит на диске, поэтому бот не может подтвердить голосовое, которого у него нет.

        В базе хранится имя файла, а не путь: каталог записей задаётся настройкой
        и может переехать, а привязка к сообщению от этого не зависит.
        """
        directory = self._cfg.audio_path
        directory.mkdir(parents=True, exist_ok=True)
        suffix = ogg_path.suffix.lower()
        if suffix not in _AUDIO_SUFFIXES:
            suffix = _NEUTRAL_SUFFIX
        target = directory / f"voice_{chat_id}_{message_id}{suffix}"
        if not target.exists():
            partial = target.with_name(target.name + ".part")
            shutil.copy2(ogg_path, partial)
            partial.replace(target)
        return self._store.add_message(chat_id, message_id, audio_path=target.name)

    def duration_matches(self, path: Path, declared_s: float) -> bool:
        """Совпадает ли длина скачанного файла с заявленной Telegram.

        Оборванная загрузка выглядит как короткое целое аудио, и слой подготовки
        аудио её не видит: источник и результат конвертации сходятся. Заявленная
        длительность — единственный независимый источник. Допуск — плоские три
        секунды независимо от длины; расхождение в любую сторону считается
        несовпадением. AudioError (файл не читается) не глотается.
        """
        actual = probe_duration(path)
        return abs(actual - declared_s) <= _DURATION_TOLERANCE_S

    def resume_all(self) -> list[Result]:
        """Периодический проход. Останов сбрасывается: расхождение мог разобрать человек.

        Если оно на месте, первое же сообщение снова поднимет ``_halted``, и git не
        будут дёргать на каждое следующее.

        Недоступный git — это свойство сети, а не сообщения: первая же ошибка git
        прекращает проход. Иначе каждое из N ожидающих сообщений платит свои 15–180 с
        (SSH-таймаут, fetch, merge-base, merge), и двадцать заметок блокируют поток
        цикла событий на полчаса — бот выглядит мёртвым. Следующий тик повторит.
        Исключение, не связанное с git, одного сообщения не мешает остальным:
        отравленное сообщение не должно морить очередь голодом.
        """
        self._halted = False
        results: list[Result] = []
        for m in self._store.pending():
            try:
                result = self.drive(m.chat_id, m.message_id)
            except GitError as exc:
                log.warning("git недоступен, прерываю проход восстановления: %s", exc)
                break
            except Exception:
                log.exception(
                    "не удалось обработать сообщение (%s, %s)", m.chat_id, m.message_id
                )
                continue
            results.append(result)
            if result.git_failed:
                log.warning(
                    "git недоступен, прерываю проход восстановления после (%s, %s): %s",
                    m.chat_id,
                    m.message_id,
                    result.error,
                )
                break
        return results

    def obsidian_uri(self, note_rel: str) -> str:
        """Ссылка открывается на маке, поэтому имя vault берётся из настройки.

        Каталог клона на Pi может называться иначе, чем папка vault у владельца,
        и тогда ссылка молча не открывала бы ничего.
        """
        vault = quote(self._cfg.obsidian_vault_name, safe="")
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
                chat_id=msg.chat_id,
                message_id=msg.message_id,
                attempts=msg.attempts,
            )

        if msg.state is State.RECEIVED and msg.audio_path and msg.transcript is None:
            msg = self._transcribe(msg)
            if msg.transcript is None:
                # Распознавание отложено: заметка пишется только когда итог известен,
                # иначе она уехала бы в репозиторий без расшифровки и уже не ожила бы.
                return Result(
                    note_rel=None,
                    state=msg.state,
                    error=msg.last_error,
                    asr_deferred=True,
                    chat_id=msg.chat_id,
                    message_id=msg.message_id,
                    attempts=msg.attempts,
                    needs_alert=_needs_alert(msg),
                )

        links: tuple[str, ...] = ()
        concept_paths: tuple[str, ...] = ()
        # Инициализация здесь, рядом с остальными: сообщение в COMMITTED или FAILED
        # не заходит ни в одну из ветвей ниже, а в итоговый Result попадает.
        enrich_failed = False
        if msg.state in (State.RECEIVED, State.TRANSCRIBED, State.ENRICHED):
            if not msg.transcript and not msg.audio_path:
                return self._fail(msg, "нет транскрипта")
            try:
                # Внутри try: сбой чтения vault при сборке кандидатов — это OSError,
                # и он должен откладывать сообщение, а не ронять проход.
                msg = self._enrich(msg)
                # Признак запоминается сразу: после _write состояние уже NOTED, а
                # last_error обнулён, и отличить «модель не ответила» от «модель не
                # нашла связей» будет нечем.
                enrich_failed = msg.enrichment == _ENRICH_FAILED_MARK
                msg, links, concept_paths = self._write(msg)
            except _DiskFullError as exc:
                return self._fail(msg, str(exc), disk_full=True)
            except OSError as exc:
                return self._retry_later(
                    msg, f"не удалось прочитать vault или записать заметку: {exc}"
                )
        elif msg.state is State.NOTED:
            links = self._links_in(msg.note_path)
            # Файл концепта мог быть записан на прошлом проходе, который не дошёл до
            # коммита: один сбой fetch, и без этой строки файл останется вне git
            # навсегда, потому что следующее упоминание увидит target.exists().
            concept_paths = self._own_concept_paths(msg)
            # Признак читается из колонки и здесь: иначе при отказе и модели, и
            # git владелец не узнаёт о сбое ни из первого ответа, ни из второго.
            enrich_failed = msg.enrichment == _ENRICH_FAILED_MARK

        git_failed = False
        if msg.state is State.NOTED:
            msg, git_failed = self._commit_and_push(msg, concept_paths)

        return Result(
            note_rel=msg.note_path,
            state=msg.state,
            links=links,
            error=msg.last_error,
            halted=self._halted and msg.state is State.NOTED,
            asr_failed=_asr_failed(msg),
            enrich_failed=enrich_failed,
            chat_id=msg.chat_id,
            message_id=msg.message_id,
            attempts=msg.attempts,
            git_failed=git_failed,
            needs_alert=_needs_alert(msg),
        )

    def _enrich_inputs(self, transcript: str) -> tuple[list[str], list[str]]:
        """Кандидаты для модели и известные концепты.

        Настоящего отбора по смыслу здесь нет: сначала дословные совпадения, затем
        остальные имена. Порядок внутри остатка не алфавитный, а «сначала названное
        человеком»: имя заметки бота начинается с даты, и алфавит вытеснял бы из
        шортлиста именно то, ради чего фаза 3 существует.

        Дальше лимита список обрезается, и на объёме больше пятидесяти заметок обрезка
        произвольна: часть кандидатов модель просто не увидит. Полноценный отбор по
        смыслу (эмбеддинги) — отдельная фаза, здесь его нет. Не считать решённым.

        Алиасы отдаются наравне с заголовками: у заметки бота заголовок — транслитный
        слаг, а алиас несёт человеческое название, и без него модель не понимает, о
        чём заметка. Ответ с алиасом резолвится правильно, потому что validate_links
        приводит алиас к заголовку заметки.
        """
        self._index.rebuild()
        candidates: list[str] = []

        def add(name: str) -> None:
            if name and name not in candidates and len(candidates) < _CANDIDATE_LIMIT:
                candidates.append(name)

        for name in self._index.find_mentions(transcript, limit=_CANDIDATE_LIMIT):
            add(name)

        entries = sorted(self._index.entries(), key=lambda e: e.title)
        human = [e for e in entries if not _low_priority_title(e.title)]
        bot = [e for e in entries if _low_priority_title(e.title)]
        for entry in (*human, *bot):
            add(entry.title)
            for alias in entry.aliases:
                add(alias)

        return candidates, self._store.concept_names(limit=_CONCEPT_LIMIT)

    def _enrich(self, msg: Message) -> Message:
        """Одна попытка. ENRICHED значит «пробовали», а не «удалось».

        Ловится Exception, а не только EnrichError, и это не лень. Любое исключение,
        вышедшее отсюда, покидает drive: сообщение остаётся без заметки, attempts не
        растёт, порог уведомления не срабатывает, а resume_all гасит исключение и
        зовёт платную модель заново каждую минуту. То есть узкий except превращал
        сбой в бесконечный платный цикл. Цена широкого: ошибка в нашем коде выглядит
        как отказ провайдера, поэтому пишется exc_info.

        Сохранённый JSON переиспользуется, поэтому заголовок и связи у заметки
        одинаковы у всех попыток: иначе повтор после падения дал бы другое имя файла
        и вторую заметку вместо подхвата первой.

        Остаточный риск, который здесь не закрыт: если упадут обе записи состояния —
        например база заблокирована или диск полон, — исключение выйдет наружу и
        модель будет вызвана ещё раз на следующем проходе. Закрывать это здесь
        нечем: при сбое самой базы встанет весь конвейер, а не одно сообщение.
        """
        if self._enricher is None or msg.state is State.ENRICHED:
            return msg
        transcript = (msg.transcript or "").strip()
        if not transcript:
            # Нечего обогащать: пустой или пробельный транскрипт — это сбой
            # распознавания, и вызов модели стоил бы денег ради пустого ответа.
            return msg
        # Сборка входа — ВНЕ try, и это важно в обе стороны. Её OSError должен
        # откладывать сообщение (drive его ловит), иначе мигнувший диск стоил бы
        # заметке обогащения навсегда. И наоборот: внутри try остаётся только то,
        # после чего повторный платный вызов недопустим, поэтому OSError из самого
        # вызова модели больше не пробрасывается — запрос уже оплачен.
        candidates, concepts = self._enrich_inputs(transcript)
        try:
            result = self._enricher.enrich(transcript, candidates, concepts)
            payload = json.dumps(
                {
                    "title": result.title,
                    "links": list(result.links),
                    "new_concepts": list(result.new_concepts),
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            # Уровень зависит от того, чей это сбой. EnrichError — отказ провайдера,
            # дело житейское. Всё остальное пришло из нашего кода или из реализации
            # Enricher — и будет повторяться на каждом сообщении, а в
            # Result не попадёт, потому что _write обнулит last_error. Для такого
            # WARNING мало: ERROR виден в `journalctl -p err` и в grep по журналу.
            level = logging.WARNING if isinstance(exc, EnrichError) else logging.ERROR
            log.log(
                level,
                "обогащение сообщения (%s, %s) не удалось, заметка будет без него: %s",
                msg.chat_id,
                msg.message_id,
                type(exc).__name__,
                exc_info=True,
            )
            # В last_error только тип: текст ошибки SDK может содержать фрагмент
            # ключа, а в базе редактирования нет — в журнале его вырезает
            # _RedactingFormatter, здесь такой защиты не будет.
            self._store.set_state(
                msg.chat_id,
                msg.message_id,
                State.ENRICHED,
                last_error=f"обогащение не удалось: {type(exc).__name__}",
                # Метка, а не пустота: last_error обнуляется переходом в NOTED, и
                # без метки признак терялся на втором проходе. При одновременном
                # отказе сети — самый вероятный случай на Pi, когда пропадает и
                # OpenAI, и git — владелец не узнавал о сбое ни из первого ответа,
                # ни из второго.
                enrichment=_ENRICH_FAILED_MARK,
            )
            return self._reload(msg)
        try:
            self._store.set_state(
                msg.chat_id,
                msg.message_id,
                State.ENRICHED,
                enrichment=payload,
                last_error=None,
                # attempts обнуляется на удачном шаге, как и на остальных: иначе
                # неудачи подготовки входа суммировались бы с неудачами записи и
                # порог уведомления срабатывал бы раньше времени.
                attempts=0,
            )
        except Exception as exc:
            # Пометить «пробовали» обязательно даже так, иначе модель будет
            # вызываться заново каждую минуту. Без payload эта запись не может
            # упасть по той же причине.
            log.warning(
                "ответ модели для сообщения (%s, %s) не сохранён: %s",
                msg.chat_id,
                msg.message_id,
                type(exc).__name__,
                exc_info=True,
            )
            self._store.set_state(
                msg.chat_id,
                msg.message_id,
                State.ENRICHED,
                last_error=f"ответ модели не сохранён: {type(exc).__name__}",
            )
        return self._reload(msg)

    def _transcribe(self, msg: Message) -> Message:
        """Одна попытка распознавания; итог фиксируется в Store до следующего шага.

        Сбой провайдера не хоронит расшифровку: состояние остаётся RECEIVED,
        ``transcript`` — NULL, и проход восстановления вернётся через минуту.
        Только после ``ASR_MAX_ATTEMPTS`` неудач пишется пустой транскрипт, то есть
        заметка с ``asr_failed: true``. Два отказа повторять бессмысленно и они
        терминальны сразу: ненастроенный движок не починится до перезапуска, а
        нечитаемая запись на следующей попытке даст те же байты и тот же AudioError.

        Ловятся только AsrError и AudioError. Остальное — ошибка в коде, и скрывать её
        значило бы выдать баг за «сбой распознавания».
        """
        rel = msg.audio_path
        if rel is None:
            raise ValueError("у сообщения нет аудио")
        if self._asr is None:
            return self._asr_gave_up(msg, "движок распознавания не настроен")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                wav = Path(tmp) / "audio.wav"
                convert_to_wav16k(self._cfg.audio_path / rel, wav)
                transcript = self._asr.transcribe(wav, lang_hint=_NOTE_LANG)
        except AudioError as exc:
            return self._asr_gave_up(msg, f"запись не читается: {exc}")
        except AsrError as exc:
            attempts = msg.attempts + 1
            if attempts >= ASR_MAX_ATTEMPTS:
                return self._asr_gave_up(msg, str(exc), attempts=attempts)
            log.warning(
                "распознавание (%s, %s) отложено, попытка %d из %d: %s",
                msg.chat_id,
                msg.message_id,
                attempts,
                ASR_MAX_ATTEMPTS,
                exc,
            )
            self._store.set_state(
                msg.chat_id,
                msg.message_id,
                State.RECEIVED,
                last_error=str(exc),
                attempts=attempts,
            )
            return self._reload(msg)
        self._store.set_state(
            msg.chat_id,
            msg.message_id,
            State.TRANSCRIBED,
            transcript=transcript.text,
            asr_engine=transcript.engine,
            last_error=None,
            attempts=0,
        )
        return self._reload(msg)

    def _asr_gave_up(
        self, msg: Message, reason: str, *, attempts: int | None = None
    ) -> Message:
        """Пустой транскрипт — решение, а не отсутствие результата: заметка пойдёт
        с ``asr_failed: true``, и повторять распознавание больше не нужно."""
        log.warning(
            "распознавание (%s, %s) окончательно не удалось: %s",
            msg.chat_id,
            msg.message_id,
            reason,
        )
        self._store.set_state(
            msg.chat_id,
            msg.message_id,
            State.TRANSCRIBED,
            transcript="",
            last_error=reason,
            attempts=msg.attempts + 1 if attempts is None else attempts,
        )
        return self._reload(msg)

    def _fail(self, msg: Message, reason: str, *, disk_full: bool = False) -> Result:
        """Терминальное состояние: FAILED не входит в ``pending()``.

        Поэтому оно обязано быть громким — в журнале ошибкой, владельцу отдельным
        уведомлением. Иначе сообщение попадает в единственное состояние, из которого
        оно не двигается и о котором никто не узнаёт.
        """
        log.error(
            "сообщение (%s, %s) переведено в failed: %s", msg.chat_id, msg.message_id, reason
        )
        self._store.set_state(msg.chat_id, msg.message_id, State.FAILED, last_error=reason)
        return Result(
            note_rel=msg.note_path,
            state=State.FAILED,
            error=reason,
            disk_full=disk_full,
            chat_id=msg.chat_id,
            message_id=msg.message_id,
            attempts=msg.attempts,
            needs_alert=True,
        )

    def _retry_later(self, msg: Message, reason: str) -> Result:
        attempts = msg.attempts + 1
        log.warning(
            "сообщение (%s, %s) отложено, попытка %d: %s",
            msg.chat_id,
            msg.message_id,
            attempts,
            reason,
        )
        self._store.set_state(
            msg.chat_id,
            msg.message_id,
            msg.state,
            last_error=reason,
            attempts=attempts,
        )
        return Result(
            note_rel=msg.note_path,
            state=msg.state,
            error=reason,
            chat_id=msg.chat_id,
            message_id=msg.message_id,
            attempts=attempts,
            needs_alert=attempts == FAILURE_ALERT_AFTER,
        )

    def _check_space(self) -> None:
        """Поднимает ``_DiskFullError``, если писать некуда.

        Без этой проверки полная карта всплывает тем, что упадёт первым: где-то
        OSError при записи, где-то сбой git уже после создания файла.

        Сбой самой проверки наружу уходит как ``OSError`` и становится повтором, а не
        отказом: недоступный на миг каталог vault — то же поправимое внешнее условие,
        что и мигнувшая сеть, и объявлять из-за него «места на диске нет» было бы
        и неверно, и необратимо.
        """
        free = shutil.disk_usage(self._cfg.vault_path).free
        if free < MIN_FREE_BYTES:
            raise _DiskFullError(
                f"свободно {free // 1024 // 1024} МБ при минимуме "
                f"{MIN_FREE_BYTES // 1024 // 1024} МБ: заметка не записана"
            )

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

    def _write(self, msg: Message) -> tuple[Message, tuple[str, ...], tuple[str, ...]]:
        transcript = msg.transcript or ""
        # Время берётся из строки приёма, а не из часов: у повтора то же имя файла.
        # Строка уже локализована в Store, второго преобразования зоны здесь нет:
        # иначе имя файла зависело бы от зоны процесса на момент чтения.
        created = datetime.fromisoformat(msg.received_at)
        asr_failed = _asr_failed(msg)
        plain_title = title_from_transcript(transcript) if transcript else "Голосовая заметка"
        # Имя файла — только от детерминированного заголовка. Заголовок модели в имени
        # сделал бы имя зависящим от недетерминированного ответа, и повтор после
        # падения не нашёл бы свою заметку.
        filename = note_filename(created, plain_title)

        existing = self._find_own_note(filename.removesuffix(".md"), msg)
        if existing is not None:
            rel = str(existing.relative_to(self._cfg.vault_path))
            digest = hashlib.sha256(existing.read_bytes()).hexdigest()
            links = self._links_in(rel)
            # Концепты не пересчитываются: заметка уже была записана, и повторный
            # bump_concept создал бы файл раньше настоящего второго упоминания.
            # Но их ПУТИ собрать обязательно: если прошлый проход успел записать
            # файл концепта и упал до перехода в NOTED, этот файл остался вне git
            # навсегда — следующее упоминание увидит target.exists() и пропустит
            # его. Коммит уже закоммиченного файла безвреден: commit_paths
            # проверяет diff --cached и выходит, когда нечего коммитить.
            concept_paths: tuple[str, ...] = self._own_concept_paths(msg)
        else:
            # Проверка места — после поиска своей заметки, а не до: в окне между
            # записью файла и переходом в NOTED заметка уже лежит на диске, и
            # отказ по месту похоронил бы готовую работу вместе с ответом
            # «заметка не создана», который в этом случае был бы ложью.
            self._check_space()
            self._index.rebuild()
            enriched = validate_enrichment(
                msg.enrichment, self._index, self._cfg.max_links_per_note
            )
            title = enriched.title or plain_title
            mentions = self._index.find_mentions(transcript, limit=self._cfg.max_links_per_note)
            deterministic, _unknown = self._index.validate_links(mentions)
            # Концепты попадают в ссылки сознательно, хотя рядом стоит правило
            # «ссылки на несуществующие заметки отбрасываются». Противоречия нет:
            # отбрасывается то, что модель ВЫДУМАЛА как существующее, а концепт
            # заявлен новым и пишется нерезолвнутой ссылкой нарочно — Obsidian такие
            # держит и показывает полым узлом, а файл появится на втором упоминании.
            merged: list[str] = []
            for name in (*enriched.links, *deterministic, *enriched.new_concepts):
                if name not in merged:
                    merged.append(name)
            links = tuple(merged[: self._cfg.max_links_per_note])
            # Оба заголовка уходят в aliases: заметка бота должна быть достижимой
            # целью ссылки и по словам транскрипта, и по названию от модели.
            aliases = (title,) if title == plain_title else (title, plain_title)
            content = NoteContent(
                title=title,
                body=transcript,
                created=created,
                tg_chat_id=msg.chat_id,
                tg_message_id=msg.message_id,
                lang=_NOTE_LANG,
                # Заголовки уходят в aliases, иначе заметка бота не может быть целью
                # ссылки: ключи сопоставления строятся из имени файла, а бот называет
                # файлы датой и латинским слагом, с которым русская речь не совпадёт
                # никогда. Без этого граф по заметкам бота остаётся пустым.
                aliases=aliases,
                links=links,
                asr=msg.asr_engine,
                asr_failed=asr_failed,
                audio_file=msg.audio_path,
                forwarded_from=msg.forwarded_from,
            )
            path, digest = write_note(
                self._cfg.vault_path, self._cfg.inbox_dir, filename, render_note(content)
            )
            rel = str(path.relative_to(self._cfg.vault_path))
            concept_paths = self._materialize_concepts(
                msg,
                # Только то, что реально попало в заметку: иначе концепт получает
                # упоминание и файл, а ссылки на него нет ни в одной заметке —
                # висячий узел графа, и порог срабатывает по заметкам, которые этот
                # концепт не упоминают.
                tuple(name for name in enriched.new_concepts if name in links),
                rel,
            )

        # attempts обнуляется на каждом удачном шаге: счётчик означает «неудач подряд
        # на текущем шаге», иначе порог уведомления срабатывал бы от суммы по разным шагам.
        self._store.set_state(
            msg.chat_id,
            msg.message_id,
            State.NOTED,
            note_path=rel,
            note_hash=digest,
            last_error=None,
            attempts=0,
        )
        return self._reload(msg), links, concept_paths

    _CONCEPT_THRESHOLD = 2

    def _materialize_concepts(
        self, msg: Message, concepts: tuple[str, ...], note_rel: str
    ) -> tuple[str, ...]:
        """Создаёт заметки-концепты, достигшие порога. Возвращает их пути.

        Порог два, а не один: концепт, встретившийся однажды, скорее случайность, и
        vault не должен зарастать пустыми файлами. До порога ссылка остаётся
        нерезолвнутой, что Obsidian переносит спокойно.

        Ни один существующий файл не правится. Ссылки в обеих заметках резолвятся
        задним числом сами — текст ссылки уже совпадает с именем нового файла.
        """
        created: list[str] = []
        for name in concepts:
            mentions = self._store.bump_concept(name, note_rel)
            if mentions < self._CONCEPT_THRESHOLD:
                continue
            target = self._cfg.vault_path / self._cfg.concepts_dir / f"{name}.md"
            if target.exists():
                continue
            try:
                path, _digest = write_note(
                    self._cfg.vault_path,
                    self._cfg.concepts_dir,
                    f"{name}.md",
                    f"# {name}\n",
                )
            except OSError as exc:
                # Основная заметка уже на диске и уедет сама; ссылка останется
                # нерезолвнутой до следующего упоминания.
                log.warning(
                    "заметка-концепт %r для сообщения (%s, %s) не создана: %s",
                    name,
                    msg.chat_id,
                    msg.message_id,
                    exc,
                )
                continue
            rel = str(path.relative_to(self._cfg.vault_path))
            self._store.set_concept_note(name, rel)
            created.append(rel)
        return tuple(created)

    def _own_concept_paths(self, msg: Message) -> tuple[str, ...]:
        """Пути файлов концептов, которые этот ответ модели мог создать.

        Имена читаются из сохранённого JSON напрямую, БЕЗ validate_enrichment: та
        разделяет концепты на существующие и новые, и как только индекс узнаёт про
        созданный Concepts/<Имя>.md, имя уезжает в links, а список новых пустеет.
        Прежняя версия поэтому работала только пока индекс случайно устарел, и одного
        мигнувшего fetch хватало, чтобы файл остался вне git навсегда.

        Возвращаются только существующие файлы. Коммит уже закоммиченного файла
        безвреден: commit_paths проверяет diff --cached и выходит, когда нечего
        коммитить.
        """
        if not msg.enrichment:
            return ()
        try:
            data = json.loads(msg.enrichment)
        except Exception:
            return ()
        if not isinstance(data, dict):
            return ()
        raw_names = data.get("new_concepts")
        if not isinstance(raw_names, list):
            return ()
        paths: list[str] = []
        for raw in raw_names:
            if not isinstance(raw, str):
                continue
            name = _concept_name_or_none(raw)
            if name is None:
                continue
            candidate = self._cfg.vault_path / self._cfg.concepts_dir / f"{name}.md"
            if not candidate.is_file():
                continue
            rel = str(candidate.relative_to(self._cfg.vault_path))
            if rel not in paths:
                paths.append(rel)
        return tuple(paths)

    def _commit_and_push(
        self, msg: Message, extra_paths: tuple[str, ...] = ()
    ) -> tuple[Message, bool]:
        """Возвращает сообщение и признак «git подвёл», по которому проход прерывается."""
        rel = msg.note_path
        if rel is None or not (self._cfg.vault_path / rel).is_file():
            self._fail(msg, f"заметка не найдена на диске: {rel}")
            return self._reload(msg), False
        # Заметка и созданные для неё концепты уезжают одним коммитом: иначе ссылка
        # резолвилась бы на маке раньше, чем там появится её цель.
        paths = [rel, *(p for p in extra_paths if (self._cfg.vault_path / p).is_file())]

        # InvariantViolation и PushFailed — подклассы GitError, поэтому порядок важен:
        # первым идёт остановка, вторым — общий повтор.
        try:
            self._git.fetch_and_fast_forward()
            # Запись не коммитится никогда: в коммит уходит только заметка.
            self._git.commit_paths(paths, f"Add note: {rel}")
            self._git.push()
        except InvariantViolation as exc:
            self._halted = True
            log.warning(
                "синхронизация остановлена на сообщении (%s, %s): %s",
                msg.chat_id,
                msg.message_id,
                exc,
            )
            self._store.set_state(
                msg.chat_id,
                msg.message_id,
                State.NOTED,
                last_error=str(exc),
                attempts=msg.attempts + 1,
            )
        except GitError as exc:
            log.warning(
                "git не отдал заметку сообщения (%s, %s), попытка %d: %s",
                msg.chat_id,
                msg.message_id,
                msg.attempts + 1,
                exc,
            )
            self._store.set_state(
                msg.chat_id,
                msg.message_id,
                State.NOTED,
                last_error=str(exc),
                attempts=msg.attempts + 1,
            )
        else:
            if msg.attempts:
                # «Доехало с опозданием» и «висит неделю» должны различаться в журнале.
                log.info(
                    "заметка сообщения (%s, %s) закоммичена после %d неудачных попыток",
                    msg.chat_id,
                    msg.message_id,
                    msg.attempts,
                )
            self._store.set_state(msg.chat_id, msg.message_id, State.COMMITTED, last_error=None)
            return self._reload(msg), False
        return self._reload(msg), True

    def _reload(self, msg: Message) -> Message:
        updated = self._store.get(msg.chat_id, msg.message_id)
        if updated is None:
            raise LookupError(f"сообщение ({msg.chat_id}, {msg.message_id}) пропало из Store")
        return updated


def _concept_name_or_none(raw: str) -> str | None:
    """Имя, пригодное и как текст вики-ссылки, и как имя файла, иначе None."""
    name = unicodedata.normalize("NFC", raw).strip()
    if not 2 <= len(name) <= 60:
        return None
    if any(_unsafe_char(ch) for ch in name) or _OBSIDIAN_COMMENT in name:
        return None
    # Ведущая точка — скрытый файл или "..md"; завершающая ломает имя на части
    # файловых систем и выглядит опечаткой.
    if name.startswith(".") or name.endswith("."):
        return None
    return name


# Больше этого числа предложений модель не делает, а квадратичные проверки на
# списке из десятков тысяч элементов занимают секунды на Pi. Режем до проверок.
# Бюджет заметки — пять ссылок, так что сотня предложений уже двадцатикратный запас.
# Цифра взята как заведомо достаточная, а не замером: смысл среза не в точности, а в
# том, чтобы квадратичные проверки не получили на вход десятки тысяч элементов.
_MAX_SUGGESTIONS = 100


def validate_enrichment(raw: str | None, index: VaultIndex, budget: int) -> Enrichment:
    """Проверяет ответ модели по реальному индексу.

    Любой непригодный ответ даёт пустой результат, а не ошибку: заметка создаётся
    всегда, а отсутствие обогащения ничего не ломает. Этим функция отличается от
    enrich.py, где несовпадение формы — сбой: там надо отличить сломанную модель от
    пустого результата, здесь уже нечего отличать.
    """
    if not raw:
        return Enrichment(None, (), ())
    try:
        data = json.loads(raw)
    except Exception:
        return Enrichment(None, (), ())
    if not isinstance(data, dict):
        return Enrichment(None, (), ())

    seen: set[str] = set()
    links: list[str] = []

    def add_link(name: str) -> None:
        key = index.key_for(name)
        if key and key not in seen:
            seen.add(key)
            links.append(name)

    known, _unknown = index.validate_links(_texts(data.get("links")))
    for name in known:
        add_link(name)

    # Имя, совпавшее с существующей заметкой или её алиасом, — это связь, а не новый
    # концепт: иначе бот создал бы второй файл про то же самое.
    existing, fresh = index.validate_links(_texts(data.get("new_concepts")))
    for name in existing:
        add_link(name)

    concepts: list[str] = []
    for raw_name in fresh:
        concept = _concept_name_or_none(raw_name)
        if concept is None:
            continue
        key = index.key_for(concept)
        # Пустой ключ означает, что в имени нет ни одного токена, который индекс
        # умеет сопоставлять: латиница, кириллица, цифры. Такое имя не совпадёт ни с
        # чем никогда, поэтому концептом не становится. Следствие: имена целиком из
        # иероглифов или греческого отбрасываются — это предел токенайзера, а не
        # решение про языки, и он задокументирован тестом ниже.
        if key and key not in seen:
            seen.add(key)
            concepts.append(concept)

    # Бюджет общий на связи и концепты: без него через двести заметок всё связано со
    # всем и граф превращается в кашу. Существующие заметки идут первыми — связь с
    # тем, что уже есть, ценнее обещания нового файла.
    room = max(budget, 0)
    links = links[:room]
    concepts = concepts[: max(room - len(links), 0)]

    return Enrichment(
        title=_title_or_none(data.get("title")),
        links=tuple(links),
        new_concepts=tuple(concepts),
    )


def _texts(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)][:_MAX_SUGGESTIONS]


def _title_or_none(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    # Скобки вики-ссылки убираются: заголовок уходит в H1 заметки, и [[Docker]] там
    # стал бы настоящей ссылкой на другую заметку, которой владелец не просил.
    cleaned = unicodedata.normalize("NFC", value).replace("[[", "").replace("]]", "")
    collapsed = " ".join(cleaned.split())
    # Невидимое и управляющее отбрасывается целиком: NUL делает заметку бинарной для
    # git, то есть диффов по ней больше не будет ни на Pi, ни на маке, а нулевой
    # пробел даёт заголовок и алиас, которых не видно глазом. str.split() их не
    # убирает — для него это не пробелы.
    if any(_unprintable_char(ch) for ch in collapsed):
        return None
    if not _TITLE_MIN <= len(collapsed) <= _TITLE_MAX:
        return None
    return collapsed
