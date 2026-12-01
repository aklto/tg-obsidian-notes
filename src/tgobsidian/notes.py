"""Запись markdown-заметок: slug, имя файла, frontmatter, атомарная запись.

Тело заметки сохраняется дословно. Любые метаданные — только в YAML frontmatter.
Модуль чистый: строит строки и пишет файлы, ничего не знает про SQLite и Telegram.

Неочевидные решения:
- суффикс .md добавляется ровно один раз, через явную проверку;
- существующий файл никогда не перезаписывается, при коллизии добавляется -2, -3;
- запись идёт через временный файл в том же каталоге и os.replace, поэтому
  читатель никогда не видит наполовину записанную заметку;
- sha256 считается от тех же байтов, что записаны на диск: по нему позже
  определяют, правил ли владелец заметку вручную.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

_TRANSLIT = {
    "а": "a",
    "б": "b",
    "в": "v",
    "г": "g",
    "д": "d",
    "е": "e",
    "ё": "e",
    "ж": "zh",
    "з": "z",
    "и": "i",
    "й": "y",
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "о": "o",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "у": "u",
    "ф": "f",
    "х": "h",
    "ц": "c",
    "ч": "ch",
    "ш": "sh",
    "щ": "sch",
    "ъ": "",
    "ы": "y",
    "ь": "",
    "э": "e",
    "ю": "yu",
    "я": "ya",
}

_ALLOWED = re.compile(r"[^a-z0-9]+")
# Точка считается концом предложения только перед пробелом или в конце строки,
# иначе «докер 1.2» превращается в «докер 1».
_SENTENCE_END = re.compile(r"[.!?](?:\s|$)|\n")
# Без кавычек пишем только заведомо безопасный скаляр: список разрешённых символов
# вместо списка запрещённых. Запятая и фигурные скобки исключены, потому что значение
# может попасть во flow-последовательность `[a, b]`, где запятая разделяет элементы.
_SAFE_SCALAR = re.compile(r"[0-9A-Za-zА-Яа-яЁё][0-9A-Za-zА-Яа-яЁё _\-/.]*")
# Пробел на будущее: YAML 1.1 считает булевыми и односимвольные «y»/«n», их здесь нет.
# Недостижимо, пока значения пишет только код: в фазе 3 теги начнёт предлагать модель,
# и список нужно будет расширить (см. index._unquote_scalar).
_RESERVED_SCALARS = frozenset(
    {"true", "false", "yes", "no", "on", "off", "null", "none", "~", ""}
)
# Строки, которые YAML привёл бы к числу, дате или булеву значению.
# Подчёркивания и висящая точка учтены: в YAML 1.1 «1_000» это 1000, «1.» это 1.0.
_NON_STRING_LIKE = re.compile(
    r"""
      ^[-+.]?\d[\d_]*([.,][\d_]*)?([eE][-+]?\d+)?$   # целое, дробное, экспонента
    | ^0[xXoObB][0-9a-fA-F_]+$                       # hex, oct, bin
    | ^\d{4}-\d{2}-\d{2}                             # дата ISO
    | ^\d{1,2}:\d{2}                                 # время, оно же 60-ричное в YAML 1.1
    """,
    re.VERBOSE,
)
# json.dumps не экранирует эти символы, но YAML 1.1 считает их переводами строки,
# поэтому внутри кавычек они всё равно способны разорвать значение.
_YAML_BREAKS = {"\u0085": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"}
_AUDIO_NOTICE = "Аудиозапись `{name}` осталась на Pi и в vault не синхронизируется."


@dataclass(frozen=True)
class NoteContent:
    title: str
    body: str
    created: datetime
    tg_chat_id: int
    tg_message_id: int
    lang: str
    tags: tuple[str, ...] = field(default=())
    links: tuple[str, ...] = field(default=())
    aliases: tuple[str, ...] = field(default=())
    asr: str | None = None
    asr_failed: bool = False
    # Имя файла записи, не путь внутри vault: запись лежит вне vault и в заметку
    # попадает только именем. Вложение `![[...]]` здесь было бы ложью — на маке
    # этого файла нет, и Obsidian показал бы неразрешённую ссылку.
    audio_file: str | None = None
    forwarded_from: str | None = None


def slugify(title: str, *, max_len: int = 60) -> str:
    lowered = title.strip().lower()
    translit = "".join(_TRANSLIT.get(ch, ch) for ch in lowered)
    cleaned = _ALLOWED.sub("-", translit).strip("-")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("-")
    return cleaned or "note"


def note_filename(created: datetime, title: str) -> str:
    """Имя вида '2026-11-30 1842 slug.md'. Суффикс .md добавляется ровно один раз."""
    stamp = created.strftime("%Y-%m-%d %H%M")
    slug = slugify(title)
    base = f"{stamp} {slug}"
    # Страховка на случай, если slugify перестанет убирать точки.
    return base if base.endswith(".md") else f"{base}.md"


def _quote(value: str) -> str:
    """Строка JSON — корректный YAML-скаляр в кавычках, плюс добиваем переводы строк."""
    quoted = json.dumps(value, ensure_ascii=False)
    for char, escape in _YAML_BREAKS.items():
        quoted = quoted.replace(char, escape)
    return quoted


def _yaml_scalar(value: str) -> str:
    """Готовит значение к записи в YAML.

    Значения приходят из ненадёжных источников: имя пользователя Telegram,
    вывод модели, транскрипт. Безопасное пишем как есть, остальное — как
    строку JSON: она же является корректным YAML-скаляром в двойных кавычках,
    поэтому YAML-библиотека не нужна.
    """
    if value != value.strip():
        return _quote(value)
    if value.lower() in _RESERVED_SCALARS or _NON_STRING_LIKE.search(value):
        return _quote(value)
    if _SAFE_SCALAR.fullmatch(value):
        return value
    return _quote(value)


def _one_line(value: str) -> str:
    """Убирает переводы строк: заголовок и ссылка обязаны занимать одну строку."""
    return " ".join(value.split())


def _wikilink(target: str) -> str:
    """Готовит цель wiki-ссылки: одна строка без закрывающих скобок внутри."""
    return _one_line(target).replace("[[", "").replace("]]", "")


def _yaml_list(values: tuple[str, ...]) -> str:
    return "[" + ", ".join(_yaml_scalar(v) for v in values) + "]"


def render_note(content: NoteContent) -> str:
    head: list[str] = [
        "---",
        # Заголовок в свойствах, а не только в теле: Obsidian показывает в графе и
        # на вкладках имя файла, а оно у заметок бота техническое. Плагин, умеющий
        # подставлять заголовок, читает именно это свойство.
        f"title: {_yaml_scalar(_one_line(content.title))}",
        f"created: {content.created.isoformat()}",
        "source: telegram",
        f"tg_chat_id: {content.tg_chat_id}",
        f"tg_message_id: {content.tg_message_id}",
        f"lang: {content.lang}",
    ]
    if content.asr:
        head.append(f"asr: {_yaml_scalar(content.asr)}")
    if content.asr_failed:
        head.append("asr_failed: true")
    if content.audio_file:
        head.append(f"audio_file: {_yaml_scalar(content.audio_file)}")
    if content.forwarded_from:
        head.append(f"forwarded_from: {_yaml_scalar(content.forwarded_from)}")
    if content.aliases:
        head.append(f"aliases: {_yaml_list(content.aliases)}")
    if content.tags:
        head.append(f"tags: {_yaml_list(content.tags)}")
    head.append("---")

    heading = _one_line(content.title)
    parts: list[str] = ["\n".join(head), "", f"# {heading}", ""]
    # У короткого сообщения заголовок равен всему тексту, и повторять его под
    # самим собой незачем: ничего не теряется, а заметка перестаёт выглядеть
    # так, будто её собрали небрежно.
    if content.body and _one_line(content.body) != heading:
        parts.append(content.body)
        parts.append("")
    if content.audio_file:
        parts.append(_AUDIO_NOTICE.format(name=_one_line(content.audio_file)))
        parts.append("")
    if content.links:
        parts.append("## Связанное")
        parts.extend(f"- [[{_wikilink(link)}]]" for link in content.links)
        parts.append("")
    return "\n".join(parts)


def write_note(vault: Path, rel_dir: str, filename: str, text: str) -> tuple[Path, str]:
    """Атомарная запись. Существующий файл не перезаписывается — добавляется суффикс."""
    directory = vault / rel_dir
    directory.mkdir(parents=True, exist_ok=True)

    stem = filename[:-3] if filename.endswith(".md") else filename
    target = directory / f"{stem}.md"
    counter = 2
    while target.exists():
        target = directory / f"{stem}-{counter}.md"
        counter += 1

    data = text.encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".md")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        # mkstemp отдаёт 0600; заметку должен читать и Obsidian, и синхронизация.
        tmp_path.chmod(0o644)
        tmp_path.replace(target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target, hashlib.sha256(data).hexdigest()


def title_from_transcript(text: str, *, max_len: int = 60) -> str:
    stripped = text.strip()
    if not stripped:
        return "Без названия"
    match = _SENTENCE_END.search(stripped)
    first = stripped[: match.start()] if match else stripped
    first = first.strip() or stripped
    if len(first) > max_len:
        first = first[:max_len].rstrip()
    return first or "Без названия"
