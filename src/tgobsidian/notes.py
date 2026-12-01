"""Writing markdown notes: slug, file name, frontmatter, atomic write.

The note body is preserved verbatim. Any metadata goes only into the YAML frontmatter.
The module is pure: it builds strings and writes files, and knows nothing about SQLite
or Telegram.

Non-obvious decisions:
- the .md suffix is added exactly once, via an explicit check;
- an existing file is never overwritten; on a collision -2, -3 is appended;
- the write goes through a temporary file in the same directory and os.replace, so a
  reader never sees a half-written note;
- sha256 is computed over the same bytes that are written to disk: it is later used to
  tell whether the owner edited the note by hand.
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
# A period counts as the end of a sentence only before whitespace or at the end of the
# string, otherwise "докер 1.2" turns into "докер 1".
_SENTENCE_END = re.compile(r"[.!?](?:\s|$)|\n")
# Only a scalar that is known to be safe is written without quotes: an allowlist of
# characters rather than a denylist. The comma and curly braces are excluded because the
# value may end up in a flow sequence `[a, b]`, where the comma separates elements.
_SAFE_SCALAR = re.compile(r"[0-9A-Za-zА-Яа-яЁё][0-9A-Za-zА-Яа-яЁё _\-/.]*")
# A gap left for the future: YAML 1.1 treats the single-character "y"/"n" as booleans
# too, and they are not listed here. Unreachable while only code writes the values: in
# phase 3 the model will start proposing tags, and the list will need to be extended
# (see index._unquote_scalar).
_RESERVED_SCALARS = frozenset(
    {"true", "false", "yes", "no", "on", "off", "null", "none", "~", ""}
)
# Strings that YAML would coerce to a number, a date or a boolean.
# Underscores and a trailing period are accounted for: in YAML 1.1 "1_000" is 1000 and
# "1." is 1.0.
_NON_STRING_LIKE = re.compile(
    r"""
      ^[-+.]?\d[\d_]*([.,][\d_]*)?([eE][-+]?\d+)?$   # целое, дробное, экспонента
    | ^0[xXoObB][0-9a-fA-F_]+$                       # hex, oct, bin
    | ^\d{4}-\d{2}-\d{2}                             # дата ISO
    | ^\d{1,2}:\d{2}                                 # время, оно же 60-ричное в YAML 1.1
    """,
    re.VERBOSE,
)
# json.dumps does not escape these characters, but YAML 1.1 treats them as line breaks,
# so even inside quotes they can still break the value apart.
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
    # The recording's file name, not a path inside the vault: the recording lives outside
    # the vault and reaches the note only by name. An `![[...]]` embed here would be a
    # lie: that file does not exist on the Mac, and Obsidian would show an unresolved
    # link.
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
    """A name like '2026-11-30 1842 slug.md'. The .md suffix is added exactly once."""
    stamp = created.strftime("%Y-%m-%d %H%M")
    slug = slugify(title)
    base = f"{stamp} {slug}"
    # A safeguard in case slugify ever stops stripping periods.
    return base if base.endswith(".md") else f"{base}.md"


def _quote(value: str) -> str:
    """A JSON string is a valid quoted YAML scalar; we also finish off the line breaks."""
    quoted = json.dumps(value, ensure_ascii=False)
    for char, escape in _YAML_BREAKS.items():
        quoted = quoted.replace(char, escape)
    return quoted


def _yaml_scalar(value: str) -> str:
    """Prepares a value for writing into YAML.

    Values come from untrusted sources: the Telegram username, model output, the
    transcript. Safe ones are written as is, everything else as a JSON string: that is
    also a valid double-quoted YAML scalar, so no YAML library is needed.
    """
    if value != value.strip():
        return _quote(value)
    if value.lower() in _RESERVED_SCALARS or _NON_STRING_LIKE.search(value):
        return _quote(value)
    if _SAFE_SCALAR.fullmatch(value):
        return value
    return _quote(value)


def _one_line(value: str) -> str:
    """Removes line breaks: a title and a link must each fit on a single line."""
    return " ".join(value.split())


def _wikilink(target: str) -> str:
    """Prepares a wiki-link target: a single line with no closing brackets inside."""
    return _one_line(target).replace("[[", "").replace("]]", "")


def _yaml_list(values: tuple[str, ...]) -> str:
    return "[" + ", ".join(_yaml_scalar(v) for v in values) + "]"


def render_note(content: NoteContent) -> str:
    head: list[str] = [
        "---",
        # The title goes into the properties, not only the body: Obsidian shows the file
        # name in the graph and on tabs, and for the bot's notes it is a technical one.
        # A plugin that can substitute the title reads exactly this property.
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
    # For a short message the title equals the entire text, and there is no point in
    # repeating it right under itself: nothing is lost, and the note no longer looks as
    # if it was put together carelessly.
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
    """Atomic write. An existing file is not overwritten; a suffix is added instead."""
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
        # mkstemp creates the file with mode 0600; both Obsidian and the sync must be able
        # to read the note.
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
