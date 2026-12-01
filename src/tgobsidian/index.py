"""Index of vault notes and deterministic mention search.

The module only reads each `.md` file in the vault directory and compares strings.
A note's title is taken from its file name, and its aliases from the `aliases: [...]`
line in the frontmatter.

Non-obvious decisions:
- Matching works on stemmed token n-grams, not on substrings: a note called `Dock`
  does not match the word `docker`, yet `докере` does find `докер`, because titles
  and text go through the same normalization and the same stemmer.
- Longer titles take priority: n-grams are tried from longest to shortest, and
  positions that are already taken are not reused.
- Link validation also goes through the stemmed key, so a link is considered unknown
  when neither a note nor an alias matches it. This keeps an invented or stale link
  out of the note.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import snowballstemmer


class _Stemmer(Protocol):
    """A typed boundary around snowballstemmer, which ships no py.typed marker."""

    def stemWord(self, word: str) -> str: ...  # noqa: N802 — name comes from the library


_RU = cast("_Stemmer", snowballstemmer.stemmer("russian"))
_EN = cast("_Stemmer", snowballstemmer.stemmer("english"))

_TOKEN = re.compile(r"[0-9a-zA-Zа-яёА-ЯЁ]+")
# Obsidian writes aliases in two ways: an `aliases: [a, b]` line and a dash-prefixed block.
_ALIASES_INLINE = re.compile(r"^aliases:\s*\[(.*)\]\s*$", re.MULTILINE)
_ALIASES_BLOCK = re.compile(r"^aliases:[ \t]*\r?$\n((?:[ \t]*-[ \t]*.+\r?$\n?)+)", re.MULTILINE)
_BLOCK_ITEM = re.compile(r"^[ \t]*-[ \t]*(.+?)[ \t]*\r?$", re.MULTILINE)
# The upper bound only guards against an absurdly long title.
_NGRAM_HARD_CAP = 16


def normalize(text: str) -> str:
    # NFC is mandatory and must come first: in NFD "й" is "и" plus a combining mark,
    # and the [а-яё] tokenizer drops the mark and splits the word in two. Without
    # this, text from a source that emits NFD never matches a note stored in NFC, and
    # no link is ever found. This affects all matching, not just concepts.
    return unicodedata.normalize("NFC", text).replace("ё", "е").replace("Ё", "Е").lower()


def stem_tokens(text: str) -> list[str]:
    tokens = _TOKEN.findall(normalize(text))
    out: list[str] = []
    for token in tokens:
        stemmer = _RU if re.search(r"[а-я]", token) else _EN
        out.append(stemmer.stemWord(token))
    return out


def _split_flow_sequence(body: str) -> list[str]:
    """Splits the contents of `[...]` on commas without breaking quoted items.

    Our own writer quotes unsafe values, so the alias "Smith, John" arrives in
    quotes and contains a comma. Naively splitting the string on commas would tear
    such an item apart.
    """
    items: list[str] = []
    current: list[str] = []
    quote: str | None = None
    escaped = False
    for char in body:
        if escaped:
            current.append(char)
            escaped = False
        elif quote == '"' and char == "\\":
            current.append(char)
            escaped = True
        elif quote is not None:
            current.append(char)
            if char == quote:
                quote = None
        elif char in "\"'":
            current.append(char)
            quote = char
        elif char == ",":
            items.append("".join(current))
            current = []
        else:
            current.append(char)
    items.append("".join(current))
    return [item.strip() for item in items if item.strip()]


def _unquote_scalar(item: str) -> str:
    """Strips quotes and decodes the escape sequences of a YAML scalar.

    A known gap, left in deliberately: the single characters `y` and `n` are
    booleans in YAML 1.1, yet notes._RESERVED_SCALARS does not list them, so such an
    alias or tag would be written without quotes. It is unreachable until phase 3,
    which starts writing model-supplied tags; the fix is to add "y" and "n" to that
    list.
    """
    value = item.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        try:
            decoded = json.loads(value)
        except ValueError:
            return value[1:-1]
        return decoded if isinstance(decoded, str) else value[1:-1]
    if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
        return value[1:-1].replace("''", "'")
    return value


def _key(text: str) -> str:
    return " ".join(stem_tokens(text))


@dataclass(frozen=True)
class IndexEntry:
    path: str
    title: str
    aliases: tuple[str, ...]


class VaultIndex:
    def __init__(
        self,
        vault: Path,
        *,
        ignore_dirs: tuple[str, ...] = (".obsidian", "assets"),
    ) -> None:
        self._vault = vault
        self._ignore = ignore_dirs
        self._entries: list[IndexEntry] = []
        self._by_key: dict[str, str] = {}
        self._max_ngram = 1

    def rebuild(self) -> None:
        """Rebuilds the index from scratch.

        All titles go into the keys first, then all aliases: when two keys collide,
        the title of a real note must not lose to another note's alias merely because
        of file order.
        """
        entries: list[IndexEntry] = []
        for path in sorted(self._vault.rglob("*.md")):
            rel = path.relative_to(self._vault)
            if any(part in self._ignore for part in rel.parts[:-1]):
                continue
            # Dot-prefixed names are skipped: after a SIGKILL, write_note can leave a
            # temporary file behind, and without this filter it would become an index
            # entry, end up in the model's shortlist and could be written into a note
            # as [[.tmp-abc123]] -- a broken link in a committed note, forever.
            if path.name.startswith("."):
                continue
            entries.append(
                IndexEntry(path=str(rel), title=path.stem, aliases=self._read_aliases(path))
            )

        by_key: dict[str, str] = {}
        for entry in entries:
            key = _key(entry.title)
            if key:
                by_key.setdefault(key, entry.title)
        for entry in entries:
            for alias in entry.aliases:
                key = _key(alias)
                if key:
                    by_key.setdefault(key, entry.title)

        self._entries = entries
        self._by_key = by_key
        self._max_ngram = min(max((len(k.split()) for k in by_key), default=1), _NGRAM_HARD_CAP)

    @staticmethod
    def key_for(name: str) -> str:
        """Matching key for a name: the same notion of identity the index uses.

        It is needed from outside so that deduplication of the model's suggestions
        follows the same rule as mention search, not exact string equality.
        """
        return _key(name)

    def entries(self) -> list[IndexEntry]:
        return list(self._entries)

    def find_mentions(self, text: str, *, limit: int = 5) -> list[str]:
        """Titles of existing notes that are mentioned in the text.

        Longer matches take priority: the search goes from the longest n-grams to
        the shortest, and positions that are already taken are not reused.
        """
        tokens = stem_tokens(text)
        used: set[int] = set()
        found: list[str] = []
        for size in range(min(self._max_ngram, len(tokens)), 0, -1):
            for start in range(0, len(tokens) - size + 1):
                positions = range(start, start + size)
                if any(p in used for p in positions):
                    continue
                key = " ".join(tokens[start : start + size])
                title = self._by_key.get(key)
                if title is None:
                    continue
                used.update(positions)
                if title not in found:
                    found.append(title)
        return found[:limit]

    def validate_links(self, links: Iterable[str]) -> tuple[list[str], list[str]]:
        known: list[str] = []
        unknown: list[str] = []
        for link in links:
            title = self._by_key.get(_key(link))
            if title is None:
                if link not in unknown:
                    unknown.append(link)
            elif title not in known:
                known.append(title)
        return known, unknown

    @staticmethod
    def _read_aliases(path: Path) -> tuple[str, ...]:
        """Reads aliases from the frontmatter in both forms Obsidian writes.

        A single unreadable or non-UTF-8 file must not bring down an index rebuild,
        so the exceptions are caught and yield an empty set of aliases.
        """
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return ()
        if not text.startswith("---"):
            return ()
        end = text.find("\n---", 3)
        head = text[: end if end > 0 else len(text)]

        inline = _ALIASES_INLINE.search(head)
        if inline:
            items = _split_flow_sequence(inline.group(1))
        else:
            block = _ALIASES_BLOCK.search(head)
            if not block:
                return ()
            items = _BLOCK_ITEM.findall(block.group(1))
        return tuple(filter(None, (_unquote_scalar(item) for item in items)))
