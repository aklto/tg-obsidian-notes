"""Индекс заметок vault и детерминированный поиск упоминаний.

Модуль читает только каждый файл `.md` в каталоге vault и сравнивает строки.
Заголовок заметки берётся из имени файла, псевдонимы из строки `aliases: [...]`
во frontmatter.

Нетривиальные решения:
- Сопоставление идёт по стеммированным n-граммам токенов, не по подстрокам:
  заметка `Dock` не равна слову `docker`, зато `докере` находит `докер`:
  заголовок и текст проходят одинаковую нормализацию и стеммер.
- Более длинные заголовки имеют приоритет: n-граммы перебираются от длинных к
  коротким, занятые позиции повторно не используются.
- Проверка ссылок тоже идёт по стеммированному ключу, поэтому неизвестной считается
  ссылка, которой не соответствует ни заметка, ни псевдоним. Так выдуманная или
  устаревшая ссылка не попадёт в заметку.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import snowballstemmer


class _Stemmer(Protocol):
    """Типизированная граница вокруг snowballstemmer, в котором нет py.typed."""

    def stemWord(self, word: str) -> str: ...  # noqa: N802 — имя из библиотеки


_RU = cast("_Stemmer", snowballstemmer.stemmer("russian"))
_EN = cast("_Stemmer", snowballstemmer.stemmer("english"))

_TOKEN = re.compile(r"[0-9a-zA-Zа-яёА-ЯЁ]+")
_ALIASES_LINE = re.compile(r"^aliases:\s*\[(.*)\]\s*$", re.MULTILINE)
_MAX_NGRAM = 6


def normalize(text: str) -> str:
    return text.replace("ё", "е").replace("Ё", "Е").lower()


def stem_tokens(text: str) -> list[str]:
    tokens = _TOKEN.findall(normalize(text))
    out: list[str] = []
    for token in tokens:
        stemmer = _RU if re.search(r"[а-я]", token) else _EN
        out.append(stemmer.stemWord(token))
    return out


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

    def rebuild(self) -> None:
        entries: list[IndexEntry] = []
        by_key: dict[str, str] = {}
        for path in sorted(self._vault.rglob("*.md")):
            rel = path.relative_to(self._vault)
            if rel.parts and rel.parts[0] in self._ignore:
                continue
            title = path.stem
            aliases = self._read_aliases(path)
            entry = IndexEntry(path=str(rel), title=title, aliases=aliases)
            entries.append(entry)
            for name in (title, *aliases):
                key = _key(name)
                if key:
                    by_key.setdefault(key, title)
        self._entries = entries
        self._by_key = by_key

    def entries(self) -> list[IndexEntry]:
        return list(self._entries)

    def find_mentions(self, text: str, *, limit: int = 5) -> list[str]:
        """Заголовки существующих заметок, упомянутых в тексте.

        Более длинные совпадения имеют приоритет: поиск идёт от длинных n-грамм
        к коротким, занятые позиции повторно не используются.
        """
        tokens = stem_tokens(text)
        used: set[int] = set()
        found: list[str] = []
        for size in range(min(_MAX_NGRAM, len(tokens)), 0, -1):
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
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return ()
        if not text.startswith("---"):
            return ()
        end = text.find("\n---", 3)
        head = text[: end if end > 0 else len(text)]
        match = _ALIASES_LINE.search(head)
        if not match:
            return ()
        items = [part.strip() for part in match.group(1).split(",")]
        return tuple(item for item in items if item)
