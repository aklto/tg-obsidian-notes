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

import json
import re
import unicodedata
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
# Obsidian пишет алиасы двумя способами: строкой `aliases: [a, b]` и блоком через дефисы.
_ALIASES_INLINE = re.compile(r"^aliases:\s*\[(.*)\]\s*$", re.MULTILINE)
_ALIASES_BLOCK = re.compile(r"^aliases:[ \t]*\r?$\n((?:[ \t]*-[ \t]*.+\r?$\n?)+)", re.MULTILINE)
_BLOCK_ITEM = re.compile(r"^[ \t]*-[ \t]*(.+?)[ \t]*\r?$", re.MULTILINE)
# Верхняя граница нужна только как защита от абсурдно длинного заголовка.
_NGRAM_HARD_CAP = 16


def normalize(text: str) -> str:
    # NFC обязателен и стоит первым: в NFD «й» — это «и» плюс комбинирующий знак,
    # токенайзер [а-яё] знак теряет и рвёт слово на два. Без этого текст из
    # источника, отдающего NFD, не совпадает с заметкой в NFC ни разу, и ни одна
    # ссылка не находится. Касается не только концептов, но и всего сопоставления.
    return unicodedata.normalize("NFC", text).replace("ё", "е").replace("Ё", "Е").lower()


def stem_tokens(text: str) -> list[str]:
    tokens = _TOKEN.findall(normalize(text))
    out: list[str] = []
    for token in tokens:
        stemmer = _RU if re.search(r"[а-я]", token) else _EN
        out.append(stemmer.stemWord(token))
    return out


def _split_flow_sequence(body: str) -> list[str]:
    """Делит содержимое `[...]` по запятым, не разрывая закавыченные элементы.

    Наш же писатель квотит небезопасные значения, поэтому алиас «Smith, John»
    приезжает в кавычках и содержит запятую. Наивное деление строки по запятым
    разорвало бы такой элемент.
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
    """Снимает кавычки и декодирует escape-последовательности YAML-скаляра.

    Известный пробел, оставленный сознательно: односимвольные `y` и `n` в YAML 1.1
    — булевы значения, а notes._RESERVED_SCALARS их не перечисляет, поэтому такой
    алиас или тег был бы записан без кавычек. Недостижимо до фазы 3, которая начнёт
    писать теги от модели; лечится добавлением «y» и «n» в тот список.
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
        """Пересобирает индекс заново.

        Сначала в ключи попадают все заголовки, потом все алиасы: при совпадении
        ключа заголовок настоящей заметки не должен проигрывать чужому алиасу
        только из-за порядка файлов.
        """
        entries: list[IndexEntry] = []
        for path in sorted(self._vault.rglob("*.md")):
            rel = path.relative_to(self._vault)
            if any(part in self._ignore for part in rel.parts[:-1]):
                continue
            # Точечные имена пропускаются: после SIGKILL от write_note может остаться
            # временный файл, и без фильтра он станет записью индекса, уедет в
            # шортлист модели и может быть записан в заметку как [[.tmp-abc123]] —
            # битая ссылка в закоммиченной заметке навсегда.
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
        """Ключ сопоставления имени: то же понятие тождества, что у индекса.

        Нужен снаружи, чтобы дедупликация предложений модели шла по тому же
        правилу, по которому ищутся упоминания, а не по точному совпадению строк.
        """
        return _key(name)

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
        """Читает алиасы из frontmatter в обеих формах, которые пишет Obsidian.

        Один нечитаемый или не-UTF-8 файл не должен обрушивать пересборку индекса,
        поэтому исключения ловятся и дают пустой набор алиасов.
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
