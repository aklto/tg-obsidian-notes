"""Чтение и валидация окружения. Единственный источник настроек."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(RuntimeError):
    """Окружение задано некорректно."""


@dataclass(frozen=True)
class Config:
    tg_token: str = field(repr=False)
    allowed_chat_ids: frozenset[int]
    vault_path: Path
    db_path: Path
    openai_api_key: str | None = field(default=None, repr=False)
    # Каталог записей. None означает «рядом с базой»; важно только то, что он
    # вне vault: внутри его втянул бы в историю либо бот, либо автокоммит
    # obsidian-git на маке, а решение владельца — аудио в репозиторий не коммитить.
    audio_dir: Path | None = None
    # Имя vault для ссылок obsidian://. None означает «как называется каталог клона».
    vault_name: str | None = None
    inbox_dir: str = "Inbox"
    concepts_dir: str = "Concepts"
    maps_dir: str = "Maps"
    git_author_name: str = "tg-obsidian-bot"
    git_author_email: str = "bot@localhost"
    max_links_per_note: int = 5
    asr_model: str = "gpt-transcribe"
    # Выбор модели и его обоснование — в спеке фазы 3, раздел 3. Цены и даты
    # отключения здесь не дублируются: в коде они устареют молча.
    llm_model: str = "gpt-6-luna"
    # Таймаут одной фазы HTTP, а не общее время вызова: httpx применяет его к
    # connect, read, write и pool по отдельности, поэтому в худшем случае ожидание
    # складывается. Реального потолка на весь вызов здесь нет — если он понадобится,
    # его придётся ставить вызывающей стороне.
    llm_timeout_s: float = 15.0

    @property
    def audio_path(self) -> Path:
        """Каталог записей: заданный явно или подкаталог рядом с файлом базы."""
        return self.audio_dir if self.audio_dir is not None else self.db_path.parent / "audio"

    @property
    def obsidian_vault_name(self) -> str:
        """Имя vault, которое ждёт Obsidian на маке."""
        return self.vault_name or self.vault_path.name


def _required(env: Mapping[str, str], key: str) -> str:
    value = env.get(key, "").strip()
    if not value:
        raise ConfigError(f"{key} не задан")
    return value


def _parse_chat_ids(raw: str) -> frozenset[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ConfigError("ALLOWED_CHAT_IDS пуст")
    try:
        return frozenset(int(p) for p in parts)
    except ValueError as exc:
        raise ConfigError(f"ALLOWED_CHAT_IDS содержит нечисловое значение: {raw!r}") from exc


def load_config(env: Mapping[str, str]) -> Config:
    token = _required(env, "TG_BOT_TOKEN")
    chat_ids = _parse_chat_ids(_required(env, "ALLOWED_CHAT_IDS"))
    vault = Path(_required(env, "VAULT_PATH"))
    db = Path(_required(env, "DB_PATH"))
    api_key = (env.get("OPENAI_API_KEY") or "").strip() or None
    raw_audio = (env.get("AUDIO_DIR") or "").strip()
    vault_name = (env.get("VAULT_NAME") or "").strip() or None
    # Значение по умолчанию берётся из поля Config, а не повторяется литералом:
    # иначе два места разойдутся при первой же правке.
    llm_model = (env.get("LLM_MODEL") or "").strip() or Config.llm_model
    raw_timeout = (env.get("LLM_TIMEOUT_S") or "").strip()
    try:
        llm_timeout = float(raw_timeout) if raw_timeout else Config.llm_timeout_s
    except ValueError as exc:
        raise ConfigError(f"LLM_TIMEOUT_S не число: {raw_timeout!r}") from exc
    # isfinite обязателен: float("nan") <= 0 даёт False, то есть nan и inf прошли бы
    # проверку на положительность и уехали в таймаут HTTP-клиента.
    if not math.isfinite(llm_timeout) or llm_timeout <= 0:
        raise ConfigError(
            f"LLM_TIMEOUT_S должен быть положительным числом, получено {raw_timeout!r}"
        )
    raw_links = (env.get("MAX_LINKS_PER_NOTE") or "").strip()
    try:
        max_links = int(raw_links) if raw_links else Config.max_links_per_note
    except ValueError as exc:
        raise ConfigError(f"MAX_LINKS_PER_NOTE не целое: {raw_links!r}") from exc
    if max_links < 0:
        raise ConfigError(f"MAX_LINKS_PER_NOTE не может быть отрицательным: {max_links}")
    cfg = Config(
        tg_token=token,
        allowed_chat_ids=chat_ids,
        vault_path=vault,
        db_path=db,
        openai_api_key=api_key,
        audio_dir=Path(raw_audio) if raw_audio else None,
        vault_name=vault_name,
        llm_model=llm_model,
        llm_timeout_s=llm_timeout,
        max_links_per_note=max_links,
    )
    # Проверка структурная, а не стилистическая: внутри vault запись рано или поздно
    # окажется в истории репозитория заметок, и отменить это уже нельзя.
    if cfg.audio_path.resolve().is_relative_to(cfg.vault_path.resolve()):
        raise ConfigError(f"каталог записей внутри vault: {cfg.audio_path}")
    return cfg
