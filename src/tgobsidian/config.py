"""Чтение и валидация окружения. Единственный источник настроек."""

from __future__ import annotations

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
    inbox_dir: str = "Inbox"
    concepts_dir: str = "Concepts"
    maps_dir: str = "Maps"
    assets_dir: str = "assets"
    git_author_name: str = "tg-obsidian-bot"
    git_author_email: str = "bot@localhost"
    max_links_per_note: int = 5
    asr_model: str = "gpt-transcribe"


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
    return Config(
        tg_token=token,
        allowed_chat_ids=chat_ids,
        vault_path=vault,
        db_path=db,
        openai_api_key=api_key,
    )
