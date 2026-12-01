"""Reading and validating the environment. The single source of settings."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(RuntimeError):
    """The environment is misconfigured."""


@dataclass(frozen=True)
class Config:
    tg_token: str = field(repr=False)
    allowed_chat_ids: frozenset[int]
    vault_path: Path
    db_path: Path
    openai_api_key: str | None = field(default=None, repr=False)
    # Recordings directory. None means "next to the database"; what matters is only
    # that it is outside the vault: inside it, either the bot or the obsidian-git
    # auto-commit on the Mac would pull it into history, and the owner has decided
    # not to commit audio to the repository.
    audio_dir: Path | None = None
    # Vault name for obsidian:// links. None means "the name of the clone directory".
    vault_name: str | None = None
    inbox_dir: str = "Inbox"
    concepts_dir: str = "Concepts"
    maps_dir: str = "Maps"
    git_author_name: str = "tg-obsidian-bot"
    git_author_email: str = "bot@localhost"
    max_links_per_note: int = 5
    asr_model: str = "gpt-transcribe"
    # The model choice and its rationale are in the phase 3 spec, section 3. Prices
    # and shutdown dates are not duplicated here: in code they would go stale silently.
    llm_model: str = "gpt-6-luna"
    # Timeout of a single HTTP phase, not the total call time: httpx applies it to
    # connect, read, write and pool separately, so in the worst case the waits add up.
    # There is no real ceiling on the whole call here -- if one is needed, the caller
    # will have to impose it.
    llm_timeout_s: float = 15.0

    @property
    def audio_path(self) -> Path:
        """Recordings directory: set explicitly, or a subdirectory next to the database file."""
        return self.audio_dir if self.audio_dir is not None else self.db_path.parent / "audio"

    @property
    def obsidian_vault_name(self) -> str:
        """Vault name as Obsidian expects it on the Mac."""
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
    # The default comes from the Config field instead of being repeated as a literal:
    # otherwise the two places would drift apart on the first edit.
    llm_model = (env.get("LLM_MODEL") or "").strip() or Config.llm_model
    raw_timeout = (env.get("LLM_TIMEOUT_S") or "").strip()
    try:
        llm_timeout = float(raw_timeout) if raw_timeout else Config.llm_timeout_s
    except ValueError as exc:
        raise ConfigError(f"LLM_TIMEOUT_S не число: {raw_timeout!r}") from exc
    # isfinite is required: float("nan") <= 0 is False, so nan and inf would pass the
    # positivity check and end up as the HTTP client's timeout.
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
    # The check is structural, not stylistic: sooner or later a recording inside the
    # vault ends up in the notes repository's history, and that cannot be undone.
    if cfg.audio_path.resolve().is_relative_to(cfg.vault_path.resolve()):
        raise ConfigError(f"каталог записей внутри vault: {cfg.audio_path}")
    return cfg
