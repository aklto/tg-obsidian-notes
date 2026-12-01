"""Точка входа: конфигурация, зависимости, запуск.

Доигрывание незавершённого живёт в ``bot.run``, а не здесь: его итоги надо
доставить владельцу, а для этого нужен уже созданный бот.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Iterable

from .asr import Asr, OpenAiAsr
from .bot import run
from .config import load_config
from .enrich import Enricher, OpenAiEnricher
from .index import VaultIndex
from .pipeline import Pipeline
from .store import Store
from .vaultgit import VaultGit


class _RedactingFormatter(logging.Formatter):
    """Вырезает известные секреты из итоговой строки лога, включая traceback.

    Секретов два, не один: ключ OpenAI попадает в сообщения об ошибках SDK так же
    легко, как токен бота — в URL Telegram.
    """

    def __init__(self, secrets: Iterable[str], fmt: str) -> None:
        super().__init__(fmt)
        self._secrets = tuple(s for s in secrets if s)

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        for secret in self._secrets:
            text = text.replace(secret, "[скрыто]")
        return text


def main() -> None:
    cfg = load_config(os.environ)

    handler = logging.StreamHandler()
    handler.setFormatter(
        _RedactingFormatter(
            (cfg.tg_token, cfg.openai_api_key or ""),
            "%(asctime)s %(levelname)s %(name)s %(message)s",
        )
    )
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    log = logging.getLogger("tgobsidian")

    store = Store(cfg.db_path)
    store.init_schema()
    index = VaultIndex(cfg.vault_path)
    index.rebuild()
    git = VaultGit(
        cfg.vault_path,
        author_name=cfg.git_author_name,
        author_email=cfg.git_author_email,
    )
    asr: Asr | None = None
    if cfg.openai_api_key:
        asr = OpenAiAsr(cfg.openai_api_key, model=cfg.asr_model)
    else:
        log.warning("OPENAI_API_KEY не задан: голосовые будут сохраняться без расшифровки")
    enricher: Enricher | None = None
    if cfg.llm_model.strip().lower() == "off":
        # Выключатель нужен для отката к поведению фазы 2 БЕЗ потери распознавания:
        # отсутствие ключа выключает и то, и другое.
        log.info("LLM_MODEL=off: обогащение выключено, заметки будут как в фазе 2")
    elif cfg.openai_api_key:
        enricher = OpenAiEnricher(
            cfg.openai_api_key, model=cfg.llm_model, timeout_s=cfg.llm_timeout_s
        )
    else:
        log.warning("OPENAI_API_KEY не задан: заметки будут без заголовков и связей от модели")
    pipeline = Pipeline(cfg, store, index, git, asr=asr, enricher=enricher)

    try:
        asyncio.run(run(cfg, pipeline))
    finally:
        store.close()


if __name__ == "__main__":
    main()
