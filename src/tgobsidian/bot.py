"""Слой Telegram: приём сообщений, ответы и whitelist.

Не знает про файлы, git и ASR — всё это за ``Pipeline``.

``Pipeline.drive`` вызывается синхронно, прямо в потоке цикла событий, и это
сделано намеренно. Соединение sqlite в ``Store`` привязано к потоку, а у ``Pipeline``
нет замка: вынос ``drive`` в ``asyncio.to_thread`` или пул потоков либо упал бы сразу,
либо (при ``check_same_thread=False``) молча включил бы настоящую конкуренцию над
``_halted`` и над чтением-изменением-записью ``attempts + 1``. Цена решения: медленный
``git push`` блокирует приём сообщений секунд на девяносто. Это принято: Telegram
хранит недоставленные обновления 24 часа, ничего не теряется. Не «оптимизировать».

Незавершённое доигрывается не только на старте: ``resume_loop`` раз в
``RESUME_INTERVAL_S`` секунд вызывает ``Pipeline.resume_all``, иначе заметка после
мигнувшей сети лежала бы без коммита до перезапуска процесса.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable

from aiogram import Bot, Dispatcher, F
from aiogram.types import Message as TgMessage

from .config import Config
from .pipeline import Pipeline, Result
from .store import State

log = logging.getLogger(__name__)

RESUME_INTERVAL_S = 60

UNSUPPORTED_REPLY = (
    "Этот тип сообщения пока не поддержан: принимаю текст и голосовые. Заметка не создана."
)


def is_allowed(cfg: Config, chat_id: int) -> bool:
    return chat_id in cfg.allowed_chat_ids


def reply_text(result: Result, uri: str | None) -> str:
    if result.halted:
        return (
            "Синхронизация остановлена: истории git разошлись, сам я это не "
            "развожу. Заметка не потеряна и уедет сразу после того, как ты "
            f"разберёшься с расхождением. Подробности: {result.error}"
        )
    if result.state is State.COMMITTED:
        lines = [f"Заметка сохранена: {result.note_rel}"]
        if result.links:
            lines.append("Связи: " + ", ".join(f"[[{x}]]" for x in result.links))
        if uri:
            lines.append(uri)
        return "\n".join(lines)
    if result.state is State.NOTED:
        return (
            f"Заметка сохранена локально: {result.note_rel}\n"
            f"Синк отложен, повторю позже. Причина: {result.error}"
        )
    return f"Не получилось: {result.error}"


def build_dispatcher(cfg: Config, pipeline: Pipeline) -> Dispatcher:
    dp = Dispatcher()

    @dp.message(F.text)
    async def on_text(message: TgMessage) -> None:
        if not is_allowed(cfg, message.chat.id):
            log.warning("отклонён чат %s", message.chat.id)
            return
        origin = message.forward_origin
        pipeline.submit_text(
            message.chat.id,
            message.message_id,
            message.text or "",
            forwarded_from=origin.type if origin is not None else None,
        )
        result = pipeline.drive(message.chat.id, message.message_id)
        uri = pipeline.obsidian_uri(result.note_rel) if result.note_rel else None
        await message.answer(reply_text(result, uri))

    @dp.message()
    async def on_other(message: TgMessage) -> None:
        if not is_allowed(cfg, message.chat.id):
            log.warning("отклонён чат %s", message.chat.id)
            return
        await message.answer(UNSUPPORTED_REPLY)

    return dp


async def resume_loop(resume: Callable[[], list[Result]], interval_s: float) -> None:
    """Периодически доигрывает незавершённое. Исключение не выходит из цикла."""
    while True:
        await asyncio.sleep(interval_s)
        try:
            recovered = resume()
        except Exception:
            log.exception("периодическое восстановление не удалось, продолжаю")
        else:
            if recovered:
                log.info("восстановлено незавершённых сообщений: %d", len(recovered))


async def run(cfg: Config, pipeline: Pipeline) -> None:
    bot = Bot(token=cfg.tg_token)
    dp = build_dispatcher(cfg, pipeline)
    resumer = asyncio.create_task(resume_loop(pipeline.resume_all, RESUME_INTERVAL_S))
    try:
        await dp.start_polling(bot)
    finally:
        resumer.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await resumer
        await bot.session.close()
