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
import re
from collections.abc import Callable, Iterable

from aiogram import Bot, Dispatcher, F
from aiogram.types import Message as TgMessage

from .config import Config
from .pipeline import Pipeline, Result
from .store import State

log = logging.getLogger(__name__)

RESUME_INTERVAL_S = 60

# Фаза 2 добавляет голосовые: эту строку нужно менять вместе с обработчиком.
UNSUPPORTED_REPLY = (
    "Этот тип сообщения пока не поддержан: принимаю только текст. Заметка не создана."
)

INTERNAL_ERROR_REPLY = "Внутренняя ошибка: заметка может быть не сохранена, отправь ещё раз"

_ERROR_LIMIT = 300
_URL_CREDENTIALS = re.compile(r"(://)[^/\s@]+@")


def _redact(text: str, secrets: Iterable[str]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[скрыто]")
    return text


def _safe_error(error: str | None, secrets: Iterable[str]) -> str:
    """Текст ошибки git может содержать URL с учётными данными: прячем и обрезаем.

    Лучшее усилие, не гарантия: секреты вырезаются до обрезки, но закодированные
    или нестандартные формы не ловятся.
    """
    text = _redact(error or "", secrets)
    text = _URL_CREDENTIALS.sub(r"\1[скрыто]@", text)
    return text if len(text) <= _ERROR_LIMIT else text[:_ERROR_LIMIT] + "…"


def is_allowed(cfg: Config, chat_id: int) -> bool:
    return chat_id in cfg.allowed_chat_ids


def reply_text(result: Result, uri: str | None, secrets: Iterable[str] = ()) -> str:
    """Текст ответа; известные секреты вырезаются из всей строки, а не из части."""
    return _redact(_compose(result, uri, secrets), secrets)


def _compose(result: Result, uri: str | None, secrets: Iterable[str]) -> str:
    if result.halted:
        return (
            "Синхронизация остановлена: истории git разошлись, сам я это не "
            "развожу. Заметка не потеряна и уедет сразу после того, как ты "
            f"разберёшься с расхождением. Подробности: {_safe_error(result.error, secrets)}"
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
            f"Синк отложен, повторю позже. Причина: {_safe_error(result.error, secrets)}"
        )
    return f"Не получилось: {_safe_error(result.error, secrets)}"


def build_dispatcher(cfg: Config, pipeline: Pipeline) -> Dispatcher:
    dp = Dispatcher()
    secrets = tuple(x for x in (cfg.tg_token, cfg.openai_api_key) if x)

    @dp.message(F.text)
    async def on_text(message: TgMessage) -> None:
        if not is_allowed(cfg, message.chat.id):
            log.warning("отклонён чат %s", message.chat.id)
            return
        try:
            origin = message.forward_origin
            pipeline.submit_text(
                message.chat.id,
                message.message_id,
                message.text or "",
                forwarded_from=origin.type if origin is not None else None,
            )
            result = pipeline.drive(message.chat.id, message.message_id)
        except Exception:
            # aiogram подтверждает обновление и после исключения: без ответа
            # потерянное сообщение осталось бы незамеченным.
            log.exception("ошибка при обработке сообщения")
            try:
                await message.answer(INTERNAL_ERROR_REPLY)
            except Exception:
                log.exception("не удалось отправить ответ об ошибке")
            return
        # Всё ниже выполняется после коммита: сбой здесь не повод просить повторить
        # сообщение, повтор получил бы другой message_id и создал бы дубль.
        uri: str | None = None
        if result.note_rel:
            try:
                uri = pipeline.obsidian_uri(result.note_rel)
            except Exception:
                log.exception("не удалось собрать ссылку obsidian://, отвечаю без неё")
        reply = reply_text(result, uri, secrets)
        try:
            await message.answer(reply)
        except Exception:
            log.exception("не удалось отправить ответ")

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
            results = resume()
        except Exception:
            log.exception("периодическое восстановление не удалось, продолжаю")
        else:
            done = sum(r.state is State.COMMITTED for r in results)
            if done:
                log.info("восстановлено незавершённых сообщений: %d", done)


async def run(cfg: Config, pipeline: Pipeline) -> None:
    bot = Bot(token=cfg.tg_token)
    dp = build_dispatcher(cfg, pipeline)
    resumer = asyncio.create_task(resume_loop(pipeline.resume_all, RESUME_INTERVAL_S))
    try:
        try:
            await dp.start_polling(bot)
        finally:
            resumer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await resumer
    finally:
        await bot.session.close()
