"""Telegram layer: receiving messages, replying, and the whitelist.

It knows nothing about files, git or ASR; all of that sits behind ``Pipeline``.

``Pipeline.drive`` is called synchronously, right in the event-loop thread, and this is
deliberate. The sqlite connection in ``Store`` is bound to its thread, and ``Pipeline``
has no lock: moving ``drive`` into ``asyncio.to_thread`` or a thread pool would either
fail immediately or (with ``check_same_thread=False``) silently introduce real
concurrency over ``_halted`` and over the read-modify-write of ``attempts + 1``. The
price of this decision: a slow ``git push`` blocks message intake for up to ninety
seconds. That is accepted: Telegram keeps undelivered updates for 24 hours, so nothing
is lost. Do not "optimize" this.

Unfinished work is replayed not only at startup: ``resume_loop`` calls
``Pipeline.resume_all`` every ``RESUME_INTERVAL_S`` seconds, otherwise a note stuck
behind a network blip would sit uncommitted until the process was restarted.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import tempfile
from collections.abc import Awaitable, Callable, Iterable, Sequence
from pathlib import Path

from aiogram import Bot, Dispatcher, F
from aiogram.exceptions import TelegramAPIError
from aiogram.types import Message as TgMessage

from .audio import AudioError
from .config import Config
from .pipeline import Pipeline, Result
from .store import State

log = logging.getLogger(__name__)

RESUME_INTERVAL_S = 60

# Change this string together with the list of handlers: it lists what the bot accepts.
UNSUPPORTED_REPLY = (
    "Этот тип сообщения пока не поддержан: принимаю текст и голосовые. Заметка не создана."
)

TRUNCATED_REPLY = (
    "Файл дошёл не целиком или повреждён: длина записи не совпадает с заявленной. "
    "Заметка не создана, отправь голосовое ещё раз."
)
TOO_BIG_REPLY = "Файл слишком большой: бот не может его скачать. Заметка не создана."
DOWNLOAD_FAILED_REPLY = (
    "Не удалось скачать файл из Telegram. Заметка не создана, отправь ещё раз."
)

# Limit on file downloads by a bot in the Bot API, per the Telegram documentation; the
# value has not been verified in practice. Exceeding it still produces a clear reply
# rather than a traceback.
MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024

# File size alone does not bound duration: 20 MB of mono at 8-16 kbit/s is 3-6 hours, and
# conversion inflates such a recording to 16 kHz PCM (32 KB/s, i.e. ~690 MB for six
# hours) in a temporary directory that lives in tmpfs on Debian 13, that is, in memory.
# Half an hour is a deliberate cap: it is ~58 MB of intermediate wav and three requests
# to the provider, which is already at the edge of an acceptable event-loop block, and
# dictation longer than half an hour is not a voice note. Checked before downloading.
MAX_VOICE_DURATION_S = 30 * 60
TOO_LONG_REPLY = (
    f"Запись длиннее {MAX_VOICE_DURATION_S // 60} минут я не обрабатываю: "
    "заметка не создана. Раздели её на части и отправь по частям."
)

# Two different failures call for two different pieces of advice. Until submit_* has
# returned, there is no row in the database: resending is safe and necessary. After
# that, the row exists and resume_all will replay it from any state, while a resend
# would arrive with a new message_id, miss the idempotency key, and create a second
# note for the same dictation.
INTERNAL_ERROR_REPLY = "Внутренняя ошибка: сообщение не принято, отправь ещё раз"
ACCEPTED_ERROR_REPLY = (
    "Сообщение принято и не потеряно, но обработка прервалась на внутренней ошибке. "
    "Я доведу её сам. Не отправляй повторно: получится вторая заметка."
)

COMMAND_REPLY = "Команды пока не поддержаны, заметка не создана."

_ERROR_LIMIT = 300
_URL_CREDENTIALS = re.compile(r"(://)[^/\s@]+@")


def _redact(text: str, secrets: Iterable[str]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[скрыто]")
    return text


def _safe_error(error: str | None, secrets: Iterable[str]) -> str:
    """A git error message may contain a URL with credentials: hide them and truncate.

    Best effort, not a guarantee: secrets are cut out before truncation, but encoded
    or non-standard forms are not caught.
    """
    text = _redact(error or "", secrets)
    text = _URL_CREDENTIALS.sub(r"\1[скрыто]@", text)
    return text if len(text) <= _ERROR_LIMIT else text[:_ERROR_LIMIT] + "…"


def is_allowed(cfg: Config, chat_id: int) -> bool:
    return chat_id in cfg.allowed_chat_ids


def reply_text(result: Result, uri: str | None, secrets: Iterable[str] = ()) -> str:
    """Reply text; known secrets are redacted from the whole string, not just a part."""
    return _redact(_compose(result, uri, secrets), secrets)


def _compose(result: Result, uri: str | None, secrets: Iterable[str]) -> str:
    if result.halted:
        return (
            "Синхронизация остановлена: истории git разошлись, сам я это не "
            "развожу. Заметка не потеряна и уедет сразу после того, как ты "
            f"разберёшься с расхождением. Подробности: {_safe_error(result.error, secrets)}"
        )
    if result.disk_full:
        return (
            "Места на диске нет, писать заметку некуда: "
            f"{_safe_error(result.error, secrets)}\n"
            "Заметка не создана. Освободи место и отправь сообщение ещё раз."
        )
    if result.asr_deferred:
        return (
            "Аудио сохранено, расшифровка отложена: повторю сам. "
            f"Причина: {_safe_error(result.error, secrets)}\n"
            "Не отправляй повторно: получится вторая заметка."
        )
    if result.state is State.COMMITTED:
        lines = [f"Заметка сохранена: {result.note_rel}"]
        if result.asr_failed:
            # The recording lives outside the vault and is not embedded in the note:
            # promising "audio in the note" would be a lie about what the owner will
            # see on the Mac.
            lines.append(
                "Расшифровка не удалась. Запись сохранена на Pi, в заметке указано её имя."
            )
        if result.enrich_failed:
            lines.append(
                "Заголовок и связи — без модели: её ответ не получен. Это не влияет на "
                "сохранность заметки."
            )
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
    if result.state is State.FAILED:
        return f"Не получилось: {_safe_error(result.error, secrets)}"
    # RECEIVED, TRANSCRIBED and ENRICHED stay in pending(): resume_all will come back to
    # them in a minute, so the reply must not sound like a final refusal.
    return (
        f"Пока не записал заметку: {_safe_error(result.error, secrets)}\n"
        "Сообщение не потеряно, повторю сам. Не отправляй повторно: "
        "получится вторая заметка."
    )


async def _answer(message: TgMessage, text: str) -> None:
    """Reply without letting an exception escape: a send failure must not turn into
    reprocessing of a message that has already been accepted."""
    try:
        await message.answer(text)
    except Exception:
        log.exception("не удалось отправить ответ")


def stuck_reply(result: Result, secrets: Iterable[str] = ()) -> str:
    """A separate message to the owner about a message that cannot be replayed to the end.

    Sent once: the pipeline decides when to warn.
    """
    if result.state is State.FAILED:
        head = f"Сообщение {result.message_id} обработать не удалось, повторов больше не будет."
        tail = "Заметки нет: если она нужна, отправь сообщение ещё раз."
    else:
        head = (
            f"Сообщение {result.message_id} не удаётся довести до конца: "
            f"{result.attempts} неудач подряд."
        )
        tail = (
            "Сообщение не потеряно, я продолжаю повторять сам. "
            "Не отправляй повторно: получится вторая заметка."
        )
    return _redact(f"{head}\nПричина: {_safe_error(result.error, secrets)}\n{tail}", secrets)


def build_dispatcher(cfg: Config, pipeline: Pipeline) -> Dispatcher:
    dp = Dispatcher()
    secrets = tuple(x for x in (cfg.tg_token, cfg.openai_api_key) if x)

    @dp.message(F.text)
    async def on_text(message: TgMessage) -> None:
        if not is_allowed(cfg, message.chat.id):
            log.warning("отклонён чат %s", message.chat.id)
            return
        text = message.text or ""
        if text.startswith("/"):
            await _answer(message, COMMAND_REPLY)
            return
        # The flag separates "no row in the database" from "row exists": only in the
        # latter case is asking for a resend not allowed.
        accepted = False
        try:
            origin = message.forward_origin
            pipeline.submit_text(
                message.chat.id,
                message.message_id,
                text,
                forwarded_from=origin.type if origin is not None else None,
            )
            accepted = True
            result = pipeline.drive(message.chat.id, message.message_id)
        except Exception:
            # aiogram acknowledges the update even after an exception: without a reply
            # the lost message would go unnoticed.
            log.exception("ошибка при обработке сообщения")
            await _answer(message, ACCEPTED_ERROR_REPLY if accepted else INTERNAL_ERROR_REPLY)
            return
        # Everything below runs after the commit: a failure here is no reason to ask for
        # a resend, since the resend would get a different message_id and create a
        # duplicate.
        uri: str | None = None
        if result.note_rel:
            try:
                uri = pipeline.obsidian_uri(result.note_rel)
            except Exception:
                log.exception("не удалось собрать ссылку obsidian://, отвечаю без неё")
        await _answer(message, reply_text(result, uri, secrets))

    @dp.message(F.voice | F.audio)
    async def on_voice(message: TgMessage) -> None:
        if not is_allowed(cfg, message.chat.id):
            log.warning("отклонён чат %s", message.chat.id)
            return
        media = message.voice or message.audio
        bot_obj = message.bot
        if media is None or bot_obj is None:
            return
        if media.duration is not None and media.duration > MAX_VOICE_DURATION_S:
            log.warning("отклонена запись длиной %s с", media.duration)
            await _answer(message, TOO_LONG_REPLY)
            return
        if media.file_size is not None and media.file_size > MAX_DOWNLOAD_BYTES:
            await _answer(message, TOO_BIG_REPLY)
            return

        name = getattr(media, "file_name", None) or ""
        suffix = Path(name).suffix
        if not suffix[1:].isalnum():
            suffix = ""
        accepted = False
        try:
            with tempfile.TemporaryDirectory() as tmp:
                local = Path(tmp) / f"voice_{message.message_id}{suffix or '.ogg'}"
                try:
                    remote = (await bot_obj.get_file(media.file_id)).file_path
                    if remote is not None:
                        await bot_obj.download_file(remote, destination=local)
                except TelegramAPIError:
                    log.exception("не удалось скачать голосовое")
                    remote = None
                if remote is None:
                    await message.answer(DOWNLOAD_FAILED_REPLY)
                    return
                # An interrupted download looks like short but intact audio: the
                # container reports the truncated length, and the audio preparation layer
                # will not catch it. The duration declared by Telegram is the only source
                # of truth.
                declared = media.duration
                try:
                    if declared and not pipeline.duration_matches(local, float(declared)):
                        log.warning("длина файла не совпадает с заявленной %s с", declared)
                        await message.answer(TRUNCATED_REPLY)
                        return
                except AudioError:
                    log.exception("загруженный файл не читается")
                    await message.answer(TRUNCATED_REPLY)
                    return
                pipeline.submit_voice(message.chat.id, message.message_id, local)
                accepted = True
            result = pipeline.drive(message.chat.id, message.message_id)
        except Exception:
            log.exception("ошибка при обработке голосового")
            await _answer(message, ACCEPTED_ERROR_REPLY if accepted else INTERNAL_ERROR_REPLY)
            return
        uri: str | None = None
        if result.note_rel:
            try:
                uri = pipeline.obsidian_uri(result.note_rel)
            except Exception:
                log.exception("не удалось собрать ссылку obsidian://, отвечаю без неё")
        await _answer(message, reply_text(result, uri, secrets))

    @dp.message()
    async def on_other(message: TgMessage) -> None:
        if not is_allowed(cfg, message.chat.id):
            log.warning("отклонён чат %s", message.chat.id)
            return
        await message.answer(UNSUPPORTED_REPLY)

    return dp


async def drain_pass(
    results: Sequence[Result],
    notify: Callable[[Result], Awaitable[None]] | None = None,
) -> None:
    """Outcome of one recovery pass: to the log and to the owner.

    Shared by the startup pass and the periodic one: the triggers are one-shot, and a
    pass that works through them silently deprives the owner of their only chance to
    learn the outcome. Committed and failed leave ``pending()``, and ``needs_alert``
    is raised exactly once per message.
    """
    done = sum(r.state is State.COMMITTED for r in results)
    if done:
        log.info("восстановлено незавершённых сообщений: %d", done)
    if notify is None:
        return
    for result in results:
        # A replayed message must get a reply: the handler has already answered it with
        # "I will retry myself", and without this the owner would never learn how it
        # ended.
        if not (result.needs_alert or result.state is State.COMMITTED):
            continue
        try:
            await notify(result)
        except Exception:
            log.exception("не удалось сообщить владельцу об итоге сообщения")


async def resume_loop(
    resume: Callable[[], list[Result]],
    interval_s: float,
    notify: Callable[[Result], Awaitable[None]] | None = None,
) -> None:
    """Periodically replays unfinished work. An exception never escapes the loop.

    A pass stays silent while all is well: the owner receives only what the pipeline
    marked ``needs_alert``, and it raises that flag once per message.
    """
    while True:
        await asyncio.sleep(interval_s)
        try:
            results = resume()
        except Exception:
            log.exception("периодическое восстановление не удалось, продолжаю")
            continue
        await drain_pass(results, notify)


async def run(cfg: Config, pipeline: Pipeline) -> None:
    bot = Bot(token=cfg.tg_token)
    dp = build_dispatcher(cfg, pipeline)
    secrets = tuple(x for x in (cfg.tg_token, cfg.openai_api_key) if x)

    async def notify(result: Result) -> None:
        if result.needs_alert:
            await bot.send_message(result.chat_id, stuck_reply(result, secrets))
            return
        uri: str | None = None
        if result.note_rel:
            try:
                uri = pipeline.obsidian_uri(result.note_rel)
            except Exception:
                log.exception("не удалось собрать ссылку obsidian://, отвечаю без неё")
        await bot.send_message(result.chat_id, reply_text(result, uri, secrets))

    # The startup pass lives here, not before the bot is created: its outcomes have to be
    # delivered, and the triggers are one-shot. The first pass after a crash is exactly
    # where a failure is most likely, and staying silent in it would mean staying silent
    # forever.
    try:
        startup = pipeline.resume_all()
    except Exception:
        log.exception("восстановление при старте не удалось, продолжаю")
    else:
        await drain_pass(startup, notify)

    resumer = asyncio.create_task(resume_loop(pipeline.resume_all, RESUME_INTERVAL_S, notify))
    try:
        try:
            await dp.start_polling(bot)
        finally:
            resumer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await resumer
    finally:
        await bot.session.close()
