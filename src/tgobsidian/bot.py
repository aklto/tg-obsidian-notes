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

# Строку нужно менять вместе со списком обработчиков: она перечисляет, что бот принимает.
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

# Лимит скачивания файла ботом в Bot API, по документации Telegram; значение не
# проверялось на практике. Превышение всё равно даёт понятный ответ, а не traceback.
MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024

# Размер сам по себе длину не ограничивает: 20 МБ моно на 8–16 кбит/с — это 3–6 часов,
# а конвертация раздувает такую запись до 16 кГц PCM (32 КБ/с, то есть ~690 МБ за шесть
# часов) во временном каталоге, который на Debian 13 лежит в tmpfs, то есть в памяти.
# Полчаса — осознанный предел: это ~58 МБ промежуточного wav и три запроса к провайдеру,
# что уже на границе допустимой блокировки потока цикла событий, а диктовка длиннее
# получаса — это не голосовая заметка. Проверяется до скачивания.
MAX_VOICE_DURATION_S = 30 * 60
TOO_LONG_REPLY = (
    f"Запись длиннее {MAX_VOICE_DURATION_S // 60} минут я не обрабатываю: "
    "заметка не создана. Раздели её на части и отправь по частям."
)

# Два разных отказа требуют двух разных советов. До того, как submit_* вернул
# управление, строки в базе нет: повтор безопасен и нужен. После — строка есть,
# resume_all доиграет её из любого состояния, а повтор приедет с новым message_id,
# промахнётся по ключу идемпотентности и создаст вторую заметку на ту же диктовку.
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
            # Запись лежит вне vault и в заметку не вложена: обещать «аудио в
            # заметке» значило бы соврать про то, что владелец увидит на маке.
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
    # RECEIVED, TRANSCRIBED и ENRICHED остаются в pending(): resume_all вернётся к ним
    # через минуту, поэтому ответ не должен звучать как окончательный отказ.
    return (
        f"Пока не записал заметку: {_safe_error(result.error, secrets)}\n"
        "Сообщение не потеряно, повторю сам. Не отправляй повторно: "
        "получится вторая заметка."
    )


async def _answer(message: TgMessage, text: str) -> None:
    """Ответ, который не выносит исключение наружу: сбой отправки не должен
    превращаться в повторную обработку уже принятого сообщения."""
    try:
        await message.answer(text)
    except Exception:
        log.exception("не удалось отправить ответ")


def stuck_reply(result: Result, secrets: Iterable[str] = ()) -> str:
    """Отдельное сообщение владельцу о сообщении, которое не доигрывается.

    Уходит один раз: решение, когда предупреждать, принимает конвейер.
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
        # Флаг отделяет «строки в базе нет» от «строка есть»: только во втором
        # случае просить повтор нельзя.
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
            # aiogram подтверждает обновление и после исключения: без ответа
            # потерянное сообщение осталось бы незамеченным.
            log.exception("ошибка при обработке сообщения")
            await _answer(message, ACCEPTED_ERROR_REPLY if accepted else INTERNAL_ERROR_REPLY)
            return
        # Всё ниже выполняется после коммита: сбой здесь не повод просить повторить
        # сообщение, повтор получил бы другой message_id и создал бы дубль.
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
                # Оборванная загрузка выглядит как короткое целое аудио: контейнер
                # сообщает усечённую длину, и слой подготовки аудио её не поймает.
                # Заявленная Telegram длительность — единственный источник правды.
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
    """Итоги одного прохода восстановления: в журнал и владельцу.

    Общая и для прохода при старте, и для периодического: поводы одноразовые, и
    проход, который разберёт их молча, лишает владельца единственного шанса
    узнать об итоге. Committed и failed выходят из ``pending()``, а
    ``needs_alert`` поднимается ровно один раз на сообщение.
    """
    done = sum(r.state is State.COMMITTED for r in results)
    if done:
        log.info("восстановлено незавершённых сообщений: %d", done)
    if notify is None:
        return
    for result in results:
        # Доигранное сообщение обязано получить ответ: обработчик на него уже
        # ответил «повторю сам», и без этого владелец никогда не узнал бы, чем
        # кончилось.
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
    """Периодически доигрывает незавершённое. Исключение не выходит из цикла.

    Проход молчит, пока всё в порядке: владельцу уходит только то, что конвейер
    пометил ``needs_alert``, а он поднимает флаг один раз на сообщение.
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

    # Проход при старте — здесь, а не до создания бота: его итоги надо доставить, а
    # поводы одноразовые. Первый проход после падения — ровно тот, где отказ наиболее
    # вероятен, и промолчать в нём значило бы промолчать навсегда.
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
