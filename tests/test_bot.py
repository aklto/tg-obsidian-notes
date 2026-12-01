import asyncio
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram import Dispatcher

from tgobsidian import bot
from tgobsidian.__main__ import _RedactingFormatter
from tgobsidian.bot import (
    DOWNLOAD_FAILED_REPLY,
    INTERNAL_ERROR_REPLY,
    TOO_BIG_REPLY,
    TRUNCATED_REPLY,
    UNSUPPORTED_REPLY,
    build_dispatcher,
    drain_pass,
    is_allowed,
    reply_text,
    resume_loop,
)
from tgobsidian.config import Config
from tgobsidian.pipeline import Result
from tgobsidian.store import State

CFG = Config(
    tg_token="123456789:FAKE-TOKEN-FOR-TESTS",
    allowed_chat_ids=frozenset({1, 2}),
    vault_path=Path("/tmp/vault"),
    db_path=Path("/tmp/state.db"),
)


def test_is_allowed_accepts_whitelisted() -> None:
    assert is_allowed(CFG, 1) is True
    assert is_allowed(CFG, 2) is True


def test_is_allowed_rejects_others() -> None:
    assert is_allowed(CFG, 123456789) is False


def test_reply_on_committed_mentions_links_and_uri() -> None:
    text = reply_text(
        Result(note_rel="Inbox/a.md", state=State.COMMITTED, links=("Docker",)),
        "obsidian://open?vault=v&file=Inbox%2Fa.md",
    )
    assert "Inbox/a.md" in text
    assert "Docker" in text
    assert "obsidian://" in text


def test_reply_on_noted_says_sync_is_delayed_not_done() -> None:
    text = reply_text(
        Result(note_rel="Inbox/a.md", state=State.NOTED, error="network down"), None
    )
    assert "отложен" in text.lower()
    assert "✅" not in text


def test_reply_on_halt_differs_and_does_not_promise_retry() -> None:
    retry = reply_text(Result(note_rel="Inbox/a.md", state=State.NOTED, error="x"), None)
    halt = reply_text(
        Result(note_rel="Inbox/a.md", state=State.NOTED, error="x", halted=True), None
    )
    assert halt != retry
    assert "повторю" not in halt.lower()
    assert "не потеряна" in halt
    assert "✅" not in halt


def test_reply_on_halt_before_note_is_written_is_still_a_halt() -> None:
    text = reply_text(Result(note_rel=None, state=State.RECEIVED, error="x", halted=True), None)
    assert "Не получилось" not in text
    assert "не потеряна" in text


def test_reply_on_failed_reports_error() -> None:
    text = reply_text(Result(note_rel=None, state=State.FAILED, error="boom"), None)
    assert "boom" in text


def test_reply_without_links_omits_links_section() -> None:
    text = reply_text(
        Result(note_rel="Inbox/a.md", state=State.COMMITTED, links=()), "obsidian://x"
    )
    assert "Связи" not in text


def test_unsupported_reply_is_explicit_and_names_text_and_voice() -> None:
    lowered = UNSUPPORTED_REPLY.lower()
    assert "не поддерж" in lowered
    assert "текст" in lowered
    assert "голос" in lowered


def _handlers(dp: Dispatcher) -> list[Any]:
    return [h.callback for h in dp.message.handlers]


def _fake_message(chat_id: int, text: str | None, forward: str | None = None) -> Any:
    return SimpleNamespace(
        chat=SimpleNamespace(id=chat_id),
        message_id=7,
        text=text,
        forward_origin=SimpleNamespace(type=forward) if forward else None,
        answer=AsyncMock(),
    )


def _fake_pipeline() -> MagicMock:
    pipe = MagicMock()
    pipe.drive.return_value = Result(note_rel="Inbox/a.md", state=State.COMMITTED)
    pipe.obsidian_uri.return_value = "obsidian://open?vault=v&file=a"
    return pipe


def test_build_dispatcher_registers_text_voice_and_fallback_handlers() -> None:
    dp = build_dispatcher(CFG, _fake_pipeline())
    assert isinstance(dp, Dispatcher)
    assert len(_handlers(dp)) == 3


async def test_text_from_unknown_chat_is_ignored_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pipe = _fake_pipeline()
    on_text = _handlers(build_dispatcher(CFG, pipe))[0]
    msg = _fake_message(999, "секрет")
    with caplog.at_level(logging.WARNING, logger="tgobsidian.bot"):
        await on_text(msg)
    pipe.submit_text.assert_not_called()
    pipe.drive.assert_not_called()
    msg.answer.assert_not_awaited()
    assert any("999" in r.getMessage() for r in caplog.records)


async def test_unsupported_from_unknown_chat_gets_no_reply() -> None:
    on_other = _handlers(build_dispatcher(CFG, _fake_pipeline()))[2]
    msg = _fake_message(999, None)
    await on_other(msg)
    msg.answer.assert_not_awaited()


async def test_unsupported_from_allowed_chat_gets_explicit_reply() -> None:
    pipe = _fake_pipeline()
    on_other = _handlers(build_dispatcher(CFG, pipe))[2]
    msg = _fake_message(1, None)
    await on_other(msg)
    msg.answer.assert_awaited_once_with(UNSUPPORTED_REPLY)
    pipe.submit_text.assert_not_called()


async def test_text_from_allowed_chat_is_submitted_driven_and_answered() -> None:
    pipe = _fake_pipeline()
    on_text = _handlers(build_dispatcher(CFG, pipe))[0]
    msg = _fake_message(1, "привет", forward="channel")
    await on_text(msg)
    pipe.submit_text.assert_called_once_with(1, 7, "привет", forwarded_from="channel")
    pipe.drive.assert_called_once_with(1, 7)
    msg.answer.assert_awaited_once()
    assert "Inbox/a.md" in msg.answer.await_args.args[0]


async def test_resume_loop_survives_exceptions_and_keeps_running() -> None:
    calls = 0
    third = asyncio.Event()

    def flaky() -> list[Result]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient")
        if calls == 3:
            third.set()
        return []

    task = asyncio.create_task(resume_loop(flaky, 0.001))
    await asyncio.wait_for(third.wait(), timeout=5)
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls >= 3


async def test_resume_loop_logs_failure(caplog: pytest.LogCaptureFixture) -> None:
    seen = asyncio.Event()

    def boom() -> list[Result]:
        seen.set()
        raise RuntimeError("transient")

    with caplog.at_level(logging.ERROR, logger="tgobsidian.bot"):
        task = asyncio.create_task(resume_loop(boom, 0.001))
        await asyncio.wait_for(seen.wait(), timeout=5)
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert any(r.exc_info for r in caplog.records)


async def test_resume_loop_stays_silent_about_messages_still_in_flight() -> None:
    stuck = Result(
        note_rel=None,
        state=State.NOTED,
        error="permission denied (publickey)",
        chat_id=1,
        message_id=7,
        attempts=10,
        needs_alert=True,
    )
    # A message that has not finished playing stays silent: the handler already replied to it.
    quiet = Result(note_rel=None, state=State.NOTED, error="x", chat_id=1, message_id=8)
    seen = asyncio.Event()
    notify = AsyncMock(side_effect=lambda _r: seen.set())

    task = asyncio.create_task(resume_loop(lambda: [stuck, quiet], 0.001, notify))
    await asyncio.wait_for(seen.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert notify.await_args_list[0].args[0] is stuck
    assert all(call.args[0] is stuck for call in notify.await_args_list)


async def test_resume_loop_survives_a_failing_notification() -> None:
    stuck = Result(note_rel=None, state=State.NOTED, error="x", chat_id=1, needs_alert=True)
    calls = 0

    def resume() -> list[Result]:
        nonlocal calls
        calls += 1
        return [stuck]

    notify = AsyncMock(side_effect=RuntimeError("telegram down"))
    task = asyncio.create_task(resume_loop(resume, 0.001, notify))
    await asyncio.sleep(0.05)
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls >= 2


def test_stuck_reply_names_the_failure_and_warns_against_resending() -> None:
    text = bot.stuck_reply(
        Result(
            note_rel=None,
            state=State.NOTED,
            error="permission denied (publickey)",
            chat_id=1,
            message_id=7,
            attempts=10,
            needs_alert=True,
        ),
        (),
    )
    assert "10" in text
    assert "publickey" in text
    assert "втор" in text.lower()


def test_stuck_reply_hides_secrets() -> None:
    text = bot.stuck_reply(
        Result(note_rel=None, state=State.NOTED, error=f"key {CFG.tg_token}", needs_alert=True),
        (CFG.tg_token,),
    )
    assert CFG.tg_token not in text


def test_resume_interval_is_a_minute() -> None:
    assert bot.RESUME_INTERVAL_S == 60


def test_log_formatter_redacts_token_in_message_and_traceback() -> None:
    fmt = _RedactingFormatter((CFG.tg_token,), "%(message)s")
    try:
        raise RuntimeError(f"url /bot{CFG.tg_token}/getUpdates")
    except RuntimeError:
        record = logging.LogRecord(
            "x", logging.ERROR, __file__, 1, "token=%s", (CFG.tg_token,), sys.exc_info()
        )
    out = fmt.format(record)
    assert CFG.tg_token not in out
    assert "[скрыто]" in out


def test_log_formatter_redacts_the_openai_key_too() -> None:
    fmt = _RedactingFormatter((CFG.tg_token, "sk-live-key"), "%(message)s")
    record = logging.LogRecord(
        "x", logging.ERROR, __file__, 1, "auth %s and %s", (CFG.tg_token, "sk-live-key"), None
    )
    out = fmt.format(record)
    assert "sk-live-key" not in out
    assert CFG.tg_token not in out


async def test_submit_failure_gets_fixed_reply_without_exception_text() -> None:
    pipe = _fake_pipeline()
    pipe.submit_text.side_effect = RuntimeError("disk full at /secret/path")
    on_text = _handlers(build_dispatcher(CFG, pipe))[0]
    msg = _fake_message(1, "привет")
    await on_text(msg)
    msg.answer.assert_awaited_once_with(INTERNAL_ERROR_REPLY)
    assert "secret" not in INTERNAL_ERROR_REPLY


async def test_failing_error_reply_does_not_raise() -> None:
    pipe = _fake_pipeline()
    pipe.submit_text.side_effect = RuntimeError("x")
    on_text = _handlers(build_dispatcher(CFG, pipe))[0]
    msg = _fake_message(1, "привет")
    msg.answer.side_effect = RuntimeError("send failed")
    await on_text(msg)


def test_reply_hides_url_credentials_and_truncates_error() -> None:
    err = "fatal: https://user:pass@example.com/r.git " + "x" * 1000
    text = reply_text(Result(note_rel="a.md", state=State.NOTED, error=err), None)
    assert "user:pass" not in text
    assert len(text) < 500


def test_config_repr_hides_secrets() -> None:
    cfg = Config(
        tg_token="tok-secret",
        allowed_chat_ids=frozenset({1}),
        vault_path=Path("/v"),
        db_path=Path("/d"),
        openai_api_key="sk-secret",
    )
    assert "secret" not in repr(cfg)


async def test_failed_final_send_does_not_ask_to_resend() -> None:
    pipe = _fake_pipeline()
    on_text = _handlers(build_dispatcher(CFG, pipe))[0]
    msg = _fake_message(1, "привет")
    msg.answer.side_effect = RuntimeError("network blip")
    await on_text(msg)
    pipe.drive.assert_called_once()
    msg.answer.assert_awaited_once()
    assert msg.answer.await_args.args[0] != INTERNAL_ERROR_REPLY


def test_secrets_in_error_do_not_survive_into_reply() -> None:
    err = f"fatal: bot{CFG.tg_token} and sk-live-key " + "x" * 400
    text = reply_text(
        Result(note_rel="a.md", state=State.NOTED, error=err),
        None,
        (CFG.tg_token, "sk-live-key"),
    )
    assert CFG.tg_token not in text
    assert "sk-live-key" not in text


async def test_uri_failure_after_commit_replies_without_link_not_internal_error() -> None:
    pipe = _fake_pipeline()
    pipe.obsidian_uri.side_effect = RuntimeError("boom")
    on_text = _handlers(build_dispatcher(CFG, pipe))[0]
    msg = _fake_message(1, "привет")
    await on_text(msg)
    msg.answer.assert_awaited_once()
    reply = msg.answer.await_args.args[0]
    assert reply != INTERNAL_ERROR_REPLY
    assert "Inbox/a.md" in reply
    assert "obsidian://" not in reply


async def test_handler_passes_config_secrets_to_reply() -> None:
    cfg = Config(
        tg_token="111:tok-secret",
        allowed_chat_ids=frozenset({1}),
        vault_path=Path("/v"),
        db_path=Path("/d"),
        openai_api_key="sk-live-key",
    )
    pipe = _fake_pipeline()
    pipe.drive.return_value = Result(
        note_rel="Inbox/a.md",
        state=State.NOTED,
        error="push to https://x/111:tok-secret failed, key sk-live-key",
    )
    on_text = _handlers(build_dispatcher(cfg, pipe))[0]
    msg = _fake_message(1, "привет")
    await on_text(msg)
    reply = msg.answer.await_args.args[0]
    assert "tok-secret" not in reply
    assert "sk-live-key" not in reply


async def test_secret_in_note_path_is_masked_in_final_reply() -> None:
    pipe = _fake_pipeline()
    pipe.drive.return_value = Result(note_rel=f"Inbox/{CFG.tg_token}.md", state=State.COMMITTED)
    on_text = _handlers(build_dispatcher(CFG, pipe))[0]
    msg = _fake_message(1, "привет")
    await on_text(msg)
    assert CFG.tg_token not in msg.answer.await_args.args[0]


def test_reply_text_masks_secrets_in_path_and_links_by_itself() -> None:
    text = reply_text(
        Result(
            note_rel=f"Inbox/{CFG.tg_token}.md",
            state=State.COMMITTED,
            links=("note-sk-live-key",),
        ),
        f"obsidian://open?file={CFG.tg_token}",
        (CFG.tg_token, "sk-live-key"),
    )
    assert CFG.tg_token not in text
    assert "sk-live-key" not in text


def test_unsupported_reply_has_no_stale_text_only_claim() -> None:
    assert "только текст" not in UNSUPPORTED_REPLY.lower()


def test_submit_error_reply_asks_to_resend_because_nothing_was_stored() -> None:
    assert "ещё раз" in INTERNAL_ERROR_REPLY


async def test_drive_failure_does_not_ask_to_resend_an_accepted_message() -> None:
    pipe = _fake_pipeline()
    pipe.drive.side_effect = RuntimeError("database or disk is full")
    on_text = _handlers(build_dispatcher(CFG, pipe))[0]
    msg = _fake_message(1, "привет")
    await on_text(msg)
    pipe.submit_text.assert_called_once()
    reply = msg.answer.await_args.args[0]
    assert reply != INTERNAL_ERROR_REPLY
    assert "ещё раз" not in reply
    assert "втор" in reply.lower()


async def test_voice_drive_failure_does_not_ask_to_resend_an_accepted_message() -> None:
    pipe = _voice_pipeline()
    pipe.drive.side_effect = RuntimeError("database or disk is full")
    on_voice = _handlers(build_dispatcher(CFG, pipe))[1]
    msg = _voice_message()
    await on_voice(msg)
    pipe.submit_voice.assert_called_once()
    reply = msg.answer.await_args.args[0]
    assert reply != INTERNAL_ERROR_REPLY
    assert "ещё раз" not in reply
    assert "втор" in reply.lower()


def test_reply_on_retryable_state_promises_retry_and_warns_about_duplicate() -> None:
    text = reply_text(Result(note_rel=None, state=State.RECEIVED, error="disk full"), None)
    assert "повторю" in text.lower()
    assert "втор" in text.lower()


def test_reply_on_failed_state_stays_final_and_promises_nothing() -> None:
    text = reply_text(Result(note_rel=None, state=State.FAILED, error="boom"), None)
    assert "повторю" not in text.lower()


async def test_command_text_is_not_stored_as_a_note() -> None:
    pipe = _fake_pipeline()
    on_text = _handlers(build_dispatcher(CFG, pipe))[0]
    msg = _fake_message(1, "/start")
    await on_text(msg)
    pipe.submit_text.assert_not_called()
    pipe.drive.assert_not_called()
    msg.answer.assert_awaited_once_with(bot.COMMAND_REPLY)


def _voice_message(
    chat_id: int = 1,
    *,
    duration: int | None = 5,
    file_size: int | None = 1000,
    audio: bool = False,
    file_name: str | None = None,
) -> Any:
    media = SimpleNamespace(
        file_id="fid", duration=duration, file_size=file_size, file_name=file_name
    )
    downloaded: list[Path] = []

    async def download_file(path: str, destination: Path) -> None:
        destination.write_bytes(b"ogg")
        downloaded.append(destination)

    bot_obj = SimpleNamespace(
        get_file=AsyncMock(return_value=SimpleNamespace(file_path="voice/x.oga")),
        download_file=AsyncMock(side_effect=download_file),
    )
    return SimpleNamespace(
        chat=SimpleNamespace(id=chat_id),
        message_id=9,
        voice=None if audio else media,
        audio=media if audio else None,
        bot=bot_obj,
        answer=AsyncMock(),
        downloaded=downloaded,
    )


def _voice_pipeline(*, matches: bool = True) -> MagicMock:
    pipe = _fake_pipeline()
    pipe.duration_matches.return_value = matches
    pipe.drive.return_value = Result(note_rel="Inbox/v.md", state=State.COMMITTED)
    return pipe


async def test_voice_from_unknown_chat_is_ignored() -> None:
    pipe = _voice_pipeline()
    on_voice = _handlers(build_dispatcher(CFG, pipe))[1]
    msg = _voice_message(999)
    await on_voice(msg)
    msg.bot.get_file.assert_not_awaited()
    pipe.submit_voice.assert_not_called()
    msg.answer.assert_not_awaited()


async def test_voice_is_downloaded_submitted_driven_and_answered() -> None:
    pipe = _voice_pipeline()
    on_voice = _handlers(build_dispatcher(CFG, pipe))[1]
    msg = _voice_message(duration=5)
    await on_voice(msg)
    pipe.duration_matches.assert_called_once()
    assert pipe.duration_matches.call_args.args[1] == 5.0
    pipe.submit_voice.assert_called_once()
    assert pipe.submit_voice.call_args.args[:2] == (1, 9)
    pipe.drive.assert_called_once_with(1, 9)
    assert "Inbox/v.md" in msg.answer.await_args.args[0]


async def test_truncated_voice_is_refused_and_creates_nothing() -> None:
    pipe = _voice_pipeline(matches=False)
    on_voice = _handlers(build_dispatcher(CFG, pipe))[1]
    msg = _voice_message()
    await on_voice(msg)
    pipe.submit_voice.assert_not_called()
    pipe.drive.assert_not_called()
    msg.answer.assert_awaited_once_with(TRUNCATED_REPLY)


async def test_voice_without_declared_duration_skips_the_check_and_is_processed() -> None:
    pipe = _voice_pipeline()
    on_voice = _handlers(build_dispatcher(CFG, pipe))[1]
    msg = _voice_message(duration=None, audio=True)
    await on_voice(msg)
    pipe.drive.assert_called_once()
    pipe.duration_matches.assert_not_called()


async def test_unreadable_downloaded_file_gets_truncated_reply_and_no_note() -> None:
    from tgobsidian.audio import AudioError

    pipe = _voice_pipeline()
    pipe.duration_matches.side_effect = AudioError("битый файл")
    on_voice = _handlers(build_dispatcher(CFG, pipe))[1]
    msg = _voice_message()
    await on_voice(msg)
    pipe.submit_voice.assert_not_called()
    msg.answer.assert_awaited_once_with(TRUNCATED_REPLY)


async def test_oversized_voice_gets_clear_reply_without_download() -> None:
    pipe = _voice_pipeline()
    on_voice = _handlers(build_dispatcher(CFG, pipe))[1]
    msg = _voice_message(file_size=bot.MAX_DOWNLOAD_BYTES + 1)
    await on_voice(msg)
    msg.bot.get_file.assert_not_awaited()
    pipe.submit_voice.assert_not_called()
    msg.answer.assert_awaited_once_with(TOO_BIG_REPLY)


async def test_too_long_voice_is_refused_before_download() -> None:
    pipe = _voice_pipeline()
    on_voice = _handlers(build_dispatcher(CFG, pipe))[1]
    msg = _voice_message(duration=bot.MAX_VOICE_DURATION_S + 1, file_size=None)
    await on_voice(msg)
    msg.bot.get_file.assert_not_awaited()
    assert msg.downloaded == []
    pipe.submit_voice.assert_not_called()
    pipe.drive.assert_not_called()
    msg.answer.assert_awaited_once_with(bot.TOO_LONG_REPLY)


async def test_voice_at_the_duration_limit_is_still_processed() -> None:
    pipe = _voice_pipeline()
    on_voice = _handlers(build_dispatcher(CFG, pipe))[1]
    msg = _voice_message(duration=bot.MAX_VOICE_DURATION_S)
    await on_voice(msg)
    pipe.submit_voice.assert_called_once()


def test_duration_cap_is_half_an_hour() -> None:
    assert bot.MAX_VOICE_DURATION_S == 30 * 60


async def test_download_failure_gets_clear_reply_not_traceback() -> None:
    from aiogram.exceptions import TelegramAPIError

    pipe = _voice_pipeline()
    on_voice = _handlers(build_dispatcher(CFG, pipe))[1]
    msg = _voice_message()
    msg.bot.get_file.side_effect = TelegramAPIError(
        method=MagicMock(), message="file is too big"
    )
    await on_voice(msg)
    pipe.submit_voice.assert_not_called()
    msg.answer.assert_awaited_once_with(DOWNLOAD_FAILED_REPLY)


async def test_voice_pipeline_exception_gets_internal_error_reply() -> None:
    pipe = _voice_pipeline()
    pipe.submit_voice.side_effect = RuntimeError("boom")
    on_voice = _handlers(build_dispatcher(CFG, pipe))[1]
    msg = _voice_message()
    await on_voice(msg)
    msg.answer.assert_awaited_once_with(INTERNAL_ERROR_REPLY)


async def test_audio_file_keeps_its_extension_for_the_pipeline() -> None:
    pipe = _voice_pipeline()
    on_voice = _handlers(build_dispatcher(CFG, pipe))[1]
    msg = _voice_message(audio=True, file_name="memo.mp3")
    await on_voice(msg)
    assert pipe.submit_voice.call_args.args[2].suffix == ".mp3"


def test_reply_on_asr_failure_says_the_recording_is_kept_but_not_in_the_note() -> None:
    text = reply_text(
        Result(note_rel="Inbox/v.md", state=State.COMMITTED, asr_failed=True), None
    )
    lowered = text.lower()
    assert "Inbox/v.md" in text
    assert "запись сохранена" in lowered
    assert "расшифров" in lowered
    # The note has no attachment, so it must not promise one.
    assert "в заметке" in lowered
    assert "аудио сохранено в заметке" not in lowered


def test_reply_on_deferred_transcription_says_saved_and_deferred_not_failed() -> None:
    text = reply_text(
        Result(note_rel=None, state=State.RECEIVED, error="429", asr_deferred=True), None
    )
    lowered = text.lower()
    assert "аудио сохранено" in lowered
    assert "отложен" in lowered
    assert "не удалась" not in lowered
    assert "втор" in lowered


def test_reply_on_exhausted_transcription_says_it_failed() -> None:
    text = reply_text(
        Result(note_rel="Inbox/v.md", state=State.COMMITTED, asr_failed=True), None
    )
    assert "не удалась" in text.lower()
    assert "отложен" not in text.lower()


def test_reply_without_asr_failure_does_not_mention_transcription() -> None:
    text = reply_text(Result(note_rel="Inbox/v.md", state=State.COMMITTED), None)
    assert "расшифров" not in text.lower()


def test_reply_on_full_disk_is_distinct_and_says_nothing_was_created() -> None:
    text = reply_text(
        Result(
            note_rel=None,
            state=State.FAILED,
            error="свободно 1 МБ при минимуме 200 МБ: заметка не записана",
            disk_full=True,
        ),
        None,
    )
    lowered = text.lower()
    assert "места" in lowered
    assert "не создана" in lowered
    assert "200" in text


async def test_resume_loop_reports_a_recovered_message_to_its_chat() -> None:
    done = Result(
        note_rel="Inbox/a.md", state=State.COMMITTED, chat_id=1, message_id=7, links=("Docker",)
    )
    pending = Result(note_rel="Inbox/b.md", state=State.NOTED, chat_id=1, message_id=8)
    seen = asyncio.Event()
    notify = AsyncMock(side_effect=lambda _r: seen.set())

    task = asyncio.create_task(resume_loop(lambda: [done, pending], 0.001, notify))
    await asyncio.wait_for(seen.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # We report on a message that has finished playing and stay silent about one still
    # in progress.
    assert all(call.args[0] is done for call in notify.await_args_list)


async def test_drain_pass_delivers_a_one_shot_alert() -> None:
    """The reasons are one-shot, so the pass must hand them over, not just count them.

    ``needs_alert`` is raised exactly once per message, and FAILED is irreversible: a pass
    that processes the outcomes silently deprives the owner of the only chance to learn
    that the message will never finish playing.
    """
    alert = Result(note_rel=None, state=State.FAILED, chat_id=1, message_id=7, needs_alert=True)
    quiet = Result(note_rel="Inbox/b.md", state=State.NOTED, chat_id=1, message_id=8)
    notify = AsyncMock()

    await drain_pass([alert, quiet], notify)

    assert [call.args[0] for call in notify.await_args_list] == [alert]


async def test_drain_pass_survives_a_failing_notification() -> None:
    done = Result(note_rel="Inbox/a.md", state=State.COMMITTED, chat_id=1, message_id=7)
    await drain_pass([done], AsyncMock(side_effect=RuntimeError("telegram упал")))


async def test_startup_pass_goes_through_the_same_delivery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first pass after a crash is the one where a failure is most likely.

    Its outcomes used to be summed and discarded: an alert lost here was never repeated.
    """
    alert = Result(note_rel=None, state=State.FAILED, chat_id=1, message_id=7, needs_alert=True)
    drained: list[list[Result]] = []

    async def fake_drain(results: Any, _notify: Any = None) -> None:
        drained.append(list(results))

    monkeypatch.setattr(bot, "drain_pass", fake_drain)
    tg = MagicMock()
    tg.session.close = AsyncMock()
    monkeypatch.setattr(bot, "Bot", MagicMock(return_value=tg))
    dispatcher = SimpleNamespace(start_polling=AsyncMock())
    monkeypatch.setattr(bot, "build_dispatcher", MagicMock(return_value=dispatcher))
    monkeypatch.setattr(bot, "resume_loop", AsyncMock())

    cfg = Config(
        tg_token="t",
        allowed_chat_ids=frozenset({1}),
        vault_path=Path("/tmp/vault"),
        db_path=Path("/tmp/state.db"),
    )
    pipeline = MagicMock()
    pipeline.resume_all.return_value = [alert]

    await bot.run(cfg, pipeline)

    assert drained and drained[0] == [alert]
