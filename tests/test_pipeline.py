import json
import logging
import shutil
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

import pytest

from tgobsidian.asr import AsrError, Transcript
from tgobsidian.audio import AudioError
from tgobsidian.bot import reply_text
from tgobsidian.config import Config
from tgobsidian.enrich import EnrichError, Enrichment
from tgobsidian.index import VaultIndex
from tgobsidian.pipeline import (
    ASR_MAX_ATTEMPTS,
    FAILURE_ALERT_AFTER,
    MIN_FREE_BYTES,
    Pipeline,
    Result,
    validate_enrichment,
)
from tgobsidian.store import State, Store
from tgobsidian.vaultgit import GitError, InvariantViolation, PushFailed, VaultGit

Env = tuple[Config, Store, VaultIndex, VaultGit]


@pytest.fixture()
def env(tmp_path: Path) -> Iterator[Env]:
    origin = tmp_path / "origin.git"
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(origin)], check=True, capture_output=True
    )
    vault = tmp_path / "vault"
    subprocess.run(["git", "clone", str(origin), str(vault)], check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Owner"], cwd=vault, check=True)
    subprocess.run(["git", "config", "user.email", "o@e.com"], cwd=vault, check=True)
    subprocess.run(["git", "checkout", "-q", "-B", "main"], cwd=vault, check=True)
    (vault / "Inbox").mkdir()
    (vault / "Inbox" / "Docker.md").write_text(
        "---\naliases: [докер]\n---\nx", encoding="utf-8"
    )
    subprocess.run(["git", "add", "-A"], cwd=vault, check=True)
    subprocess.run(["git", "commit", "-m", "seed"], cwd=vault, check=True, capture_output=True)
    subprocess.run(
        ["git", "push", "-u", "origin", "main"], cwd=vault, check=True, capture_output=True
    )

    cfg = Config(
        tg_token="t",
        allowed_chat_ids=frozenset({1}),
        vault_path=vault,
        db_path=tmp_path / "state.db",
    )
    store = Store(cfg.db_path)
    store.init_schema()
    index = VaultIndex(vault)
    index.rebuild()
    git = VaultGit(vault, author_name=cfg.git_author_name, author_email=cfg.git_author_email)
    yield cfg, store, index, git
    store.close()


def _new_notes(cfg: Config) -> list[Path]:
    return [p for p in (cfg.vault_path / "Inbox").iterdir() if p.name != "Docker.md"]


def test_text_message_becomes_committed_note(env: Env) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    assert pipe.submit_text(1, 100, "Надо развернуть на докере новый сервис.") is True
    result = pipe.drive(1, 100)

    assert result.state is State.COMMITTED
    assert result.note_rel is not None
    note = cfg.vault_path / result.note_rel
    assert note.exists()
    text = note.read_text(encoding="utf-8")
    assert "Надо развернуть на докере новый сервис." in text
    assert "- [[Docker]]" in text
    assert result.links == ("Docker",)


def test_note_lands_in_inbox_only(env: Env) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "текст")
    result = pipe.drive(1, 100)
    assert result.note_rel is not None
    assert result.note_rel.startswith("Inbox/")


def test_commit_touches_only_the_new_file(env: Env) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "текст про докер")
    pipe.drive(1, 100)
    changed = subprocess.run(
        ["git", "show", "--name-only", "--format=", "HEAD"],
        cwd=cfg.vault_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert len(changed) == 1
    assert changed[0].startswith("Inbox/")


def test_duplicate_submit_creates_one_note(env: Env) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    assert pipe.submit_text(1, 100, "текст") is True
    assert pipe.submit_text(1, 100, "текст") is False
    pipe.drive(1, 100)
    pipe.drive(1, 100)
    assert len(_new_notes(cfg)) == 1


def test_links_respect_budget(env: Env) -> None:
    cfg, store, index, git = env
    for name in ["A", "B", "C", "D", "E", "F", "G"]:
        (cfg.vault_path / "Inbox" / f"{name}.md").write_text("x", encoding="utf-8")
    index.rebuild()
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "A B C D E F G")
    result = pipe.drive(1, 100)
    assert 0 < len(result.links) <= cfg.max_links_per_note


def test_push_failure_keeps_note_and_stays_noted(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)

    def boom() -> None:
        raise PushFailed("network down")

    monkeypatch.setattr(git, "push", boom)
    pipe.submit_text(1, 100, "текст")
    result = pipe.drive(1, 100)

    assert result.state is State.NOTED
    assert result.error is not None
    assert result.note_rel is not None
    assert (cfg.vault_path / result.note_rel).exists()
    msg = store.get(1, 100)
    assert msg is not None
    assert msg.last_error is not None
    assert msg.attempts == 1


def test_resume_finishes_work_after_crash(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)

    def boom() -> None:
        raise PushFailed("network down")

    monkeypatch.setattr(git, "push", boom)
    pipe.submit_text(1, 100, "текст")
    pipe.drive(1, 100)
    msg = store.get(1, 100)
    assert msg is not None
    assert msg.state is State.NOTED

    monkeypatch.undo()
    fresh = Pipeline(cfg, store, index, git)
    results = fresh.resume_all()
    assert [r.state for r in results] == [State.COMMITTED]

    assert len(_new_notes(cfg)) == 1
    msg = store.get(1, 100)
    assert msg is not None
    assert msg.last_error is None
    local = git.current_sha()
    remote = subprocess.run(
        ["git", "rev-parse", "origin/main"],
        cwd=cfg.vault_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert local == remote


def test_resume_is_noop_when_nothing_pending(env: Env) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "текст")
    pipe.drive(1, 100)
    assert pipe.resume_all() == []


def test_obsidian_uri_encodes_path(env: Env) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    uri = pipe.obsidian_uri("Inbox/2026-11-30 1842 test.md")
    assert uri.startswith("obsidian://open?vault=")
    assert "%20" in uri
    assert " " not in uri


def test_obsidian_uri_uses_the_configured_vault_name(env: Env) -> None:
    cfg, store, index, git = env
    named = replace(cfg, vault_name="Заметки")
    uri = Pipeline(named, store, index, git).obsidian_uri("Inbox/a.md")
    assert f"vault={quote('Заметки', safe='')}" in uri
    # The name of the clone directory on the Pi does not end up in the link.
    assert f"vault={cfg.vault_path.name}" not in uri


def test_note_filename_follows_the_stored_offset_not_the_local_one(env: Env) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "текст")
    store._conn.execute(
        "UPDATE messages SET received_at=? WHERE chat_id=1 AND message_id=100",
        ("2020-01-01T12:00:00+05:45",),
    )
    result = pipe.drive(1, 100)
    assert result.note_rel is not None
    # The name is built from the stored time, not recomputed in the process's timezone.
    assert Path(result.note_rel).name.startswith("2020-01-01 1200")


def test_engine_is_recorded_outside_the_enrichment_column(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, asr=_ok())
    pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))
    result = pipe.drive(1, 200)
    msg = store.get(1, 200)
    assert msg is not None
    assert msg.asr_engine == "gpt-transcribe"
    assert msg.enrichment is None
    assert result.note_rel is not None
    assert "asr: gpt-transcribe" in (cfg.vault_path / result.note_rel).read_text(
        encoding="utf-8"
    )


def test_plain_git_error_is_retryable_not_a_halt(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    real_fetch = git.fetch_and_fast_forward

    def flaky() -> None:
        raise GitError("index.lock exists")

    monkeypatch.setattr(git, "fetch_and_fast_forward", flaky)
    pipe.submit_text(1, 100, "первая")
    pipe.submit_text(1, 101, "вторая")
    first = pipe.drive(1, 100)
    assert first.state is State.NOTED
    assert first.error is not None

    monkeypatch.setattr(git, "fetch_and_fast_forward", real_fetch)
    assert pipe.drive(1, 100).state is State.COMMITTED
    assert pipe.drive(1, 101).state is State.COMMITTED


def test_diverged_history_halts_and_keeps_message_noted(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)

    def diverged() -> None:
        raise InvariantViolation("истории разошлись")

    monkeypatch.setattr(git, "fetch_and_fast_forward", diverged)
    pipe.submit_text(1, 100, "первая")
    pipe.submit_text(1, 101, "вторая")
    result = pipe.drive(1, 100)
    assert result.state is State.NOTED
    assert result.error is not None

    monkeypatch.undo()
    other = pipe.drive(1, 101)
    assert other.state is State.RECEIVED
    assert other.error is not None
    log = subprocess.run(
        ["git", "log", "--format=%s"],
        cwd=cfg.vault_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\n")
    assert not any(line.startswith("Add note") for line in log)


def test_halt_then_restart_commits_after_divergence_is_resolved(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)

    def diverged() -> None:
        raise InvariantViolation("истории разошлись")

    monkeypatch.setattr(git, "fetch_and_fast_forward", diverged)
    pipe.submit_text(1, 100, "текст")
    assert pipe.drive(1, 100).state is State.NOTED
    assert [m.state for m in store.pending()] == [State.NOTED]

    monkeypatch.undo()
    results = Pipeline(cfg, store, index, git).resume_all()
    assert [r.state for r in results] == [State.COMMITTED]
    assert len(_new_notes(cfg)) == 1


def test_restart_during_unresolved_divergence_loses_nothing(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env

    def diverged() -> None:
        raise InvariantViolation("истории разошлись")

    monkeypatch.setattr(git, "fetch_and_fast_forward", diverged)
    Pipeline(cfg, store, index, git).submit_text(1, 100, "текст")
    for _ in range(3):
        Pipeline(cfg, store, index, git).resume_all()
    assert [m.state for m in store.pending()] == [State.NOTED]


def test_forwarded_submit_records_origin_in_frontmatter(env: Env) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "текст", forwarded_from="Иван Петров")
    result = pipe.drive(1, 100)
    assert result.note_rel is not None
    text = (cfg.vault_path / result.note_rel).read_text(encoding="utf-8")
    assert "forwarded_from: " in text
    assert "Иван Петров" in text


def test_plain_submit_has_no_forwarded_key(env: Env) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "текст")
    result = pipe.drive(1, 100)
    assert result.note_rel is not None
    text = (cfg.vault_path / result.note_rel).read_text(encoding="utf-8")
    assert "forwarded_from" not in text


def test_link_lookalike_in_transcript_is_not_reported_on_resume(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)

    def boom() -> None:
        raise PushFailed("network down")

    monkeypatch.setattr(git, "push", boom)
    pipe.submit_text(1, 100, "list:\n- [[Phantom]]\nend")
    pipe.drive(1, 100)
    monkeypatch.undo()
    result = Pipeline(cfg, store, index, git).resume_all()[0]
    assert result.links == ()


def test_crash_after_file_written_before_noted_does_not_duplicate(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "текст про докер")
    # Old receive time: the filename must come from the store, not from the clock.
    store._conn.execute(
        "UPDATE messages SET received_at=? WHERE chat_id=1 AND message_id=100",
        ("2020-01-01T12:00:00+00:00",),
    )

    real_set_state = store.set_state

    def die_on_noted(chat_id: int, message_id: int, state: State, **updates: object) -> None:
        if state is State.NOTED:
            raise RuntimeError("process killed")
        real_set_state(chat_id, message_id, state, **updates)

    monkeypatch.setattr(store, "set_state", die_on_noted)
    with pytest.raises(RuntimeError):
        pipe.drive(1, 100)
    assert [p.name[:10] for p in _new_notes(cfg)] == ["2020-01-01"]
    msg = store.get(1, 100)
    assert msg is not None
    assert msg.state is State.RECEIVED

    monkeypatch.undo()
    results = Pipeline(cfg, store, index, git).resume_all()
    assert [r.state for r in results] == [State.COMMITTED]
    assert len(_new_notes(cfg)) == 1


def test_noted_with_missing_file_fails_instead_of_claiming_commit(env: Env) -> None:
    cfg, store, index, git = env
    store.add_message(1, 100, transcript="текст")
    store.set_state(1, 100, State.NOTED, note_path="Inbox/ghost.md", note_hash="x")
    result = Pipeline(cfg, store, index, git).drive(1, 100)
    assert result.state is State.FAILED
    assert result.error is not None


def test_full_disk_fails_loudly_before_anything_is_written(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "текст про докер")

    def almost_full(_path: object) -> shutil._ntuple_diskusage:
        return shutil._ntuple_diskusage(total=10**9, used=10**9, free=1024)

    monkeypatch.setattr("tgobsidian.pipeline.shutil.disk_usage", almost_full)
    result = pipe.drive(1, 100)

    assert result.state is State.FAILED
    assert result.disk_full is True
    assert result.error is not None
    assert _new_notes(cfg) == []
    log = subprocess.run(
        ["git", "log", "--format=%s"],
        cwd=cfg.vault_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "Add note" not in log


def test_free_space_just_above_the_threshold_still_writes(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "текст")

    def enough(_path: object) -> shutil._ntuple_diskusage:
        return shutil._ntuple_diskusage(total=10**9, used=0, free=MIN_FREE_BYTES)

    monkeypatch.setattr("tgobsidian.pipeline.shutil.disk_usage", enough)
    assert pipe.drive(1, 100).state is State.COMMITTED


def test_drive_unknown_message_does_not_touch_store(env: Env) -> None:
    cfg, store, index, git = env
    result = Pipeline(cfg, store, index, git).drive(1, 999)
    assert result.state is State.FAILED
    assert store.get(1, 999) is None


def test_halted_drive_reports_halted_and_push_failure_does_not(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)

    def push_down() -> None:
        raise PushFailed("network down")

    monkeypatch.setattr(git, "push", push_down)
    pipe.submit_text(1, 100, "первая")
    retryable = pipe.drive(1, 100)
    assert retryable.state is State.NOTED
    assert retryable.halted is False

    def diverged() -> None:
        raise InvariantViolation("истории разошлись")

    monkeypatch.setattr(git, "fetch_and_fast_forward", diverged)
    halted = pipe.drive(1, 100)
    assert halted.state is State.NOTED
    assert halted.halted is True


def test_message_arriving_while_halted_is_reported_as_halted(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)

    def diverged() -> None:
        raise InvariantViolation("истории разошлись")

    monkeypatch.setattr(git, "fetch_and_fast_forward", diverged)
    pipe.submit_text(1, 100, "первая")
    pipe.submit_text(1, 101, "вторая")
    assert pipe.drive(1, 100).halted is True
    assert pipe.drive(1, 101).halted is True


def test_resume_all_clears_halt_once_divergence_is_resolved(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)

    def diverged() -> None:
        raise InvariantViolation("истории разошлись")

    monkeypatch.setattr(git, "fetch_and_fast_forward", diverged)
    pipe.submit_text(1, 100, "первая")
    assert pipe.drive(1, 100).halted is True

    # The mismatch is still there: the pass stops again, and nothing is lost.
    assert pipe.resume_all()[0].halted is True

    monkeypatch.undo()
    results = pipe.resume_all()
    assert [r.state for r in results] == [State.COMMITTED]
    msg = store.get(1, 100)
    assert msg is not None
    assert msg.state is State.COMMITTED


def test_resume_all_continues_past_a_message_that_raises(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "первая")
    pipe.submit_text(1, 101, "вторая")
    real_drive = pipe.drive

    def drive(chat_id: int, message_id: int) -> Result:
        if message_id == 100:
            raise RuntimeError("poison")
        return real_drive(chat_id, message_id)

    monkeypatch.setattr(pipe, "drive", drive)
    results = pipe.resume_all()
    assert [r.state for r in results] == [State.COMMITTED]


def test_resume_stops_the_pass_on_the_first_git_failure(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    for mid in (100, 101, 102):
        pipe.submit_text(1, mid, f"текст {mid}")
    calls = 0

    def unreachable() -> None:
        nonlocal calls
        calls += 1
        raise GitError("ssh: connect to host github.com port 22: Network is unreachable")

    monkeypatch.setattr(git, "fetch_and_fast_forward", unreachable)
    results = pipe.resume_all()
    assert calls == 1
    assert len(results) == 1
    # The other two messages were not even touched: no network calls were made for them.
    assert [m.state for m in store.pending()] == [State.NOTED, State.RECEIVED, State.RECEIVED]

    monkeypatch.undo()
    assert [r.state for r in pipe.resume_all()] == [State.COMMITTED] * 3


def test_resume_still_steps_over_a_non_git_exception(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "первая")
    pipe.submit_text(1, 101, "вторая")
    real_drive = pipe.drive

    def drive(chat_id: int, message_id: int) -> Result:
        if message_id == 100:
            raise RuntimeError("poison")
        return real_drive(chat_id, message_id)

    monkeypatch.setattr(pipe, "drive", drive)
    assert [r.state for r in pipe.resume_all()] == [State.COMMITTED]


def test_push_failure_is_logged_with_message_identity(
    env: Env, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)

    def boom() -> None:
        raise PushFailed("permission denied (publickey)")

    monkeypatch.setattr(git, "push", boom)
    pipe.submit_text(1, 100, "текст")
    with caplog.at_level(logging.WARNING, logger="tgobsidian.pipeline"):
        pipe.drive(1, 100)
    messages = [r.getMessage() for r in caplog.records]
    assert any("publickey" in m and "100" in m for m in messages)


def test_write_failure_is_logged_with_message_identity(
    env: Env, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "текст")

    def boom(*_a: object, **_k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("tgobsidian.pipeline.write_note", boom)
    with caplog.at_level(logging.WARNING, logger="tgobsidian.pipeline"):
        pipe.drive(1, 100)
    logged = [r.getMessage() for r in caplog.records]
    assert any("disk full" in m and "100" in m for m in logged)


def test_failed_transition_is_logged_as_error_and_alerts_the_owner(
    env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    cfg, store, index, git = env
    store.add_message(1, 100, transcript="текст")
    store.set_state(1, 100, State.NOTED, note_path="Inbox/ghost.md", note_hash="x")
    with caplog.at_level(logging.ERROR, logger="tgobsidian.pipeline"):
        result = Pipeline(cfg, store, index, git).drive(1, 100)
    assert result.state is State.FAILED
    assert result.needs_alert is True
    assert result.chat_id == 1
    assert result.message_id == 100
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any("ghost.md" in m and "100" in m for m in errors)


def test_commit_after_a_delay_is_logged(
    env: Env, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)

    def boom() -> None:
        raise PushFailed("network down")

    monkeypatch.setattr(git, "push", boom)
    pipe.submit_text(1, 100, "текст")
    pipe.drive(1, 100)
    monkeypatch.undo()
    with caplog.at_level(logging.INFO, logger="tgobsidian.pipeline"):
        assert pipe.drive(1, 100).state is State.COMMITTED
    assert any("100" in r.getMessage() for r in caplog.records)


def test_owner_is_alerted_exactly_once_after_k_consecutive_failures(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)

    def boom() -> None:
        raise PushFailed("network down")

    monkeypatch.setattr(git, "push", boom)
    pipe.submit_text(1, 100, "текст")
    alerts = [pipe.drive(1, 100).needs_alert for _ in range(FAILURE_ALERT_AFTER + 3)]
    assert alerts.count(True) == 1
    assert alerts.index(True) == FAILURE_ALERT_AFTER - 1


class StubAsr:
    def __init__(self, outcome: Transcript | Exception) -> None:
        self.outcome = outcome
        self.calls = 0

    def transcribe(self, wav_path: Path, *, lang_hint: str | None = None) -> Transcript:
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class SeqAsr:
    """An engine with a fixed sequence of outcomes: the last one repeats."""

    def __init__(self, outcomes: list[Transcript | Exception]) -> None:
        self.outcomes = outcomes
        self.calls = 0

    def transcribe(self, wav_path: Path, *, lang_hint: str | None = None) -> Transcript:
        self.calls += 1
        outcome = self.outcomes[min(self.calls - 1, len(self.outcomes) - 1)]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _tone(path: Path, seconds: float = 2.0, codec: str | None = None) -> Path:
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi"]
    cmd += ["-i", f"sine=frequency=440:duration={seconds}", "-ac", "1", "-ar", "48000"]
    if codec:
        cmd += ["-c:a", codec]
    subprocess.run([*cmd, str(path)], check=True)
    return path


def _ok(text: str = "Поднять докер на сервере.", lang: str = "ru") -> StubAsr:
    return StubAsr(Transcript(text=text, lang=lang, engine="gpt-transcribe"))


def test_voice_message_becomes_note_with_transcript(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    asr = _ok()
    pipe = Pipeline(cfg, store, index, git, asr=asr)
    ogg = _tone(tmp_path / "voice.ogg")

    assert pipe.submit_voice(1, 200, ogg) is True
    result = pipe.drive(1, 200)

    assert result.state is State.COMMITTED
    assert result.asr_failed is False
    assert result.note_rel is not None
    text = (cfg.vault_path / result.note_rel).read_text(encoding="utf-8")
    assert "Поднять докер на сервере." in text
    assert "asr: gpt-transcribe" in text
    assert "asr_failed" not in text
    assert "- [[Docker]]" in text
    assert "audio_file: voice_1_200.ogg" in text
    assert "![[" not in text
    assert asr.calls == 1


def test_note_lang_is_the_hinted_language_not_the_auto_sentinel(
    env: Env, tmp_path: Path
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, asr=_ok(lang="auto"))
    pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))
    result = pipe.drive(1, 200)
    assert result.note_rel is not None
    text = (cfg.vault_path / result.note_rel).read_text(encoding="utf-8")
    assert "lang: ru\n" in text
    assert "auto" not in text


def test_voice_is_transcribed_only_once_across_retries(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    asr = _ok("текст")
    pipe = Pipeline(cfg, store, index, git, asr=asr)
    pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))
    pipe.drive(1, 200)
    pipe.drive(1, 200)
    assert asr.calls == 1


def test_voice_is_not_retranscribed_when_note_write_fails_then_retries(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    asr = _ok("текст")
    pipe = Pipeline(cfg, store, index, git, asr=asr)
    pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))

    def boom(*_a: object, **_k: object) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr("tgobsidian.pipeline.write_note", boom)
        first = pipe.drive(1, 200)
    assert first.state is State.TRANSCRIBED
    second = pipe.drive(1, 200)
    assert second.state is State.COMMITTED
    assert asr.calls == 1


def test_asr_failure_still_creates_note_with_audio(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, asr=StubAsr(AsrError("429 rate limit")))
    pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))
    for _ in range(ASR_MAX_ATTEMPTS):
        result = pipe.drive(1, 200)

    assert result.state is State.COMMITTED
    assert result.asr_failed is True
    assert result.note_rel is not None
    text = (cfg.vault_path / result.note_rel).read_text(encoding="utf-8")
    assert "asr_failed: true" in text
    assert "asr:" not in text.replace("asr_failed:", "").replace("audio_file:", "")
    assert "![[" not in text
    assert "voice_1_200.ogg" in text
    assert list(cfg.audio_path.glob("*.ogg"))


def test_asr_failure_leaves_the_message_received_and_is_retried(
    env: Env, tmp_path: Path
) -> None:
    cfg, store, index, git = env
    asr = StubAsr(AsrError("boom"))
    pipe = Pipeline(cfg, store, index, git, asr=asr)
    pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))
    first = pipe.drive(1, 200)
    assert first.state is State.RECEIVED
    assert first.asr_deferred is True
    assert first.note_rel is None
    assert _new_notes(cfg) == []
    assert pipe.drive(1, 200).asr_deferred is True
    assert asr.calls == 2
    # The message stays in the queue, so the recovery pass will come back to it.
    assert [m.state for m in store.pending()] == [State.RECEIVED]


def test_asr_gives_up_only_after_n_attempts(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    asr = StubAsr(AsrError("503 service unavailable"))
    pipe = Pipeline(cfg, store, index, git, asr=asr)
    pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))
    states = [pipe.drive(1, 200).state for _ in range(ASR_MAX_ATTEMPTS)]
    assert states[:-1] == [State.RECEIVED] * (ASR_MAX_ATTEMPTS - 1)
    assert states[-1] is State.COMMITTED
    assert asr.calls == ASR_MAX_ATTEMPTS
    assert len(_new_notes(cfg)) == 1


def test_transcription_that_succeeds_on_a_later_attempt_lands_in_the_note(
    env: Env, tmp_path: Path
) -> None:
    cfg, store, index, git = env
    asr = SeqAsr(
        [
            AsrError("429 rate limit"),
            AsrError("429 rate limit"),
            Transcript(text="Поднять докер на сервере.", lang="ru", engine="gpt-transcribe"),
        ]
    )
    pipe = Pipeline(cfg, store, index, git, asr=asr)
    pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))
    assert pipe.drive(1, 200).asr_deferred is True
    assert pipe.drive(1, 200).asr_deferred is True
    final = pipe.drive(1, 200)
    assert final.state is State.COMMITTED
    assert final.asr_failed is False
    assert final.note_rel is not None
    text = (cfg.vault_path / final.note_rel).read_text(encoding="utf-8")
    assert "Поднять докер на сервере." in text
    assert "asr_failed" not in text
    assert len(_new_notes(cfg)) == 1


def test_resume_pass_retries_a_deferred_transcription(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    asr = SeqAsr(
        [
            AsrError("timeout"),
            Transcript(text="текст из второй попытки", lang="ru", engine="gpt-transcribe"),
        ]
    )
    pipe = Pipeline(cfg, store, index, git, asr=asr)
    pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))
    assert pipe.drive(1, 200).asr_deferred is True
    assert [r.state for r in pipe.resume_all()] == [State.COMMITTED]
    assert len(_new_notes(cfg)) == 1


def test_audio_error_during_conversion_also_yields_note_with_audio(
    env: Env, tmp_path: Path
) -> None:
    cfg, store, index, git = env
    asr = _ok()
    pipe = Pipeline(cfg, store, index, git, asr=asr)
    garbage = tmp_path / "voice.ogg"
    garbage.write_bytes(b"not audio at all")
    pipe.submit_voice(1, 200, garbage)
    result = pipe.drive(1, 200)
    assert result.state is State.COMMITTED
    assert result.asr_failed is True
    assert asr.calls == 0
    assert list(cfg.audio_path.glob("*.ogg"))


def test_missing_asr_engine_still_saves_audio_note(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))
    result = pipe.drive(1, 200)
    assert result.state is State.COMMITTED
    assert result.asr_failed is True


def _committed_paths(cfg: Config) -> list[str]:
    return subprocess.run(
        ["git", "-c", "core.quotepath=off", "show", "--name-only", "--format=", "HEAD"],
        cwd=cfg.vault_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()


def test_asr_failure_commits_the_note_and_not_the_recording(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, asr=StubAsr(AsrError("boom")))
    pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))
    for _ in range(ASR_MAX_ATTEMPTS):
        pipe.drive(1, 200)
    changed = _committed_paths(cfg)
    assert [p.split("/")[0] for p in changed] == ["Inbox"]


def test_successful_voice_commit_contains_only_the_note(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, asr=_ok())
    pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))
    pipe.drive(1, 200)
    assert [p.split("/")[0] for p in _committed_paths(cfg)] == ["Inbox"]


def test_recording_lives_outside_the_vault_and_git_never_sees_it(
    env: Env, tmp_path: Path
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, asr=_ok())
    pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))
    pipe.drive(1, 200)
    saved = list(cfg.audio_path.iterdir())
    assert [p.name for p in saved] == ["voice_1_200.ogg"]
    assert not cfg.audio_path.resolve().is_relative_to(cfg.vault_path.resolve())
    # Neither committed nor even visible to git as untracked.
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=cfg.vault_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert status == ""
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=cfg.vault_path, check=True, capture_output=True, text=True
    ).stdout
    assert ".ogg" not in tracked


def test_recording_is_persisted_before_the_row_exists(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, asr=_ok())

    def refuse(*_a: object, **_k: object) -> bool:
        raise RuntimeError("база недоступна")

    monkeypatch.setattr(store, "add_message", refuse)
    with pytest.raises(RuntimeError):
        pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))
    assert (cfg.audio_path / "voice_1_200.ogg").is_file()
    assert store.get(1, 200) is None


def test_unexpected_asr_exception_is_not_swallowed_and_audio_survives(
    env: Env, tmp_path: Path
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, asr=StubAsr(KeyError("bug")))
    pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))
    with pytest.raises(KeyError):
        pipe.drive(1, 200)
    assert list(cfg.audio_path.glob("*.ogg"))
    stored = store.get(1, 200)
    assert stored is not None
    assert stored.state is State.RECEIVED
    assert stored.audio_path is not None


def test_submit_voice_saves_audio_and_is_idempotent(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, asr=_ok())
    ogg = _tone(tmp_path / "voice.ogg")
    assert pipe.submit_voice(1, 200, ogg) is True
    assert pipe.submit_voice(1, 200, ogg) is False
    saved = list(cfg.audio_path.iterdir())
    assert [p.name for p in saved] == ["voice_1_200.ogg"]
    assert saved[0].read_bytes() == ogg.read_bytes()


def test_submit_voice_leaves_no_partial_file_behind(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, asr=_ok())
    pipe.submit_voice(1, 200, _tone(tmp_path / "voice.ogg"))
    assert [p.name for p in cfg.audio_path.iterdir()] == ["voice_1_200.ogg"]


def test_submit_voice_keeps_a_known_audio_extension_and_normalises_unknown(
    env: Env, tmp_path: Path
) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, asr=_ok())
    src = _tone(tmp_path / "a.mp3", codec="libmp3lame")
    odd = tmp_path / "a.md"
    odd.write_bytes(src.read_bytes())
    pipe.submit_voice(1, 1, src)
    pipe.submit_voice(1, 2, odd)
    names = sorted(p.name for p in cfg.audio_path.iterdir())
    # An unfamiliar extension becomes neutral instead of posing as .ogg.
    assert names == ["voice_1_1.mp3", "voice_1_2.bin"]


def test_duration_matches_accepts_exact_and_rounded(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    ogg = _tone(tmp_path / "v.ogg", seconds=10, codec="libopus")
    assert pipe.duration_matches(ogg, 10.0)
    assert pipe.duration_matches(ogg, 11.0)
    assert pipe.duration_matches(ogg, 9.0)


def test_duration_matches_rejects_truncated_container(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    full = _tone(tmp_path / "full.ogg", seconds=30, codec="libopus")
    data = full.read_bytes()
    cut = tmp_path / "cut.ogg"
    cut.write_bytes(data[: int(len(data) * 0.4)])
    assert not pipe.duration_matches(cut, 30.0)


def test_duration_matches_rejects_gross_mismatch_both_ways(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    ogg = _tone(tmp_path / "v.ogg", seconds=10, codec="libopus")
    assert not pipe.duration_matches(ogg, 30.0)
    assert not pipe.duration_matches(ogg, 3.0)


def test_duration_tolerance_is_flat_not_proportional(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    ogg = _tone(tmp_path / "v.ogg", seconds=100, codec="libopus")
    assert pipe.duration_matches(ogg, 101.5)
    # A proportional tolerance (2% = 2.05 s) would reject this; the flat 3 s accepts it.
    assert pipe.duration_matches(ogg, 102.5)
    assert not pipe.duration_matches(ogg, 110.0)


def test_long_recording_loses_no_more_than_the_flat_tolerance(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The main case: 600 s claimed, 589 s on disk, so 11 seconds of speech went missing."""
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    probe = tmp_path / "v.ogg"
    probe.write_bytes(b"probe is faked")
    actual = 0.0

    def fake_probe(_path: Path) -> float:
        return actual

    monkeypatch.setattr("tgobsidian.pipeline.probe_duration", fake_probe)
    actual = 589.0
    assert not pipe.duration_matches(probe, 600.0)
    actual = 2360.0
    assert not pipe.duration_matches(probe, 2400.0)
    actual = 598.0
    assert pipe.duration_matches(probe, 600.0)


def test_duration_matches_propagates_audio_error_for_garbage(env: Env, tmp_path: Path) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    bad = tmp_path / "bad.ogg"
    bad.write_bytes(b"garbage")
    with pytest.raises(AudioError):
        pipe.duration_matches(bad, 5.0)


def test_unreadable_vault_is_retried_not_declared_full(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure of the space check itself is a recoverable condition, not "the disk is full".

    Otherwise a vault directory that is briefly unavailable would send every incoming
    message to an irreversible FAILED with a "free up some space" reply, which is false.
    """
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "текст про докер")

    def unreadable(_path: object) -> shutil._ntuple_diskusage:
        raise FileNotFoundError("vault недоступен")

    monkeypatch.setattr("tgobsidian.pipeline.shutil.disk_usage", unreadable)
    result = pipe.drive(1, 100)

    assert result.state is State.RECEIVED
    assert result.disk_full is False
    assert result.error is not None
    # The main point: the message stayed in the queue and will be replayed on its own.
    assert [(m.chat_id, m.message_id) for m in store.pending()] == [(1, 100)]


def test_low_space_adopts_the_orphan_instead_of_abandoning_it(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finished note must not be buried by a space refusal.

    The window between writing the file and moving to NOTED is exactly the one the lookup
    of the bot's own note exists for. A space check placed before it would refuse and
    answer "note not created" while the file is sitting in Inbox.
    """
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "текст про докер")

    real_set_state = store.set_state

    def crash_on_noted(*args: object, **kwargs: object) -> None:
        if State.NOTED in args:
            raise RuntimeError("процесс убит сразу после записи файла")
        real_set_state(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(store, "set_state", crash_on_noted)
    with pytest.raises(RuntimeError):
        pipe.drive(1, 100)
    monkeypatch.undo()

    orphan = _new_notes(cfg)
    assert len(orphan) == 1, "файл должен был остаться на диске"

    def almost_full(_path: object) -> shutil._ntuple_diskusage:
        return shutil._ntuple_diskusage(total=10**9, used=10**9, free=1024)

    monkeypatch.setattr("tgobsidian.pipeline.shutil.disk_usage", almost_full)
    result = pipe.drive(1, 100)

    assert result.state is State.COMMITTED
    assert result.disk_full is False
    assert _new_notes(cfg) == orphan, "вторая заметка появиться не должна"


def test_bot_note_becomes_a_link_target_for_later_messages(env: Env) -> None:
    """A bot note must be a reachable link target.

    Matching keys are built from the file name, and the bot names files with a date and a
    Latin slug: without a human-readable title in aliases, Russian speech would never
    match a bot note, and the graph would stay empty.
    """
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)

    pipe.submit_text(1, 100, "цветы лучше лампочек")
    first = pipe.drive(1, 100)
    assert first.state is State.COMMITTED
    assert first.note_rel is not None

    pipe.submit_text(1, 101, "вчера понял, что цветы лучше лампочек, и это важно")
    second = pipe.drive(1, 101)

    assert second.state is State.COMMITTED
    target = Path(first.note_rel).stem
    assert target in second.links, f"ожидалась ссылка на {target}, получено {second.links}"
    body = (cfg.vault_path / str(second.note_rel)).read_text(encoding="utf-8")
    assert f"[[{target}]]" in body


def test_note_carries_its_human_title_as_alias(env: Env) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(1, 100, "цветы лучше лампочек")
    result = pipe.drive(1, 100)

    assert result.note_rel is not None
    text = (cfg.vault_path / result.note_rel).read_text(encoding="utf-8")
    assert "aliases:" in text
    assert "цветы лучше лампочек" in text.split("---")[1]


def test_validation_drops_links_that_do_not_exist(env: Env) -> None:
    """The only thing standing between the owner and invented links."""
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps(
        {"title": "Про докер", "links": ["Docker", "Выдуманная заметка"], "new_concepts": []},
        ensure_ascii=False,
    )
    result = validate_enrichment(raw, index, budget=5)
    assert result.links == ("Docker",)


def test_validation_moves_an_existing_name_from_concepts_to_links(env: Env) -> None:
    """A name that already exists in the vault is a link, not a new concept."""
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = '{"title": "т", "links": [], "new_concepts": ["докер", "PostgreSQL"]}'
    result = validate_enrichment(raw, index, budget=5)
    assert result.links == ("Docker",)
    assert result.new_concepts == ("PostgreSQL",)


def test_validation_refuses_concept_names_that_would_break_a_link(env: Env) -> None:
    _cfg, _store, index, _git = env
    index.rebuild()
    bad = [
        "",
        "я",
        "x" * 61,
        "Имя[[со скобками",
        "путь/внутри",
        "обратный\\слеш",
        "две\nстроки",
        "..",
        ".скрытый",
        "Тема|Алиас",
        "Тема#Раздел",
        "Блок^ссылка",
        "Проект:итоги",
        "Скрытое%%внутри",
    ]
    raw = json.dumps({"title": "т", "links": [], "new_concepts": bad}, ensure_ascii=False)
    assert validate_enrichment(raw, index, budget=5).new_concepts == ()


def test_validation_keeps_names_that_only_look_dangerous(env: Env) -> None:
    """The ban must not be wider than necessary: a dot inside a name is legitimate."""
    _cfg, _store, index, _git = env
    index.rebuild()
    good = ["Node.js", "C++", "PostgreSQL 16"]
    raw = json.dumps({"title": "т", "links": [], "new_concepts": good}, ensure_ascii=False)
    assert validate_enrichment(raw, index, budget=5).new_concepts == tuple(good)


def test_validation_enforces_the_budget_links_first(env: Env) -> None:
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps(
        {"title": "т", "links": ["Docker"], "new_concepts": ["Redis", "Nginx", "Kafka"]},
        ensure_ascii=False,
    )
    result = validate_enrichment(raw, index, budget=2)
    assert result.links == ("Docker",)
    # An existing note takes the first slot in the budget, leaving one for the concept:
    # a link to something that already exists is worth more than the promise of a new file.
    assert result.new_concepts == ("Redis",)


def test_validation_truncates_links_when_they_exceed_the_budget(env: Env) -> None:
    """There must be MORE links than the budget, otherwise truncation goes untested.

    In the ordering test there is one link with a budget of two, and removing truncation
    does not fail it. Here there are three existing notes with a budget of two.
    """
    cfg, _store, index, _git = env
    for name in ("Redis", "Nginx"):
        (cfg.vault_path / "Inbox" / f"{name}.md").write_text(f"# {name}\n", encoding="utf-8")
    index.rebuild()

    raw = json.dumps(
        {"title": "т", "links": ["Docker", "Redis", "Nginx"], "new_concepts": []},
        ensure_ascii=False,
    )
    result = validate_enrichment(raw, index, budget=2)
    assert len(result.links) == 2
    assert result.links == ("Docker", "Redis")
    assert result.new_concepts == ()


def test_validation_rejects_a_bad_title(env: Env) -> None:
    _cfg, _store, index, _git = env
    index.rebuild()
    for title in ["", "   ", "ab", "x" * 81]:
        raw = json.dumps({"title": title, "links": [], "new_concepts": []}, ensure_ascii=False)
        assert validate_enrichment(raw, index, budget=5).title is None


def test_validation_collapses_a_multiline_title(env: Env) -> None:
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps(
        {"title": "первая\nвторая   строка", "links": [], "new_concepts": []},
        ensure_ascii=False,
    )
    assert validate_enrichment(raw, index, budget=5).title == "первая вторая строка"


def test_validation_on_absent_or_broken_input_returns_nothing(env: Env) -> None:
    _cfg, _store, index, _git = env
    index.rebuild()
    for raw in [None, "", "не json", "[]", "{}"]:
        assert validate_enrichment(raw, index, budget=5) == Enrichment(None, (), ())


def test_validation_drops_duplicates(env: Env) -> None:
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps(
        {"title": "т", "links": ["Docker", "докер"], "new_concepts": ["Redis", "Redis"]},
        ensure_ascii=False,
    )
    result = validate_enrichment(raw, index, budget=5)
    # "Docker" and "докер" are the same note: the alias must not produce a second edge.
    assert result.links == ("Docker",)
    assert result.new_concepts == ("Redis",)


def test_validation_links_an_nfd_name_instead_of_making_a_duplicate(env: Env) -> None:
    """The NFD form of an existing name is a link, not a new concept.

    Without normalization a second file about the same thing would appear, and on macOS
    a name collision as well.
    """
    import unicodedata

    _cfg, _store, index, _git = env
    (_cfg.vault_path / "Inbox" / "Йога.md").write_text("# Йога\n", encoding="utf-8")
    index.rebuild()

    nfd = unicodedata.normalize("NFD", "Йога")
    raw = json.dumps({"title": "т", "links": [], "new_concepts": [nfd]}, ensure_ascii=False)
    result = validate_enrichment(raw, index, budget=5)
    assert result.links == ("Йога",)
    assert result.new_concepts == ()


def test_validation_deduplicates_concepts_by_index_key(env: Env) -> None:
    """Three spellings of one name must not yield three files."""
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps(
        {"title": "т", "links": [], "new_concepts": ["Redis", "redis", "REDIS"]},
        ensure_ascii=False,
    )
    assert validate_enrichment(raw, index, budget=5).new_concepts == ("Redis",)


@pytest.mark.parametrize(
    "name",
    [
        "Redis\x00",
        "Redis\tтаб",
        "Redis\x7f",
        "Redis‮справа",
        "con.",
        "--",
        "++",
        "!!",
        "__",
    ],
)
def test_validation_refuses_unusable_concept_names(env: Env, name: str) -> None:
    """Each name is checked on its own: a shared list cannot tell the reason for a refusal."""
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps({"title": "т", "links": [], "new_concepts": [name]}, ensure_ascii=False)
    assert validate_enrichment(raw, index, budget=5).new_concepts == ()


@pytest.mark.parametrize("name", ["ab", "x" * 60, "Node.js", "C++", "100% надёжности"])
def test_validation_keeps_names_at_the_edges_of_the_rule(env: Env, name: str) -> None:
    """Length limits and legal characters: the ban must not be wider than necessary."""
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps({"title": "т", "links": [], "new_concepts": [name]}, ensure_ascii=False)
    assert validate_enrichment(raw, index, budget=5).new_concepts == (name,)


@pytest.mark.parametrize("name", ["a", "x" * 61])
def test_validation_refuses_names_just_outside_the_rule(env: Env, name: str) -> None:
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps({"title": "т", "links": [], "new_concepts": [name]}, ensure_ascii=False)
    assert validate_enrichment(raw, index, budget=5).new_concepts == ()


@pytest.mark.parametrize("length", [3, 80])
def test_validation_keeps_titles_at_the_edges(env: Env, length: int) -> None:
    _cfg, _store, index, _git = env
    index.rebuild()
    title = "т" * length
    raw = json.dumps({"title": title, "links": [], "new_concepts": []}, ensure_ascii=False)
    assert validate_enrichment(raw, index, budget=5).title == title


def test_validation_strips_wikilink_brackets_from_the_title(env: Env) -> None:
    """The title goes into the H1, and [[Docker]] there would become an unrequested link."""
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps(
        {"title": "про [[Docker]] и сети", "links": [], "new_concepts": []},
        ensure_ascii=False,
    )
    assert validate_enrichment(raw, index, budget=5).title == "про Docker и сети"


@pytest.mark.parametrize("budget", [0, -1])
def test_validation_gives_nothing_on_a_non_positive_budget(env: Env, budget: int) -> None:
    """With -1 the slice links[:-1] would drop all links except the last one."""
    _cfg, _store, index, _git = env
    for name in ("Redis", "Nginx"):
        (_cfg.vault_path / "Inbox" / f"{name}.md").write_text(f"# {name}\n", encoding="utf-8")
    index.rebuild()
    raw = json.dumps(
        {"title": "т", "links": ["Docker", "Redis", "Nginx"], "new_concepts": ["Kafka"]},
        ensure_ascii=False,
    )
    result = validate_enrichment(raw, index, budget=budget)
    assert result.links == ()
    assert result.new_concepts == ()


def test_validation_does_not_link_the_same_note_twice(env: Env) -> None:
    """«Docker» in links and «докер» in new_concepts are one note, one edge."""
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps(
        {"title": "т", "links": ["Docker"], "new_concepts": ["докер"]},
        ensure_ascii=False,
    )
    assert validate_enrichment(raw, index, budget=5).links == ("Docker",)


def test_validation_caps_the_input_before_checking_it(env: Env) -> None:
    """Items beyond the hundredth are not checked: the response is cut before the checks.

    The Docker note comes one hundred and first, after a hundred invented names. Without
    the slice it would reach the result; with the slice it is not seen at all.
    """
    _cfg, _store, index, _git = env
    index.rebuild()
    invented = [f"Выдуманная{i}" for i in range(100)]
    raw = json.dumps(
        {"title": "т", "links": [*invented, "Docker"], "new_concepts": []},
        ensure_ascii=False,
    )
    assert validate_enrichment(raw, index, budget=5).links == ()


def test_validation_strips_outer_spaces_from_concept_names(env: Env) -> None:
    """ " Redis " would produce the file " Redis .md" and a second concept next to "Redis"."""
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps(
        {"title": "т", "links": [], "new_concepts": [" Redis ", "Redis"]},
        ensure_ascii=False,
    )
    assert validate_enrichment(raw, index, budget=5).new_concepts == ("Redis",)


@pytest.mark.parametrize("answer", ["[" * 100000, '{"title": "т", "links": "строка"}'])
def test_validation_survives_an_unusable_answer(env: Env, answer: str) -> None:
    """An unusable response yields an empty result, not an exception.

    json.loads on nested garbage raises RecursionError, which is not a subclass of
    ValueError: the old except did not catch it, and the function crashed, meaning the
    model prevented the note from appearing.
    """
    _cfg, _store, index, _git = env
    index.rebuild()
    assert validate_enrichment(answer, index, budget=5) == Enrichment(None, (), ())


class FakeEnricher:
    """Records the arguments: without this, _enrich_inputs is not checked by anything."""

    def __init__(
        self, result: Enrichment | None = None, error: Exception | None = None
    ) -> None:
        self._result = result or Enrichment("Заголовок от модели", (), ())
        self._error = error
        self.calls = 0
        self.candidates: list[str] = []
        self.concepts: list[str] = []
        self.transcripts: list[str] = []

    def enrich(
        self, transcript: str, candidates: Sequence[str], concepts: Sequence[str]
    ) -> Enrichment:
        self.calls += 1
        self.transcripts.append(transcript)
        self.candidates = list(candidates)
        self.concepts = list(concepts)
        if self._error is not None:
            raise self._error
        return self._result


def test_model_title_goes_to_heading_and_aliases_not_to_filename(env: Env) -> None:
    """The file name is deterministic: otherwise a retry after a crash makes a second note."""
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, enricher=FakeEnricher())
    pipe.submit_text(123456789, 100, "цветы лучше лампочек")
    result = pipe.drive(123456789, 100)

    assert result.note_rel is not None
    assert "cvety-luchshe-lampochek" in result.note_rel
    assert "zagolovok" not in result.note_rel
    text = (cfg.vault_path / result.note_rel).read_text(encoding="utf-8")
    assert "# Заголовок от модели" in text
    front = text.split("---")[1]
    assert "Заголовок от модели" in front
    assert "цветы лучше лампочек" in front


def test_enrichment_is_stored_and_reused_after_a_crash(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry does not call the model again: the note content is the same for all attempts."""
    cfg, store, index, git = env
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "цветы лучше лампочек")

    real_set_state = store.set_state

    def crash_on_noted(*args: object, **kwargs: object) -> None:
        if State.NOTED in args:
            raise RuntimeError("процесс убит после обогащения")
        real_set_state(*args, **kwargs)  # type: ignore[arg-type]

    with monkeypatch.context() as patch:
        patch.setattr(store, "set_state", crash_on_noted)
        with pytest.raises(RuntimeError, match="процесс убит после обогащения"):
            pipe.drive(123456789, 100)

    assert enricher.calls == 1
    stored = store.get(123456789, 100)
    assert stored is not None and stored.enrichment is not None

    result = pipe.drive(123456789, 100)
    assert result.state is State.COMMITTED
    assert enricher.calls == 1, "второй вызов модели недопустим"
    assert len(_new_notes(cfg)) == 1
    text = (cfg.vault_path / str(result.note_rel)).read_text(encoding="utf-8")
    assert "# Заголовок от модели" in text


def test_enrichment_failure_still_produces_a_note(
    env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    cfg, store, index, git = env
    enricher = FakeEnricher(error=EnrichError("таймаут"))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "цветы лучше лампочек")
    with caplog.at_level(logging.WARNING, logger="tgobsidian.pipeline"):
        result = pipe.drive(123456789, 100)

    assert result.state is State.COMMITTED
    text = (cfg.vault_path / str(result.note_rel)).read_text(encoding="utf-8")
    assert "# цветы лучше лампочек" in text
    record = next(r for r in caplog.records if "обогащение" in r.getMessage())
    # The content is checked, not "is not None": with exc_info=False, logging stores
    # exactly False in the record, and `is not None` passes even with tracing DISABLED.
    assert record.exc_info, "без трассировки ошибка в нашем коде не видна"
    assert isinstance(record.exc_info[1], EnrichError), record.exc_info


def test_enrichment_is_never_retried(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """One attempt per message: ENRICHED without a response means "tried", not "succeeded".

    The check goes through a write failure: after a successful write the message moves to
    COMMITTED and a repeat pass does not touch it, so without the failure the test would
    be vacuous.
    """
    cfg, store, index, git = env
    enricher = FakeEnricher(error=EnrichError("таймаут"))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "цветы лучше лампочек")

    def disk_error(*args: object, **kwargs: object) -> None:
        raise OSError("диск отвалился")

    with monkeypatch.context() as patch:
        patch.setattr("tgobsidian.pipeline.write_note", disk_error)
        pipe.drive(123456789, 100)
    stored = store.get(123456789, 100)
    assert stored is not None and stored.state is State.ENRICHED

    result = pipe.drive(123456789, 100)
    assert result.state is State.COMMITTED
    assert enricher.calls == 1


def test_empty_transcript_is_not_sent_to_the_model(env: Env) -> None:
    cfg, store, index, git = env
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    store.add_message(123456789, 100, transcript="", audio_path="Inbox/audio/a.ogg")
    result = pipe.drive(123456789, 100)
    assert result.state is State.COMMITTED
    assert enricher.calls == 0


def test_without_an_enricher_behaviour_is_unchanged(env: Env) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(123456789, 100, "цветы лучше лампочек")
    result = pipe.drive(123456789, 100)
    assert result.state is State.COMMITTED
    text = (cfg.vault_path / str(result.note_rel)).read_text(encoding="utf-8")
    assert "# цветы лучше лампочек" in text


def test_model_links_appear_in_the_note(env: Env) -> None:
    cfg, store, index, git = env
    enricher = FakeEnricher(Enrichment("Про докер", ("Docker",), ()))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "сегодня ничего про контейнеры не упоминал")
    result = pipe.drive(123456789, 100)
    text = (cfg.vault_path / str(result.note_rel)).read_text(encoding="utf-8")
    assert "[[Docker]]" in text


@pytest.mark.parametrize(
    "name",
    [
        "Re\ud800dis",
        "Re\x00dis",
        "Re\rdis",
        "Re\tdis",
        "Re\x7fdis",
        "Re​dis",
        "Re‎dis",
        "Re⁠dis",
        "Re⁦dis",
        "Re­dis",
        "Re؜dis",
        "Re‪dis",
        "Re‭dis",
        "Re‮dis",
        "Re﻿dis",
        "Re dis",
        "Re dis",
        "Что такое Redis?",
        "Redis*",
        'Redis"',
        "Redis<x>",
        "C#",
    ],
)
def test_validation_refuses_names_a_file_or_a_link_cannot_carry(env: Env, name: str) -> None:
    """One input per character: a shared list cannot tell the reason for a refusal.

    A lone surrogate is the most dangerous: write_text raises UnicodeEncodeError on it,
    which is a ValueError, not an OSError, and nothing in the pipeline catches it.
    Invisible characters produce a file indistinguishable by eye from the real one. "C#"
    is correctly rejected: [[C#]] in Obsidian means a link to a heading.
    """
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps({"title": "т", "links": [], "new_concepts": [name]}, ensure_ascii=False)
    assert validate_enrichment(raw, index, budget=5).new_concepts == ()


def test_validation_normalizes_a_concept_name_to_nfc(env: Env) -> None:
    """The NFC mutation in the concept name survived: no test used an NFD NEW concept name."""
    import unicodedata

    _cfg, _store, index, _git = env
    index.rebuild()
    nfd = unicodedata.normalize("NFD", "Йогурт")
    assert nfd != "Йогурт"
    raw = json.dumps({"title": "т", "links": [], "new_concepts": [nfd]}, ensure_ascii=False)
    assert validate_enrichment(raw, index, budget=5).new_concepts == ("Йогурт",)


def test_validation_normalizes_the_title_to_nfc(env: Env) -> None:
    """The NFC mutation in the title survived too."""
    import unicodedata

    _cfg, _store, index, _git = env
    index.rebuild()
    nfd = unicodedata.normalize("NFD", "Йога по утрам")
    raw = json.dumps({"title": nfd, "links": [], "new_concepts": []}, ensure_ascii=False)
    assert validate_enrichment(raw, index, budget=5).title == "Йога по утрам"


def test_validation_keeps_the_last_suggestion_inside_the_cap(env: Env) -> None:
    """The slice was pinned only from above: the 100->99 and 100->50 mutations survived."""
    _cfg, _store, index, _git = env
    index.rebuild()
    concepts = [f"Концепт{i:03d}" for i in range(99)] + ["Последний"]
    raw = json.dumps({"title": "т", "links": [], "new_concepts": concepts}, ensure_ascii=False)
    result = validate_enrichment(raw, index, budget=100)
    assert len(result.new_concepts) == 100
    assert result.new_concepts[-1] == "Последний"


def test_validation_drops_a_name_the_index_cannot_tokenize(env: Env) -> None:
    """A tokenizer limit, not a decision about languages: an empty key is not a concept.

    Pins down the real rule in place of the former dead check for letters and digits.
    """
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps(
        {"title": "т", "links": [], "new_concepts": ["日本語", "--", "++"]},
        ensure_ascii=False,
    )
    assert validate_enrichment(raw, index, budget=5).new_concepts == ()


def test_model_gets_candidates_and_concepts_in_the_right_places(env: Env) -> None:
    """The arguments could be swapped, and no test noticed."""
    cfg, store, index, git = env
    store.bump_concept("PostgreSQL", "Inbox/x.md")
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "текст про докер")
    pipe.drive(123456789, 100)

    assert enricher.transcripts == ["текст про докер"]
    assert "Docker" in enricher.candidates
    assert enricher.concepts == ["PostgreSQL"]
    assert "PostgreSQL" not in enricher.candidates


def test_exact_matches_come_first_among_candidates(env: Env) -> None:
    """Verbatim matches come first: under the limit the model must see exactly those."""
    cfg, store, index, git = env
    for name in ("Aaa", "Bbb"):
        (cfg.vault_path / "Inbox" / f"{name}.md").write_text(f"# {name}\n", encoding="utf-8")
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "текст про докер")
    pipe.drive(123456789, 100)

    assert enricher.candidates[0] == "Docker"
    assert len(enricher.candidates) >= 3


def test_candidate_list_is_capped(env: Env) -> None:
    cfg, store, index, git = env
    for i in range(60):
        name = f"Z{i:03d}"
        (cfg.vault_path / "Inbox" / f"{name}.md").write_text(f"# {name}\n", encoding="utf-8")
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "текст")
    pipe.drive(123456789, 100)

    assert len(enricher.candidates) == 50


def test_merged_links_are_capped_with_model_suggestions_first(env: Env) -> None:
    """Budget slice in the merge: the verbatim match comes after the model's suggestions."""
    cfg, store, index, git = env
    names = [f"Заметка{i}" for i in range(cfg.max_links_per_note)]
    for name in names:
        (cfg.vault_path / "Inbox" / f"{name}.md").write_text(f"# {name}\n", encoding="utf-8")
    index.rebuild()
    enricher = FakeEnricher(Enrichment("Про всё", tuple(names), ()))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "про докер")
    result = pipe.drive(123456789, 100)

    assert list(result.links) == names
    assert "Docker" not in result.links


def test_a_link_found_by_both_the_model_and_the_text_appears_once(env: Env) -> None:
    cfg, store, index, git = env
    enricher = FakeEnricher(Enrichment("Про докер", ("Docker",), ()))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "про докер")
    result = pipe.drive(123456789, 100)

    assert list(result.links) == ["Docker"]


def test_a_new_concept_reaches_the_note_as_a_link(env: Env) -> None:
    cfg, store, index, git = env
    enricher = FakeEnricher(Enrichment("Про базы", (), ("Совсем новое",)))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "ставил базу")
    result = pipe.drive(123456789, 100)

    assert "Совсем новое" in result.links
    text = (cfg.vault_path / str(result.note_rel)).read_text(encoding="utf-8")
    assert "[[Совсем новое]]" in text


def test_a_non_enrich_error_does_not_cost_a_second_model_call(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The main review finding: a narrow except produced an endless paid loop.

    The check goes through a write failure. Without it the message moves to COMMITTED in
    the same pass, a repeat pass does not touch it, and `calls == 1` would hold even with
    the ENRICHED mark disabled, so the test would pass with broken code.
    """
    cfg, store, index, git = env
    enricher = FakeEnricher(error=ValueError("чужая реализация сломалась"))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "цветы лучше лампочек")

    def disk_error(*args: object, **kwargs: object) -> None:
        raise OSError("диск отвалился")

    with monkeypatch.context() as patch:
        patch.setattr("tgobsidian.pipeline.write_note", disk_error)
        pipe.drive(123456789, 100)

    stored = store.get(123456789, 100)
    assert stored is not None
    assert stored.state is State.ENRICHED, "сбой обогащения обязан означать «пробовали»"
    assert enricher.calls == 1

    result = pipe.drive(123456789, 100)
    assert result.state is State.COMMITTED
    assert enricher.calls == 1, "второй платный вызов недопустим"


def test_an_unstorable_answer_does_not_cost_a_second_model_call(env: Env) -> None:
    """A failure to save the response must also mean "tried".

    The note write is aborted as well: otherwise the note is written in the same pass and
    there would be nothing left to count on the retry.
    """
    cfg, store, index, git = env
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "цветы лучше лампочек")

    real = store.set_state
    payload_failures: list[object] = []

    def fail(*args: object, **kwargs: object) -> None:
        if "enrichment" in kwargs:
            payload_failures.append(kwargs)
            raise UnicodeEncodeError("utf-8", "x", 0, 1, "surrogates not allowed")
        if State.NOTED in args:
            raise RuntimeError("процесс убит после обогащения")
        real(*args, **kwargs)  # type: ignore[arg-type]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(store, "set_state", fail)
        with pytest.raises(RuntimeError, match="процесс убит"):
            pipe.drive(123456789, 100)

    assert payload_failures, "ветка сохранения ответа не выполнялась"
    stored = store.get(123456789, 100)
    assert stored is not None and stored.state is State.ENRICHED
    result = pipe.drive(123456789, 100)
    assert result.state is State.COMMITTED
    assert enricher.calls == 1


@pytest.mark.parametrize("transcript", ["", "   ", "\n\t "])
def test_a_blank_transcript_does_not_reach_the_model(env: Env, transcript: str) -> None:
    """The empty-string guard missed a whitespace-only one: the call was paid and pointless."""
    cfg, store, index, git = env
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, transcript)
    pipe.drive(123456789, 100)
    assert enricher.calls == 0


@pytest.mark.parametrize("failure", [EnrichError("провайдер молчит"), ValueError("наш баг")])
def test_error_text_never_reaches_last_error(env: Env, failure: Exception) -> None:
    """The database does no redaction, while an SDK error text may include a key fragment.

    The value is read from the transition record itself: later _retry_later or _write
    overwrite last_error, so the message's final state is no good for this.
    """
    cfg, store, index, git = env
    enricher = FakeEnricher(error=failure)
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "текст")

    real = store.set_state
    written: list[object] = []

    def spy(*args: object, **kwargs: object) -> None:
        if State.ENRICHED in args:
            written.append(kwargs.get("last_error"))
        real(*args, **kwargs)  # type: ignore[arg-type]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(store, "set_state", spy)
        pipe.drive(123456789, 100)

    assert len(written) == 1 and isinstance(written[0], str)
    assert type(failure).__name__ in written[0]
    assert str(failure) not in written[0]


def test_our_own_bug_in_enrichment_is_logged_at_error_level(
    env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    """A provider refusal and our own bug must be distinguishable in the log.

    Our bug will recur on every message, yet it will not reach Result: _write clears
    last_error. A single WARNING per message is not enough for this.
    """
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, enricher=FakeEnricher(error=ValueError("наш баг")))
    pipe.submit_text(123456789, 100, "текст")
    with caplog.at_level(logging.WARNING, logger="tgobsidian.pipeline"):
        pipe.drive(123456789, 100)
    ours = next(r for r in caplog.records if "обогащение" in r.getMessage())
    assert ours.levelno == logging.ERROR, "ошибка нашего кода обязана быть ERROR"

    caplog.clear()
    pipe2 = Pipeline(cfg, store, index, git, enricher=FakeEnricher(error=EnrichError("молчит")))
    pipe2.submit_text(123456789, 101, "текст")
    with caplog.at_level(logging.WARNING, logger="tgobsidian.pipeline"):
        pipe2.drive(123456789, 101)
    theirs = next(r for r in caplog.records if "обогащение" in r.getMessage())
    assert theirs.levelno == logging.WARNING, "отказ провайдера — дело житейское"


def test_a_vault_read_failure_defers_instead_of_losing_enrichment(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OSError while assembling candidates must defer the message, not lose it.

    Catching OSError in _enrich would be a regression: after a flickering disk the
    message would stay without enrichment forever.
    """
    cfg, store, index, git = env
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "текст про докер")

    def vault_gone(_self: object) -> None:
        raise OSError("vault недоступен")

    with monkeypatch.context() as patch:
        patch.setattr("tgobsidian.index.VaultIndex.rebuild", vault_gone)
        first = pipe.drive(123456789, 100)

    assert first.state is not State.ENRICHED, "обогащение не должно считаться испробованным"
    assert enricher.calls == 0
    assert [(m.chat_id, m.message_id) for m in store.pending()] == [(123456789, 100)]

    second = pipe.drive(123456789, 100)
    assert second.state is State.COMMITTED
    assert enricher.calls == 1, "после восстановления vault обогащение обязано состояться"


def test_candidates_have_no_duplicates(env: Env) -> None:
    """A duplicate in the prompt means wasted tokens and a worse model choice."""
    cfg, store, index, git = env
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "докер и ещё раз докер и докер")
    pipe.drive(123456789, 100)
    assert len(set(enricher.candidates)) == len(enricher.candidates)


def test_candidates_beyond_exact_matches_are_alphabetical(env: Env) -> None:
    """The order must be well defined: otherwise the prompt contents depend on FS traversal.

    The index returns entries by path, not by title; the Archive directory deliberately
    puts the path and the title in different orders, otherwise a mutation of the sorting
    would go unnoticed. An alias comes right after its own title, not at the end of the
    list: truncation by the limit must not separate a note's name from the one under which
    a person knows it.
    """
    cfg, store, index, git = env
    (cfg.vault_path / "Archive").mkdir()
    (cfg.vault_path / "Archive" / "Zulu.md").write_text("# Zulu\n", encoding="utf-8")
    (cfg.vault_path / "Inbox" / "Alpha.md").write_text("# Alpha\n", encoding="utf-8")
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "текст без совпадений")
    pipe.drive(123456789, 100)

    assert enricher.candidates == ["Alpha", "Docker", "докер", "Zulu"]


def test_exact_match_limit_is_passed_through(env: Env) -> None:
    """The limit on verbatim matches was not checked: find_mentions(limit=1) passed.

    Aaa and Bbb come earlier alphabetically: with a reduced limit they would have crowded
    out the matches from the head of the list.
    """
    cfg, store, index, git = env
    for name in ("Aaa", "Bbb", "Redis", "Nginx"):
        (cfg.vault_path / "Inbox" / f"{name}.md").write_text(f"# {name}\n", encoding="utf-8")
    index.rebuild()
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "redis nginx docker в одном сообщении")
    pipe.drive(123456789, 100)

    assert set(enricher.candidates[:3]) == {"Docker", "Redis", "Nginx"}, enricher.candidates


def test_first_concept_mention_creates_no_file_but_leaves_a_link(env: Env) -> None:
    """Until the threshold the link hangs unresolved: Obsidian handles such links calmly."""
    cfg, store, index, git = env
    enricher = FakeEnricher(Enrichment("Про базы", (), ("PostgreSQL",)))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "ставил базу данных")
    result = pipe.drive(123456789, 100)

    assert not (cfg.vault_path / cfg.concepts_dir).exists()
    text = (cfg.vault_path / str(result.note_rel)).read_text(encoding="utf-8")
    assert "[[PostgreSQL]]" in text


def test_second_mention_creates_exactly_one_concept_note(env: Env) -> None:
    cfg, store, index, git = env
    enricher = FakeEnricher(Enrichment("Про базы", (), ("PostgreSQL",)))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "ставил базу данных")
    pipe.drive(123456789, 100)
    pipe.submit_text(123456789, 101, "опять возился с базой")
    second = pipe.drive(123456789, 101)

    assert second.state is State.COMMITTED
    created = sorted(p.name for p in (cfg.vault_path / cfg.concepts_dir).iterdir())
    assert created == ["PostgreSQL.md"]
    concept = (cfg.vault_path / cfg.concepts_dir / "PostgreSQL.md").read_text(encoding="utf-8")
    assert concept.strip() == "# PostgreSQL"


def test_third_mention_does_not_create_a_second_concept_note(env: Env) -> None:
    cfg, store, index, git = env
    enricher = FakeEnricher(Enrichment("Про базы", (), ("PostgreSQL",)))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    for message_id, text in ((100, "раз"), (101, "два"), (102, "три")):
        pipe.submit_text(123456789, message_id, f"база данных {text}")
        pipe.drive(123456789, message_id)
    created = sorted(p.name for p in (cfg.vault_path / cfg.concepts_dir).iterdir())
    assert created == ["PostgreSQL.md"]


def test_concept_note_rides_in_the_same_commit_as_the_note(env: Env) -> None:
    cfg, store, index, git = env
    enricher = FakeEnricher(Enrichment("Про базы", (), ("PostgreSQL",)))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "ставил базу данных")
    pipe.drive(123456789, 100)
    pipe.submit_text(123456789, 101, "опять возился с базой")
    pipe.drive(123456789, 101)

    names = subprocess.run(
        ["git", "show", "--name-only", "--format=", "HEAD"],
        cwd=cfg.vault_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    files = [line for line in names if line.strip()]
    assert any("Concepts/PostgreSQL.md" in f for f in files)
    assert any("Inbox/" in f for f in files)


def test_every_commit_only_adds_files(env: Env) -> None:
    """Invariant: the bot does not edit existing files, otherwise the merge would stop being
    a fast-forward."""
    cfg, store, index, git = env
    enricher = FakeEnricher(Enrichment("Про базы", (), ("PostgreSQL",)))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    for message_id in (100, 101, 102):
        pipe.submit_text(123456789, message_id, f"база данных {message_id}")
        pipe.drive(123456789, message_id)

    revs = subprocess.run(
        ["git", "log", "--format=%H", "HEAD"],
        cwd=cfg.vault_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    for rev in revs[:-1]:  # the last one is the fixture's seed commit
        statuses = subprocess.run(
            ["git", "show", "--name-status", "--format=", rev],
            cwd=cfg.vault_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        for line in statuses:
            if not line.strip():
                continue
            # Note names contain spaces, so parse only on the first tab.
            status = line.split("\t", 1)[0]
            assert status == "A", f"коммит {rev[:8]} не только добавляет: {line}"


def test_adopted_note_does_not_bump_concepts_again(env: Env) -> None:
    """Picking up the bot's own note after a crash must not count the concept twice."""
    cfg, store, index, git = env
    enricher = FakeEnricher(Enrichment("Про базы", (), ("PostgreSQL",)))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "ставил базу данных")

    real_set_state = store.set_state

    def crash_on_noted(*args: object, **kwargs: object) -> None:
        if State.NOTED in args:
            raise RuntimeError("убит после записи файла")
        real_set_state(*args, **kwargs)  # type: ignore[arg-type]

    mp = pytest.MonkeyPatch()
    mp.setattr(store, "set_state", crash_on_noted)
    with pytest.raises(RuntimeError):
        pipe.drive(123456789, 100)
    mp.undo()

    pipe.drive(123456789, 100)
    # Picking up does not count the concept a second time: the file must not exist yet.
    # Without this check the test from the brief passed even with double counting, because
    # the second message still brought the file to the same final state.
    assert not (cfg.vault_path / cfg.concepts_dir).exists()
    pipe.submit_text(123456789, 101, "опять возился с базой")
    pipe.drive(123456789, 101)
    created = sorted(p.name for p in (cfg.vault_path / cfg.concepts_dir).iterdir())
    assert created == ["PostgreSQL.md"]


def test_concept_note_path_is_recorded_in_store(env: Env) -> None:
    cfg, store, index, git = env
    enricher = FakeEnricher(Enrichment("Про базы", (), ("PostgreSQL",)))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    for message_id in (100, 101):
        pipe.submit_text(123456789, message_id, f"база данных {message_id}")
        pipe.drive(123456789, message_id)
    row = store._conn.execute(
        "SELECT note_path FROM concepts WHERE name=?", ("PostgreSQL",)
    ).fetchone()
    assert row["note_path"] == "Concepts/PostgreSQL.md"


def test_existing_concept_file_is_never_duplicated_under_a_suffix(env: Env) -> None:
    """write_note with a taken name adds a suffix; without the check, PostgreSQL-2.md would
    have appeared on the third mention. It cannot be reached through drive (the index
    already knows the file and moves the name into the links), hence the direct call."""
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git)
    pipe.submit_text(123456789, 100, "база данных")
    msg = store.get(123456789, 100)
    assert msg is not None
    first = pipe._materialize_concepts(msg, ("PostgreSQL",), "Inbox/a.md")
    second = pipe._materialize_concepts(msg, ("PostgreSQL",), "Inbox/b.md")
    third = pipe._materialize_concepts(msg, ("PostgreSQL",), "Inbox/c.md")
    assert (first, second, third) == ((), ("Concepts/PostgreSQL.md",), ())
    assert sorted(p.name for p in (cfg.vault_path / cfg.concepts_dir).iterdir()) == [
        "PostgreSQL.md"
    ]


def test_concept_write_failure_does_not_defer_the_note(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The main note must not suffer from a concept write failure."""
    cfg, store, index, git = env
    enricher = FakeEnricher(Enrichment("Про базы", (), ("PostgreSQL",)))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "ставил базу данных")
    pipe.drive(123456789, 100)

    import tgobsidian.pipeline as pipeline_module

    real_write_note = pipeline_module.write_note

    def failing(vault: Path, rel_dir: str, filename: str, text: str) -> tuple[Path, str]:
        if rel_dir == cfg.concepts_dir:
            raise OSError("диск не принял концепт")
        return real_write_note(vault, rel_dir, filename, text)

    monkeypatch.setattr(pipeline_module, "write_note", failing)
    pipe.submit_text(123456789, 101, "опять возился с базой")
    second = pipe.drive(123456789, 101)
    assert second.state is State.COMMITTED
    assert not (cfg.vault_path / cfg.concepts_dir).exists()

    monkeypatch.setattr(pipeline_module, "write_note", real_write_note)
    pipe.submit_text(123456789, 102, "и ещё про базу")
    pipe.drive(123456789, 102)
    assert (cfg.vault_path / cfg.concepts_dir / "PostgreSQL.md").is_file()


def test_a_concept_file_written_before_a_crash_still_gets_committed(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The window between writing the concept file and moving to NOTED.

    Without collecting paths on pickup, the concept file stayed outside git forever: the
    pickup returned an empty list, and the next mention saw target.exists() and skipped
    it. On the Pi the link resolved; on the Mac it did not.
    """
    cfg, store, index, git = env
    enricher = FakeEnricher(Enrichment("Про базы", (), ("PostgreSQL",)))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)

    pipe.submit_text(123456789, 100, "ставил базу данных")
    pipe.drive(123456789, 100)

    pipe.submit_text(123456789, 101, "опять возился с базой")
    real = store.set_state

    def crash_on_noted(*args: object, **kwargs: object) -> None:
        if State.NOTED in args:
            raise RuntimeError("убит после записи файлов")
        real(*args, **kwargs)  # type: ignore[arg-type]

    with monkeypatch.context() as patch:
        patch.setattr(store, "set_state", crash_on_noted)
        with pytest.raises(RuntimeError):
            pipe.drive(123456789, 101)

    concept = cfg.vault_path / cfg.concepts_dir / "PostgreSQL.md"
    assert concept.is_file(), "файл концепта должен был быть записан до падения"

    result = pipe.drive(123456789, 101)
    assert result.state is State.COMMITTED

    tracked = subprocess.run(
        ["git", "ls-files", cfg.concepts_dir],
        cwd=cfg.vault_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert tracked, "файл концепта остался вне git"

    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=cfg.vault_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert untracked == [], f"в vault остались неотслеживаемые файлы: {untracked}"


def test_adoption_without_concepts_commits_only_the_note(env: Env) -> None:
    """Collecting paths must not pull extras into the commit when there were no concepts."""
    cfg, store, index, git = env
    enricher = FakeEnricher(Enrichment("Заголовок", (), ()))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "цветы лучше лампочек")
    result = pipe.drive(123456789, 100)

    names = subprocess.run(
        ["git", "show", "--name-only", "--format=", "HEAD"],
        cwd=cfg.vault_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    files = [line for line in names if line.strip()]
    assert len(files) == 1, files
    assert str(result.note_rel) in files[0]


def test_a_concept_file_survives_a_flaky_fetch(env: Env) -> None:
    """A path that needs neither a crash nor a restart.

    A single fetch failure and the old version left the concept file outside git forever:
    on the next pass the message is already in NOTED, and the NOTED branch returned an
    empty list.
    """
    cfg, store, index, git = env
    enricher = FakeEnricher(Enrichment("Про базы", (), ("PostgreSQL",)))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)

    pipe.submit_text(123456789, 100, "ставил базу данных")
    pipe.drive(123456789, 100)

    pipe.submit_text(123456789, 101, "опять возился с базой")
    real_ff = git.fetch_and_fast_forward
    calls = {"n": 0}

    def flaky() -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise GitError("сеть мигнула")
        real_ff()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(git, "fetch_and_fast_forward", flaky)
        pipe.drive(123456789, 101)
        assert (cfg.vault_path / cfg.concepts_dir / "PostgreSQL.md").is_file()
        pipe.resume_all()

    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=cfg.vault_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert untracked == [], f"файл остался вне git: {untracked}"


def test_a_concept_file_written_before_a_crash_survives_a_fresh_index(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same scenario as the previous test, but with a rebuilt index.

    The previous test passed with broken code only because the index was not rebuilt
    between the crash and the pickup. A single index.rebuild() line, exactly where
    __main__ makes it at startup, made it fail.
    """
    cfg, store, index, git = env
    enricher = FakeEnricher(Enrichment("Про базы", (), ("PostgreSQL",)))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)

    pipe.submit_text(123456789, 100, "ставил базу данных")
    pipe.drive(123456789, 100)
    pipe.submit_text(123456789, 101, "опять возился с базой")

    real = store.set_state

    def crash_on_noted(*args: object, **kwargs: object) -> None:
        if State.NOTED in args:
            raise RuntimeError("убит после записи файлов")
        real(*args, **kwargs)  # type: ignore[arg-type]

    with monkeypatch.context() as patch:
        patch.setattr(store, "set_state", crash_on_noted)
        with pytest.raises(RuntimeError):
            pipe.drive(123456789, 101)

    index.rebuild()  # as at process startup
    pipe.drive(123456789, 101)

    tracked = subprocess.run(
        ["git", "ls-files", cfg.concepts_dir],
        cwd=cfg.vault_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert tracked, "файл концепта остался вне git"


@pytest.mark.parametrize(
    "title",
    [
        "​​​",
        "\xad\xad\xad",
        "⁦abc⁩",
        "ab\u0000c",
        "Re\ud800dis как заголовок",
    ],
)
def test_validation_refuses_a_title_with_invisible_or_control_characters(
    env: Env, title: str
) -> None:
    """NUL makes a note binary for git, invisible characters break the frontmatter."""
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps({"title": title, "links": [], "new_concepts": []}, ensure_ascii=False)
    assert validate_enrichment(raw, index, budget=5).title is None


@pytest.mark.parametrize(
    "title",
    ["Что такое Redis?", "C# и .NET", "Проект: итоги", 'Цитата "в кавычках"', "A * B"],
)
def test_validation_keeps_a_title_a_filename_could_not_carry(env: Env, title: str) -> None:
    """The set is softer for a title than for a concept name: it will not become a file name."""
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps({"title": title, "links": [], "new_concepts": []}, ensure_ascii=False)
    assert validate_enrichment(raw, index, budget=5).title == title


def test_validation_collapses_real_whitespace_in_a_title(env: Env) -> None:
    """A newline from the model is no reason to lose the title.

    The invisible-character check runs on the already collapsed string, and this is a
    decision, not an oversight: str.split() removes real whitespace characters itself,
    while a stray \\n in the model's response is common, and rejecting the title because of
    it would be a silent loss of quality on every note. The test keeps this decision
    explicit: in the final wave's brief such a title was on the list of rejected ones,
    where it contradicted both the code and the rule's own rationale.
    """
    _cfg, _store, index, _git = env
    index.rebuild()
    raw = json.dumps(
        {"title": "Заголовок\nвторая строка", "links": [], "new_concepts": []},
        ensure_ascii=False,
    )
    assert validate_enrichment(raw, index, budget=5).title == "Заголовок вторая строка"


def test_an_oserror_from_the_model_does_not_buy_a_second_call(env: Env) -> None:
    """The request is already paid for, so a retry is unacceptable even for an OSError.

    A third-party Enricher implementation may raise an OSError subclass from the transport
    after a paid request. The old code propagated it into _retry_later, the state did not
    advance, and every pass paid again.
    """
    cfg, store, index, git = env
    enricher = FakeEnricher(error=ConnectionResetError("соединение сброшено"))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "цветы лучше лампочек")

    pipe.drive(123456789, 100)
    pipe.resume_all()
    pipe.drive(123456789, 100)
    assert enricher.calls == 1


def test_the_owner_learns_that_enrichment_failed(env: Env) -> None:
    """Otherwise "the model was silent all day" is indistinguishable from "no links found"."""
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, enricher=FakeEnricher(error=EnrichError("молчит")))
    pipe.submit_text(123456789, 100, "цветы лучше лампочек")
    result = pipe.drive(123456789, 100)

    assert result.state is State.COMMITTED
    assert result.enrich_failed is True
    assert "ответ не получен" in reply_text(result, None)


def test_a_successful_enrichment_says_nothing_about_failure(env: Env) -> None:
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, enricher=FakeEnricher())
    pipe.submit_text(123456789, 100, "цветы лучше лампочек")
    result = pipe.drive(123456789, 100)
    assert result.enrich_failed is False
    assert "ответ не получен" not in reply_text(result, None)


def test_human_named_notes_are_not_crowded_out_by_bot_dates(env: Env) -> None:
    """The most likely way to lose the benefit of phase 3, and it is unnoticeable.

    A bot note's name starts with a date, so dates sort before letters alphabetically.
    With sixty notes, not a single substantive one made it into the shortlist.
    """
    cfg, store, index, git = env
    for i in range(60):
        name = f"2026-11-02 12{i:02d} zametka-{i}"
        (cfg.vault_path / "Inbox" / f"{name}.md").write_text(f"# {name}\n", encoding="utf-8")
    for name in ("Проект", "Рецепты"):
        (cfg.vault_path / "Inbox" / f"{name}.md").write_text(f"# {name}\n", encoding="utf-8")
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "текст без совпадений")
    pipe.drive(123456789, 100)

    assert "Проект" in enricher.candidates
    assert "Рецепты" in enricher.candidates
    assert "Docker" in enricher.candidates


def test_aliases_are_offered_to_the_model(env: Env) -> None:
    """Spec section 5 promises "names with aliases"; without them the model cannot make sense
    of the bot's notes."""
    cfg, store, index, git = env
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "текст без совпадений")
    pipe.drive(123456789, 100)
    # In the fixture, Inbox/Docker.md has the alias «докер».
    assert "докер" in enricher.candidates


def test_known_concepts_are_capped(env: Env) -> None:
    cfg, store, index, git = env
    for i in range(60):
        store.bump_concept(f"Концепт{i:03d}", "Inbox/x.md")
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "текст")
    pipe.drive(123456789, 100)
    assert len(enricher.concepts) == 50


def test_a_concept_dropped_by_the_merge_budget_is_not_counted(env: Env) -> None:
    """The same branch, but the concept reaches the merge alive.

    The test above does not exercise it: five links from the model eat the budget already
    inside validate_enrichment, so new_concepts arrives in _write empty and there is
    nothing for the merge slice to check. Here the model proposes no links, so
    validate_enrichment's budget lets the concept through, and it is the verbatim matches
    that squeeze it out at the merge, which is exactly the branch the filter was added for.
    """
    cfg, store, index, git = env
    for name in ("Redis", "Nginx", "Kafka", "Mongo"):
        (cfg.vault_path / "Inbox" / f"{name}.md").write_text(f"# {name}\n", encoding="utf-8")
    index.rebuild()
    enricher = FakeEnricher(Enrichment("Про инфраструктуру", (), ("Выброшенный",)))
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "redis nginx kafka mongo docker в одном сообщении")
    result = pipe.drive(123456789, 100)

    assert len(result.links) == cfg.max_links_per_note, result.links
    assert "Выброшенный" not in result.links
    assert store.concept_names() == []


def test_a_successful_enrichment_resets_the_attempt_counter(env: Env) -> None:
    """Strict == in the notification threshold: without resetting the failure, failures of
    different steps add up, and the single notification about a stuck message never comes."""
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, enricher=FakeEnricher())
    pipe.submit_text(123456789, 100, "цветы лучше лампочек")
    store.set_state(123456789, 100, State.RECEIVED, attempts=7)

    pipe._enrich(store.get(123456789, 100))  # type: ignore[arg-type]

    stored = store.get(123456789, 100)
    assert stored is not None
    assert stored.attempts == 0


def test_the_owner_learns_about_enrichment_even_when_git_is_slow(env: Env) -> None:
    """The most likely case on the Pi: the network dropped, and both the model and git failed.

    The failure flag was derived from an empty column, and on the second pass the NOTED
    branch cleared it, so the owner learned of the failure from neither the first reply
    nor the second.
    """
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, enricher=FakeEnricher(error=EnrichError("молчит")))
    pipe.submit_text(123456789, 100, "цветы лучше лампочек")

    real_ff = git.fetch_and_fast_forward
    calls = {"n": 0}

    def flaky() -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise GitError("сеть мигнула")
        real_ff()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(git, "fetch_and_fast_forward", flaky)
        first = pipe.drive(123456789, 100)
        assert first.state is State.NOTED
        assert first.enrich_failed is True
        second = pipe.resume_all()[0]

    assert second.state is State.COMMITTED
    assert second.enrich_failed is True
    assert "ответ не получен" in reply_text(second, None)


def test_a_voice_note_without_a_transcript_is_not_called_an_enrichment_failure(
    env: Env, tmp_path: Path
) -> None:
    """A false-positive flag: enrichment was not attempted, which is not "it failed".

    An empty transcript does not go to the model, so there was no failure either. Deriving
    the flag from an empty column would give a false "no response received" here.
    """
    cfg, store, index, git = env
    ogg = tmp_path / "voice.ogg"
    ogg.write_bytes(b"x" * 64)
    pipe = Pipeline(cfg, store, index, git, enricher=FakeEnricher())
    pipe.submit_voice(123456789, 100, ogg)
    store.set_state(123456789, 100, State.TRANSCRIBED, transcript="")

    result = pipe.drive(123456789, 100)
    assert result.enrich_failed is False
    assert "ответ не получен" not in reply_text(result, None)


def test_a_repeated_drive_on_a_finished_message_claims_no_failure(env: Env) -> None:
    """Initializing the flag outside the enrichment branch must not lie either."""
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, enricher=FakeEnricher())
    pipe.submit_text(123456789, 100, "цветы лучше лампочек")
    pipe.drive(123456789, 100)
    again = pipe.drive(123456789, 100)
    assert again.state is State.COMMITTED
    assert again.enrich_failed is False


@pytest.mark.parametrize(
    "stored",
    [
        "[1]",
        '{"new_concepts": 5}',
        "[1,{},null]",
        '"x"',
        "не json",
        '{"new_concepts": [1, null]}',
    ],
)
def test_own_concept_paths_survives_garbage_in_the_column(env: Env, stored: str) -> None:
    """Defensive code without a test is no defense. Garbage must not raise exceptions."""
    cfg, store, index, git = env
    pipe = Pipeline(cfg, store, index, git, enricher=FakeEnricher())
    pipe.submit_text(123456789, 100, "цветы лучше лампочек")
    store.set_state(123456789, 100, State.ENRICHED, enrichment=stored)
    message = store.get(123456789, 100)
    assert message is not None
    assert pipe._own_concept_paths(message) == ()


def test_a_fresh_concept_is_not_squeezed_out_of_the_prompt(env: Env) -> None:
    """A fresh concept needs a second mention, and with an alphabetical tie-break it
    dropped out of the prompt and never got one."""
    cfg, store, index, git = env
    for i in range(60):
        store.bump_concept(f"Концепт{i:03d}", "Inbox/x.md")
    store.bump_concept("Яблоко", "Inbox/y.md")
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "текст")
    pipe.drive(123456789, 100)
    assert "Яблоко" in enricher.concepts


def test_daily_notes_do_not_crowd_out_human_titles(env: Env) -> None:
    """Obsidian daily notes start with a digit and crowded out substantive ones just
    like bot notes did: the marker must be broader than the bot's name."""
    cfg, store, index, git = env
    for day in range(1, 60):
        name = f"2026-10-{day:02d}"
        (cfg.vault_path / "Inbox" / f"{name}.md").write_text(f"# {name}\n", encoding="utf-8")
    (cfg.vault_path / "Inbox" / "Проект.md").write_text("# Проект\n", encoding="utf-8")
    enricher = FakeEnricher()
    pipe = Pipeline(cfg, store, index, git, enricher=enricher)
    pipe.submit_text(123456789, 100, "текст без совпадений")
    pipe.drive(123456789, 100)
    assert "Проект" in enricher.candidates
