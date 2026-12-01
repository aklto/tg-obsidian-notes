from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pytest

from tgobsidian.store import State, Store


@pytest.fixture()
def store(tmp_path: Path) -> Iterator[Store]:
    s = Store(tmp_path / "state.db")
    s.init_schema()
    yield s
    s.close()


def test_add_message_returns_true_once_and_false_on_repeat(store: Store):
    assert store.add_message(1, 100, transcript="привет") is True
    assert store.add_message(1, 100, transcript="привет") is False
    assert store.add_message(1, 101, transcript="второе") is True


def test_new_message_starts_in_received(store: Store):
    store.add_message(1, 100, transcript="текст")
    msg = store.get(1, 100)
    assert msg is not None
    assert msg.state is State.RECEIVED
    assert msg.transcript == "текст"
    assert msg.attempts == 0
    assert msg.received_at


def test_get_unknown_returns_none(store: Store):
    assert store.get(7, 7) is None


def test_set_state_updates_state_and_extra_fields(store: Store):
    store.add_message(1, 100, transcript="текст")
    store.set_state(1, 100, State.NOTED, note_path="Inbox/a.md", note_hash="deadbeef")
    msg = store.get(1, 100)
    assert msg is not None
    assert msg.state is State.NOTED
    assert msg.note_path == "Inbox/a.md"
    assert msg.note_hash == "deadbeef"


def test_set_state_rejects_unknown_field(store: Store):
    store.add_message(1, 100, transcript="текст")
    with pytest.raises(ValueError, match="nonsense"):
        store.set_state(1, 100, State.NOTED, nonsense="x")


def test_pending_excludes_committed_and_failed(store: Store):
    store.add_message(1, 1, transcript="a")
    store.add_message(1, 2, transcript="b")
    store.add_message(1, 3, transcript="c")
    store.set_state(1, 2, State.COMMITTED)
    store.set_state(1, 3, State.FAILED, last_error="boom")
    ids = [m.message_id for m in store.pending()]
    assert ids == [1]


def test_set_state_on_missing_row_raises(store: Store):
    with pytest.raises(LookupError):
        store.set_state(9, 9, State.NOTED)


def test_add_message_repeat_does_not_alter_row(store: Store):
    store.add_message(1, 100, transcript="первое")
    assert store.add_message(1, 100, transcript="второе") is False
    msg = store.get(1, 100)
    assert msg is not None
    assert msg.transcript == "первое"


def test_durability_pragmas_are_actually_set(store: Store):
    journal = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
    synchronous = store._conn.execute("PRAGMA synchronous").fetchone()[0]
    assert journal.lower() == "wal"
    assert synchronous == 2


def test_committed_state_survives_an_unclosed_connection(tmp_path: Path):
    """Имитация аварийной остановки: первое соединение не закрывается.

    Чистый close() делает checkpoint WAL, поэтому тест после закрытия прошёл бы
    даже без synchronous=FULL и автокоммита. Здесь первое соединение остаётся
    открытым, то есть проверяется именно зафиксированность каждого перехода.
    """
    db = tmp_path / "state.db"
    first = Store(db)
    first.init_schema()
    first.add_message(1, 1, transcript="текст")
    first.set_state(1, 1, State.NOTED, note_path="Inbox/a.md", note_hash="abc")

    second = Store(db)
    second.init_schema()
    pend = second.pending()
    assert [m.message_id for m in pend] == [1]
    assert pend[0].state is State.NOTED
    assert pend[0].note_path == "Inbox/a.md"
    assert pend[0].note_hash == "abc"
    assert second.add_message(1, 1, transcript="дубль") is False

    second.close()
    first.close()


def test_pending_is_ordered_and_includes_mid_pipeline_states(store: Store):
    store.add_message(2, 20, transcript="b")
    store.add_message(1, 10, transcript="a")
    store.set_state(1, 10, State.TRANSCRIBED)
    store.set_state(2, 20, State.NOTED, note_path="Inbox/b.md")

    pend = store.pending()
    assert {(m.chat_id, m.message_id) for m in pend} == {(1, 10), (2, 20)}
    assert {m.state for m in pend} == {State.TRANSCRIBED, State.NOTED}
    keys = [(m.received_at, m.chat_id, m.message_id) for m in pend]
    assert keys == sorted(keys)


def test_bump_concept_counts_mentions(store: Store):
    assert store.bump_concept("PostgreSQL", "Inbox/a.md") == 1
    assert store.bump_concept("PostgreSQL", "Inbox/b.md") == 2
    assert store.bump_concept("Docker", "Inbox/b.md") == 1


def test_set_concept_note_records_path(store: Store):
    store.bump_concept("PostgreSQL", "Inbox/a.md")
    store.set_concept_note("PostgreSQL", "Concepts/PostgreSQL.md")
    row = store._conn.execute(
        "SELECT note_path FROM concepts WHERE name=?", ("PostgreSQL",)
    ).fetchone()
    assert row["note_path"] == "Concepts/PostgreSQL.md"


def test_set_concept_note_does_not_reset_the_counter(store: Store):
    store.bump_concept("PostgreSQL", "Inbox/a.md")
    store.set_concept_note("PostgreSQL", "Concepts/PostgreSQL.md")
    assert store.bump_concept("PostgreSQL", "Inbox/c.md") == 2


def test_bump_tag_counts_notes(store: Store):
    assert store.bump_tag("docker") == 1
    assert store.bump_tag("docker") == 2


def test_received_at_is_stored_already_localised(store: Store):
    store.add_message(1, 100, transcript="текст")
    msg = store.get(1, 100)
    assert msg is not None
    stored = datetime.fromisoformat(msg.received_at)
    assert stored.utcoffset() == datetime.now().astimezone().utcoffset()


def test_asr_engine_is_its_own_column(store: Store):
    store.add_message(1, 100, audio_path="voice_1_100.ogg")
    store.set_state(1, 100, State.TRANSCRIBED, transcript="текст", asr_engine="gpt-transcribe")
    msg = store.get(1, 100)
    assert msg is not None
    assert msg.asr_engine == "gpt-transcribe"
    # enrichment остаётся свободным под JSON от LLM в фазе 3.
    assert msg.enrichment is None


def test_concept_names_are_sorted(store: Store):
    store.bump_concept("Яблоко", "Inbox/a.md")
    store.bump_concept("Авокадо", "Inbox/b.md")
    assert store.concept_names() == ["Авокадо", "Яблоко"]


def test_concept_names_puts_the_most_mentioned_first(store: Store) -> None:
    store.bump_concept("Редкий", "Inbox/a.md")
    for _ in range(3):
        store.bump_concept("Частый", "Inbox/b.md")
    assert store.concept_names()[0] == "Частый"
    assert store.concept_names(limit=1) == ["Частый"]
