from collections.abc import Iterator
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


def test_pending_survives_reopen(tmp_path: Path):
    db = tmp_path / "state.db"
    first = Store(db)
    first.init_schema()
    first.add_message(1, 1, transcript="a")
    first.close()

    second = Store(db)
    second.init_schema()
    assert [m.message_id for m in second.pending()] == [1]
    second.close()


def test_bump_concept_counts_mentions(store: Store):
    assert store.bump_concept("PostgreSQL", "Inbox/a.md") == 1
    assert store.bump_concept("PostgreSQL", "Inbox/b.md") == 2
    assert store.bump_concept("Docker", "Inbox/b.md") == 1


def test_set_concept_note_records_path(store: Store):
    store.bump_concept("PostgreSQL", "Inbox/a.md")
    store.set_concept_note("PostgreSQL", "Concepts/PostgreSQL.md")
    assert store.bump_concept("PostgreSQL", "Inbox/c.md") == 2


def test_bump_tag_counts_notes(store: Store):
    assert store.bump_tag("docker") == 1
    assert store.bump_tag("docker") == 2
