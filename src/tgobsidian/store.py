"""SQLite queue: idempotency, state transitions, counters.

Every incoming message goes into SQLite immediately, before any processing, so a
killed process resumes from the last state it reached; a repeated Telegram update
does not create a second note.

Non-obvious decisions:
- the primary key (chat_id, message_id) plus INSERT OR IGNORE give idempotency:
  add_message returns False on a repeat and changes nothing;
- isolation_level=None (autocommit), WAL and synchronous=FULL: every state
  transition is committed to disk on its own and survives an abrupt shutdown;
- time is stored as an ISO string already in the local zone, and datetime objects
  are never passed into queries (the built-in sqlite3 datetime adapters are
  deprecated). The local zone rather than UTC, because the note's file name is built
  from this string: stored in UTC, the name would depend on the process's zone at
  read time, and a repeated write in a different zone would produce a second file for
  the same message;
- set_state rejects unknown field names with ValueError, so a typo cannot turn into
  a silently lost write.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
  chat_id      INTEGER NOT NULL,
  message_id   INTEGER NOT NULL,
  state        TEXT    NOT NULL,
  received_at  TEXT    NOT NULL,
  audio_path   TEXT,
  transcript   TEXT,
  enrichment   TEXT,    -- ответ LLM после проверки формы, не сырой (фаза 3)
  asr_engine   TEXT,    -- движок распознавания, отдельно от enrichment
  note_path    TEXT,
  note_hash    TEXT,
  forwarded_from TEXT,  -- автор пересланного сообщения, если это форвард
  attempts     INTEGER NOT NULL DEFAULT 0,
  last_error   TEXT,
  PRIMARY KEY (chat_id, message_id)
);
CREATE TABLE IF NOT EXISTS concepts (
  name        TEXT PRIMARY KEY,
  mentions    INTEGER NOT NULL DEFAULT 0,
  first_note  TEXT,
  note_path   TEXT,
  created_at  TEXT
);
CREATE TABLE IF NOT EXISTS tag_counts (
  tag       TEXT PRIMARY KEY,
  notes     INTEGER NOT NULL DEFAULT 0,
  moc_path  TEXT
);
"""


class State(StrEnum):
    RECEIVED = "received"
    TRANSCRIBED = "transcribed"
    ENRICHED = "enriched"
    NOTED = "noted"
    COMMITTED = "committed"
    FAILED = "failed"


@dataclass
class Message:
    chat_id: int
    message_id: int
    state: State
    received_at: str
    audio_path: str | None = None
    transcript: str | None = None
    enrichment: str | None = None
    asr_engine: str | None = None
    note_path: str | None = None
    note_hash: str | None = None
    forwarded_from: str | None = None
    attempts: int = 0
    last_error: str | None = None


_UPDATABLE = {
    "audio_path",
    "transcript",
    "enrichment",
    "asr_engine",
    "note_path",
    "note_hash",
    "forwarded_from",
    "attempts",
    "last_error",
}


class Store:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")

    def init_schema(self) -> None:
        self._conn.executescript(SCHEMA)

    def close(self) -> None:
        self._conn.close()

    def add_message(
        self,
        chat_id: int,
        message_id: int,
        *,
        transcript: str | None = None,
        audio_path: str | None = None,
        forwarded_from: str | None = None,
    ) -> bool:
        """True if the message is new; False if it already exists (nothing is changed)."""
        cur = self._conn.execute(
            "INSERT OR IGNORE INTO messages "
            "(chat_id, message_id, state, received_at, transcript, audio_path, forwarded_from) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                chat_id,
                message_id,
                State.RECEIVED.value,
                datetime.now().astimezone().isoformat(),
                transcript,
                audio_path,
                forwarded_from,
            ),
        )
        return cur.rowcount == 1

    def get(self, chat_id: int, message_id: int) -> Message | None:
        row = self._conn.execute(
            "SELECT * FROM messages WHERE chat_id=? AND message_id=?",
            (chat_id, message_id),
        ).fetchone()
        return self._row_to_message(row) if row else None

    def set_state(self, chat_id: int, message_id: int, state: State, **updates: object) -> None:
        """Moves a message to a new state.

        Raises ValueError on an unknown field and LookupError if there is no such
        row: a silently lost state transition is unacceptable in a module whose whole
        point is to survive an abrupt stop.
        """
        unknown = set(updates) - _UPDATABLE
        if unknown:
            raise ValueError(f"нельзя обновить поля: {sorted(unknown)}")
        assignments = ", ".join(f"{k}=?" for k in updates)
        sql = "UPDATE messages SET state=?" + (f", {assignments}" if updates else "")
        sql += " WHERE chat_id=? AND message_id=?"
        params = [state.value, *updates.values(), chat_id, message_id]
        cur = self._conn.execute(sql, params)
        if cur.rowcount == 0:
            raise LookupError(f"нет сообщения ({chat_id}, {message_id})")

    def pending(self) -> list[Message]:
        rows = self._conn.execute(
            "SELECT * FROM messages WHERE state NOT IN (?, ?) "
            "ORDER BY received_at, chat_id, message_id",
            (State.COMMITTED.value, State.FAILED.value),
        ).fetchall()
        return [self._row_to_message(r) for r in rows]

    def bump_concept(self, name: str, note_path: str) -> int:
        self._conn.execute(
            "INSERT INTO concepts (name, mentions, first_note, created_at) "
            "VALUES (?, 1, ?, ?) "
            "ON CONFLICT(name) DO UPDATE SET mentions = mentions + 1",
            (name, note_path, datetime.now(UTC).isoformat()),
        )
        row = self._conn.execute(
            "SELECT mentions FROM concepts WHERE name=?", (name,)
        ).fetchone()
        return int(row["mentions"])

    def concept_names(self, limit: int | None = None) -> list[str]:
        """Names of known concepts, most-mentioned first.

        Ordered by mention count rather than alphabetically: the list goes into the
        prompt, and when it is truncated it should keep the concepts that are really
        in use, not the ones whose names happen to start with "А".
        """
        # created_at before name: a fresh concept needs a second mention to become a
        # file, and with an alphabetical tie-break it would fall out of the prompt and
        # never get that mention if its name sorts late in the alphabet.
        sql = "SELECT name FROM concepts ORDER BY mentions DESC, created_at DESC, name"
        params: tuple[int, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (limit,)
        rows = self._conn.execute(sql, params).fetchall()
        return [str(row["name"]) for row in rows]

    def set_concept_note(self, name: str, note_path: str) -> None:
        self._conn.execute("UPDATE concepts SET note_path=? WHERE name=?", (note_path, name))

    def bump_tag(self, tag: str) -> int:
        self._conn.execute(
            "INSERT INTO tag_counts (tag, notes) VALUES (?, 1) "
            "ON CONFLICT(tag) DO UPDATE SET notes = notes + 1",
            (tag,),
        )
        row = self._conn.execute("SELECT notes FROM tag_counts WHERE tag=?", (tag,)).fetchone()
        return int(row["notes"])

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> Message:
        data = {f.name: row[f.name] for f in fields(Message)}
        data["state"] = State(data["state"])
        return Message(**data)
