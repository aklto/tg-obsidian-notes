"""State machine: a message goes from "received" to "committed".

Knows nothing about Telegram: it takes identifiers and text and returns a ``Result``.

    RECEIVED -> TRANSCRIBED -> ENRICHED -> NOTED -> COMMITTED
                                              \\-> FAILED

A text message goes straight from RECEIVED to NOTED. A voice message is transcribed
first: a successful result is recorded in TRANSCRIBED before the file is written, so
a repeated ``drive`` does not pay for transcription a second time. A provider failure
leaves the message in RECEIVED with an empty ``transcript``, and the recovery pass
retries; after ``ASR_MAX_ATTEMPTS`` failures an empty string is written to TRANSCRIBED,
which means a note with ``asr_failed: true``. In neither case is the message lost.
The recording is saved at intake, before anything else, to a directory outside the
vault: it never reaches the notes repository, whether transcription succeeds or fails.
Enrichment sits between transcription and writing: one attempt per message, and the
model's response is saved in the Store and reused by a retry.

Every transition is written to the Store before the next step begins, so a process
killed at any point picks up ``Store.pending()`` on start and continues from the last
state it reached. The windows between steps are handled as follows:

* before the file is written — the state is unchanged, and a retry simply writes the note;
* the file is written but NOTED is not set yet — a retry finds its own note by
  ``tg_chat_id`` and ``tg_message_id`` in the frontmatter and adopts it, so no second
  file appears;
* NOTED, no commit yet — a retry commits the same file;
* the commit is made but not pushed — ``commit_paths`` finds nothing in the index and
  returns the current SHA, so only the push is repeated;
* the push went through but COMMITTED is not set yet — the same, a push with no changes.

COMMITTED is set only after the commit and the push have returned without error, and
they are impossible without an existing file. A note that vanished from disk in the
NOTED state moves the message to FAILED: silently writing it again would risk a
duplicate.

A history divergence (``InvariantViolation``) halts the pipeline: pushes in this
process stop, and the message stays in NOTED with the error recorded. FAILED would be
destructive: it is not part of ``pending()``, and after a human resolved the divergence
the note would never be delivered. This way, once the divergence is fixed,
``resume_all`` (it clears the halt, so no restart is needed) commits it with no special
handling. Any other git error, ``PushFailed`` included, is recoverable: the message
stays in NOTED and the attempt counter grows.

Concurrent ``drive`` of the same message is ruled out by the design of the Store: the
sqlite connection is bound to a thread, and the bot runs in a single process. A
duplicate note from a repeated call after a failure is prevented by adoption, not by a
lock.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import tempfile
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from .asr import Asr, AsrError
from .audio import AudioError, convert_to_wav16k, probe_duration
from .config import Config
from .enrich import Enricher, EnrichError, Enrichment
from .index import VaultIndex
from .notes import (
    NoteContent,
    note_filename,
    render_note,
    title_from_transcript,
    write_note,
)
from .store import Message, State, Store
from .vaultgit import GitError, InvariantViolation, VaultGit

log = logging.getLogger(__name__)

_LINKS_SECTION = re.compile(r"\n## Связанное\n((?:- \[\[.+?\]\]\n?)+)\Z")
_LINK_LINE = re.compile(r"^- \[\[(.+?)\]\]$", re.MULTILINE)

_AUDIO_SUFFIXES = frozenset(
    {".ogg", ".oga", ".opus", ".mp3", ".m4a", ".wav", ".flac", ".aac", ".webm"}
)
# An unfamiliar extension is not renamed to .ogg: a name must not lie about the contents.
_NEUTRAL_SUFFIX = ".bin"
# The language is given to the engine as a hint and written to the note as a single
# value: Transcript.lang repeats the hint when one is given, but equals "auto" without
# one, which is not acceptable in frontmatter.
_NOTE_LANG = "ru"
# The tolerance is flat and does not grow with the length of the recording. It covers
# exactly what it is meant to fix: rounding of the duration in the container and in
# Telegram's data, which is an absolute one or two seconds, not a percentage. A
# proportional part would let a forty-minute dictation lose up to 48 seconds of speech
# while the note still read as complete. A false rejection is cheap: it is loud, and
# the recording is kept.
_DURATION_TOLERANCE_S = 3.0


# How many consecutive failures of one message pass silently before the owner gets a
# separate notification. The recovery pass runs once a minute, so 10 is about ten
# minutes of continuous failure: a network blip does not last that long, while a
# revoked key or a renamed repository will be noticed the same morning.
FAILURE_ALERT_AFTER = 10

# How many times transcription is retried before the note is written without a
# transcript. The recovery pass runs once a minute, so five attempts is five minutes
# of patience with 429s, 5xx errors and a flaky network (up to fifteen requests once
# the SDK's own retries are counted). Waiting longer is pointless: the owner gets a
# note with the recording preserved and an honest reply, not silence.
ASR_MAX_ATTEMPTS = 5

# Minimum free space at which writing a note begins at all (section 9 of the spec).
# The note itself is a few kilobytes, but the same card also holds git objects, the
# database WAL, journald and an intermediate wav of tens of megabytes, so the threshold
# leaves room for one whole voice message. 200 MB is half a percent of the free space
# on the target card, so it triggers only when the card has genuinely run out, and
# never in normal operation.
MIN_FREE_BYTES = 200 * 1024 * 1024


# Characters Obsidian calls link-breaking ("# | ^ : %% [[ ]]"), plus path separators,
# plus those Obsidian itself does not allow in file names ("? * " < >"). The concept
# name becomes BOTH the wiki-link text AND the file name. A consequence worth knowing:
# "C#" is dropped too. That is correct, not unfortunate: [[C#]] in Obsidian means a
# link to a heading, so it would be a broken link.
_CONCEPT_EXPLICIT = frozenset('[]/\\#|^:?*"<>')
_OBSIDIAN_COMMENT = "%%"


def _unprintable_char(ch: str) -> bool:
    """Control, format, surrogate, unassigned or non-standard whitespace character.

    Category C*: control, format, surrogates, unassigned, private use.
    Z* except the ordinary space: other spaces and line and paragraph separators.

    The check goes by category rather than by listing code points: a list has already
    turned out incomplete twice. The main case is a lone surrogate. json.loads accepts
    it, but write_text raises UnicodeEncodeError on it, and that is a ValueError, NOT an
    OSError: no except in the pipeline catches it, so the message escapes into the broad
    catch in resume_all and is retried forever without notifying the owner. The second
    case is invisible characters: a zero-width space inside "Redis" yields a file that
    looks identical to the real one, i.e. two notes about the same thing.
    """
    category = unicodedata.category(ch)
    return category.startswith("C") or (category.startswith("Z") and ch != " ")


def _unsafe_char(ch: str) -> bool:
    """Same, plus characters not allowed in a file name or in wiki-link text.

    The split is not cosmetic: a title lives in the note body, where "What is Redis?"
    is legitimate, while a concept name becomes BOTH the file name AND the link text,
    so its set is stricter.
    """
    return ch in _CONCEPT_EXPLICIT or _unprintable_char(ch)


# The bounds are chosen by eye, not by measurement, and that is safe: the title takes
# no part in the file name, so a mistake here is cosmetic. 3 cuts off "ok" and "yes";
# 80 is the limit at which a title still reads as one line in Obsidian's file list.
_TITLE_MIN = 3
_TITLE_MAX = 80

# More than fifty names in the prompt is already tens of thousands of tokens per call,
# and the model starts choosing worse, not better.
_CANDIDATE_LIMIT = 50

# A bot note's name starts with a date, and when sorted by title, dates come before any
# letter. Without this check, the owner's substantive notes get pushed out of the
# shortlist within a couple of days of use.
# Bot notes are named by date, and in the model's shortlist dates must not push out
# substantive titles. The check is wider than the bot's naming: Obsidian daily notes
# ("2026-10-01") and anything that does not start with a letter sort before letters and
# have the same effect, so any such title goes to the tail.
# The enrichment failure mark lives in the enrichment column itself rather than being
# derived from its emptiness: emptiness cannot tell "tried and failed" from "never
# tried".
_ENRICH_FAILED_MARK = '{"failed": true}'


def _low_priority_title(title: str) -> bool:
    """A title that should not take a shortlist slot away from substantive ones."""
    head = title.lstrip()
    return not head[:1].isalpha()


# Concepts accumulate over time, and they go into the prompt in full. The cut needs to
# be the same as for candidates.
_CONCEPT_LIMIT = 50


class _DiskFullError(Exception):
    """There genuinely is no space, as opposed to a failure of the check itself.

    Deliberately not a subclass of ``OSError``: the difference between "the card ran
    out" and "the directory was briefly unavailable" decides here whether a message
    becomes irreversibly rejected or merely deferred.
    """


@dataclass(frozen=True)
class Result:
    note_rel: str | None
    state: State
    links: tuple[str, ...] = ()
    error: str | None = None
    halted: bool = False
    asr_failed: bool = False
    # Enrichment was attempted and failed: the note is created with a deterministic
    # title and links. A separate flag, because otherwise this cannot be told apart from
    # "the model found no links" — last_error is cleared by the transition to NOTED.
    enrich_failed: bool = False
    # Transcription failed but attempts are not exhausted: there is no note yet, and the
    # reply must say "deferred", not "failed".
    asr_deferred: bool = False
    # Not enough disk space: a separate flag, because the reply is special here and the
    # cause is external and will not change until the owner intervenes.
    disk_full: bool = False
    chat_id: int = 0
    message_id: int = 0
    attempts: int = 0
    # Git is unavailable for this message, so it is unavailable for the rest too: the
    # recovery pass breaks off at this point.
    git_failed: bool = False
    # It is time to tell the owner the message is stuck. Set exactly once per message,
    # so the notification cannot go around in circles.
    needs_alert: bool = False


def _asr_failed(msg: Message) -> bool:
    return bool(msg.audio_path) and not msg.transcript


def _needs_alert(msg: Message) -> bool:
    """Exactly on the K-th consecutive failure, and only on it.

    Strict equality, not ">=": the counter grows by one per pass, so the notification
    goes out once and does not turn into a stream of messages every minute.

    FAILED always notifies: it is a terminal state, not part of ``pending()``, so a
    message gets here exactly once and there is no looping.
    """
    if msg.state is State.FAILED:
        return True
    return msg.state is not State.COMMITTED and msg.attempts == FAILURE_ALERT_AFTER


class Pipeline:
    def __init__(
        self,
        cfg: Config,
        store: Store,
        index: VaultIndex,
        git: VaultGit,
        asr: Asr | None = None,
        enricher: Enricher | None = None,
    ) -> None:
        self._cfg = cfg
        self._store = store
        self._index = index
        self._git = git
        self._asr = asr
        self._enricher = enricher
        self._halted = False

    def submit_text(
        self,
        chat_id: int,
        message_id: int,
        text: str,
        *,
        forwarded_from: str | None = None,
    ) -> bool:
        """False — the message was already accepted earlier; no repeat note will be made."""
        return self._store.add_message(
            chat_id, message_id, transcript=text, forwarded_from=forwarded_from
        )

    def submit_voice(self, chat_id: int, message_id: int, ogg_path: Path) -> bool:
        """Saves the recording outside the vault and queues the message.

        The copy is made before anything else and via a temporary name: an interrupted
        copy must not remain as a file that a repeated intake would take for a whole one.
        The order is mandatory: the database row appears only after the recording is on
        disk, so the bot cannot acknowledge a voice message it does not have.

        The database stores the file name, not the path: the recordings directory is set
        by a setting and may move, and the binding to the message does not depend on it.
        """
        directory = self._cfg.audio_path
        directory.mkdir(parents=True, exist_ok=True)
        suffix = ogg_path.suffix.lower()
        if suffix not in _AUDIO_SUFFIXES:
            suffix = _NEUTRAL_SUFFIX
        target = directory / f"voice_{chat_id}_{message_id}{suffix}"
        if not target.exists():
            partial = target.with_name(target.name + ".part")
            shutil.copy2(ogg_path, partial)
            partial.replace(target)
        return self._store.add_message(chat_id, message_id, audio_path=target.name)

    def duration_matches(self, path: Path, declared_s: float) -> bool:
        """Whether the length of the downloaded file matches the one Telegram declared.

        A truncated download looks like a short, complete audio file, and the audio
        preparation layer does not see it: the source and the conversion result agree.
        The declared duration is the only independent source. The tolerance is a flat
        three seconds regardless of length; a discrepancy in either direction counts as
        a mismatch. AudioError (the file is unreadable) is not swallowed.
        """
        actual = probe_duration(path)
        return abs(actual - declared_s) <= _DURATION_TOLERANCE_S

    def resume_all(self) -> list[Result]:
        """Periodic pass. The halt is cleared: a human may have resolved the divergence.

        If it is still there, the very first message raises ``_halted`` again, and git
        will not be bothered for every subsequent one.

        Unavailable git is a property of the network, not of the message: the first git
        error ends the pass. Otherwise each of N pending messages pays its own 15–180 s
        (SSH timeout, fetch, merge-base, merge), and twenty notes block the event loop
        thread for half an hour — the bot looks dead. The next tick will retry.
        An exception unrelated to git does not stop the other messages: a poisoned
        message must not starve the queue.
        """
        self._halted = False
        results: list[Result] = []
        for m in self._store.pending():
            try:
                result = self.drive(m.chat_id, m.message_id)
            except GitError as exc:
                log.warning("git недоступен, прерываю проход восстановления: %s", exc)
                break
            except Exception:
                log.exception(
                    "не удалось обработать сообщение (%s, %s)", m.chat_id, m.message_id
                )
                continue
            results.append(result)
            if result.git_failed:
                log.warning(
                    "git недоступен, прерываю проход восстановления после (%s, %s): %s",
                    m.chat_id,
                    m.message_id,
                    result.error,
                )
                break
        return results

    def obsidian_uri(self, note_rel: str) -> str:
        """The link opens on the Mac, so the vault name comes from the settings.

        The clone directory on the Pi may be named differently from the owner's vault
        folder, and then the link would silently open nothing.
        """
        vault = quote(self._cfg.obsidian_vault_name, safe="")
        file_ = quote(note_rel, safe="")
        return f"obsidian://open?vault={vault}&file={file_}"

    def drive(self, chat_id: int, message_id: int) -> Result:
        msg = self._store.get(chat_id, message_id)
        if msg is None:
            return Result(note_rel=None, state=State.FAILED, error="сообщение неизвестно")
        if self._halted and msg.state not in (State.COMMITTED, State.FAILED):
            return Result(
                note_rel=msg.note_path,
                state=msg.state,
                error="пуши остановлены до разбора нарушения инварианта",
                halted=True,
                chat_id=msg.chat_id,
                message_id=msg.message_id,
                attempts=msg.attempts,
            )

        if msg.state is State.RECEIVED and msg.audio_path and msg.transcript is None:
            msg = self._transcribe(msg)
            if msg.transcript is None:
                # Transcription is deferred: the note is written only once the outcome
                # is known, otherwise it would go to the repository without a transcript
                # and never come back to life.
                return Result(
                    note_rel=None,
                    state=msg.state,
                    error=msg.last_error,
                    asr_deferred=True,
                    chat_id=msg.chat_id,
                    message_id=msg.message_id,
                    attempts=msg.attempts,
                    needs_alert=_needs_alert(msg),
                )

        links: tuple[str, ...] = ()
        concept_paths: tuple[str, ...] = ()
        # Initialised here with the rest: a message in COMMITTED or FAILED enters none of
        # the branches below, yet still ends up in the final Result.
        enrich_failed = False
        if msg.state in (State.RECEIVED, State.TRANSCRIBED, State.ENRICHED):
            if not msg.transcript and not msg.audio_path:
                return self._fail(msg, "нет транскрипта")
            try:
                # Inside the try: a vault read failure while assembling candidates is an
                # OSError, and it should defer the message, not crash the pass.
                msg = self._enrich(msg)
                # The flag is remembered right away: after _write the state is already
                # NOTED and last_error is cleared, and there would be no way to tell "the
                # model did not respond" from "the model found no links".
                enrich_failed = msg.enrichment == _ENRICH_FAILED_MARK
                msg, links, concept_paths = self._write(msg)
            except _DiskFullError as exc:
                return self._fail(msg, str(exc), disk_full=True)
            except OSError as exc:
                return self._retry_later(
                    msg, f"не удалось прочитать vault или записать заметку: {exc}"
                )
        elif msg.state is State.NOTED:
            links = self._links_in(msg.note_path)
            # The concept file may have been written on a previous pass that never got to
            # the commit: one failed fetch, and without this line the file stays outside
            # git forever, because the next mention will see target.exists().
            concept_paths = self._own_concept_paths(msg)
            # The flag is read from the column here too: otherwise, if both the model and
            # git fail, the owner learns of the failure from neither the first reply nor
            # the second.
            enrich_failed = msg.enrichment == _ENRICH_FAILED_MARK

        git_failed = False
        if msg.state is State.NOTED:
            msg, git_failed = self._commit_and_push(msg, concept_paths)

        return Result(
            note_rel=msg.note_path,
            state=msg.state,
            links=links,
            error=msg.last_error,
            halted=self._halted and msg.state is State.NOTED,
            asr_failed=_asr_failed(msg),
            enrich_failed=enrich_failed,
            chat_id=msg.chat_id,
            message_id=msg.message_id,
            attempts=msg.attempts,
            git_failed=git_failed,
            needs_alert=_needs_alert(msg),
        )

    def _enrich_inputs(self, transcript: str) -> tuple[list[str], list[str]]:
        """Candidates for the model and known concepts.

        There is no real selection by meaning here: verbatim matches first, then the
        remaining names. The order within the remainder is not alphabetical but "named
        by a human first": a bot note's name starts with a date, and the alphabet would
        push out of the shortlist exactly what phase 3 exists for.

        The list is cut at the limit, and with more than fifty notes the cut is
        arbitrary: the model simply will not see some of the candidates. Proper
        selection by meaning (embeddings) is a separate phase and is absent here. Do not
        treat this as solved.

        Aliases are offered on a par with titles: a bot note's title is a transliterated
        slug while the alias carries the human name, and without it the model cannot
        tell what the note is about. A response with an alias resolves correctly,
        because validate_links maps the alias to the note's title.
        """
        self._index.rebuild()
        candidates: list[str] = []

        def add(name: str) -> None:
            if name and name not in candidates and len(candidates) < _CANDIDATE_LIMIT:
                candidates.append(name)

        for name in self._index.find_mentions(transcript, limit=_CANDIDATE_LIMIT):
            add(name)

        entries = sorted(self._index.entries(), key=lambda e: e.title)
        human = [e for e in entries if not _low_priority_title(e.title)]
        bot = [e for e in entries if _low_priority_title(e.title)]
        for entry in (*human, *bot):
            add(entry.title)
            for alias in entry.aliases:
                add(alias)

        return candidates, self._store.concept_names(limit=_CONCEPT_LIMIT)

    def _enrich(self, msg: Message) -> Message:
        """One attempt. ENRICHED means "tried", not "succeeded".

        Exception is caught, not just EnrichError, and this is not laziness. Any
        exception that escapes from here leaves drive: the message stays without a note,
        attempts does not grow, the notification threshold is not reached, and
        resume_all swallows the exception and calls the paid model again every minute.
        That is, a narrow except turned a failure into an endless paid loop. The price
        of the broad one: a bug in our code looks like a provider refusal, which is why
        exc_info is logged.

        The saved JSON is reused, so the title and links of a note are the same across
        all attempts: otherwise a retry after a crash would produce a different file
        name and a second note instead of picking up the first.

        A residual risk that is not closed here: if both state writes fail — for
        example the database is locked or the disk is full — the exception escapes and
        the model will be called once more on the next pass. There is nothing to close
        this with here: if the database itself fails, the whole pipeline stops, not one
        message.
        """
        if self._enricher is None or msg.state is State.ENRICHED:
            return msg
        transcript = (msg.transcript or "").strip()
        if not transcript:
            # Nothing to enrich: an empty or whitespace transcript is a transcription
            # failure, and calling the model would cost money for an empty reply.
            return msg
        # Input assembly is OUTSIDE the try, and that matters in both directions. Its
        # OSError must defer the message (drive catches it), otherwise a blip in the disk
        # would cost the note its enrichment forever. And conversely: only what makes a
        # second paid call unacceptable stays inside the try, so an OSError from the
        # model call itself is no longer propagated — the request is already paid for.
        candidates, concepts = self._enrich_inputs(transcript)
        try:
            result = self._enricher.enrich(transcript, candidates, concepts)
            payload = json.dumps(
                {
                    "title": result.title,
                    "links": list(result.links),
                    "new_concepts": list(result.new_concepts),
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            # The level depends on whose failure it is. EnrichError is a provider
            # refusal, a fact of life. Everything else came from our code or from the
            # Enricher implementation — and will repeat on every message, and will not
            # reach Result, because _write clears last_error. WARNING is too little for
            # that: ERROR is visible in `journalctl -p err` and in a grep of the journal.
            level = logging.WARNING if isinstance(exc, EnrichError) else logging.ERROR
            log.log(
                level,
                "обогащение сообщения (%s, %s) не удалось, заметка будет без него: %s",
                msg.chat_id,
                msg.message_id,
                type(exc).__name__,
                exc_info=True,
            )
            # Only the type goes into last_error: an SDK error's text may contain a
            # fragment of the key, and the database has no redaction — in the log it is
            # cut out by _RedactingFormatter, but there is no such protection here.
            self._store.set_state(
                msg.chat_id,
                msg.message_id,
                State.ENRICHED,
                last_error=f"обогащение не удалось: {type(exc).__name__}",
                # A mark, not emptiness: last_error is cleared by the transition to
                # NOTED, and without the mark the flag was lost on the second pass. When
                # the network fails at once — the most likely case on the Pi, when both
                # OpenAI and git drop out — the owner learned of the failure from
                # neither the first reply nor the second.
                enrichment=_ENRICH_FAILED_MARK,
            )
            return self._reload(msg)
        try:
            self._store.set_state(
                msg.chat_id,
                msg.message_id,
                State.ENRICHED,
                enrichment=payload,
                last_error=None,
                # attempts is reset on a successful step, as on the others: otherwise
                # failures of input preparation would add up with write failures and
                # the notification threshold would fire too early.
                attempts=0,
            )
        except Exception as exc:
            # Marking "tried" is mandatory even so, otherwise the model will be called
            # again every minute. Without the payload this write cannot fail for the
            # same reason.
            log.warning(
                "ответ модели для сообщения (%s, %s) не сохранён: %s",
                msg.chat_id,
                msg.message_id,
                type(exc).__name__,
                exc_info=True,
            )
            self._store.set_state(
                msg.chat_id,
                msg.message_id,
                State.ENRICHED,
                last_error=f"ответ модели не сохранён: {type(exc).__name__}",
            )
        return self._reload(msg)

    def _transcribe(self, msg: Message) -> Message:
        """One transcription attempt; the outcome goes into the Store before the next step.

        A provider failure does not bury the transcript: the state stays RECEIVED,
        ``transcript`` stays NULL, and the recovery pass returns in a minute. Only after
        ``ASR_MAX_ATTEMPTS`` failures is an empty transcript written, i.e. a note with
        ``asr_failed: true``. Two refusals are pointless to retry and are terminal at
        once: an unconfigured engine will not fix itself before a restart, and an
        unreadable recording will give the same bytes and the same AudioError on the
        next attempt.

        Only AsrError and AudioError are caught. Anything else is a bug in the code, and
        hiding it would pass a bug off as a "transcription failure".
        """
        rel = msg.audio_path
        if rel is None:
            raise ValueError("у сообщения нет аудио")
        if self._asr is None:
            return self._asr_gave_up(msg, "движок распознавания не настроен")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                wav = Path(tmp) / "audio.wav"
                convert_to_wav16k(self._cfg.audio_path / rel, wav)
                transcript = self._asr.transcribe(wav, lang_hint=_NOTE_LANG)
        except AudioError as exc:
            return self._asr_gave_up(msg, f"запись не читается: {exc}")
        except AsrError as exc:
            attempts = msg.attempts + 1
            if attempts >= ASR_MAX_ATTEMPTS:
                return self._asr_gave_up(msg, str(exc), attempts=attempts)
            log.warning(
                "распознавание (%s, %s) отложено, попытка %d из %d: %s",
                msg.chat_id,
                msg.message_id,
                attempts,
                ASR_MAX_ATTEMPTS,
                exc,
            )
            self._store.set_state(
                msg.chat_id,
                msg.message_id,
                State.RECEIVED,
                last_error=str(exc),
                attempts=attempts,
            )
            return self._reload(msg)
        self._store.set_state(
            msg.chat_id,
            msg.message_id,
            State.TRANSCRIBED,
            transcript=transcript.text,
            asr_engine=transcript.engine,
            last_error=None,
            attempts=0,
        )
        return self._reload(msg)

    def _asr_gave_up(
        self, msg: Message, reason: str, *, attempts: int | None = None
    ) -> Message:
        """An empty transcript is a decision, not a missing result: the note goes out
        with ``asr_failed: true``, and transcription need not be retried."""
        log.warning(
            "распознавание (%s, %s) окончательно не удалось: %s",
            msg.chat_id,
            msg.message_id,
            reason,
        )
        self._store.set_state(
            msg.chat_id,
            msg.message_id,
            State.TRANSCRIBED,
            transcript="",
            last_error=reason,
            attempts=msg.attempts + 1 if attempts is None else attempts,
        )
        return self._reload(msg)

    def _fail(self, msg: Message, reason: str, *, disk_full: bool = False) -> Result:
        """Terminal state: FAILED is not part of ``pending()``.

        So it has to be loud — an error in the log, a separate notification to the
        owner. Otherwise the message lands in the one state it never leaves and that
        nobody hears about.
        """
        log.error(
            "сообщение (%s, %s) переведено в failed: %s", msg.chat_id, msg.message_id, reason
        )
        self._store.set_state(msg.chat_id, msg.message_id, State.FAILED, last_error=reason)
        return Result(
            note_rel=msg.note_path,
            state=State.FAILED,
            error=reason,
            disk_full=disk_full,
            chat_id=msg.chat_id,
            message_id=msg.message_id,
            attempts=msg.attempts,
            needs_alert=True,
        )

    def _retry_later(self, msg: Message, reason: str) -> Result:
        attempts = msg.attempts + 1
        log.warning(
            "сообщение (%s, %s) отложено, попытка %d: %s",
            msg.chat_id,
            msg.message_id,
            attempts,
            reason,
        )
        self._store.set_state(
            msg.chat_id,
            msg.message_id,
            msg.state,
            last_error=reason,
            attempts=attempts,
        )
        return Result(
            note_rel=msg.note_path,
            state=msg.state,
            error=reason,
            chat_id=msg.chat_id,
            message_id=msg.message_id,
            attempts=attempts,
            needs_alert=attempts == FAILURE_ALERT_AFTER,
        )

    def _check_space(self) -> None:
        """Raises ``_DiskFullError`` if there is nowhere to write.

        Without this check a full card surfaces as whatever fails first: somewhere an
        OSError on write, somewhere a git failure after the file has been created.

        A failure of the check itself goes out as ``OSError`` and becomes a retry, not a
        rejection: a vault directory unavailable for a moment is the same recoverable
        external condition as a network blip, and declaring "no disk space" because of
        it would be both wrong and irreversible.
        """
        free = shutil.disk_usage(self._cfg.vault_path).free
        if free < MIN_FREE_BYTES:
            raise _DiskFullError(
                f"свободно {free // 1024 // 1024} МБ при минимуме "
                f"{MIN_FREE_BYTES // 1024 // 1024} МБ: заметка не записана"
            )

    def _links_in(self, note_rel: str | None) -> tuple[str, ...]:
        if note_rel is None:
            return ()
        path = self._cfg.vault_path / note_rel
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return ()
        section = _LINKS_SECTION.search(text)
        return tuple(_LINK_LINE.findall(section.group(1))) if section else ()

    def _find_own_note(self, stem: str, msg: Message) -> Path | None:
        """This message's note, written before a failure but not recorded in the Store."""
        directory = self._cfg.vault_path / self._cfg.inbox_dir
        marks = (f"tg_chat_id: {msg.chat_id}\n", f"tg_message_id: {msg.message_id}\n")
        for candidate in sorted(directory.glob(f"{stem}*.md")):
            try:
                text = candidate.read_text(encoding="utf-8")
            except OSError:
                continue
            if all(mark in text for mark in marks):
                return candidate
        return None

    def _write(self, msg: Message) -> tuple[Message, tuple[str, ...], tuple[str, ...]]:
        transcript = msg.transcript or ""
        # The time comes from the intake row, not from the clock: a retry gets the same
        # file name. The row is already localised in the Store, there is no second
        # timezone conversion here: otherwise the file name would depend on the
        # process's zone at the time of reading.
        created = datetime.fromisoformat(msg.received_at)
        asr_failed = _asr_failed(msg)
        plain_title = title_from_transcript(transcript) if transcript else "Голосовая заметка"
        # The file name derives only from the deterministic title. A model title in the
        # name would make the name depend on a nondeterministic response, and a retry
        # after a crash would not find its own note.
        filename = note_filename(created, plain_title)

        existing = self._find_own_note(filename.removesuffix(".md"), msg)
        if existing is not None:
            rel = str(existing.relative_to(self._cfg.vault_path))
            digest = hashlib.sha256(existing.read_bytes()).hexdigest()
            links = self._links_in(rel)
            # Concepts are not recounted: the note was already written, and a repeated
            # bump_concept would create the file before the real second mention.
            # But their PATHS must be collected: if the previous pass managed to write
            # the concept file and crashed before the transition to NOTED, that file
            # stayed outside git forever — the next mention would see target.exists()
            # and skip it. Committing an already committed file is harmless:
            # commit_paths checks diff --cached and exits when there is nothing to
            # commit.
            concept_paths: tuple[str, ...] = self._own_concept_paths(msg)
        else:
            # The space check comes after the search for our own note, not before: in the
            # window between writing the file and the transition to NOTED the note is
            # already on disk, and a refusal over space would bury finished work along
            # with a reply "note not created", which in this case would be a lie.
            self._check_space()
            self._index.rebuild()
            enriched = validate_enrichment(
                msg.enrichment, self._index, self._cfg.max_links_per_note
            )
            title = enriched.title or plain_title
            mentions = self._index.find_mentions(transcript, limit=self._cfg.max_links_per_note)
            deterministic, _unknown = self._index.validate_links(mentions)
            # Concepts go into the links deliberately, even though the rule "links to
            # nonexistent notes are dropped" stands right beside it. There is no
            # contradiction: what is dropped is what the model INVENTED as existing,
            # while a concept is declared new and is written as an unresolved link on
            # purpose — Obsidian keeps such links and shows them as a hollow node, and
            # the file will appear on the second mention.
            merged: list[str] = []
            for name in (*enriched.links, *deterministic, *enriched.new_concepts):
                if name not in merged:
                    merged.append(name)
            links = tuple(merged[: self._cfg.max_links_per_note])
            # Both titles go into aliases: a bot note must be a reachable link target
            # both by the transcript's words and by the model's name.
            aliases = (title,) if title == plain_title else (title, plain_title)
            content = NoteContent(
                title=title,
                body=transcript,
                created=created,
                tg_chat_id=msg.chat_id,
                tg_message_id=msg.message_id,
                lang=_NOTE_LANG,
                # Titles go into aliases, otherwise a bot note cannot be a link target:
                # matching keys are built from the file name, and the bot names files
                # with a date and a Latin slug, which Russian speech will never match.
                # Without this the graph over bot notes stays empty.
                aliases=aliases,
                links=links,
                asr=msg.asr_engine,
                asr_failed=asr_failed,
                audio_file=msg.audio_path,
                forwarded_from=msg.forwarded_from,
            )
            path, digest = write_note(
                self._cfg.vault_path, self._cfg.inbox_dir, filename, render_note(content)
            )
            rel = str(path.relative_to(self._cfg.vault_path))
            concept_paths = self._materialize_concepts(
                msg,
                # Only what actually made it into the note: otherwise a concept gets a
                # mention and a file but no note links to it — a dangling graph node, and
                # the threshold fires on notes that do not mention the concept.
                tuple(name for name in enriched.new_concepts if name in links),
                rel,
            )

        # attempts is reset on every successful step: the counter means "consecutive
        # failures on the current step", otherwise the notification threshold would fire
        # on a sum across different steps.
        self._store.set_state(
            msg.chat_id,
            msg.message_id,
            State.NOTED,
            note_path=rel,
            note_hash=digest,
            last_error=None,
            attempts=0,
        )
        return self._reload(msg), links, concept_paths

    _CONCEPT_THRESHOLD = 2

    def _materialize_concepts(
        self, msg: Message, concepts: tuple[str, ...], note_rel: str
    ) -> tuple[str, ...]:
        """Creates concept notes that have reached the threshold. Returns their paths.

        The threshold is two, not one: a concept seen once is more likely an accident,
        and the vault should not overgrow with empty files. Below the threshold the link
        stays unresolved, which Obsidian tolerates calmly.

        No existing file is edited. The links in both notes resolve retroactively on
        their own — the link text already matches the new file's name.
        """
        created: list[str] = []
        for name in concepts:
            mentions = self._store.bump_concept(name, note_rel)
            if mentions < self._CONCEPT_THRESHOLD:
                continue
            target = self._cfg.vault_path / self._cfg.concepts_dir / f"{name}.md"
            if target.exists():
                continue
            try:
                path, _digest = write_note(
                    self._cfg.vault_path,
                    self._cfg.concepts_dir,
                    f"{name}.md",
                    f"# {name}\n",
                )
            except OSError as exc:
                # The main note is already on disk and will go out on its own; the link
                # stays unresolved until the next mention.
                log.warning(
                    "заметка-концепт %r для сообщения (%s, %s) не создана: %s",
                    name,
                    msg.chat_id,
                    msg.message_id,
                    exc,
                )
                continue
            rel = str(path.relative_to(self._cfg.vault_path))
            self._store.set_concept_note(name, rel)
            created.append(rel)
        return tuple(created)

    def _own_concept_paths(self, msg: Message) -> tuple[str, ...]:
        """Paths of the concept files that this model response may have created.

        The names are read from the saved JSON directly, WITHOUT validate_enrichment:
        that splits concepts into existing and new, and as soon as the index learns
        about the created Concepts/<Name>.md, the name moves to links and the list of
        new ones empties. The earlier version therefore worked only while the index
        happened to be stale, and a single failed fetch was enough for the file to stay
        outside git forever.

        Only existing files are returned. Committing an already committed file is
        harmless: commit_paths checks diff --cached and exits when there is nothing to
        commit.
        """
        if not msg.enrichment:
            return ()
        try:
            data = json.loads(msg.enrichment)
        except Exception:
            return ()
        if not isinstance(data, dict):
            return ()
        raw_names = data.get("new_concepts")
        if not isinstance(raw_names, list):
            return ()
        paths: list[str] = []
        for raw in raw_names:
            if not isinstance(raw, str):
                continue
            name = _concept_name_or_none(raw)
            if name is None:
                continue
            candidate = self._cfg.vault_path / self._cfg.concepts_dir / f"{name}.md"
            if not candidate.is_file():
                continue
            rel = str(candidate.relative_to(self._cfg.vault_path))
            if rel not in paths:
                paths.append(rel)
        return tuple(paths)

    def _commit_and_push(
        self, msg: Message, extra_paths: tuple[str, ...] = ()
    ) -> tuple[Message, bool]:
        """Returns the message and a "git failed" flag, on which the pass is interrupted."""
        rel = msg.note_path
        if rel is None or not (self._cfg.vault_path / rel).is_file():
            self._fail(msg, f"заметка не найдена на диске: {rel}")
            return self._reload(msg), False
        # The note and the concepts created for it go out in one commit: otherwise the
        # link would resolve on the Mac before its target appears there.
        paths = [rel, *(p for p in extra_paths if (self._cfg.vault_path / p).is_file())]

        # InvariantViolation and PushFailed are subclasses of GitError, so the order
        # matters: the halt comes first, the general retry second.
        try:
            self._git.fetch_and_fast_forward()
            # The recording is never committed: only the note goes into the commit.
            self._git.commit_paths(paths, f"Add note: {rel}")
            self._git.push()
        except InvariantViolation as exc:
            self._halted = True
            log.warning(
                "синхронизация остановлена на сообщении (%s, %s): %s",
                msg.chat_id,
                msg.message_id,
                exc,
            )
            self._store.set_state(
                msg.chat_id,
                msg.message_id,
                State.NOTED,
                last_error=str(exc),
                attempts=msg.attempts + 1,
            )
        except GitError as exc:
            log.warning(
                "git не отдал заметку сообщения (%s, %s), попытка %d: %s",
                msg.chat_id,
                msg.message_id,
                msg.attempts + 1,
                exc,
            )
            self._store.set_state(
                msg.chat_id,
                msg.message_id,
                State.NOTED,
                last_error=str(exc),
                attempts=msg.attempts + 1,
            )
        else:
            if msg.attempts:
                # "Arrived late" and "hanging for a week" must differ in the log.
                log.info(
                    "заметка сообщения (%s, %s) закоммичена после %d неудачных попыток",
                    msg.chat_id,
                    msg.message_id,
                    msg.attempts,
                )
            self._store.set_state(msg.chat_id, msg.message_id, State.COMMITTED, last_error=None)
            return self._reload(msg), False
        return self._reload(msg), True

    def _reload(self, msg: Message) -> Message:
        updated = self._store.get(msg.chat_id, msg.message_id)
        if updated is None:
            raise LookupError(f"сообщение ({msg.chat_id}, {msg.message_id}) пропало из Store")
        return updated


def _concept_name_or_none(raw: str) -> str | None:
    """A name usable both as wiki-link text and as a file name, otherwise None."""
    name = unicodedata.normalize("NFC", raw).strip()
    if not 2 <= len(name) <= 60:
        return None
    if any(_unsafe_char(ch) for ch in name) or _OBSIDIAN_COMMENT in name:
        return None
    # A leading dot is a hidden file or "..md"; a trailing one breaks the name on some
    # file systems and looks like a typo.
    if name.startswith(".") or name.endswith("."):
        return None
    return name


# The model does not make more suggestions than this, and quadratic checks over a list
# of tens of thousands of items take seconds on the Pi. The cut comes before the checks.
# The note's budget is five links, so a hundred suggestions is already a twentyfold
# margin. The figure was picked as obviously sufficient, not measured: the point of the
# cut is not precision but keeping tens of thousands of items away from the quadratic
# checks.
_MAX_SUGGESTIONS = 100


def validate_enrichment(raw: str | None, index: VaultIndex, budget: int) -> Enrichment:
    """Validates the model's response against the real index.

    Any unusable response yields an empty result rather than an error: a note is always
    created, and the absence of enrichment breaks nothing. This is how the function
    differs from enrich.py, where a shape mismatch is a failure: there a broken model
    has to be told apart from an empty result, here there is nothing left to tell apart.
    """
    if not raw:
        return Enrichment(None, (), ())
    try:
        data = json.loads(raw)
    except Exception:
        return Enrichment(None, (), ())
    if not isinstance(data, dict):
        return Enrichment(None, (), ())

    seen: set[str] = set()
    links: list[str] = []

    def add_link(name: str) -> None:
        key = index.key_for(name)
        if key and key not in seen:
            seen.add(key)
            links.append(name)

    known, _unknown = index.validate_links(_texts(data.get("links")))
    for name in known:
        add_link(name)

    # A name that matches an existing note or its alias is a link, not a new concept:
    # otherwise the bot would create a second file about the same thing.
    existing, fresh = index.validate_links(_texts(data.get("new_concepts")))
    for name in existing:
        add_link(name)

    concepts: list[str] = []
    for raw_name in fresh:
        concept = _concept_name_or_none(raw_name)
        if concept is None:
            continue
        key = index.key_for(concept)
        # An empty key means the name has no tokens the index knows how to match: Latin,
        # Cyrillic, digits. Such a name will never match anything, so it does not become
        # a concept. A consequence: names made entirely of CJK characters or Greek are
        # dropped — that is a tokenizer limit, not a decision about languages, and the
        # test below documents it.
        if key and key not in seen:
            seen.add(key)
            concepts.append(concept)

    # The budget is shared between links and concepts: without it, after two hundred
    # notes everything is linked to everything and the graph turns to mush. Existing
    # notes go first — a link to something that already exists is worth more than a
    # promise of a new file.
    room = max(budget, 0)
    links = links[:room]
    concepts = concepts[: max(room - len(links), 0)]

    return Enrichment(
        title=_title_or_none(data.get("title")),
        links=tuple(links),
        new_concepts=tuple(concepts),
    )


def _texts(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)][:_MAX_SUGGESTIONS]


def _title_or_none(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    # Wiki-link brackets are stripped: the title goes into the note's H1, and [[Docker]]
    # there would become a real link to another note the owner did not ask for.
    cleaned = unicodedata.normalize("NFC", value).replace("[[", "").replace("]]", "")
    collapsed = " ".join(cleaned.split())
    # Invisible and control characters are rejected outright: NUL makes the note binary
    # to git, i.e. there will be no diffs for it either on the Pi or on the Mac, and a
    # zero-width space gives a title and alias that cannot be seen by eye. str.split()
    # does not strip them — to it they are not whitespace.
    if any(_unprintable_char(ch) for ch in collapsed):
        return None
    if not _TITLE_MIN <= len(collapsed) <= _TITLE_MAX:
        return None
    return collapsed
