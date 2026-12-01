# Telegram → Obsidian: Design

Date: 2026-11-30
Status: approved, ready for an implementation plan to be written

## 1. Goal

A voice or text message sent to a Telegram bot becomes a note in an Obsidian vault:
with a meaningful title, tags, correct `[[wiki-links]]` to existing notes and, as a
result, edges in Obsidian's built-in graph.

### Success criteria

1. **No message is lost or duplicated.** This is the primary criterion, stated
   explicitly by the owner: the previous implementation was abandoned precisely
   because of unreliability, not because of recognition quality or structure.
2. The note appears in the vault on the Mac with no manual action.
3. The Obsidian graph fills up with connections instead of staying a flat list in
   `Inbox/`.
4. Russian is the primary language; English appears as scattered terms and sometimes
   as whole messages.
5. Editing the title, folder and links is done from Telegram, without opening
   Obsidian.

### Supported message types

Phases 1–4 handle only `text`, `voice` and `audio`. Forwarded messages are handled as
text, with the source recorded in the frontmatter (`forwarded_from`).

Photos, videos, documents, stickers, polls and video messages (`video_note`) are
**not handled** in phases 1–4: the bot replies that the type is not supported and does
not create a note. This is a deliberate narrowing of scope, so that we do not
produce half-empty notes before the main path is reliable.

### Out of scope

Multi-user support, a web interface, Docker, working with the vault on a phone,
two-way sync of edits from Obsidian back to Telegram, OCR of images.

## 2. What existed before and why it died

The existing vault (a private git repository of notes, referred to below as
`<vault-repo>`) holds 8 notes created by the previous version of the bot, the latest
dated 31.01.2026. Diagnosis:

**The cause of death was the git topology, not the bot's code.** The `obsidian-git`
settings on the Mac:

```
autoSaveInterval: 5      autocommit every 5 minutes
autoPushInterval: 0      no autopush
autoPullInterval: 0      no autopull
autoPullOnBoot: true     pull only when Obsidian starts
```

The Mac committed locally every 5 minutes and never pulled. The bot independently
pushed `Add note: ...` to the same remote. Two divergent histories on one branch → the
push from the Mac fails, or the bot's notes never arrive. Any bot in this setup would
die the same way.

**Format defects visible in the artifacts:**

- `Untitled.md.md`, `rattatatatatata.md.md` — the extension was appended twice;
- metadata was written as plain text at the end of the note rather than in YAML
  frontmatter: `Saved At: ... / From User: @<username> (ID: ...) / Tags: #Docker #Deployment`;
- tags were flat text and there were no `[[links]]` at all — the graph was empty;
- the LLM over-interpreted garbage: a voice message of "ratatatata" (a burst of nonsense
  syllables) became a note titled "Repetitive Sound Expression", and "privet"
  ("hello") became "Russian Greeting".

All four defects are addressed in sections 6, 7 and 11.

## 3. Decisions and their rationale

### 3.1. Speech recognition: OpenAI `gpt-transcribe`

Owner's decision: do not use products or models of Russian origin. This exclusion
covers GigaAM (Sber), Vosk/Alpha Cephei, T-one (T-Technologies) and Yandex SpeechKit.

Measurements were taken on the target hardware (Raspberry Pi 5, 8 GB, 4×Cortex-A76
@2.4 GHz, Debian 13, `onnxruntime 1.32.0` cp313/aarch64) on 28 samples: 10 short
commands from Golos Crowd, 8 fragments of spontaneous technical speech from
podlodka_speech, and 10 English LibriSpeech samples. The full figures are in
appendix A.

The best local option among the permitted ones is Parakeet TDT 0.6B v3 (Nvidia):
WER 0.099 on spontaneous Russian speech, 0.014 on English, 1504 MB RAM, RTFx 7.6.
According to the independent TypeWhisper benchmark (300 Russian clips, October 2026),
`gpt-4o-transcribe` scores 4.8% on clean Russian speech against 10.1% for Parakeet,
and also has the best result in noise (4.1%) and the best punctuation (89%).

Conclusion: cloud OpenAI is roughly twice as accurate as the best available local
option. `gpt-transcribe` was chosen — it is also the one the vendor recommends for
files; `whisper-1` and `gpt-4o-transcribe` are, according to third-party data, being
shut down on 26.02.2027, so nothing can be built on them.

**The accepted price of this decision:** an external dependency enters the main path,
which weakens criterion 1. This is compensated by section 9: audio is always saved,
the note is always created, and the transcript catches up through retries. The local
fallback is deferred to phase 5 (section 12); the interface for it is in place from
the start.

### 3.2. Interpretation: OpenAI LLM

A local LLM was rejected: on the Pi 5 a 4B-class model at Q4 is ~2.5 GB and 3–5
tokens/s, with ~4.4 GB of free memory that is already shared with unrelated
long-running processes and a browser in the graphical session. With the move to cloud
ASR, local models are not needed at all, and the memory pressure disappears.

The LLM is responsible for the title, tags, aliases and suggestions for semantic
links. The constraints on it are in section 7.

### 3.3. Implementation language: Python

Rust was rejected despite the owner's preference: all the complexity of the task is in
Russian morphology, markdown, the state machine and the prompts, not in performance.
No heavy computation is left in the bot process at all.

### 3.4. Delivery to the vault: git, origin on GitHub

The vault is needed only on the Mac (owner's decision). The existing origin stays —
`<vault-repo>` (owner's decision). The option of moving origin onto the Pi itself was
considered and rejected.

The resulting external dependencies: Telegram API, OpenAI API, GitHub.

Verified on 2026-11-30: the repository is **private** (the GitHub API returns 404
without authorization), so the notes are not publicly visible. The Mac and GitHub are
on the same commit (`5031236`) — the January breakage left no divergence behind, so the
starting state is clean.

## 4. Architecture

Seven modules, each with a single responsibility.

| Module | Responsibility | Dependencies |
|---|---|---|
| `tgbot/` | receiving messages, replies, inline buttons | aiogram 3, `store` |
| `store/` | SQLite queue, state machine, idempotency | stdlib `sqlite3` |
| `asr/` | `transcribe(audio_path, lang) -> Transcript` | OpenAI SDK, ffmpeg |
| `enrich/` | `enrich(text, candidates) -> Enrichment` | OpenAI SDK |
| `index/` | index of vault titles/aliases/tags, candidate retrieval, link validation | snowballstemmer |
| `notes/` | markdown writing: names, frontmatter, atomicity | stdlib |
| `vaultgit/` | the only writer to git, commit and push under a lock | stdlib `subprocess` |

`tgbot` performs no ASR, no file writing and no git — it only receives, enqueues and
replies. This makes it possible to test the pipeline without Telegram.

## 5. Data flow and state machine

```
Telegram update
  → store: INSERT (chat_id, message_id) UNIQUE        [received]
  → audio? download .ogg → AUDIO_DIR (outside the vault) → ffmpeg → 16k mono FLAC
  → asr: gpt-transcribe                                [transcribed]
  → index: candidate retrieval
  → enrich: LLM → title, tags, aliases, links          [enriched]
  → index: validate links against the real index
  → notes: atomic write of Inbox/*.md                  [noted]
  → vaultgit: add + commit + push                      [committed]
  → tgbot: reply with an obsidian:// link and buttons
```

### The `messages` table

```sql
CREATE TABLE messages (
  chat_id      INTEGER NOT NULL,
  message_id   INTEGER NOT NULL,
  state        TEXT    NOT NULL,   -- received|transcribed|enriched|noted|committed|failed
  received_at  TEXT    NOT NULL,
  audio_path   TEXT,
  transcript   TEXT,
  enrichment   TEXT,               -- JSON of the LLM response, as received
  note_path    TEXT,
  note_hash    TEXT,               -- sha256 of the file at the time the bot wrote it
  attempts     INTEGER NOT NULL DEFAULT 0,
  last_error   TEXT,
  PRIMARY KEY (chat_id, message_id)
);
```

### The `concepts` table

A counter of concept mentions, which drives the creation threshold from 7.3.

```sql
CREATE TABLE concepts (
  name        TEXT PRIMARY KEY,   -- normalized concept name
  mentions    INTEGER NOT NULL DEFAULT 0,
  first_note  TEXT,               -- path of the note with the first mention
  note_path   TEXT,               -- path of Concepts/<name>.md, once created
  created_at  TEXT
);
```

### The `tag_counts` table

A counter of notes per tag, which drives the MOC threshold from 7.3.

```sql
CREATE TABLE tag_counts (
  tag       TEXT PRIMARY KEY,
  notes     INTEGER NOT NULL DEFAULT 0,
  moc_path  TEXT                  -- path of Maps/<Topic>.md, once created
);
```

SQLite runs in WAL mode. Key properties:

- **Idempotency.** `PRIMARY KEY (chat_id, message_id)`: a repeated update from Telegram
  (which happens on retries) does not create a second note.
- **Crash resume.** Each state transition is a separate transaction commit. If the
  process is killed at any step, on startup the bot finds all records not in
  `committed` and continues from the last state reached.
- **Stability despite an unstable LLM.** `enrichment` is saved before the file is
  written. A retry after a failure uses the saved response and produces the same note,
  not a second one with a different title.

### The invariant that reliability rests on

**The bot only creates new files. The bot never edits existing ones.**

This is possible because the Obsidian graph is undirected: in the
[documentation](https://github.com/obsidianmd/obsidian-help/blob/master/en/Plugins/Graph%20view.md)
nodes are circles and edges are lines between two nodes, with no direction. A
one-way link from a new note to an old one is enough for the edge to appear and be
visible from both sides. There is no need to append backlinks to old notes for the
graph.

Consequence: the set of files the bot writes and the set of files the owner edits do
not intersect. There is simply nothing a merge conflict could be built from.

The only exception, where the bot touches a file it has already written, is the
automatic transcript upgrade (phase 5): it is allowed only if the file's `sha256`
matches `note_hash`, meaning the owner has not touched it. Otherwise the bot offers a
button and changes nothing.

## 6. Note format

File name: `Inbox/2026-11-30 1842 slug.md`

- the date and time give natural sorting and rule out collisions;
- `slug` is a transliteration of the title, up to 60 characters, with no characters
  forbidden in paths;
- the `.md` extension is added **exactly once**, via an explicit suffix check (a
  direct cure for `Untitled.md.md`);
- writing is atomic: a temporary file in the same directory + `os.replace`;
- if the path is taken, the suffix `-2`, `-3` is added; an existing file is **never**
  overwritten.

```markdown
---
created: 2026-11-30T18:42:11+04:00
source: telegram
tg_chat_id: <chat-id>
tg_message_id: 12345
lang: ru
asr: gpt-transcribe
aliases: [деплой на сервере]
tags: [docker, deployment]
---
# Разворот на сервере

Для развертывания на сервере достаточно поднять докер. Нужно зайти в свою
директорию, склонировать репозиторий с сабмодулями...

## Связанное
- [[Docker]]
- [[Имя проекта]]
```

Content rules:

- **The transcript in the body is verbatim and always present.** The LLM does not
  overwrite or shorten it. The title, tags and links are a separate layer on top.
- All machine metadata goes in the YAML frontmatter, not as text at the end.
- If ASR fails, the frontmatter gets `asr_failed: true` and the name of the recording
  file, and the body gets a line saying that the recording remained on the Pi. **Audio
  is never committed to the notes repository** (owner's decision, 2026-12-01): the
  files live in a separate directory outside the vault, set via `AUDIO_DIR`, so neither
  the bot nor the obsidian-git autocommit can pull them into the history. The `![[...]]`
  embed is deliberately not used: the file is not on the Mac, and Obsidian would show
  an unresolved link. The recording is not lost, but it is available only on the Pi.

## 7. The linker and the graph

Two layers: a deterministic one and an LLM one. The deterministic layer does not go
away — it selects candidates and validates the result.

### 7.1. The index

`index/` builds, at startup, and refreshes by mtime: the titles of all notes, their
`aliases` from the frontmatter, and the existing tags.

For indexing purposes, a note's title is its file name — that is how Obsidian itself
works, and the target of a wiki-link is also a file name. For notes named by a human
this is enough, but the bot's notes are named with a date and a Latin slug, which
Russian speech will never match. So the bot writes the human title into the `aliases`
of its own note: without this, its own notes cannot be the target of a link, and the
graph stays empty for them no matter how many messages arrive. This is the
deterministic part; connections by meaning, rather than by phrase match, belong to LLM
enrichment (section 8).

Mentions are found using stemmed n-grams: both the titles and the message text go
through the same normalization (`ё`→`е`, lowercase, Snowball stemmer), after which a
match is looked up by whole tokens. This is how Russian cases are caught
(«разверни на докере» → `Docker`). Longer matches take priority and positions
already used are not reused, so `Selective Tunneling in VPN` beats `VPN`.

`snowballstemmer` was chosen (pure Python, no dependencies or build step) over the
`pymorphy3` + `pyahocorasick` combination: it installs without problems on Python 3.13,
and stemming is enough for matching titles because it is applied to both sides.
Verified on the target Pi: «докере» and «докером» both stem to «докер». An Aho-Corasick
automaton brings no gain for a vault of up to a few thousand notes — lookup goes
through a `dict`. A move to full lemmatization is possible later behind the same
interface.

### 7.2. Retrieval → LLM → validation

> Sections 7.2–7.4 were written before deployment and are superseded by the phase 3
> spec: `2026-12-01-llm-enrichment-design.md`. It also records what was taken from
> them, what was deferred and why. What follows is the original design, kept for the
> history of decisions.


Right now the vault has 8 notes, and the whole index fits into the prompt in full. At
~2000 notes, titles with aliases come to tens of thousands of tokens per call —
expensive and noisy. So the order is:

1. deterministic matching produces a shortlist of candidates (limit 50);
2. the LLM receives the transcript, the shortlist and the current tag vocabulary, and
   returns strict JSON: `title`, `tags`, `aliases`, `links`, `new_concepts`;
3. **validation:** the two fields are handled differently, and the difference is
   essential.
   - `links` — links to **existing** notes. Each one is checked against the index;
     anything not in the vault is discarded. This stops model hallucinations.
   - `new_concepts` — concepts that are not in the vault yet. They are **allowed** and
     written as unresolved links, under the threshold rule from 7.3. Validation here is
     different: only the correctness of the name is checked (permitted characters,
     length, no match with an existing note — such a match is moved to `links`).

### 7.3. Rules that keep the graph readable

The model only proposes; the shape of the graph is set by rules, not by the model.

- **Link budget: 3–5 per note**, with priority given to the specific over the general.
  Without this, after 200 notes everything is linked to `[[Work]]` and `[[Code]]`, and
  the graph turns into mush.
- **Concept creation threshold: 2.** A `[[PostgreSQL]]` link is written immediately,
  even if there is no note — Obsidian holds unresolved links without complaint. The
  concept note `Concepts/PostgreSQL.md` is created only when the concept is met a
  second time (a counter in SQLite). At that moment the links in **both** notes resolve
  retroactively, and not a single existing file is touched in the process. The graph
  thickens by itself, and the vault does not fill up with empty files from one-off
  mentions.
- **MOC by threshold.** When N notes accumulate under a tag (N=7 by default),
  `Maps/<Topic>.md` is created with a list of links. Again only a new file. Hubs make
  clusters distinguishable by eye.
- **Aliases compound.** The LLM writes `aliases: [Докер, docker]`; after that the
  deterministic matching catches the variants on its own, without model calls. The more
  notes there are, the better the vault links itself.
- **Garbage is not enriched.** Messages shorter than 4 words, or with low entropy
  ("ratatatata"), do not go to the LLM at all: they are saved as is, with a truncated
  transcript as the title. A direct cure for "Repetitive Sound Expression".

### 7.4. Titles

The title comes from the LLM but can be edited with one tap from Telegram. The fallback
without the LLM is the first phrase of the transcript, up to 60 characters.

## 8. Synchronization

The shared origin is the private notes repository `<vault-repo>`, branch `main`.

On the Pi:

- `~/vault` is the working clone, the only writer to `Inbox/`, `Concepts/` and `Maps/`;
  audio never gets into the vault at all;
- access to GitHub is already set up: `~/.ssh/config` contains a `Host github.com`
  section with a dedicated `IdentityFile` and `IdentitiesOnly yes`; the check
  `ssh -T git@github.com` confirms write access.
  No new credentials need to be created;
- a git identity is already set on the Pi, but the bot's commits must come from a
  separate author — `tg-obsidian-bot <bot@localhost>`, set locally in the clone
  (`git -C ~/vault config user.name/user.email`), so that the history shows what the
  bot did and what a human did.

On the Mac, in the existing vault:

- `origin` does not change;
- **`autoPullInterval: 0` → `1`** — without this change the setup will fail the same
  way it did in January. This is the only mandatory settings change on the Mac;
- `pullBeforePush: true` and `syncMethod: merge` stay as they are;
- `autoSaveInterval: 5` can stay: the bot and the owner write to non-overlapping sets
  of files (section 5), so the Mac's autocommit no longer creates conflicts.

### Why this topology works now

The same setup died in January, and it matters to understand exactly what has changed.
It was broken not by the shared point on GitHub as such, but by two factors together:
the absence of autopull on the Mac and the fact that the bot and the owner could touch
the same files. Autopull is enabled here, and the overlap in files is eliminated by the
invariant from section 5. Neither fix is sufficient alone; together they close the
problem.

### The bot's order of operations on push

All steps happen under a single process lock; the bot never pushes concurrently with
itself:

1. `git fetch origin main`;
2. `git merge --ff-only origin/main` — this must always succeed, since the bot does not
   change existing files. If it does not, that is a signal that the invariant has been
   violated: the bot does not resolve the conflict itself, moves the message to
   `failed`, writes to the owner and stops pushing until someone intervenes;
3. `git add <specific file>` — never `git add -A`;
4. `git commit`;
5. `git push origin main`, and on failure, retries with backoff (section 9).

## 9. Failure handling

| Failure | Behavior |
|---|---|
| OpenAI ASR is unavailable or returned an error | the recording is saved outside the vault, the state stays `received`, retries with backoff, the bot replies "audio saved, transcription deferred"; only after N failures is a note created with `asr_failed: true` and the reply "failed" |
| OpenAI LLM is unavailable | the note is created with a deterministic title and deterministic links; enrichment does not catch up and is not repeated — adding links to a finished note would mean editing it, which the invariant of section 6 forbids. The absence of enrichment breaks nothing |
| `git push` failed | the commit stays local, retries with backoff; the bot replies "saved, sync deferred" rather than drawing a checkmark |
| Telegram is unavailable | aiogram retries; the state in SQLite prevents a message from being processed twice |
| Audio over the limit | the Telegram Bot API does not let the bot download a file larger than 20 MB, and the upload limit to OpenAI is 25 MB (both confirmed against vendor documentation on 01.12.2026). A recording longer than 30 minutes is rejected immediately, leaving a margin under both limits; anything shorter is cut into overlapping fragments and sent one at a time. Silent truncation is forbidden |
| Process killed | systemd `Restart=always`; on startup all records not in `committed` are replayed |
| Disk full | free space is checked before writing; if there is not enough, the state becomes `failed` with a clear error in the reply |

The systemd unit: `Restart=always`, `RestartSec=5`, logs to journald.

## 10. Privacy

What leaves the machine: the audio of voice messages (unavoidable with cloud ASR), the
full transcript to the LLM layer, and the notes themselves to the private GitHub
repository. The full transcript is sent deliberately — semantic links need all of the
context.

The bot token and the OpenAI key are in `.env`, outside git, with `0600` permissions.
The bot serves only a whitelist of `tg_chat_id` values; all other messages are ignored.

**Filtering secrets in the bot's replies is best-effort, not a guarantee.** Secrets
known to the owner (the bot token and the OpenAI key) are stripped from the error text
**before** it is truncated to 300 characters, so a break at the truncation boundary
does not let them through. Credentials of the form `://user:pass@` are stripped as
well.

Still getting through the filter: a URL-encoded secret; a password containing `@` or
`/` (the pattern stops at the first of them); secrets in a query string or in headers;
and any secret that is not on the known list. Chasing full coverage with regular
expressions is an endless race, so the limitation is accepted deliberately: replies go
only to whitelisted chats, which means that at most the owner sees up to 300 characters
of git output. In the logs the text passes through a separate redactor, while the
`last_error` field in the database keeps it unredacted.

**A known departure from good practice, left in place deliberately.** The Pi
reaches GitHub with the owner's personal key rather than a key issued only for this
repository, so the bot process technically has access to all of the account's
repositories, not just the notes repository. The right thing is to create a deploy key
with write access tied to the notes repository. This does not block implementation and
can be done at any time by replacing the `IdentityFile` in `~/.ssh/config`, but it is
worth recording.

## 11. Tests

- **Golden files for `notes/`:** file names, no double `.md`, correct frontmatter, name
  collisions, forbidden characters in the slug.
- **`index/` on Russian morphology:** cases, transliteration, aliases, letter case, no
  false positives on substrings.
- **Idempotency:** the same update twice → exactly one note.
- **Crash resume:** the process is killed between every pair of states → after restart
  exactly one note, and the audio is not lost.
- **Link validation:** feed `enrich` a response with nonexistent links → all are
  discarded, and the note is correct.
- **Budget and threshold:** 10 notes with the same concept → `Concepts/` is created
  once, on the second mention.
- **Failures:** mocked 429/500/timeout from OpenAI → the note is still created.

## 12. Phases

1. **Text → note.** `store`, `index`, `notes`, `vaultgit`, `tgbot`, systemd.
   No ASR and no LLM: the title comes from the first phrase, links are deterministic.
   Verifiable end-to-end, and closes criterion 1.
2. **Voice.** `asr/` on `gpt-transcribe`, download and conversion, splitting of long
   recordings.
3. **LLM enrichment.** `enrich/`, validation, budget, concept threshold, MOC.
4. **Buttons.** Rename, move to `Ideas`/`Tasks`/`Journal`, accept a suggested link,
   delete, regenerate.
5. **Local fallback.** Parakeet TDT 0.6B v3 behind the same `asr/` interface,
   automatic transcript upgrade by `note_hash`.

## 13. Risks and unverified items

- **The price and availability of `gpt-transcribe` are confirmed** against vendor pages
  on 01.12.2026: $0.0045 per minute of audio, the model is recommended for files and is
  not on the list of models being shut down; `whisper-1` and `gpt-4o-transcribe` are
  shut down on 26.02.2027. What remains unverified is the cost of LLM enrichment
  (~$0.25/1M input and ~$2/1M output tokens according to third-party trackers): the
  estimate of $1–4 a month at ~20 notes a day rests on those figures. A consolidated
  table of external limits and the constants that depend on them is in
  `docs/deploy.md`.
- **WER was measured on public datasets, not on the owner's voice or microphone.**
  The spontaneous speech of podlodka is close to the target case, but it is not the
  target case. The regression bench on the Pi (`~/asr-bench`, 28 samples with
  references) has been kept and is reused.
- **The quality of `gpt-transcribe` on Russian is taken from an independent benchmark**
  (TypeWhisper PR #5), not from our own measurement: there was no OpenAI key at design
  time. The first real voice messages should be run through and the result recorded.
- The authors of the TypeWhisper benchmark note that an overlap between GigaAM's
  training data and the test sets cannot be ruled out; for the chosen solution this no
  longer matters.
- The stemmer's behavior on technical slang and transliteration has not been verified;
  it is covered by the tests from section 11 as real examples appear. Stemming is
  coarser than lemmatization and may fail to collapse strongly irregular forms — if
  that shows up, it is cured by adding `aliases` to the note.
- **The Python version differs between the development machine and production:** 3.15.2
  on the Mac, 3.13.5 on the Pi. The target is 3.13. Running the tests on the Pi is
  mandatory in every task that touches code, otherwise an incompatibility will surface
  only in production.
- **GitHub is the third external dependency**, in addition to Telegram and OpenAI, and
  it is at exactly this point that the setup died in January. The risk is accepted and
  mitigated by autopull on the Mac, by the invariant "the bot does not edit existing
  files", and by `--ff-only` with a stop on pushes when the invariant is violated
  (section 8). A GitHub outage does not lose notes: they stay committed in the clone on
  the Pi and go out on the next successful push.
- **The pipeline runs synchronously on the event-loop thread, and this limits
  availability.** The decision is deliberate (section 4): the SQLite connection is bound
  to its thread and the pipeline has no lock, so moving the work to another thread would
  require either giving up the thread check (which silently enables real concurrency
  over the state) or a separate worker with its own connection. As long as there is one
  bot and one user, the cost is that the bot does not respond while a long push or
  recognition is in progress. This is mitigated by timeouts on every call and an overall
  deadline for recognition, but not eliminated: the real cure is a single worker thread
  with its own database connection, and that is phase 3 work, not a patch.
- **The SQLite schema is created with `CREATE TABLE IF NOT EXISTS` and cannot migrate.**
  For now this is safe: the database is created from scratch on first run and is not
  deployed anywhere. But any later schema change on a running bot will require an
  explicit migration — a column added to an already existing database file will not
  appear by itself. Recorded so that this is not discovered in production.
- The privacy of the repository was verified once, on 2026-11-30. If it ever becomes
  public, all the notes will leak out in full at once. Worth keeping in mind during any
  manipulation of the repository settings.

## Appendix A. ASR measurements on the Raspberry Pi 5

All models are int8 ONNX via `onnx-asr 0.12.0`. 28 samples, summarized by group.
RTFx is the ratio of audio duration to compute time; higher is faster.

| model | vendor | RAM peak | RTFx spont. | RU spont. WER | RU Golos WER | EN WER |
|---|---|---|---|---|---|---|
| gigaam-v3-e2e-ctc | Sber (excluded) | 659 MB | 11.1 | 0.035 | 0.160\* | 0.669 |
| gigaam-v3-ctc | Sber (excluded) | ~510 MB | 10.4 | 0.070 | 0.017 | 1.000 |
| gigaam-multilingual-ctc | Sber (excluded) | 783 MB | 5.4 | 0.054 | 0.067 | 0.073 |
| **parakeet-tdt-0.6b-v3** | Nvidia | 1504 MB | 7.6 | **0.099** | 0.000 | **0.014** |
| canary-1b-v2 (lang=ru) | Nvidia | 2085 MB | 1.7 | 0.109 | 0.167 | 0.024 |
| fastconformer-ru-ctc | Nvidia | — | 26.4 | 0.166 | 0.033 | RU only |
| fastconformer-ru-rnnt | Nvidia | — | 17.4 | 0.155 | 0.083 | RU only |
| whisper-base | OpenAI | — | 3.0 | 0.294 | 0.493 | 0.091 |

\* The Golos WER for the E2E models is artificially inflated: the reference is
«шестьдесят тысяч тенге» spelled out in words, while the model writes «60 тысяч
тенге». Number normalization is not implemented for Russian.

Noted along the way: `canary-1b-v2` without the `language` parameter **translates**
Russian speech into English instead of transcribing it (WER > 1.0). If the model ever
comes back under consideration, the language must be specified.

Samples: `bond005/sberdevices_golos_10h_crowd` (10), `bond005/podlodka_speech` (8),
`hf-internal-testing/librispeech_asr_dummy` (10). WER normalization: lowercasing,
`ё`→`е`, stripping punctuation, word-level Levenshtein.

## Appendix B. Target hardware

Raspberry Pi 5 Model B Rev 1.1, 8 GB RAM, 4×Cortex-A76 @2.4 GHz, Debian GNU/Linux 13
(trixie), aarch64, kernel 6.18.34. SD card 58 GB (36 free), a 466 GB USB HDD on a
separate mount point. Temperature 48 °C, no throttling, uptime 40 days.

Present: `python3.13`, `ffmpeg 7.1.4`, `git 2.47.3`, `gcc 14.2`, `cmake 3.31`.
Absent: docker, rust, ollama, uv. No AI accelerator.
`pip` requires a venv (`EXTERNALLY-MANAGED`). The `ondemand` governor — for latency,
`performance` makes sense.

Memory under load: of 7.9 GB, ~3.5 is used and ~4.4 is available, with 1.3 of 2 GB of
zram swap in use. The consumers are unrelated long-running processes (~3 GB) and a
browser in the graphical session. For a bot on cloud ASR this is not a constraint: the
expected consumption is on the order of 100 MB.
