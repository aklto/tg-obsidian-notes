# tg-obsidian

[![CI](https://github.com/aklto/tg-obsidian-notes/actions/workflows/ci.yml/badge.svg)](https://github.com/aklto/tg-obsidian-notes/actions/workflows/ci.yml)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%E2%80%933.15-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A Telegram bot that turns voice messages and text into Obsidian notes, with titles
and links written by a language model. It runs on a Raspberry Pi, writes into a git
clone of your vault, and pushes every note as its own commit.

The design goal is not features. It is that a thought you spoke into Telegram is
either in your vault or reported as missing — never silently lost, never duplicated,
never half-written.

## What happens to a message

```
Telegram message
   ↓  voice: download, slice into chunks, transcribe        [transcribed]
   ↓  ask the model for a title, links and concepts         [enriched]
   ↓  render Markdown, write atomically into the vault      [noted]
   ↓  git add the note's path, commit, push                 [committed]
Reply in Telegram, with an obsidian:// link to the note
```

Every message is a row in SQLite, and every step moves it to the next state. If the
bot dies between two steps, it resumes from the state it reached. If a step keeps
failing, the owner is told once, in plain language, what is stuck and whether the
note exists.

## Guarantees, and how they are kept

**A message produces exactly one note.** The row is keyed by `(chat_id, message_id)`
and inserted with `INSERT OR IGNORE`; the file name is derived only from the arrival
time and the transcript, never from anything a retry could change. Re-delivery of the
same Telegram update cannot create a second note.

**The bot only ever creates files.** It never edits, renames or deletes a note — not
even one it wrote. That is what makes every pull a fast-forward: your vault and the
bot's clone cannot produce a merge conflict, because they never touch the same bytes.
Commits are path-scoped, so a file you are editing on your laptop is never swept into
the bot's commit.

**A failure is visible.** Nothing is retried forever in silence. The reply says
whether the note was written, whether it reached the remote, and what failed — with
tokens and credentials redacted from the error text before it is sent.

**Audio never enters the vault.** Recordings are kept outside it, and the note names
the recording instead of embedding it, because the file is on the Pi and not on the
machine where you read the note.

## The note

```markdown
---
title: Sausages tomorrow
created: 2026-12-01T18:56:19.643741+04:00
source: telegram
tg_chat_id: 1
tg_message_id: 28
lang: en
asr: gpt-transcribe
aliases: [Sausages tomorrow, i want sausages tomorrow]
---

# Sausages tomorrow

i want sausages tomorrow

## Related
- [[2026-12-01 1856 i-want-sausages-tomorrow]]
```

The file name stays ASCII and is derived from the timestamp and the transcript; the
human title lives in `title` and in `aliases`, so search and display find the note by
either. A concept mentioned twice becomes its own note in `Concepts/`, which is how
the graph grows hubs instead of a flat pile of entries.

## Reading the notes in Obsidian

Obsidian lists notes by file name, so out of the box you see
`2026-12-01 1856 i-want-sausages-tomorrow` rather than "Sausages tomorrow".
[Vault Companion](https://github.com/aklto/obsidian-vault-companion) is the plugin
made for this bot: it shows the title instead, in the file explorer, on tabs and in
the graph, adds a dashboard of recent notes and concepts, and colours the bot's notes
in the graph.

[Download it](https://github.com/aklto/obsidian-vault-companion/releases/latest/download/vault-companion.zip)
or follow the [step-by-step installation](https://github.com/aklto/obsidian-vault-companion#install)
([по-русски](https://github.com/aklto/obsidian-vault-companion/blob/main/README.ru.md#установка)),
which needs no terminal. The bot does not depend on it, and the notes stay plain
Markdown either way.

## Requirements

- Python 3.13–3.15
- `ffmpeg` and `ffprobe` (voice messages are sliced before transcription)
- A Telegram bot token from [@BotFather](https://t.me/BotFather)
- An OpenAI API key — optional: without it, voice notes are saved untranscribed and
  notes get no model-written titles or links
- A git repository for your vault, reachable from the machine the bot runs on

## Configuration

All configuration is environment variables; see [.env.example](.env.example).

| Variable | Required | Meaning |
| --- | --- | --- |
| `TG_BOT_TOKEN` | yes | Bot token from @BotFather |
| `ALLOWED_CHAT_IDS` | yes | Numeric chat ids the bot serves; everything else is ignored in silence |
| `VAULT_PATH` | yes | Working clone of the vault repository |
| `DB_PATH` | yes | SQLite state file |
| `OPENAI_API_KEY` | no | Transcription and enrichment; absent means both are off |
| `AUDIO_DIR` | no | Where recordings are kept. Must be outside the vault |
| `VAULT_NAME` | no | Vault name for `obsidian://` links, if it differs from the clone's folder |
| `LLM_MODEL` | no | Model for titles and links; `off` disables enrichment without disabling transcription |
| `LLM_TIMEOUT_S` | no | How long one model call may take. Default 15 |
| `MAX_LINKS_PER_NOTE` | no | Links and concepts per note. Default 5; `0` keeps titles, drops links |

## Running it

[docs/deploy.md](docs/deploy.md) is the runbook: a systemd user service on a
Raspberry Pi, the vault clone, the environment file, and a launchd agent on macOS
that pulls the vault every minute so notes appear in Obsidian without opening
anything.

For a quick local run:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # fill it in
set -a && . ./.env && set +a && .venv/bin/python -m tgobsidian
```

## Development

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest -q
.venv/bin/mypy src
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

The test suite is the specification: it covers the state machine, idempotency under
crashes and duplicate deliveries, git divergence, full disks, malformed model output,
and the Unicode corners that break Markdown and YAML. `mypy` runs in strict mode.

## A note on language

The bot talks to its owner in Russian: replies, the text written into notes, and the
model's instructions are Russian string literals. Code, comments and documentation
are English. If you want the bot to speak another language, those literals are the
only place to change.

## Design documents

- [docs/specs/2026-11-30-telegram-obsidian-design.md](docs/specs/2026-11-30-telegram-obsidian-design.md)
  — the bot itself: pipeline, storage, git, failure handling
- [docs/specs/2026-12-01-llm-enrichment-design.md](docs/specs/2026-12-01-llm-enrichment-design.md)
  — titles, links and concept notes from a model
- [docs/specs/2026-12-09-beginner-install-design.md](docs/specs/2026-12-09-beginner-install-design.md)
  — one-command installation and a setup wizard (designed, not built yet)

## License

MIT. See [LICENSE](LICENSE).
