# Deploying to a Raspberry Pi

The bot lives on the Pi under systemd and pushes notes to a private notes repository.
These instructions target Debian 13 (trixie) with Python 3.13 and ffmpeg 7.1; both
dependencies ship with the system out of the box.

In the commands below, `$PI` is the Pi's host (for example, its Tailscale name) and
`$APP` is the application directory on the Pi (`~/tg-obsidian`). Substitute your own
values; this file deliberately contains no real addresses or paths, because the
repository is public.

## 0. External limits the settings depend on

Checked against vendor documentation on 2026-12-01. If any of this changes, the
constants named next to it are the ones to change.

| Fact | Source | What relies on it |
| --- | --- | --- |
| the `gpt-transcribe` model exists, $0.0045 per minute of audio | OpenAI model page | `Config.asr_model`; a half-hour recording costs about 14 cents |
| `gpt-transcribe` is the recommended model and is not on the deprecation list | OpenAI speech-to-text guide | model choice |
| `whisper-1`, `gpt-4o-transcribe` and related models are retired on 2027-02-26 | same guide | why not to use them even as fallbacks |
| `/v1/audio/transcriptions` accepts a file of up to 25 MB | same guide | `_CHUNK_S`: a 600 s chunk in FLAC is 9-11 MB |
| FLAC is on the list of accepted formats | API reference, `file` parameter | `_CHUNK_CODEC` |
| a Telegram bot can download files of up to 20 MB | `getFile` in the Bot API | the cap on recording length |
| the documentation sets no duration limit on a request | both OpenAI pages | chunking is needed because of size, not length |

The cap in the code is 30 minutes (`MAX_VOICE_DURATION_S`), and it stays comfortably
under both external limits: half an hour of Opus voice is about 3.5 MB against the
20 MB download limit, and OpenAI receives one chunk at a time, not the whole
recording. The bot rejects a longer recording immediately and says so, rather than
running into someone else's limit halfway through processing.

## 1. Clone the notes repository on the Pi

```bash
ssh $PI 'test -d ~/vault || git clone <vault-repo-url> ~/vault'
ssh $PI 'cd ~/vault && git rev-parse --abbrev-ref HEAD && git status --short && for d in Inbox Concepts; do git check-ignore -v "$d" || echo "$d is not ignored"; done'
```

GitHub access on the Pi is already set up with a dedicated key in `~/.ssh/config`
(`ssh -T git@github.com` answers with a greeting). No new credentials are needed.

Two things in the output matter. The clone must be on `main`: on any other branch the
bot refuses to sync and says so. Without this check the commit would land on the
wrong branch, `git push` would answer "Everything up-to-date" with a zero exit code,
and the owner would get "note saved" for notes that are not in origin. This is easy
to fix: put `main` back and the bot catches up on its own, no restart needed. And
`Inbox` must not fall under any `.gitignore` or `core.excludesFile`: an ignored path
breaks `git add` on every pass, and when git fails the queue stops at the oldest
message, so the whole queue stalls.

The same applies to `Concepts`, the directory of concept notes introduced in phase 3.
A note and the concept created for it go out in a single `git add`, so an ignored
`Concepts` stops the sync of **all** notes, not just the concepts: replies turn into
"saved locally, sync deferred", and a separate notification arrives only about ten
minutes later. Nothing is lost, but it looks like a complete breakdown.

## 2. Code and dependencies

```bash
rsync -av --exclude '.venv' --exclude '__pycache__' --exclude '.pytest_cache' \
      --exclude '.mypy_cache' --exclude '.ruff_cache' --exclude '.env' \
      --exclude 'tmp' --exclude 'docs/plans' ./ $PI:$APP/
```

```bash
ssh $PI "cd $APP && python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q -r requirements-dev.txt && .venv/bin/python --version"
```

## 3. Run the tests on the Pi

A required step, not a formality: development happens on a different Python version,
and an incompatibility should surface here, not in production.

```bash
ssh $PI "cd $APP && .venv/bin/pytest -q && .venv/bin/mypy src"
```

## 4. Environment variables

Copy `.env.example` to `.env` and fill it in. Get the token from `@BotFather` and
the numeric chat id from any bot such as `@userinfobot`.

```bash
ssh $PI "cd $APP && test -f .env || cp .env.example .env && chmod 600 .env && ls -l .env"
```

What matters in the values:

- `ALLOWED_CHAT_IDS` is the only access control. Messages from other chats are
  ignored silently;
- `VAULT_PATH` is the path to the clone from step 1;
- `AUDIO_DIR` **must be outside the vault**. Audio is not committed to the notes
  repository, and inside the vault obsidian-git's auto-commit on the Mac would pull
  it in;
- `VAULT_NAME` should be filled in only if the vault folder on the Mac is named
  differently from the clone on the Pi. The `obsidian://` links in the bot's replies
  depend on it. For Obsidian, the vault name is the folder name, so if it contains a
  space the value must be quoted (`VAULT_NAME="Obsidian Vault"`): without quotes the
  line breaks `source .env`, and only the part before the space reaches the process.
  To check what the service actually received:
  `tr '\0' '\n' < /proc/$(systemctl --user show tg-obsidian -p MainPID --value)/environ | grep VAULT_NAME`;
- `OPENAI_API_KEY`: without it, voice messages are saved but without a transcript;
- `LLM_MODEL` and `LLM_TIMEOUT_S` control the title and links produced by the model.
  Both are optional: the defaults are `gpt-6-luna` and 15 seconds. Without
  `OPENAI_API_KEY`, enrichment is switched off entirely, and notes are created as in
  phase 2, with a title from the first sentence and links based on verbatim matches;
- `DB_PATH`: on the first run there must be no file at this path. The schema has no
  migrations, deliberately (spec, section 13): the database is created once and only
  grows from then on. If an old file is left over from debugging, delete it, or
  reads will fail on a missing column.

Separately, check that `ffmpeg` and `ffprobe` are visible to the service: without
`ffprobe` the bot rejects every voice message, and without `ffmpeg` every one turns
into a note without a transcript. Both failures are loud, but they share a generic
wording that does not point at the cause, so it is worth ruling this out up front.

## 5. systemd

The unit is generated from a template, because the username and home paths must not
end up in the public repository.

```bash
ssh $PI "cd $APP && sed -e \"s|__USER__|\$(whoami)|g\" -e \"s|__APP_DIR__|\$HOME/tg-obsidian|g\" -e \"s|__TZ__|<your timezone, for example Europe/Berlin>|g\" deploy/tg-obsidian.service.template > deploy/tg-obsidian.service && cat deploy/tg-obsidian.service"
```

```bash
ssh $PI "sudo cp $APP/deploy/tg-obsidian.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now tg-obsidian && sleep 3 && systemctl is-active tg-obsidian"
```

`__TZ__` is the owner's time zone, not the Pi's. The note's file name and its
`created` field come from the process's local time, so a Pi in a different zone would
stamp a note with the wrong date; with a half-day offset, the wrong day as well, and
the order in `Inbox` would no longer match when you actually spoke. To check what was
substituted: `systemctl show tg-obsidian -p Environment`.

### Without root

If `sudo` is unavailable and linger is enabled for the user
(`loginctl show-user <user> -p Linger` answers `yes`), the service is installed into
the user manager and still comes up at boot:

```bash
ssh $PI "cd $APP && sed -e \"s|__APP_DIR__|\$HOME/tg-obsidian|g\" -e \"s|__TZ__|<your timezone>|g\" deploy/tg-obsidian.user.service.template > deploy/tg-obsidian.user.service && mkdir -p ~/.config/systemd/user && install -m 644 deploy/tg-obsidian.user.service ~/.config/systemd/user/tg-obsidian.service && systemctl --user daemon-reload && systemctl --user enable --now tg-obsidian && sleep 5 && systemctl --user is-active tg-obsidian"
```

Logs are then read with `journalctl --user-unit tg-obsidian -f`, and the management
commands need `--user`.

There is one difference from the system variant, and it matters: `MemoryMax` does not
work in a user unit without cgroup delegation. Check it with
`systemctl --user show tg-obsidian -p MemoryMax` (`infinity` means "unlimited"). The
risk is smaller than when the limit was designed: a long voice message is processed
one chunk at a time, and intermediate files live on disk, not in tmpfs. But there is
no limit, and that is a reason to move to the system unit someday.

**Moving from the user unit to the system unit.** Never run two instances at the same
time: both call `getUpdates`, Telegram hands updates to one and then the other, and
half the messages go to the wrong place. Stop the user unit first, and only then
install the system one:

```bash
ssh $PI -t 'systemctl --user disable --now tg-obsidian && rm -f ~/.config/systemd/user/tg-obsidian.service && systemctl --user daemon-reload && systemctl --user is-active tg-obsidian'
```

Three settings in the template are non-default, and all are deliberate:

- `TMPDIR` points at disk, not at `/tmp`. On Debian 13 `/tmp` is a tmpfs, that is,
  RAM, and the intermediate audio of a long voice message can eat it up on an
  8 GB Pi where memory is already shared with other processes;
- `StartLimitIntervalSec=300` and `StartLimitBurst=20` widen the restart-limit
  window. By default, after five crashes in ten seconds systemd stops the unit and
  never touches it again, so the bot would be silently dead, which is worse than a
  visible crash loop in the log.

## 6. The Mac side

It is not enough to push a note: it has to be pulled onto the machine where you read
it. This is exactly where the previous version of the system died: it committed every
five minutes and never pulled.

obsidian-git's auto-pull is not sufficient for this, and not because of its
configuration. The plugin pulls only while Obsidian is open, and only with the
settings it read at startup: editing the settings in a running app has no effect
until restart. The loop breaks silently: the bot pushes, everything is on GitHub,
nothing appears on the machine, and neither side reports it.

So the pulling is done by a separate launchd agent that does not depend on Obsidian.
Files that appear in the vault directory are picked up by Obsidian itself, through
its file watcher.

**The vault must not live in `~/Documents`, `~/Desktop` or `~/Downloads`.** macOS
privacy protection denies processes started through launchd access to those
directories, and it looks deceptive: `cd` succeeds, `ls` shows `.git`, and `git`
fails with `fatal: Unable to read current working directory: Operation not permitted`.
Access can be granted only through Full Disk Access in System Settings, by hand and
with administrator rights, so it is simpler to keep the vault elsewhere, for example
in `~/Vaults/<name>`. Obsidian itself works in any directory: the app is asked for
access to `Documents` on first use, and that is exactly why its plugin pulls where
the agent cannot. The script checks this explicitly and logs the actual cause rather
than a generic git error.

If you have to move the vault, Obsidian remembers its path in
`~/Library/Application Support/obsidian/obsidian.json`. Editing that file while the
app is **closed** saves you from reopening the vault by hand; if Obsidian is running,
the file will be overwritten. After a move you also need to fix `VAULT_NAME` on the
Pi, if the folder name changed, and the path in the agent's `ProgramArguments`.

```bash
mkdir -p ~/.local/bin ~/Library/LaunchAgents ~/Library/Logs
install -m 755 deploy/mac/vault-pull ~/.local/bin/vault-pull
```

```bash
sed -e "s|__LABEL__|local.vault-pull|g" -e "s|__SCRIPT__|$HOME/.local/bin/vault-pull|g" -e "s|__VAULT__|<path to the vault>|g" -e "s|__LOG__|$HOME/Library/Logs/vault-pull.log|g" deploy/mac/vault-pull.plist.template > ~/Library/LaunchAgents/local.vault-pull.plist && plutil -lint ~/Library/LaunchAgents/local.vault-pull.plist
```

```bash
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.vault-pull.plist && launchctl print gui/$(id -u)/local.vault-pull | grep -E 'runs =|last exit code'
```

What the script does and does not do. It only pulls: committing and pushing the edits
made on the machine remains obsidian-git's job. Divergence is determined from commit
ancestry, not from an exit code: when there are no local commits, it is a
fast-forward; when there are, it is a merge, which goes through without conflict
because the bot's notes and the human's edits live in different files. If a merge
nevertheless fails, the script runs `merge --abort` and logs it, instead of resolving
the conflict itself.

The single-instance lock is built on `mkdir`, not `flock`: `flock` is part of
util-linux and does not exist on macOS, so trying to use it would produce a silent
exit on every pass. A lock directory left behind by a killed process is cleared by
age.

The log is written only when something has happened: silence in
`~/Library/Logs/vault-pull.log` means everything is fine. A `fetch` failure does not
count as silence, though: the first failure goes to the log immediately, and after
that no more than once every half hour until the cause goes away. This matters more
than it seems: in the first version of the script a failure was swallowed with
`|| exit 0`, and the agent did nothing for twenty minutes without saying so.

```bash
tail -f ~/Library/Logs/vault-pull.log
```

To remove the agent if you need to:

```bash
launchctl bootout gui/$(id -u)/local.vault-pull && rm ~/Library/LaunchAgents/local.vault-pull.plist
```

## 7. Live check

```bash
journalctl -u tg-obsidian -f
```

In order:

1. **Text.** Send the bot a message that mentions an existing note. Expected: a
   reply with the path, the list of links and an `obsidian://` link; a commit
   `Add note: Inbox/...` by the author `tg-obsidian-bot`; the note on the Mac after
   the pull.
2. **Voice message.** Expected: the transcript in the note body, `asr: gpt-transcribe`
   in the frontmatter, `audio_file` with the recording's name, the recording in
   `AUDIO_DIR`, and **no** audio file in the vault.
3. **Long voice message** (over ten minutes). Expected: one coherent transcript; if
   the provider returned an empty chunk, the text will contain a visible marker with
   the chunk number and time, not a silent gap.
4. **Degradation without a key.** Temporarily replace `OPENAI_API_KEY` with an
   invalid one, restart, and send a voice message. Expected: a note with
   `asr_failed: true`, the recording saved, and a reply that honestly says the
   transcription failed. Restore the key.
5. **Resilience.** `sudo systemctl kill -s SIGKILL tg-obsidian`; a few seconds later
   `systemctl is-active` is `active` again, and unfinished messages are replayed on
   their own.
6. **Unsupported type.** Send a photo: expected an explicit reply that the type is
   not supported, and no note.

## 8. What to watch in the first days

- `journalctl -u tg-obsidian | grep -iE 'warning|error'`: failures are now logged
  with the chat and message ids; before, they were not visible at all;
- the size of the clone on the Pi and on the Mac: audio does not go into history, so
  only text should grow;
- if the bot stops responding for a few minutes, that is expected during a long
  transcription or a push: the pipeline runs synchronously in the event-loop thread
  (spec, section 13). Telegram keeps undelivered updates for a day, so messages are
  not lost and the reply comes later;
- when git histories diverge, the bot stops pushing and says so plainly. Once you fix
  the divergence it catches up on its own within a minute, no restart needed;
- the size of `AUDIO_DIR`. Recordings are not deleted, by decision, but up to 20 MB
  per note accumulates on the same card whose free space the bot checks before
  writing, with a threshold of 200 MB. Crossing that threshold turns messages into
  rejections, so the directory's growth needs watching, and age-based cleanup should
  be added someday;
- the first long voice message end to end. A half-hour recording is four requests to
  the provider; against a hung endpoint the bot may go unresponsive for minutes, and
  if the deadline fires repeatedly, a good dictation will end as a note without a
  transcript. If you see that, lower the length cap or remove the retries inside a
  chunk;
- the skipped-chunk marker, the first time the provider returns an empty chunk on a
  long recording. The logic is covered by tests but has never run against a live
  provider, and this is the one place where a silent splice would go unnoticed;
- a repeating traceback `не удалось обработать сообщение` once a minute. This is the
  only form of hang that the bot cannot report on its own.
