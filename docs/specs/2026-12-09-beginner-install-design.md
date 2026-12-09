# Installation for people who have never seen code — design

**Status:** accepted for implementation on 09.12.2026. Covers both repositories: this
one (the bot) and `obsidian-vault-companion` (the plugin). The earlier specs remain in
force; where this one changes behaviour they describe, it says so explicitly.

**Goal:** someone who has never opened a terminal on purpose gets from "I have a
Raspberry Pi or a VPS" to "I sent a voice message and a note appeared in Obsidian"
by following one page, without editing a file by hand and without learning what a
chat id, an SSH key or a systemd unit is.

## 1. Decisions

Settled with the owner before this document was written:

| Question | Decision |
| --- | --- |
| Install routes | a one-command installer for Linux, and Docker |
| Entering secrets | an interactive setup wizard that writes one plain settings file |
| Getting notes to the desktop | git stays; the installer does all of the git setup |
| Language | Russian and English, for the bot and for the plugin |

Not in scope, each for its own reason:

- **running on the user's own computer.** Telegram keeps undelivered updates for a
  bot for about a day; a laptop closed over a weekend loses voice messages, which is
  the one failure this project exists to rule out;
- **a mode without git.** Git is what makes the sync atomic and conflict-free (the
  bot only ever adds files); replacing it means rewriting the delivery core and its
  guarantees for a convenience;
- **Linux distributions whose Python is older than 3.13** (Ubuntu 24.04 and older).
  The installer refuses them with a message that points at the Docker route, whose
  image brings its own Python. Bundling a second Python into the native route would
  double what can go wrong for the same result;
- **servers without `sudo`.** The installer needs it for packages and for the
  system unit. The user-unit route stays documented in `docs/deploy.md` as an
  advanced path;
- **submitting the plugin to Obsidian's community catalogue.** Everything the
  submission needs is prepared; sending it is the owner's decision (section 9.4);
- **update notifications from the bot.** Updating is one command; telling people when
  to run it can come later.

## 2. What the user does

```bash
curl -fsSL https://github.com/aklto/tg-obsidian-notes/releases/latest/download/install.sh | bash
```

The script is a release asset, not a file from `main`: it carries the version it was
released with and installs exactly that version. The documentation shows the
alternative next to it — download, read, run — for anyone who wants to look first.
Piping a script into a shell does not change the trust involved for someone who would
not read the code either way; what matters is that what runs is a fixed, published
version fetched over HTTPS from the project's own releases.

The same command, run again, is the update.

## 3. Layout on the server

```
~/tg-obsidian/
  config.env   all settings; the only file a person ever edits
  app/         the installed release: code and its virtualenv, replaced on update
  app.prev/    the previous release, kept for one rollback
  data/        state.db and audio recordings; never inside the vault
  vault/       the clone of the notes repository
  ssh/         the key that opens the notes repository, and nothing else
```

One directory, so that "where is everything" has a one-sentence answer, and so that
removing the product is removing a directory and a unit.

`config.env` and everything in `ssh/` are mode 600. The directory is created by the
installer with mode 700.

## 4. The settings file

`config.env` uses the variable names the bot already reads, so the owner's existing
`.env` remains a valid settings file. Two variables are new:

| Variable | Meaning | Default |
| --- | --- | --- |
| `LANGUAGE` | language of the bot's replies and of the note scaffolding: `ru` or `en` | `en` |
| `TZ` | the owner's time zone, as an IANA name | the server's zone |

`TZ` moves from the unit file into `config.env`, so that the wizard, the systemd unit
and the Docker container all take it from the same place. The unit no longer sets it.

The file the wizard writes is grouped and commented in the chosen language: what each
value is, where it came from, and whether it is safe to change by hand. Secrets are
the first group, so a person who opens the file to change a token finds it at once.

The default for `LANGUAGE` is `en` because the wizard always writes the value
explicitly; the default only matters for a file written by hand. The owner's server
gets `LANGUAGE=ru` during its migration (section 12), before it runs a release with
this change.

## 5. Commands

### 5.1 The Python entry point

`python -m tgobsidian` keeps running the bot when called without arguments, so the
existing unit keeps working unchanged. Two subcommands are added:

- `setup` — the wizard (section 6);
- `doctor` — the checks (section 7).

Both read and write `config.env` through one module, which parses and renders the
format, preserves comments and unknown keys on rewrite, and writes atomically
(temporary file, `fsync`, rename) with mode 600.

### 5.2 The `tg-obsidian` command

A small shell script installed as `/usr/local/bin/tg-obsidian`, so that nobody has to
remember paths or `systemctl` syntax:

| Command | What it does |
| --- | --- |
| `tg-obsidian setup` | stops the service, runs the wizard, starts the service |
| `tg-obsidian doctor` | runs the checks |
| `tg-obsidian update` | fetches the latest release's installer and runs it |
| `tg-obsidian logs` | follows the service's journal |
| `tg-obsidian restart` | restarts the service |
| `tg-obsidian status` | whether the service is running, and since when |

`setup` stops the service first because pairing (section 6, step 3) reads the bot's
updates, and two readers of one bot's updates split them between each other.

## 6. The setup wizard

Eight steps. Every value is checked at the moment it is entered; nothing is written
until all of them pass. Each failure is reported as what happened and what to do,
never as a traceback.

1. **Language.** Russian or English, defaulting to the system locale. Every later
   prompt is in this language, and it becomes `LANGUAGE`: the person who answers the
   wizard is the person the bot will talk to.
2. **Bot token.** The prompt explains how to get one from @BotFather in three lines.
   The token is checked with `getMe`; success prints the bot's username.
3. **Owner.** "Open @<bot> in Telegram and press Start." The wizard waits for that
   update with long polling, shows the sender's name and username, and asks for
   confirmation. The chat id is taken from the update; the person never sees the
   words "chat id". The update is then acknowledged (`getUpdates` with the next
   offset), so the bot does not receive this `/start` again when it starts. A webhook
   set on the bot is reported, not removed: it belongs to something else, and
   deleting it silently would break that.
4. **OpenAI key.** Optional; skipping it is explained (voice notes stored without a
   transcript, notes without model titles or links). The key is checked by listing
   models, and the listing is checked for the transcription and enrichment models
   the bot will use, so "this key has no access to the model" surfaces here rather
   than on the first voice message. The price per minute of audio is shown.
5. **Notes repository.** The person pastes the repository's address as their browser
   shows it; the wizard derives the SSH address. It generates an ed25519 key in
   `ssh/`, prints the public half, and prints the exact address of the repository's
   "add deploy key" page, with the three things to do there (paste, tick "allow write
   access", add). It then waits for Enter and checks access with `git ls-remote`.
   GitHub's host keys are taken from `https://api.github.com/meta`, which is
   authenticated by TLS, rather than accepted on first contact. If the repository is
   empty, the wizard makes the first commit on `main` and pushes it, because the bot
   refuses to work on any other branch. If the clone exists, it is checked instead of
   recreated: right remote, branch `main`, `Inbox` and `Concepts` not ignored. Hosts
   other than GitHub are accepted as SSH addresses; the step-by-step text is written
   for GitHub.
6. **Time zone.** The owner's zone, not the server's: it decides the date in every
   note's file name. The server's zone is the default; the input is checked against
   the zone database.
7. **Writing.** `config.env` is written, and a summary is printed with secrets masked
   to their first and last characters.
8. **First run.** Outside Docker, the wizard starts the service and waits for the bot
   to report itself ready (section 8). Inside Docker, it prints the command that
   starts the container.

Running the wizard again shows the current value of every step as the default;
pressing Enter keeps it. Secrets are re-checked even when kept, because a revoked
token is the most likely reason to run the wizard again.

The wizard reads input through one small interface and talks to Telegram, OpenAI and
git through three more, so every step is a function testable with fakes. A
`--non-interactive` flag takes every answer from environment variables and fails on
the first missing one; it exists for the installer's CI and for people provisioning
servers with scripts.

Secret input is visible while it is typed. Hidden input is the safer convention, but
a person pasting a token into a terminal that shows nothing assumes the paste failed
and pastes again. The value is never written to a log or to shell history.

## 7. `doctor`

Checks, in order, each printed as one line with a mark and, on failure, one sentence
on what to do:

- `config.env` exists, parses, has mode 600, and passes `load_config`;
- the bot token is accepted by Telegram, and no webhook is set;
- the OpenAI key, if set, is accepted, and the configured models are available;
- `ffmpeg` and `ffprobe` are on the service's `PATH`;
- the vault clone is on `main`, reaches its remote with the configured key, has no
  divergence from it, and does not ignore `Inbox` or `Concepts`;
- the audio directory is outside the vault;
- the service is running (skipped inside Docker);
- the queue has no message stuck in a non-final state for more than an hour.

The exit code is the number of failed checks, capped at 100, so scripts can use it.
`--offline` skips every check that needs the network; the Docker build uses it.

## 8. The first message

When the bot starts and finds no `data/welcomed` marker, it sends the owner a short
message in their language — that it is running and that a voice message or text sent
now becomes a note — and then writes the marker. The wizard waits up to sixty seconds
for the marker to appear and reports success when it does.

This is the end-to-end proof that matters to the person: the service runs, the token
works, the owner is right, Telegram delivers. A green line in a terminal proves only
that a process exists.

## 9. Distribution

### 9.1 Bot releases

A tag `vX.Y.Z` triggers a workflow that builds:

- `tg-obsidian-X.Y.Z.tar.gz` — `src/`, `requirements.txt`, the unit template, the
  licence and the README;
- `install.sh` with the version written into it;
- `compose.yaml` pinned to the image of the same version (section 9.3);
- `SHA256SUMS` for all three.

`install.sh` downloads the tarball of its own version and refuses to unpack it if the
checksum differs. The version moves into `tgobsidian/__init__.py` and `pyproject.toml`
reads it from there. `CHANGELOG.md` gets an entry per release.

### 9.2 What `install.sh` does

1. Checks the system: Debian 13, Raspberry Pi OS based on it, or Ubuntu 26.04 and
   newer, on arm64 or amd64; Python 3.13 or newer available from the system. Anything
   else stops here with a message naming the Docker route.
2. Checks that it is not running as root and that `sudo` works, and says why it asks
   for a password before it does.
3. Installs the system packages it needs: `python3-venv`, `ffmpeg`, `git`,
   `openssh-client`.
4. Downloads and verifies the release, unpacks it into a fresh directory, creates the
   virtualenv there and installs the pinned requirements.
5. Imports the package and runs `doctor --offline` from the new directory. A release
   that fails here never replaces the running one.
6. Moves `app/` to `app.prev/` and the new directory to `app/`.
7. Runs the wizard if `config.env` is missing or incomplete; otherwise keeps it.
8. Installs or updates the system unit and `/usr/local/bin/tg-obsidian`, enables the
   service and restarts it.
9. Prints where everything is and the three commands worth remembering.

Every step is safe to repeat. A second run with nothing new to install changes
nothing and says so.

### 9.3 Docker

A multi-architecture image (`linux/arm64`, `linux/amd64`) is published to
`ghcr.io/aklto/tg-obsidian-notes` for each release tag, plus `latest`. It is built
on `python:3.13-slim` with `ffmpeg`, `git` and `openssh-client`, runs as a non-root
user, and keeps everything under one volume mounted at `/data` with the layout of
section 3 minus `app/`.

The entry point accepts `run` (the default), `setup` and `doctor`. The person's three
commands are:

```bash
curl -fsSLO https://github.com/aklto/tg-obsidian-notes/releases/latest/download/compose.yaml
docker compose run --rm tg-obsidian setup
docker compose up -d
```

The container takes `TZ` from `config.env` through the entry point, not from the host.

### 9.4 Plugin releases

In `obsidian-vault-companion`:

- a tag `X.Y.Z` (no `v`, as Obsidian's catalogue expects) builds and attaches
  `main.js`, `manifest.json`, `styles.css`, and `vault-companion.zip` holding the
  plugin folder ready to drop into `.obsidian/plugins/`. The zip's name carries no
  version on purpose: GitHub serves `releases/latest/download/<name>` only for a
  name that stays the same, and that address is what lets the README offer a
  one-click download of the newest build;
- `versions.json` maps each plugin version to its `minAppVersion`;
- `npm version` updates `manifest.json` and `versions.json` together;
- the README offers three ways to install: BRAT (paste the repository address),
  manual (download the zip, unpack into the plugins folder, enable), and the
  catalogue once it is accepted — with badges for the latest version and the
  download count.

The catalogue submission is prepared but not sent. Its reviewers object to plugins
that patch Obsidian's internals, which this one does for the explorer, the tab
headers and the graph; the owner decides whether to submit and argue the case.

## 10. Two languages

### 10.1 The bot

- Every string a person reads — replies, the note scaffolding, the wizard, `doctor`
  — lives in one module, keyed by language, Russian and English side by side, so a
  missing translation is a missing key that a test catches.
- `LANGUAGE` selects the language for replies and for the note scaffolding (the
  "Related" section heading and the like). It is a property of the vault, not of a
  message: a vault whose notes switch heading language note by note is worse than
  one in a language its owner did not pick.
- Model-written titles keep following the language of the message, as they do now.
  Link matching already stems Russian and English.
- Log lines and `ConfigError` messages become English. They are read by whoever
  operates the server and quoted in issues, where a shared language matters more
  than the owner's. `docs/deploy.md` is updated where it quotes them.

### 10.2 The plugin

- Strings already live in `src/strings.ts`; they get an English set next to the
  Russian one, under the same keys.
- The language follows Obsidian's own interface language; a setting overrides it.
- The folders the setup command creates keep their names (`Inbox`, `Concepts`) in
  both languages, because the bot writes to those exact paths.

## 11. Documentation

For a reader who has never used a terminal, in English and in Russian:

- **README** — what it does, one picture of the flow, the one command, links onward.
  `README.ru.md` is its translation.
- **Getting started** (`docs/getting-started.md`, `docs/ru/getting-started.md`) —
  from nothing to the first note: create the bot, create the private notes
  repository, rent or prepare a server, run the command, answer the wizard; then the
  computer side: clone the notes with GitHub Desktop, open the folder in Obsidian,
  install Obsidian Git with automatic pull, install Vault Companion and run "Set up
  vault". Every step says what the person should see when it worked.
- **Troubleshooting** — every `doctor` failure, by its exact line, with the fix.
- **FAQ** — what it costs, where the data goes, what happens when the server is off,
  how to move to another server, how to remove it.

Diagrams are Mermaid, which GitHub renders. `docs/deploy.md` stays as the manual,
advanced route and is cross-linked.

## 12. Migrating the owner's server

The owner's Pi runs a hand-built install whose layout predates section 3. It is
migrated with the owner, after the release exists, in this order: stop the service;
add `LANGUAGE=ru` and `TZ` to the existing `.env`; move code, state, audio and the
vault clone into the new layout; run the installer, which finds a complete
`config.env` and keeps it; confirm a voice message end to end. The old directories
are kept until that confirmation. The bot's database and the vault are moved, never
recreated: the database holds the idempotency keys, and recreating it would turn a
redelivered message into a duplicate note.

## 13. How this is tested

- **Wizard and `doctor`:** each step and each check against fakes of the input,
  Telegram, OpenAI and git, including the failures a beginner will actually hit — a
  token with a stray space, a key without model access, a deploy key added without
  write access, an empty repository, a clone on the wrong branch. Tests are checked
  by breaking the code they cover, as everywhere in this project.
- **The settings file:** round-trips preserve comments, order and unknown keys;
  writes are atomic and leave mode 600.
- **`install.sh`:** `shellcheck`, then a CI job that runs it non-interactively in
  Debian 13 and Ubuntu 26.04 containers with the service step disabled, twice in a
  row, and asserts the layout, the permissions and that the second run changed
  nothing.
- **Docker:** the image is built for both architectures and runs `doctor --offline`.
- **Languages:** a test that both languages define exactly the same keys, in the bot
  and in the plugin.

## 14. Order of work

Each part ends in something that works and is released:

1. plugin releases and the plugin's two languages;
2. the bot's two languages;
3. the settings file module, the wizard, `doctor` and the first message;
4. `install.sh`, the `tg-obsidian` command and bot releases;
5. Docker;
6. documentation in both languages;
7. the owner's migration (section 12).
