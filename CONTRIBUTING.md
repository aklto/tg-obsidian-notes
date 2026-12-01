# Contributing

Thanks for taking an interest. This is a small project with a narrow purpose, so the
most useful contributions are bug reports with a reproduction, and fixes that keep
the guarantees in the README intact.

## Getting set up

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
```

You also need `ffmpeg` and `ffprobe` on `PATH` for the audio tests.

## The gate

Everything below must pass before a pull request is ready. CI runs the same commands.

```bash
.venv/bin/pytest -q
.venv/bin/mypy src
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

`mypy` runs in strict mode and `warn_unreachable` is on. If a dependency has no type
information, type the boundary yourself with a `Protocol` rather than loosening the
settings.

## What a good test looks like here

A test that passes against a broken implementation is worse than no test, because it
makes the next person confident for no reason. Before you submit one, break the code
it covers — delete the branch, invert the condition, drop the guard — and confirm the
test fails. If it still passes, the test is asserting something other than what you
think.

Prefer tests that reproduce the failure as the system would meet it: a crash between
two steps, a duplicate delivery, a disk that fills mid-write, a model that answers
with the wrong shape. Several of the existing tests exist because exactly those
things happened.

## Conventions

- Comments and documentation are English. Comments explain *why*, not what — the code
  already says what.
- Russian string literals are deliberate: they are what the bot says to its owner and
  what it writes into notes. Leave them alone unless you are changing the product's
  language on purpose.
- Line length is 96 characters, enforced by `ruff format`.
- Commit messages are conventional commits (`feat:`, `fix:`, `docs:`, `test:`),
  written in the imperative, with a body that explains the reason when the reason is
  not obvious from the diff.

## Never commit

- Secrets of any kind — tokens, API keys, `.env` files
- Personal data: real chat ids, host names, home directory paths, note contents
- Audio recordings or anything else derived from real messages

The repository is public and its history is public with it; a secret removed in a
later commit is still published. If you believe something sensitive has landed, say
so privately first — see [SECURITY.md](SECURITY.md).
