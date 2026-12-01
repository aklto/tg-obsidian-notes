"""Git operations on the vault. The only writer; everything runs under a lock.

Invariant: the bot never modifies existing files, so a merge is always a
fast-forward. Diverged histories mean the invariant has been broken, and the bot
stops instead of resolving the conflict itself.

The split between error types is part of the contract with the pipeline:

* ``InvariantViolation`` -- the histories diverged; stop and wait for a human;
* ``PushFailed`` -- the push failed but the commit is still in place; retry;
* ``GitError`` -- everything else: a dirty working tree, a lock file, a timeout,
  git missing. The vault state is intact and a retry makes sense.

The lock guards against simultaneous calls from several threads of one process.
It cannot stop a second bot process: on the Pi, systemd keeps a single instance.
"""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

_LOCAL_TIMEOUT = 30.0
_NETWORK_TIMEOUT = 90.0


class GitError(RuntimeError):
    """Git failed, but the vault state is intact: a retry makes sense."""


class InvariantViolation(GitError):  # noqa: N818 — name is fixed by the contract
    """Fast-forward is impossible: the histories have diverged."""


class PushFailed(GitError):  # noqa: N818 — name is fixed by the contract
    """The push failed; the commit remains local."""


def _describe(args: tuple[str, ...]) -> str:
    """Subcommand name for an error message, skipping any `-c key=value` prefixes."""
    rest = list(args)
    while rest and rest[0] == "-c":
        rest = rest[2:]
    return rest[0] if rest else "git"


class VaultGit:
    def __init__(
        self,
        repo: Path,
        *,
        author_name: str,
        author_email: str,
        remote: str = "origin",
        branch: str = "main",
    ) -> None:
        self._repo = repo
        self._author_name = author_name
        self._author_email = author_email
        self._remote = remote
        self._branch = branch
        self._lock = threading.Lock()
        # No git call may wait for input: otherwise a hung process holds the lock
        # and the bot stalls silently.
        self._env = {
            **os.environ,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_SSH_COMMAND": "ssh -o BatchMode=yes -o ConnectTimeout=15",
        }

    def _run(
        self, *args: str, timeout: float = _LOCAL_TIMEOUT
    ) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                ["git", *args],
                cwd=self._repo,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                env=self._env,
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise GitError("git не найден в PATH") from exc
        except subprocess.TimeoutExpired as exc:
            raise GitError(f"git {_describe(args)} не ответил за {timeout:.0f} с") from exc

    def _checked(
        self, *args: str, timeout: float = _LOCAL_TIMEOUT
    ) -> subprocess.CompletedProcess[str]:
        proc = self._run(*args, timeout=timeout)
        if proc.returncode != 0:
            raise GitError(
                f"git {_describe(args)} завершился с кодом {proc.returncode}: "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        return proc

    def current_sha(self) -> str:
        """Takes no lock: it is called from methods that already hold it."""
        return self._checked("rev-parse", "HEAD").stdout.strip()

    def _current_branch(self) -> str:
        """Takes no lock: it is called from methods that already hold it.

        For a detached HEAD it returns the string ``HEAD``, which never equals a
        branch name -- as intended, since committing there is not allowed.
        """
        return self._checked("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()

    def _is_ancestor(self, ancestor: str, descendant: str) -> bool:
        proc = self._run("merge-base", "--is-ancestor", ancestor, descendant)
        if proc.returncode in (0, 1):
            return proc.returncode == 0
        raise GitError(
            f"merge-base не сравнил {ancestor} и {descendant}: {proc.stderr.strip()}"
        )

    def fetch_and_fast_forward(self) -> None:
        """Pulls in the remote branch.

        Divergence is determined from commit ancestry, not from the exit code of
        merge: a dirty working tree also breaks merge, but that is a fixable local
        problem rather than a broken invariant, and the bot must not be stopped
        because of it.
        """
        with self._lock:
            # A foreign branch is the worst possible breakage, and a silent one: the
            # commit would land on it, `push <remote> <branch>` would print
            # "Everything up-to-date" with exit code 0, and origin/<branch> would
            # remain an ancestor of HEAD, so the divergence check below would stay
            # quiet too. The owner would keep getting "note saved" while no notes
            # ever leave the machine. The cause is fixable, so this is a stop rather
            # than a refusal: restore the right branch and the bot catches up by itself.
            head = self._current_branch()
            if head != self._branch:
                raise InvariantViolation(
                    f"клон на ветке {head}, а синхронизируется {self._branch}: "
                    f"коммит остался бы в {head} и никогда не уехал в {self._remote}"
                )
            self._checked("fetch", self._remote, self._branch, timeout=_NETWORK_TIMEOUT)
            upstream = f"{self._remote}/{self._branch}"
            if self._is_ancestor(upstream, "HEAD"):
                return
            if not self._is_ancestor("HEAD", upstream):
                raise InvariantViolation(
                    f"истории разошлись: HEAD не является предком {upstream}; "
                    "бот не разрешает конфликты сам"
                )
            merged = self._run("merge", "--ff-only", upstream)
            if merged.returncode != 0:
                raise GitError(
                    "fast-forward возможен, но merge не прошёл — вероятно, "
                    "незакоммиченные изменения или lock-файл: "
                    f"{merged.stderr.strip() or merged.stdout.strip()}"
                )

    def commit_paths(self, rel_paths: list[str], message: str) -> str:
        """Commits only the listed paths.

        The pathspec is passed to both diff and commit: without it `git commit` would
        take the whole index, including anything the owner may have staged in this
        same clone.
        """
        with self._lock:
            if not rel_paths:
                return self.current_sha()
            self._checked("add", "--", *rel_paths)
            staged = self._checked(
                "diff", "--cached", "--name-only", "--", *rel_paths
            ).stdout.strip()
            if not staged:
                return self.current_sha()
            commit = self._run(
                "-c",
                f"user.name={self._author_name}",
                "-c",
                f"user.email={self._author_email}",
                "commit",
                "-m",
                message,
                "--",
                *rel_paths,
            )
            if commit.returncode != 0:
                # Otherwise the paths would stay in the index and go out with the next commit.
                self._run("reset", "-q", "--", *rel_paths)
                raise GitError(
                    f"commit не прошёл: {commit.stderr.strip() or commit.stdout.strip()}"
                )
            return self.current_sha()

    def push(self) -> None:
        with self._lock:
            try:
                pushed = self._run("push", self._remote, self._branch, timeout=_NETWORK_TIMEOUT)
            except GitError as exc:
                raise PushFailed(str(exc)) from exc
            if pushed.returncode != 0:
                raise PushFailed(pushed.stderr.strip() or pushed.stdout.strip())
