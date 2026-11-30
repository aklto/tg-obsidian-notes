"""Git-операции над vault. Единственный писатель, всё под процессным локом.

Инвариант: бот только создаёт новые файлы и никогда не правит существующие,
поэтому merge с удалённой веткой всегда fast-forward. Прежняя версия системы
сломалась именно здесь: Obsidian владельца коммитил каждые пять минут и не
делал pull, бот пушил в ту же ветку, истории разошлись, и заметки перестали
доходить.

Если `merge --ff-only` не прошёл, инвариант нарушен. Бот не пытается
разрешить конфликт сам, а поднимает InvariantViolation и останавливается:
любое автоматическое слияние рискует тихо испортить заметки владельца.

Лок не реентерабельный: публичные методы вызываются последовательно и друг из
друга не вызываются. current_sha лок не берёт, потому что его вызывает
commit_paths, уже удерживающий лок.
"""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path


class GitError(RuntimeError):
    """Базовая ошибка git-слоя."""


class InvariantViolation(GitError):
    """Fast-forward невозможен: истории разошлись."""


class PushFailed(GitError):
    """Пуш не удался, коммит остался локально."""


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

    def _run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        done = subprocess.run(
            ["git", *args],
            cwd=self._repo,
            check=False,
            capture_output=True,
            text=True,
        )
        if check and done.returncode != 0:
            # CalledProcessError не содержит stderr, а он нужен в сообщении владельцу.
            raise GitError(
                f"git {args[0]} завершился с кодом {done.returncode}: "
                f"{done.stderr.strip() or done.stdout.strip()}"
            )
        return done

    def current_sha(self) -> str:
        return self._run("rev-parse", "HEAD").stdout.strip()

    def fetch_and_fast_forward(self) -> None:
        with self._lock:
            fetched = self._run("fetch", self._remote, self._branch, check=False)
            if fetched.returncode != 0:
                raise GitError(f"fetch не удался: {fetched.stderr.strip()}")
            merged = self._run(
                "merge", "--ff-only", f"{self._remote}/{self._branch}", check=False
            )
            if merged.returncode != 0:
                raise InvariantViolation(
                    "merge --ff-only не прошёл, истории разошлись: "
                    f"{merged.stderr.strip() or merged.stdout.strip()}"
                )

    def commit_paths(self, rel_paths: list[str], message: str) -> str:
        """Коммитит только перечисленные пути. Никогда не использует `git add -A`."""
        with self._lock:
            if rel_paths:
                self._run("add", "--", *rel_paths)
            staged = self._run("diff", "--cached", "--name-only").stdout.strip()
            if not staged:
                return self.current_sha()
            self._run(
                "-c",
                f"user.name={self._author_name}",
                "-c",
                f"user.email={self._author_email}",
                "commit",
                "-m",
                message,
            )
            return self.current_sha()

    def push(self) -> None:
        with self._lock:
            pushed = self._run("push", self._remote, self._branch, check=False)
            if pushed.returncode != 0:
                raise PushFailed(pushed.stderr.strip() or pushed.stdout.strip())
