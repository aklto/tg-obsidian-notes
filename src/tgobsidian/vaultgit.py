"""Git-операции над vault. Единственный писатель, всё под локом.

Инвариант: бот не меняет существующие файлы, поэтому слияние всегда fast-forward.
Расхождение историй означает, что инвариант нарушен, и бот останавливается,
а не разрешает конфликт сам.

Разделение ошибок — часть контракта с конвейером:

* ``InvariantViolation`` — истории разошлись, нужна остановка и человек;
* ``PushFailed`` — пуш не удался, коммит остался на месте, нужен повтор;
* ``GitError`` — всё остальное: грязное рабочее дерево, lock-файл, таймаут,
  отсутствие git. Состояние vault не испорчено, повтор осмыслен.

Лок защищает от одновременного вызова из нескольких потоков одного процесса.
Второй процесс бота им не остановить: на Pi systemd держит один экземпляр.
"""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

_LOCAL_TIMEOUT = 30.0
_NETWORK_TIMEOUT = 90.0


class GitError(RuntimeError):
    """Git не справился, но состояние vault не испорчено: повтор осмыслен."""


class InvariantViolation(GitError):  # noqa: N818 — имя зафиксировано контрактом
    """Fast-forward невозможен: истории разошлись."""


class PushFailed(GitError):  # noqa: N818 — имя зафиксировано контрактом
    """Пуш не удался, коммит остался локально."""


def _describe(args: tuple[str, ...]) -> str:
    """Имя подкоманды для сообщения об ошибке, в обход префиксов `-c key=value`."""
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
        # Ни один вызов git не должен ждать ввода: иначе подвисший процесс
        # держит лок и бот встаёт молча.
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
        """Без лока: вызывается из методов, которые лок уже держат."""
        return self._checked("rev-parse", "HEAD").stdout.strip()

    def _current_branch(self) -> str:
        """Без лока: вызывается из методов, которые лок уже держат.

        У отсоединённого HEAD отдаёт строку ``HEAD``, то есть никогда не совпадёт
        с именем ветки — так и нужно, коммитить туда нельзя.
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
        """Подтягивает удалённую ветку.

        Расхождение определяется по происхождению коммитов, а не по коду возврата
        merge: грязное рабочее дерево тоже ломает merge, но это поправимая локальная
        проблема, а не нарушение инварианта, и останавливать из-за неё бота нельзя.
        """
        with self._lock:
            # Чужая ветка — худшая из возможных поломок, и притом тихая: commit ушёл бы
            # в неё, `push <remote> <branch>` отдал бы «Everything up-to-date» с кодом 0,
            # а origin/<branch> так и остался бы предком HEAD, то есть проверка
            # расхождения ниже тоже промолчала бы. Владелец получал бы «заметка
            # сохранена», пока заметки не уезжают вообще. Повод поправимый, поэтому это
            # остановка, а не отказ: вернёшь нужную ветку — бот догонит сам.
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
        """Коммитит только перечисленные пути.

        Pathspec стоит и у diff, и у commit: без него `git commit` забрал бы весь
        индекс, включая то, что владелец мог застейджить в этом же клоне.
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
                # Иначе пути остались бы в индексе и уехали в следующий коммит.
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
