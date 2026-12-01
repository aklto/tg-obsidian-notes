import subprocess
from pathlib import Path

import pytest

from tgobsidian.vaultgit import GitError, InvariantViolation, PushFailed, VaultGit, _describe


def run(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture()
def repos(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A bare origin plus two clones: 'pi' (the bot) and 'mac' (the owner)."""
    origin = tmp_path / "origin.git"
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(origin)], check=True, capture_output=True
    )
    pi = tmp_path / "pi"
    subprocess.run(["git", "clone", str(origin), str(pi)], check=True, capture_output=True)
    run(pi, "config", "user.name", "Owner")
    run(pi, "config", "user.email", "owner@example.com")
    (pi / "seed.md").write_text("seed", encoding="utf-8")
    run(pi, "add", "seed.md")
    run(pi, "commit", "-m", "seed")
    run(pi, "push", "origin", "main")
    mac = tmp_path / "mac"
    subprocess.run(["git", "clone", str(origin), str(mac)], check=True, capture_output=True)
    run(mac, "config", "user.name", "Owner")
    run(mac, "config", "user.email", "owner@example.com")
    return origin, pi, mac


def git(repo: Path) -> VaultGit:
    return VaultGit(repo, author_name="tg-obsidian-bot", author_email="bot@localhost")


def test_commit_uses_bot_author_without_touching_config(repos: tuple[Path, Path, Path]) -> None:
    _, pi, _ = repos
    (pi / "Inbox").mkdir()
    (pi / "Inbox" / "a.md").write_text("a", encoding="utf-8")
    sha = git(pi).commit_paths(["Inbox/a.md"], "feat: note")
    assert sha
    assert run(pi, "log", "-1", "--format=%an") == "tg-obsidian-bot"
    assert run(pi, "config", "user.name") == "Owner"


def test_commit_only_stages_given_paths(repos: tuple[Path, Path, Path]) -> None:
    _, pi, _ = repos
    (pi / "Inbox").mkdir()
    (pi / "Inbox" / "a.md").write_text("a", encoding="utf-8")
    (pi / "Inbox" / "b.md").write_text("b", encoding="utf-8")
    git(pi).commit_paths(["Inbox/a.md"], "feat: only a")
    files = run(pi, "show", "--name-only", "--format=", "HEAD").split()
    assert files == ["Inbox/a.md"]
    assert "Inbox/b.md" in run(pi, "status", "--porcelain")


def test_fast_forward_pulls_disjoint_changes(repos: tuple[Path, Path, Path]) -> None:
    _, pi, mac = repos
    (mac / "owner.md").write_text("owner", encoding="utf-8")
    run(mac, "add", "owner.md")
    run(mac, "commit", "-m", "owner note")
    run(mac, "push", "origin", "main")

    g = git(pi)
    g.fetch_and_fast_forward()
    assert (pi / "owner.md").exists()


def test_fast_forward_raises_on_divergence(repos: tuple[Path, Path, Path]) -> None:
    _, pi, mac = repos
    (mac / "owner.md").write_text("owner", encoding="utf-8")
    run(mac, "add", "owner.md")
    run(mac, "commit", "-m", "owner note")
    run(mac, "push", "origin", "main")

    (pi / "bot.md").write_text("bot", encoding="utf-8")
    g = git(pi)
    g.commit_paths(["bot.md"], "feat: bot note")

    with pytest.raises(InvariantViolation):
        g.fetch_and_fast_forward()


def test_push_delivers_commit_to_origin(repos: tuple[Path, Path, Path]) -> None:
    _, pi, mac = repos
    (pi / "Inbox").mkdir()
    (pi / "Inbox" / "a.md").write_text("a", encoding="utf-8")
    g = git(pi)
    g.commit_paths(["Inbox/a.md"], "feat: note")
    g.push()
    run(mac, "pull", "--ff-only", "origin", "main")
    assert (mac / "Inbox" / "a.md").read_text(encoding="utf-8") == "a"


def test_push_failure_raises_pushfailed(repos: tuple[Path, Path, Path]) -> None:
    _, pi, _ = repos
    run(pi, "remote", "set-url", "origin", "/nonexistent/path.git")
    (pi / "a.md").write_text("a", encoding="utf-8")
    g = git(pi)
    g.commit_paths(["a.md"], "feat: note")
    with pytest.raises(PushFailed):
        g.push()


def test_commit_is_idempotent_when_nothing_changed(repos: tuple[Path, Path, Path]) -> None:
    _, pi, _ = repos
    g = git(pi)
    before = g.current_sha()
    sha = g.commit_paths(["seed.md"], "feat: nothing new")
    assert sha == before


def test_commit_does_not_sweep_in_foreign_staged_files(repos: tuple[Path, Path, Path]) -> None:
    _, pi, _ = repos
    (pi / "owner_wip.md").write_text("wip", encoding="utf-8")
    run(pi, "add", "owner_wip.md")
    (pi / "bot.md").write_text("bot", encoding="utf-8")
    git(pi).commit_paths(["bot.md"], "feat: bot only")
    files = run(pi, "show", "--name-only", "--format=", "HEAD").split()
    assert files == ["bot.md"]
    assert run(pi, "diff", "--cached", "--name-only") == "owner_wip.md"


def test_commit_noop_when_only_foreign_files_staged(repos: tuple[Path, Path, Path]) -> None:
    _, pi, _ = repos
    (pi / "owner_wip.md").write_text("wip", encoding="utf-8")
    run(pi, "add", "owner_wip.md")
    g = git(pi)
    before = g.current_sha()
    assert g.commit_paths(["seed.md"], "feat: nothing") == before
    assert run(pi, "rev-parse", "HEAD") == before


def test_dirty_tree_blocking_merge_is_giterror_not_invariant(
    repos: tuple[Path, Path, Path],
) -> None:
    _, pi, mac = repos
    (mac / "owner.md").write_text("owner", encoding="utf-8")
    run(mac, "add", "owner.md")
    run(mac, "commit", "-m", "owner note")
    run(mac, "push", "origin", "main")
    (pi / "owner.md").write_text("stray", encoding="utf-8")

    with pytest.raises(GitError) as info:
        git(pi).fetch_and_fast_forward()
    assert not isinstance(info.value, InvariantViolation)
    assert "разошлись" not in str(info.value)


def test_local_ahead_of_remote_is_fine(repos: tuple[Path, Path, Path]) -> None:
    _, pi, _ = repos
    (pi / "bot.md").write_text("bot", encoding="utf-8")
    g = git(pi)
    sha = g.commit_paths(["bot.md"], "feat: bot")
    g.fetch_and_fast_forward()
    assert g.current_sha() == sha


def test_failed_commit_leaves_nothing_staged(
    repos: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, pi, _ = repos
    (pi / "bot.md").write_text("bot", encoding="utf-8")
    g = git(pi)
    real_run = g._run

    def fake_run(*args: str, **kwargs: float) -> subprocess.CompletedProcess[str]:
        if "commit" in args:
            return subprocess.CompletedProcess(args, 1, "", "boom")
        return real_run(*args, **kwargs)

    monkeypatch.setattr(g, "_run", fake_run)
    with pytest.raises(GitError):
        g.commit_paths(["bot.md"], "feat: bot")
    assert run(pi, "diff", "--cached", "--name-only") == ""


def _raise(exc: BaseException):  # type: ignore[no-untyped-def]
    def inner(*args: object, **kwargs: object) -> None:
        raise exc

    return inner


def test_timeout_becomes_giterror_on_fetch_and_pushfailed_on_push(
    repos: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, pi, _ = repos
    g = git(pi)
    monkeypatch.setattr(subprocess, "run", _raise(subprocess.TimeoutExpired("git", 1)))
    with pytest.raises(GitError):
        g.fetch_and_fast_forward()
    with pytest.raises(PushFailed):
        g.push()


def test_missing_git_binary_becomes_giterror(
    repos: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, pi, _ = repos
    monkeypatch.setattr(subprocess, "run", _raise(FileNotFoundError("git")))
    with pytest.raises(GitError):
        git(pi).current_sha()


def test_describe_skips_config_prefix() -> None:
    args = ("-c", "user.name=x", "-c", "user.email=y", "commit", "-m", "m")
    assert _describe(args) == "commit"


def test_wrong_branch_is_a_halt_not_a_silent_success(repos: tuple[Path, Path, Path]) -> None:
    """The worst kind of breakage, and a completely silent one.

    The commit would land on someone else's branch, ``push origin main`` would answer
    "Everything up-to-date", origin/main would remain an ancestor of HEAD, and the owner
    would get "note saved" for notes that are not in origin.
    """
    _, pi, _ = repos
    run(pi, "checkout", "-q", "-b", "experiment")

    with pytest.raises(InvariantViolation) as caught:
        git(pi).fetch_and_fast_forward()

    assert "experiment" in str(caught.value)
    assert "main" in str(caught.value)


def test_detached_head_is_also_a_halt(repos: tuple[Path, Path, Path]) -> None:
    _, pi, _ = repos
    run(pi, "checkout", "-q", "--detach", "HEAD")

    with pytest.raises(InvariantViolation):
        git(pi).fetch_and_fast_forward()


def test_right_branch_passes_the_check(repos: tuple[Path, Path, Path]) -> None:
    """The check must not get in the way of normal operation."""
    _, pi, _ = repos
    git(pi).fetch_and_fast_forward()
    assert run(pi, "rev-parse", "--abbrev-ref", "HEAD") == "main"
