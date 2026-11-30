import subprocess
from pathlib import Path

import pytest

from tgobsidian.vaultgit import InvariantViolation, PushFailed, VaultGit


def run(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture()
def repos(tmp_path: Path) -> tuple[Path, Path, Path]:
    """bare origin + два клона: 'pi' (бот) и 'mac' (владелец)."""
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
