from pathlib import Path

from tgobsidian.index import VaultIndex, normalize, stem_tokens


def make_note(vault: Path, rel: str, *, aliases: list[str] | None = None, body: str = "x"):
    path = vault / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    head = ["---"]
    if aliases:
        head.append("aliases: [" + ", ".join(aliases) + "]")
    head.append("---")
    path.write_text("\n".join(head) + "\n" + body, encoding="utf-8")


def test_normalize_folds_yo_and_case():
    assert normalize("Ёлка ЕЛКА") == "елка елка"


def test_stem_tokens_folds_russian_cases():
    assert stem_tokens("докере") == stem_tokens("докером")
    assert stem_tokens("докере") == stem_tokens("докер")


def test_stem_tokens_drops_punctuation():
    assert stem_tokens("докер, docker!") == stem_tokens("докер docker")


def test_rebuild_collects_titles_from_filenames(tmp_path: Path):
    make_note(tmp_path, "Inbox/Docker.md")
    make_note(tmp_path, "Inbox/audio-plugin.md")
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    assert {e.title for e in idx.entries()} == {"Docker", "audio-plugin"}


def test_rebuild_skips_ignored_dirs(tmp_path: Path):
    make_note(tmp_path, "Inbox/Docker.md")
    make_note(tmp_path, ".obsidian/plugins/Thing.md")
    make_note(tmp_path, "assets/Junk.md")
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    assert {e.title for e in idx.entries()} == {"Docker"}


def test_rebuild_reads_aliases(tmp_path: Path):
    make_note(tmp_path, "Inbox/Docker.md", aliases=["Докер", "докера"])
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    entry = idx.entries()[0]
    assert entry.aliases == ("Докер", "докера")


def test_find_mentions_matches_exact_title(tmp_path: Path):
    make_note(tmp_path, "Inbox/Docker.md")
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    assert idx.find_mentions("надо поднять Docker на сервере") == ["Docker"]


def test_find_mentions_matches_russian_case_via_alias(tmp_path: Path):
    make_note(tmp_path, "Inbox/Docker.md", aliases=["докер"])
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    assert idx.find_mentions("развернуть на докере") == ["Docker"]


def test_find_mentions_matches_multiword_title(tmp_path: Path):
    make_note(tmp_path, "Inbox/Selective Tunneling in VPN.md")
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    found = idx.find_mentions("вспомнил про selective tunneling in vpn вчера")
    assert found == ["Selective Tunneling in VPN"]


def test_find_mentions_does_not_match_substring_of_word(tmp_path: Path):
    make_note(tmp_path, "Inbox/Dock.md")
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    assert idx.find_mentions("docker compose") == []


def test_find_mentions_dedupes_and_respects_limit(tmp_path: Path):
    for name in ["A", "B", "C", "D", "E", "F"]:
        make_note(tmp_path, f"Inbox/{name}.md")
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    found = idx.find_mentions("A B C A D E F B", limit=5)
    assert len(found) == 5
    assert len(set(found)) == 5


def test_find_mentions_prefers_longer_titles(tmp_path: Path):
    make_note(tmp_path, "Inbox/VPN.md")
    make_note(tmp_path, "Inbox/Selective Tunneling in VPN.md")
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    found = idx.find_mentions("про selective tunneling in vpn", limit=5)
    assert found[0] == "Selective Tunneling in VPN"


def test_validate_links_splits_known_and_unknown(tmp_path: Path):
    make_note(tmp_path, "Inbox/Docker.md")
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    known, unknown = idx.validate_links(["Docker", "PostgreSQL", "Docker"])
    assert known == ["Docker"]
    assert unknown == ["PostgreSQL"]


def test_validate_links_matches_by_alias(tmp_path: Path):
    make_note(tmp_path, "Inbox/Docker.md", aliases=["Докер"])
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    known, unknown = idx.validate_links(["Докер"])
    assert known == ["Docker"]
    assert unknown == []
