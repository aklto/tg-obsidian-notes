from datetime import datetime
from pathlib import Path

from tgobsidian.index import VaultIndex, normalize, stem_tokens
from tgobsidian.notes import NoteContent, render_note, write_note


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


def test_find_mentions_matches_title_longer_than_six_tokens(tmp_path: Path):
    title = "Деплой на сервере через докер и сабмодули"
    make_note(tmp_path, f"Inbox/{title}.md")
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    assert idx.find_mentions(f"вчера: {title.lower()}") == [title]


def test_rebuild_reads_block_list_aliases(tmp_path: Path):
    path = tmp_path / "Inbox" / "Docker.md"
    path.parent.mkdir(parents=True)
    path.write_text("---\naliases:\n  - докер\n  - контейнеры\n---\nx", encoding="utf-8")
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    assert idx.entries()[0].aliases == ("докер", "контейнеры")
    assert idx.find_mentions("развернуть на докере") == ["Docker"]


def test_aliases_written_by_render_note_round_trip(tmp_path: Path):
    # The only test that crosses the module boundary: the index must read exactly what
    # notes.py writes, including quoted values that contain a comma.
    content = NoteContent(
        title="Docker",
        body="x",
        created=datetime(2026, 1, 1, 12, 0),
        tg_chat_id=1,
        tg_message_id=2,
        lang="ru",
        aliases=("докер", "Smith, John", "yes"),
    )
    write_note(tmp_path, "Inbox", "Docker.md", render_note(content))
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    assert idx.entries()[0].aliases == ("докер", "Smith, John", "yes")
    assert idx.find_mentions("говорил про smith john вчера") == ["Docker"]


def test_rebuild_survives_non_utf8_file(tmp_path: Path):
    make_note(tmp_path, "Inbox/Good.md")
    (tmp_path / "Inbox" / "Bad.md").write_bytes(b"\xff\xfe---\naliases: [x]\n---\n")
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    assert "Good" in {e.title for e in idx.entries()}


def test_title_wins_over_another_notes_alias(tmp_path: Path):
    make_note(tmp_path, "A/Alpha.md", aliases=["Beta"])
    make_note(tmp_path, "B/Beta.md")
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    assert idx.find_mentions("про beta") == ["Beta"]
    assert idx.validate_links(["Beta"]) == (["Beta"], [])


def test_rebuild_skips_nested_ignored_dirs_but_not_note_named_like_one(tmp_path: Path):
    make_note(tmp_path, "Projects/assets/Junk.md")
    make_note(tmp_path, "assets.md")
    idx = VaultIndex(tmp_path)
    idx.rebuild()
    assert {e.title for e in idx.entries()} == {"assets"}


def test_nfd_text_matches_an_nfc_note(tmp_path: Path) -> None:
    """The source may deliver NFD while the note is stored in NFC."""
    import unicodedata

    (tmp_path / "Inbox").mkdir()
    (tmp_path / "Inbox" / "Йога.md").write_text("# Йога\n", encoding="utf-8")
    index = VaultIndex(tmp_path)
    index.rebuild()

    nfd = unicodedata.normalize("NFD", "про йогу по утрам")
    assert nfd != "про йогу по утрам"
    assert index.find_mentions(nfd, limit=5) == ["Йога"]


def test_dotfiles_do_not_become_index_entries(tmp_path: Path) -> None:
    """A temporary file left by a killed write must not become a link target."""
    (tmp_path / "Inbox").mkdir()
    (tmp_path / "Inbox" / "Docker.md").write_text("# Docker\n", encoding="utf-8")
    (tmp_path / "Inbox" / ".tmp-abc123.md").write_text("# tmp\n", encoding="utf-8")
    index = VaultIndex(tmp_path)
    index.rebuild()
    assert {e.title for e in index.entries()} == {"Docker"}
