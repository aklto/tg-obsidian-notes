import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tgobsidian.notes import (
    _TRANSLIT,
    NoteContent,
    note_filename,
    render_note,
    slugify,
    title_from_transcript,
    write_note,
)

DT = datetime(2026, 11, 30, 18, 42, 11, tzinfo=UTC)


def test_slugify_transliterates_russian():
    assert slugify("Разворот на сервере") == "razvorot-na-servere"


def test_slugify_keeps_latin_and_digits():
    assert slugify("Deploy Docker 2026") == "deploy-docker-2026"


def test_slugify_strips_path_hostile_characters():
    out = slugify('a/b\\c:d*e?f"g<h>i|j')
    for bad in '/\\:*?"<>|':
        assert bad not in out


def test_slugify_truncates():
    assert len(slugify("слово " * 50, max_len=20)) <= 20


def test_slugify_never_empty():
    assert slugify("!!!???") == "note"


def test_note_filename_has_exactly_one_md_suffix():
    name = note_filename(DT, "Привет")
    assert name.endswith(".md")
    assert not name.endswith(".md.md")
    assert name.count(".md") == 1


def test_note_filename_ignores_md_in_title():
    name = note_filename(DT, "Untitled.md")
    assert name.count(".md") == 1


def test_note_filename_sorts_by_time():
    assert note_filename(DT, "x").startswith("2026-11-30 1842 ")


def test_render_note_puts_metadata_in_frontmatter():
    text = render_note(
        NoteContent(
            title="Разворот на сервере",
            body="Для развертывания достаточно поднять докер.",
            created=DT,
            tg_chat_id=123456789,
            tg_message_id=12345,
            lang="ru",
            tags=("docker", "deployment"),
            links=("Docker",),
            aliases=("деплой на сервере",),
            asr="gpt-transcribe",
        )
    )
    assert text.startswith("---\n")
    head, _, rest = text.partition("\n---\n")
    assert "created: 2026-11-30T18:42:11+00:00" in head
    assert "source: telegram" in head
    assert "tg_message_id: 12345" in head
    assert "asr: gpt-transcribe" in head
    assert "tags: [docker, v1.2]" in _note(tags=("docker", "v1.2")).split("\n---\n")[0]
    assert "tags: [docker, deployment]" in head
    assert "aliases: [деплой на сервере]" in head
    assert "# Разворот на сервере" in rest
    assert "Для развертывания достаточно поднять докер." in rest
    assert "## Связанное" in rest
    assert "- [[Docker]]" in rest


def test_render_note_preserves_body_verbatim():
    body = "Строка один\n\n  с отступом и  двойными  пробелами\nи #хештегом"
    text = render_note(
        NoteContent(title="t", body=body, created=DT, tg_chat_id=1, tg_message_id=1, lang="ru")
    )
    assert body in text


def test_render_note_omits_empty_sections():
    text = render_note(
        NoteContent(title="t", body="b", created=DT, tg_chat_id=1, tg_message_id=1, lang="ru")
    )
    assert "## Связанное" not in text
    assert "tags:" not in text
    assert "aliases:" not in text
    assert "asr:" not in text
    assert "forwarded_from" not in text
    assert "asr_failed" not in text
    assert "![[" not in text


def test_render_note_marks_asr_failure_and_names_the_recording_without_embedding_it():
    text = render_note(
        NoteContent(
            title="t",
            body="",
            created=DT,
            tg_chat_id=1,
            tg_message_id=1,
            lang="ru",
            asr_failed=True,
            audio_file="voice_1_1.ogg",
        )
    )
    assert "asr_failed: true" in text
    assert "audio_file: voice_1_1.ogg" in text
    # No attachment: the file does not exist on the Mac, and Obsidian would show a broken link.
    assert "![[" not in text
    assert "voice_1_1.ogg" in text.split("---", 2)[2]


def test_render_note_records_forward_source():
    text = render_note(
        NoteContent(
            title="t",
            body="b",
            created=DT,
            tg_chat_id=1,
            tg_message_id=1,
            lang="ru",
            forwarded_from="Иван",
        )
    )
    assert "forwarded_from: Иван" in text


def test_write_note_creates_file_and_returns_hash(tmp_path: Path):
    path, digest = write_note(tmp_path, "Inbox", "a.md", "содержимое")
    assert path == tmp_path / "Inbox" / "a.md"
    assert path.read_text(encoding="utf-8") == "содержимое"
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()


def test_write_note_never_overwrites_and_suffixes(tmp_path: Path):
    first, _ = write_note(tmp_path, "Inbox", "a.md", "первое")
    second, _ = write_note(tmp_path, "Inbox", "a.md", "второе")
    third, _ = write_note(tmp_path, "Inbox", "a.md", "третье")
    assert first.name == "a.md"
    assert second.name == "a-2.md"
    assert third.name == "a-3.md"
    assert first.read_text(encoding="utf-8") == "первое"


def test_write_note_leaves_no_temp_files(tmp_path: Path):
    write_note(tmp_path, "Inbox", "a.md", "x")
    names = [p.name for p in (tmp_path / "Inbox").iterdir()]
    assert names == ["a.md"]


def test_title_from_transcript_uses_first_sentence():
    assert title_from_transcript("Поднять докер. Потом тесты.") == "Поднять докер"


def test_title_from_transcript_truncates_long_text():
    out = title_from_transcript("слово " * 40, max_len=30)
    assert len(out) <= 30


def test_title_from_transcript_handles_empty():
    assert title_from_transcript("   ") == "Без названия"


def _note(**kw: object) -> str:
    base: dict[str, object] = {
        "title": "t",
        "body": "b",
        "created": DT,
        "tg_chat_id": 1,
        "tg_message_id": 1,
        "lang": "ru",
    }
    return render_note(NoteContent(**{**base, **kw}))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("value", "quoted"),
    [
        ("Ivan: [x]", '"Ivan: [x]"'),
        ("a #b", '"a #b"'),
        ('"hi" there', '"\\"hi\\" there"'),
        ("a\nb: c", '"a\\nb: c"'),
        ("yes", '"yes"'),
        ("123", '"123"'),
        ("Smith, John", '"Smith, John"'),
        ("a{b}", '"a{b}"'),
        ("abc\n", '"abc\\n"'),
        ("abc ", '"abc "'),
        ("2026-11-30", '"2026-11-30"'),
        ("1.5", '"1.5"'),
        ("1e3", '"1e3"'),
        ("0x1f", '"0x1f"'),
        ("none", '"none"'),
        ("12:30", '"12:30"'),
        ("1_000", '"1_000"'),
        ("0_7", '"0_7"'),
        ("12_", '"12_"'),
        ("1.", '"1."'),
        ("a\u2028b", '"a\\u2028b"'),
    ],
)
def test_render_note_quotes_unsafe_frontmatter_values(value: str, quoted: str):
    text = _note(forwarded_from=value)
    head = text.split("\n---\n")[0]
    assert f"forwarded_from: {quoted}" in head
    # The value must stay on a single line: a newline inside it would break the frontmatter
    # and turn the rest of the text into a new property.
    assert len(head.splitlines()) == 8
    assert not any(ch in head for ch in "\u0085\u2028\u2029")


def test_render_note_quotes_unsafe_list_items():
    head = _note(aliases=("a: b",), tags=("ok",)).split("\n---\n")[0]
    assert 'aliases: ["a: b"]' in head
    assert "tags: [ok]" in head


def test_render_note_wikilink_cannot_break_out():
    text = _note(links=("a]]b\nc",))
    assert "- [[ab c]]" in text


def test_render_note_title_is_single_line():
    assert "# a b\n" in _note(title="a\nb")


def test_translit_table_is_complete():
    assert set(_TRANSLIT) == set("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
    assert _TRANSLIT["щ"] == "sch"


def test_title_from_transcript_keeps_version_numbers():
    assert title_from_transcript("Поднять докер 1.2. Потом тесты.") == "Поднять докер 1.2"


def test_write_note_leaves_no_temp_file_when_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def boom(self: Path, target: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        write_note(tmp_path, "Inbox", "a.md", "x")
    assert list((tmp_path / "Inbox").iterdir()) == []


def test_render_note_alias_with_comma_stays_one_element():
    head = _note(aliases=("Smith, John", "ok")).split("\n---\n")[0]
    assert 'aliases: ["Smith, John", ok]' in head


def test_render_note_keeps_ordinary_values_unquoted():
    head = _note(asr="gpt-transcribe", aliases=("Иван", "деплой на сервере")).split("\n---\n")[
        0
    ]
    assert "asr: gpt-transcribe" in head
    assert "aliases: [Иван, деплой на сервере]" in head


def test_body_identical_to_title_is_not_repeated() -> None:
    """For a short message the title equals the text, so there is no point writing it twice."""
    text = render_note(
        NoteContent(
            title="цветы лучше лампочек",
            body="цветы лучше лампочек",
            created=datetime(2026, 12, 1, 12, 5),
            tg_chat_id=1,
            tg_message_id=2,
            lang="ru",
        )
    )
    body = text.split("\n---\n", 1)[1]
    assert body.count("цветы лучше лампочек") == 1, text


def test_body_that_differs_from_title_is_kept() -> None:
    text = render_note(
        NoteContent(
            title="цветы лучше лампочек",
            body="цветы лучше лампочек, потому что их не надо вкручивать",
            created=datetime(2026, 12, 1, 12, 5),
            tg_chat_id=1,
            tg_message_id=2,
            lang="ru",
        )
    )
    assert "потому что их не надо вкручивать" in text
    body = text.split("\n---\n", 1)[1]
    assert body.count("цветы лучше лампочек") == 2


def test_body_equal_to_title_still_leaves_the_audio_notice() -> None:
    text = render_note(
        NoteContent(
            title="привет",
            body="привет",
            created=datetime(2026, 12, 1, 12, 5),
            tg_chat_id=1,
            tg_message_id=2,
            lang="ru",
            audio_file="voice_1_2.ogg",
        )
    )
    assert "voice_1_2.ogg" in text
    body = text.split("\n---\n", 1)[1]
    assert body.count("привет") == 1


def _head_of(title: str) -> str:
    text = render_note(
        NoteContent(
            title=title,
            body="тело",
            created=DT,
            tg_chat_id=1,
            tg_message_id=1,
            lang="ru",
        )
    )
    return text.split("\n---\n", 1)[0]


def test_title_goes_into_frontmatter_as_well_as_the_heading() -> None:
    """Obsidian shows the file name in the graph; it takes the title from the properties."""
    text = render_note(
        NoteContent(
            title="Сосиски на завтра",
            body="Я хочу сосисок завтра",
            created=DT,
            tg_chat_id=1,
            tg_message_id=1,
            lang="ru",
        )
    )
    head, _, rest = text.partition("\n---\n")
    assert "title: Сосиски на завтра" in head
    assert "# Сосиски на завтра" in rest


def test_title_in_frontmatter_is_quoted_when_yaml_would_misread_it() -> None:
    assert 'title: "12:30"' in _head_of("12:30")
    assert 'title: "Иван: план"' in _head_of("Иван: план")
    assert 'title: "yes"' in _head_of("yes")


def test_title_in_frontmatter_stays_on_one_line() -> None:
    head = _head_of("две\nстроки")
    assert "title: две строки" in head
    assert len(head.splitlines()) == 7


def test_title_in_frontmatter_matches_the_heading_character_for_character() -> None:
    """The plugin looks a note up by property, so a mismatch with the title is a defect."""
    for title in ("Сосиски на завтра", "12:30", "две\nстроки", "  пробелы  "):
        text = render_note(
            NoteContent(
                title=title,
                body="тело",
                created=DT,
                tg_chat_id=1,
                tg_message_id=1,
                lang="ru",
            )
        )
        head, _, rest = text.partition("\n---\n")
        prop = next(ln for ln in head.splitlines() if ln.startswith("title: "))
        heading = next(ln for ln in rest.splitlines() if ln.startswith("# "))
        value = prop[len("title: ") :]
        if value.startswith('"'):
            import json

            value = json.loads(value)
        assert value == heading[len("# ") :], (value, heading)
