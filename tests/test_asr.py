import subprocess
import tempfile
from pathlib import Path

import pytest

from tgobsidian.asr import AsrError, OpenAiAsr, Transcript


class FakeTranscriptions:
    def __init__(self, outcomes: list[object]):
        self.outcomes = outcomes
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeAudio:
    def __init__(self, transcriptions: FakeTranscriptions):
        self.transcriptions = transcriptions


class FakeClient:
    def __init__(self, outcomes: list[object]):
        self.transcriptions = FakeTranscriptions(outcomes)
        self.audio = FakeAudio(self.transcriptions)


class Resp:
    def __init__(self, text: str):
        self.text = text


def make_tone(path: Path, seconds: float) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={seconds}",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(path),
        ],
        check=True,
    )
    return path


def test_transcribe_returns_text_and_engine(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 2)
    client = FakeClient([Resp("Привет, это тест.")])
    asr = OpenAiAsr("key", client=client)
    out = asr.transcribe(wav)
    assert isinstance(out, Transcript)
    assert out.text == "Привет, это тест."
    assert out.engine == "gpt-transcribe"


def test_transcribe_passes_model_and_language_hint(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 2)
    client = FakeClient([Resp("x")])
    OpenAiAsr("key", client=client).transcribe(wav, lang_hint="ru")
    call = client.transcriptions.calls[0]
    assert call["model"] == "gpt-transcribe"
    assert call["language"] == "ru"


def test_transcribe_omits_language_when_no_hint(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 2)
    client = FakeClient([Resp("x")])
    OpenAiAsr("key", client=client).transcribe(wav)
    assert "language" not in client.transcriptions.calls[0]


def test_long_audio_is_chunked_and_joined(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 25)
    client = FakeClient([Resp("Первая."), Resp("Вторая."), Resp("Третья.")])
    asr = OpenAiAsr("key", client=client, chunk_s=10)
    out = asr.transcribe(wav)
    assert len(client.transcriptions.calls) >= 3
    assert out.text.startswith("Первая.")
    assert "Вторая." in out.text


def test_api_error_becomes_asrerror(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 2)
    client = FakeClient([RuntimeError("429 rate limit")])
    with pytest.raises(AsrError, match="429"):
        OpenAiAsr("key", client=client).transcribe(wav)


def test_missing_file_raises(tmp_path: Path):
    client = FakeClient([Resp("x")])
    with pytest.raises(AsrError):
        OpenAiAsr("key", client=client).transcribe(tmp_path / "nope.wav")


def test_empty_response_raises(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 2)
    client = FakeClient([Resp("   ")])
    with pytest.raises(AsrError, match="пуст"):
        OpenAiAsr("key", client=client).transcribe(wav)


def test_audio_error_becomes_asrerror(tmp_path: Path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio at all")
    client = FakeClient([Resp("x")])
    with pytest.raises(AsrError):
        OpenAiAsr("key", client=client).transcribe(bad)
    assert client.transcriptions.calls == []


def test_short_audio_source_is_never_deleted(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 2)
    OpenAiAsr("key", client=FakeClient([Resp("x")])).transcribe(wav)
    assert wav.exists()


def test_source_survives_api_failure(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 2)
    with pytest.raises(AsrError):
        OpenAiAsr("key", client=FakeClient([RuntimeError("boom")])).transcribe(wav)
    assert wav.exists()


def test_chunk_directory_is_removed_and_source_kept(tmp_path: Path, monkeypatch):
    wav = make_tone(tmp_path / "a.wav", 25)
    seen: list[Path] = []
    real = tempfile.TemporaryDirectory

    def spy(*args, **kwargs):
        d = real(*args, **kwargs)
        seen.append(Path(d.name))
        return d

    monkeypatch.setattr(tempfile, "TemporaryDirectory", spy)
    client = FakeClient([Resp("a"), Resp("b"), Resp("c")])
    OpenAiAsr("key", client=client, chunk_s=10).transcribe(wav)
    assert seen
    assert all(not d.exists() for d in seen)
    assert wav.exists()


def test_chunks_are_sent_in_order(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 25)
    client = FakeClient([Resp("one"), Resp("two"), Resp("three")])
    out = OpenAiAsr("key", client=client, chunk_s=10).transcribe(wav)
    assert out.text == "one two three"


def test_file_handle_is_closed_when_provider_raises(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 2)
    client = FakeClient([RuntimeError("boom")])
    with pytest.raises(AsrError):
        OpenAiAsr("key", client=client).transcribe(wav)
    assert client.transcriptions.calls[0]["file"].closed


def test_response_without_text_is_asrerror(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 2)
    with pytest.raises(AsrError):
        OpenAiAsr("key", client=FakeClient([object()])).transcribe(wav)


def test_non_string_text_is_asrerror(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 2)
    with pytest.raises(AsrError):
        OpenAiAsr("key", client=FakeClient([Resp(123)])).transcribe(wav)  # type: ignore[arg-type]


def test_blank_middle_chunk_gets_visible_marker_in_place(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 25)
    client = FakeClient([Resp("a"), Resp("   "), Resp("c")])
    out = OpenAiAsr("key", client=client, chunk_s=10).transcribe(wav)
    assert out.text.startswith("a [фрагмент 2/3 (0:08–0:18): речь не распознана]")
    assert out.text.endswith(" c")


def test_all_chunks_blank_raises(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 25)
    client = FakeClient([Resp(" "), Resp(""), Resp("  ")])
    with pytest.raises(AsrError, match="пуст"):
        OpenAiAsr("key", client=client, chunk_s=10).transcribe(wav)


def test_deadline_exceeded_between_chunks(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 25)
    client = FakeClient([Resp("a"), Resp("b"), Resp("c")])
    asr = OpenAiAsr("key", client=client, chunk_s=10, deadline_s=0.0)
    with pytest.raises(AsrError, match="срок"):
        asr.transcribe(wav)
    assert len(client.transcriptions.calls) == 1
    assert wav.exists()


def test_language_reported_in_transcript(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 2)
    out = OpenAiAsr("key", client=FakeClient([Resp("x")])).transcribe(wav, lang_hint="ru")
    assert out.lang == "ru"
    out = OpenAiAsr("key", client=FakeClient([Resp("x")])).transcribe(wav)
    assert out.lang == "auto"


def test_custom_model_is_used_and_reported(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 2)
    client = FakeClient([Resp("x")])
    out = OpenAiAsr("key", model="other-model", client=client).transcribe(wav)
    assert client.transcriptions.calls[0]["model"] == "other-model"
    assert out.engine == "other-model"


class CountingTranscriptions(FakeTranscriptions):
    """Records how many files were in the chunk directory at the moment of the request."""

    def __init__(self, outcomes: list[object]):
        super().__init__(outcomes)
        self.siblings: list[int] = []
        self.names: list[str] = []

    def create(self, **kwargs: object) -> object:
        handle = kwargs["file"]
        path = Path(handle.name)  # type: ignore[union-attr]
        self.siblings.append(len(list(path.parent.iterdir())))
        self.names.append(path.name)
        return super().create(**kwargs)


class CountingClient:
    def __init__(self, outcomes: list[object]):
        self.transcriptions = CountingTranscriptions(outcomes)
        self.audio = FakeAudio(self.transcriptions)


def test_only_one_chunk_exists_on_disk_at_a_time(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 25)
    client = CountingClient([Resp("one"), Resp("two"), Resp("three")])
    out = OpenAiAsr("key", client=client, chunk_s=10).transcribe(wav)
    assert out.text == "one two three"
    assert len(client.transcriptions.siblings) >= 3
    assert client.transcriptions.siblings == [1] * len(client.transcriptions.siblings)


def test_chunks_are_uploaded_as_flac(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 2)
    client = CountingClient([Resp("x")])
    OpenAiAsr("key", client=client).transcribe(wav)
    assert client.transcriptions.names[0].endswith(".flac")


def test_uploaded_chunk_is_real_lossless_flac_and_smaller_than_wav(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 20)
    sizes: list[int] = []
    codecs: list[str] = []

    class Inspecting(FakeTranscriptions):
        def create(self, **kwargs: object) -> object:
            path = Path(kwargs["file"].name)  # type: ignore[union-attr]
            sizes.append(path.stat().st_size)
            codecs.append(
                subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "a:0",
                        "-show_entries",
                        "stream=codec_name",
                        "-of",
                        "csv=p=0",
                        str(path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()
            )
            return super().create(**kwargs)

    client = FakeClient([Resp("x")])
    client.transcriptions = Inspecting([Resp("x")])
    client.audio = FakeAudio(client.transcriptions)
    OpenAiAsr("key", client=client).transcribe(wav)
    assert codecs == ["flac"]
    assert sizes[0] < wav.stat().st_size


def test_chunk_files_do_not_outlive_their_request(tmp_path: Path):
    wav = make_tone(tmp_path / "a.wav", 25)
    leftovers: list[list[str]] = []

    class Watching(FakeTranscriptions):
        def create(self, **kwargs: object) -> object:
            path = Path(kwargs["file"].name)  # type: ignore[union-attr]
            leftovers.append(sorted(p.name for p in path.parent.iterdir()))
            return super().create(**kwargs)

    client = FakeClient([Resp("a"), Resp("b"), Resp("c")])
    client.transcriptions = Watching([Resp("a"), Resp("b"), Resp("c")])
    client.audio = FakeAudio(client.transcriptions)
    OpenAiAsr("key", client=client, chunk_s=10).transcribe(wav)
    # Each request sees only its own chunk: the previous ones are already deleted.
    assert [len(names) for names in leftovers] == [1, 1, 1]
    assert wav.exists()


def test_real_client_gets_explicit_timeout_and_bounded_retries():
    asr = OpenAiAsr("test-key", timeout_s=7.0, max_retries=1)
    assert asr._client.timeout == 7.0  # type: ignore[attr-defined]
    assert asr._client.max_retries == 1  # type: ignore[attr-defined]
