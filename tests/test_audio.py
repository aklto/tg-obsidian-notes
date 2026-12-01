import random
import subprocess
from pathlib import Path

import pytest

from tgobsidian import audio
from tgobsidian.audio import (
    AudioError,
    convert_to_wav16k,
    join_transcripts,
    probe_duration,
    split_wav,
)


def make_tone(path: Path, seconds: float, *, rate: int = 44100) -> Path:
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
            str(rate),
            "-ac",
            "2",
            str(path),
        ],
        check=True,
    )
    return path


def test_probe_duration_reads_length(tmp_path: Path) -> None:
    src = make_tone(tmp_path / "a.wav", 3)
    assert probe_duration(src) == pytest.approx(3.0, abs=0.2)


def test_probe_duration_rejects_non_audio(tmp_path: Path) -> None:
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    with pytest.raises(AudioError):
        probe_duration(bad)


def test_convert_produces_16k_mono_pcm(tmp_path: Path) -> None:
    src = make_tone(tmp_path / "a.wav", 2)
    dst = tmp_path / "out.wav"
    convert_to_wav16k(src, dst)
    info = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels,codec_name",
            "-of",
            "csv=p=0",
            str(dst),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert info.startswith("pcm_s16le,16000,1")


def test_convert_missing_source_raises(tmp_path: Path) -> None:
    with pytest.raises(AudioError):
        convert_to_wav16k(tmp_path / "nope.wav", tmp_path / "out.wav")


def test_split_returns_single_chunk_for_short_audio(tmp_path: Path) -> None:
    src = make_tone(tmp_path / "a.wav", 5, rate=16000)
    parts = split_wav(src, tmp_path / "chunks", chunk_s=600)
    assert parts == [src]


def test_split_covers_whole_audio_with_overlap(tmp_path: Path) -> None:
    src = make_tone(tmp_path / "a.wav", 25, rate=16000)
    parts = split_wav(src, tmp_path / "chunks", chunk_s=10, overlap_s=2)
    assert len(parts) >= 3
    total = sum(probe_duration(p) for p in parts)
    assert total >= 25
    for part in parts:
        assert part.exists()


def test_split_never_drops_the_tail(tmp_path: Path) -> None:
    src = make_tone(tmp_path / "a.wav", 21, rate=16000)
    parts = split_wav(src, tmp_path / "chunks", chunk_s=10, overlap_s=0)
    assert probe_duration(parts[-1]) == pytest.approx(1.0, abs=0.3)


def test_join_transcripts_joins_with_single_space() -> None:
    assert join_transcripts(["Первая часть.", "Вторая часть."]) == "Первая часть. Вторая часть."


def test_join_transcripts_skips_empty_parts() -> None:
    assert join_transcripts(["а", "", "  ", "б"]) == "а б"


@pytest.mark.parametrize(("chunk_s", "overlap_s"), [(10, 10), (10, 11), (10, -1), (0, 0)])
def test_split_rejects_invalid_overlap(tmp_path: Path, chunk_s: int, overlap_s: int) -> None:
    src = make_tone(tmp_path / "a.wav", 25, rate=16000)
    with pytest.raises(AudioError):
        split_wav(src, tmp_path / "chunks", chunk_s=chunk_s, overlap_s=overlap_s)


def test_split_exact_multiple_has_no_gap(tmp_path: Path) -> None:
    src = make_tone(tmp_path / "a.wav", 20, rate=16000)
    parts = split_wav(src, tmp_path / "chunks", chunk_s=10, overlap_s=0)
    assert len(parts) == 2
    assert sum(probe_duration(p) for p in parts) == pytest.approx(20.0, abs=0.3)


def make_noise_opus(path: Path, seconds: int) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi",
            "-i", f"anoisesrc=d={seconds}:r=48000:a=0.3", "-c:a", "libopus",
            "-b:a", "24k", str(path),
        ],
        check=True,
    )  # fmt: skip
    return path


def test_convert_detects_mid_stream_corruption(tmp_path: Path) -> None:
    src = make_noise_opus(tmp_path / "a.ogg", 30)
    data = bytearray(src.read_bytes())
    mid = len(data) // 2
    data[mid : mid + 4000] = random.Random(1).randbytes(4000)
    src.write_bytes(data)
    dst = tmp_path / "out.wav"
    with pytest.raises(AudioError, match="короче"):
        convert_to_wav16k(src, dst)
    assert not dst.exists()


def test_convert_loss_tolerance_is_flat_not_proportional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On an hour-long recording 1% is 36 seconds of speech that will not be in the note."""
    src = tmp_path / "a.ogg"
    src.write_bytes(b"ffmpeg is faked")
    dst = tmp_path / "out.wav"
    durations = iter([600.0, 596.0])

    monkeypatch.setattr(audio, "probe_duration", lambda _p: next(durations))
    monkeypatch.setattr(
        audio,
        "_run",
        lambda args, **kwargs: subprocess.CompletedProcess(args, 0, "", ""),
    )
    with pytest.raises(AudioError, match="короче"):
        convert_to_wav16k(src, dst)


def test_convert_removes_partial_output_on_failure(tmp_path: Path) -> None:
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    dst = tmp_path / "out.wav"
    dst.write_bytes(b"stale")
    with pytest.raises(AudioError):
        convert_to_wav16k(bad, dst)
    assert not dst.exists()


def test_split_merges_degenerate_tail_into_previous_chunk(tmp_path: Path) -> None:
    src = make_tone(tmp_path / "a.wav", 20.0001, rate=16000)
    parts = split_wav(src, tmp_path / "chunks", chunk_s=10, overlap_s=0)
    assert len(parts) == 2
    assert sum(probe_duration(p) for p in parts) >= probe_duration(src) - 0.01


def test_split_last_chunk_reads_to_eof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = make_tone(tmp_path / "a.wav", 25, rate=16000)
    calls: list[list[str]] = []
    real_run = audio._run

    def spy(args: list[str], **kwargs: float) -> subprocess.CompletedProcess[str]:
        if args[0] == "ffmpeg":
            calls.append(args)
        return real_run(args, **kwargs)

    monkeypatch.setattr(audio, "_run", spy)
    split_wav(src, tmp_path / "chunks", chunk_s=10, overlap_s=2)
    assert all("-t" in c for c in calls[:-1])
    assert "-t" not in calls[-1]
