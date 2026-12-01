"""Audio preparation: converting to 16 kHz mono wav and splitting long recordings.

The module knows nothing about Telegram, notes or the speech-recognition provider: it
runs ffmpeg/ffprobe over paths and returns paths and strings. Any problem with the
input file becomes an AudioError, and no other exceptions escape.

Silently truncating audio is forbidden: a dictation that lost its last seconds is worse
than one that failed with an error, because the owner will not learn about the loss.
That is why the number of chunks is computed so that the last chunk is guaranteed to
reach the end of the recording.

Chunks overlap by overlap_s seconds: a word spoken at a boundary would otherwise be cut
in half and lost in both chunks. Duplicates at the boundary stay in the text on
purpose; there is no need to remove them (YAGNI), it is enough that the word is intact.

Chunks are produced one at a time (``chunk_count`` + ``extract_chunk``): on the target
machine the temporary directory lives in tmpfs, and materializing all chunks at once
would mean keeping a second copy of the whole recording in memory.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

# A corrupted or maliciously crafted file must not hang the process: ffmpeg has a
# timeout, and stdin is closed so that it does not wait for input. A lesson from the
# git layer.
_FFMPEG_TIMEOUT = 120.0
_STDERR_LIMIT = 500
# The tolerated loss during conversion is a flat two seconds, not a fraction of the
# length. A percentage would correct the wrong thing: the discrepancy between containers
# is absolute, and a proportional tolerance would silently allow losing half a minute of
# speech on an hour-long recording.
_LOSS_MAX_S = 2.0
_MIN_TAIL_S = 0.5


class AudioError(RuntimeError):
    """ffmpeg/ffprobe could not process the file."""


def _run(
    args: list[str], *, timeout: float = _FFMPEG_TIMEOUT
) -> subprocess.CompletedProcess[str]:
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise AudioError(f"{args[0]} не найден в PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioError(f"{args[0]} не ответил за {timeout:.0f} с") from exc
    except OSError as exc:
        raise AudioError(f"не удалось запустить {args[0]}: {exc}") from exc
    if proc.returncode != 0:
        raise AudioError(
            f"{args[0]} вернул {proc.returncode}: {proc.stderr.strip()[:_STDERR_LIMIT]}"
        )
    return proc


def probe_duration(path: Path) -> float:
    proc = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        ]
    )
    raw = proc.stdout.strip()
    try:
        duration = float(raw)
    except ValueError as exc:
        raise AudioError(f"не удалось прочитать длительность {path}: {raw!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise AudioError(f"некорректная длительность {path}: {raw!r}")
    return duration


def convert_to_wav16k(src: Path, dst: Path) -> None:
    """Converts to 16 kHz mono s16 wav.

    ffmpeg exits with code 0 even if data in the middle of the stream is corrupted, and
    simply drops the damaged piece. That is why the duration of the result is compared
    with the duration of the source, and a noticeable loss raises AudioError.

    The check does NOT catch a file cut short during download: the container itself
    then reports the shortened duration, and the source and the result agree. The only
    way to compare against the true length of the recording is Telegram's data
    (voice.duration), and that is the caller's job.
    """
    if not src.exists():
        raise AudioError(f"нет исходного файла: {src}")
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise AudioError(f"не удалось создать каталог {dst.parent}: {exc}") from exc
    try:
        src_duration = probe_duration(src)
        _run(
            [
                "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
                "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(dst),
            ]
        )  # fmt: skip
        dst_duration = probe_duration(dst)
        if dst_duration < src_duration - _LOSS_MAX_S:
            raise AudioError(
                f"результат короче источника: {dst_duration:.2f} с вместо {src_duration:.2f} с"
            )
    except AudioError:
        dst.unlink(missing_ok=True)
        raise


def _validate_chunking(chunk_s: int, overlap_s: int) -> None:
    if chunk_s <= 0 or overlap_s < 0 or overlap_s >= chunk_s:
        # A negative overlap would leave gaps between chunks.
        raise AudioError("нужно 0 <= overlap_s < chunk_s")


def chunk_count(duration: float, *, chunk_s: int = 600, overlap_s: int = 2) -> int:
    """How many chunks are needed to cover the whole recording.

    Chunk i covers [i*step, i*step + chunk_s]. The last one (i = count - 1)
    ends at count*step + overlap_s >= duration, because
    count >= (duration - overlap_s) / step. The tail is not lost.
    """
    _validate_chunking(chunk_s, overlap_s)
    if duration <= chunk_s:
        return 1
    step = chunk_s - overlap_s
    count = math.ceil((duration - overlap_s) / step)
    # The provider may reject a tail shorter than _MIN_TAIL_S as an empty file. The last
    # chunk is read to the end of the stream, so once merged it picks up this tail
    # itself.
    if count > 1 and duration - (count - 1) * step < _MIN_TAIL_S:
        count -= 1
    return count


def extract_chunk(
    src: Path,
    out_dir: Path,
    index: int,
    count: int,
    *,
    chunk_s: int = 600,
    overlap_s: int = 2,
    codec: str | None = None,
    suffix: str = ".wav",
) -> Path:
    """Cuts out exactly one chunk without materializing the others.

    Cutting one chunk at a time exists for the sake of memory: on the target machine
    /tmp is tmpfs, that is, resident memory, and all the chunks of a long recording at
    once would weigh as much there as the recording itself. ``index`` and ``count`` are
    the same as in ``chunk_count``, so the offsets and indices match cutting the whole
    recording in one go.
    """
    _validate_chunking(chunk_s, overlap_s)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise AudioError(f"не удалось создать каталог {out_dir}: {exc}") from exc
    step = chunk_s - overlap_s
    dst = out_dir / f"{src.stem}.part{index:03d}{suffix}"
    # The last chunk has no -t: it reads to the end of the stream and does not depend on
    # how honestly the container header states the duration.
    length = [] if index == count - 1 else ["-t", f"{chunk_s}"]
    encode = ["-c:a", codec] if codec else []
    _run(
        [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
            "-ss", f"{index * step}", *length, "-i", str(src),
            "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", *encode, str(dst),
        ]
    )  # fmt: skip
    return dst


def split_wav(
    src: Path, out_dir: Path, *, chunk_s: int = 600, overlap_s: int = 2
) -> list[Path]:
    """Splits audio into overlapping chunks. A short recording is returned as is.

    The returned list may be exactly [src]: the caller must delete out_dir as a whole
    and not delete the returned paths one by one, or the source file will be lost. It
    materializes all chunks at once, which is why recognition goes through
    ``chunk_count`` and ``extract_chunk`` instead.
    """
    duration = probe_duration(src)
    count = chunk_count(duration, chunk_s=chunk_s, overlap_s=overlap_s)
    if duration <= chunk_s:
        return [src]
    return [
        extract_chunk(src, out_dir, i, count, chunk_s=chunk_s, overlap_s=overlap_s)
        for i in range(count)
    ]


def join_transcripts(parts: list[str]) -> str:
    return " ".join(p.strip() for p in parts if p.strip())
