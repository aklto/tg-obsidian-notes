"""Подготовка аудио: конвертация в wav 16 кГц моно и нарезка длинного.

Модуль ничего не знает о Telegram, заметках и провайдере распознавания: он
гоняет ffmpeg/ffprobe над путями и возвращает пути и строки. Любая проблема с
входным файлом превращается в AudioError, других исключений наружу не уходит.

Молча обрезать аудио запрещено: диктовка, потерявшая последние секунды, хуже
упавшей с ошибкой, потому что владелец не узнает о потере. Поэтому число
кусков считается так, чтобы последний кусок гарантированно дотягивался до
конца записи.

Куски перекрываются на overlap_s секунд: слово, произнесённое на стыке, иначе
разрезалось бы пополам и терялось в обоих кусках. Дубли на стыке остаются в
тексте осознанно; убирать их не нужно (YAGNI), хватает того, что слово цело.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

# Повреждённый или подложенный файл не должен подвесить процесс: у ffmpeg есть
# таймаут, и stdin закрыт, чтобы он не ждал ввода. Урок из git-слоя.
_FFMPEG_TIMEOUT = 120.0
_STDERR_LIMIT = 500


class AudioError(RuntimeError):
    """ffmpeg/ffprobe не смогли обработать файл."""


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
    if not src.exists():
        raise AudioError(f"нет исходного файла: {src}")
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise AudioError(f"не удалось создать каталог {dst.parent}: {exc}") from exc
    _run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-sample_fmt",
            "s16",
            str(dst),
        ]
    )


def split_wav(
    src: Path, out_dir: Path, *, chunk_s: int = 600, overlap_s: int = 2
) -> list[Path]:
    """Нарезает аудио на перекрывающиеся куски. Короткое возвращает как есть.

    Каталог out_dir и созданные в нём куски остаются на совести вызывающего.
    """
    if chunk_s <= 0 or overlap_s < 0 or overlap_s >= chunk_s:
        # Отрицательное перекрытие оставило бы между кусками дыры.
        raise AudioError("нужно 0 <= overlap_s < chunk_s")
    duration = probe_duration(src)
    if duration <= chunk_s:
        return [src]

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise AudioError(f"не удалось создать каталог {out_dir}: {exc}") from exc
    step = chunk_s - overlap_s
    # Кусок i покрывает [i*step, i*step + chunk_s]. Последний (i = count - 1)
    # кончается на count*step + overlap_s >= duration, потому что
    # count >= (duration - overlap_s) / step. Хвост не теряется.
    count = math.ceil((duration - overlap_s) / step)
    parts: list[Path] = []
    for i in range(count):
        start = i * step
        dst = out_dir / f"{src.stem}.part{i:03d}.wav"
        _run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{start}",
                "-t",
                f"{chunk_s}",
                "-i",
                str(src),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-sample_fmt",
                "s16",
                str(dst),
            ]
        )
        parts.append(dst)
    return parts


def join_transcripts(parts: list[str]) -> str:
    return " ".join(p.strip() for p in parts if p.strip())
