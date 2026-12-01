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

Куски выдаются по одному (``chunk_count`` + ``extract_chunk``): на целевой машине
временный каталог лежит в tmpfs, и материализовать сразу все куски значило бы
держать в памяти вторую копию всей записи.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

# Повреждённый или подложенный файл не должен подвесить процесс: у ffmpeg есть
# таймаут, и stdin закрыт, чтобы он не ждал ввода. Урок из git-слоя.
_FFMPEG_TIMEOUT = 120.0
_STDERR_LIMIT = 500
# Допустимая потеря при конвертации — плоские две секунды, без доли длины.
# Процент корректировал бы не то: расхождение между контейнерами абсолютное, а
# пропорциональный допуск молча разрешал бы на часовой записи потерять полминуты речи.
_LOSS_MAX_S = 2.0
_MIN_TAIL_S = 0.5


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
    """Конвертирует в wav 16 кГц моно s16.

    ffmpeg выходит с кодом 0, даже если в середине потока повреждены данные, и
    просто выкидывает испорченный кусок. Поэтому длительность результата
    сверяется с длительностью источника, и заметная потеря даёт AudioError.

    Проверка НЕ ловит обрыв файла при скачивании: контейнер тогда сам
    сообщает укороченную длительность, и источник с результатом сходятся.
    Сравнить с настоящей длиной записи можно только по данным Telegram
    (voice.duration), это забота вызывающего.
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
        # Отрицательное перекрытие оставило бы между кусками дыры.
        raise AudioError("нужно 0 <= overlap_s < chunk_s")


def chunk_count(duration: float, *, chunk_s: int = 600, overlap_s: int = 2) -> int:
    """Сколько кусков нужно, чтобы покрыть запись целиком.

    Кусок i покрывает [i*step, i*step + chunk_s]. Последний (i = count - 1)
    кончается на count*step + overlap_s >= duration, потому что
    count >= (duration - overlap_s) / step. Хвост не теряется.
    """
    _validate_chunking(chunk_s, overlap_s)
    if duration <= chunk_s:
        return 1
    step = chunk_s - overlap_s
    count = math.ceil((duration - overlap_s) / step)
    # Хвост короче _MIN_TAIL_S провайдер может отвергнуть как пустой файл.
    # Последний кусок читается до конца потока, так что при слиянии он сам
    # захватывает этот хвост.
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
    """Вырезает ровно один кусок, не материализуя остальные.

    Нарезка по одному куску существует ради памяти: на целевой машине /tmp — это
    tmpfs, то есть резидентная память, и сразу все куски длинной записи весили бы
    там столько же, сколько сама запись. ``index`` и ``count`` — те же, что в
    ``chunk_count``, поэтому смещения и индексы совпадают с нарезкой целиком.
    """
    _validate_chunking(chunk_s, overlap_s)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise AudioError(f"не удалось создать каталог {out_dir}: {exc}") from exc
    step = chunk_s - overlap_s
    dst = out_dir / f"{src.stem}.part{index:03d}{suffix}"
    # У последнего куска нет -t: он читает до конца потока и не зависит от
    # того, насколько честно заголовок контейнера указывает длительность.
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
    """Нарезает аудио на перекрывающиеся куски. Короткое возвращает как есть.

    Возвращаемый список может быть ровно [src]: вызывающий должен удалять
    out_dir целиком и не удалять возвращённые пути по одному, иначе пропадёт
    исходный файл. Материализует все куски сразу, поэтому распознавание ходит
    не сюда, а в ``chunk_count`` и ``extract_chunk``.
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
