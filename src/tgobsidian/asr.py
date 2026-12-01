"""Speech recognition. The engine hides behind the Asr interface.

The pipeline knows only about Transcript and AsrError, so the provider can be
replaced (phase 5 will add a local fallback) without touching the rest of the code.

Only AsrError leaves the module: a provider error, a timeout, a missing file and a
failure while slicing the audio (AudioError) all arrive as one type. The module
never deletes the source audio: each chunk is created in a temporary directory and
removed right after its own request, and the directory is removed as a whole.
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol, cast

from .audio import AudioError, chunk_count, extract_chunk, join_transcripts, probe_duration

_OVERLAP_S = 2
# Chunks are sent as FLAC rather than raw PCM: the compression is lossless, so
# accuracy does not change at all, while a request weighs ~10 MB instead of ~19 MB
# per ten minutes. That keeps chunk_s=600 (the gap-marker indices and the proof that
# the tail is covered are built on it) and avoids running into the provider's
# unconfirmed 20 MB limit and the request timeout on a home connection.
_CHUNK_CODEC = "flac"
_CHUNK_SUFFIX = ".flac"


@dataclass(frozen=True)
class Transcript:
    text: str
    lang: str
    engine: str


class AsrError(RuntimeError):
    """Recognition failed. The audio is not lost in the process."""


class Asr(Protocol):
    def transcribe(self, wav_path: Path, *, lang_hint: str | None = None) -> Transcript: ...


class _Response(Protocol):
    text: str


class _Transcriptions(Protocol):
    def create(self, **kwargs: object) -> _Response: ...


class _Audio(Protocol):
    transcriptions: _Transcriptions


class _Client(Protocol):
    """The part of openai.OpenAI that we actually use."""

    audio: _Audio


class OpenAiAsr:
    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gpt-transcribe",
        client: _Client | None = None,
        chunk_s: int = 600,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        deadline_s: float = 600.0,
    ) -> None:
        self._deadline_s = deadline_s
        self._model = model
        self._chunk_s = chunk_s
        if client is not None:
            self._client = client
        else:
            from openai import OpenAI

            # The request runs synchronously in the event-loop thread, so the timeout
            # and the retry count are set explicitly: otherwise a hung HTTP call would
            # stop message intake, and the SDK's default retries would multiply that
            # pause.
            self._client = cast(
                "_Client",
                OpenAI(api_key=api_key, timeout=timeout_s, max_retries=max_retries),
            )

    def transcribe(self, wav_path: Path, *, lang_hint: str | None = None) -> Transcript:
        """Any failure, AudioError included, is turned into AsrError."""
        if not wav_path.is_file():
            raise AsrError(f"нет файла для распознавания: {wav_path}")
        started = time.monotonic()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                count = chunk_count(
                    probe_duration(wav_path), chunk_s=self._chunk_s, overlap_s=_OVERLAP_S
                )
                texts: list[str] = []
                for index in range(count):
                    # Requests run in the event-loop thread: the overall deadline stops
                    # a long recording from blocking message intake for tens of minutes.
                    if index and time.monotonic() - started >= self._deadline_s:
                        raise AsrError("превышен общий срок распознавания")
                    # A chunk is created, sent and deleted: the directory holds at most
                    # one, otherwise a long recording would be duplicated in tmpfs.
                    part = extract_chunk(
                        wav_path,
                        Path(tmp),
                        index,
                        count,
                        chunk_s=self._chunk_s,
                        overlap_s=_OVERLAP_S,
                        codec=_CHUNK_CODEC,
                        suffix=_CHUNK_SUFFIX,
                    )
                    try:
                        texts.append(self._one(part, lang_hint))
                    finally:
                        part.unlink(missing_ok=True)
        except AudioError as exc:
            raise AsrError(f"не удалось подготовить аудио: {exc}") from exc
        except OSError as exc:
            raise AsrError(f"ошибка файловой системы: {exc}") from exc

        if len(texts) > 1 and any(texts):
            # An empty chunk is not dropped silently: the owner must see the hole.
            texts = [t or self._gap_marker(i, len(texts)) for i, t in enumerate(texts)]
        text = join_transcripts(texts)
        if not text:
            raise AsrError("ответ распознавания пуст")
        return Transcript(text=text, lang=lang_hint or "auto", engine=self._model)

    def _gap_marker(self, index: int, total: int) -> str:
        start = index * (self._chunk_s - _OVERLAP_S)
        span = f"{_mmss(start)}–{_mmss(start + self._chunk_s)}"
        if index == total - 1:
            span = f"с {_mmss(start)}"
        return f"[фрагмент {index + 1}/{total} ({span}): речь не распознана]"

    def _one(self, path: Path, lang_hint: str | None) -> str:
        kwargs: dict[str, object] = {"model": self._model}
        if lang_hint:
            kwargs["language"] = lang_hint
        try:
            with path.open("rb") as handle:
                kwargs["file"] = cast("BinaryIO", handle)
                response = self._client.audio.transcriptions.create(**kwargs)
            text = response.text
            if not isinstance(text, str):
                raise TypeError(f"поле text имеет тип {type(text).__name__}")
        except Exception as exc:  # any SDK failure must come out as AsrError
            raise AsrError(f"ошибка распознавания: {exc}") from exc
        return text.strip()


def _mmss(seconds: int) -> str:
    return f"{seconds // 60}:{seconds % 60:02d}"
