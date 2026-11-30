"""Распознавание речи. Движок спрятан за интерфейсом Asr.

Пайплайн знает только про Transcript и AsrError, поэтому провайдера можно
заменить (фаза 5 добавит локальный fallback), не трогая остальной код.

Наружу из модуля выходит только AsrError: ошибка провайдера, таймаут, нет
файла и сбой нарезки аудио (AudioError) приходят одним типом. Исходное аудио
модуль никогда не удаляет: куски лежат во временном каталоге, который
удаляется целиком.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol, cast

from .audio import AudioError, join_transcripts, split_wav


@dataclass(frozen=True)
class Transcript:
    text: str
    lang: str
    engine: str


class AsrError(RuntimeError):
    """Распознать не удалось. Аудио при этом не теряется."""


class Asr(Protocol):
    def transcribe(self, wav_path: Path, *, lang_hint: str | None = None) -> Transcript: ...


class _Response(Protocol):
    text: str


class _Transcriptions(Protocol):
    def create(self, **kwargs: object) -> _Response: ...


class _Audio(Protocol):
    transcriptions: _Transcriptions


class _Client(Protocol):
    """Та часть openai.OpenAI, которой мы пользуемся."""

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
    ) -> None:
        self._model = model
        self._chunk_s = chunk_s
        if client is not None:
            self._client = client
        else:
            from openai import OpenAI

            # Запрос идёт синхронно в потоке цикла событий, поэтому таймаут и
            # число повторов заданы явно: иначе подвисший HTTP остановит приём
            # сообщений, а повторы SDK по умолчанию умножат эту паузу.
            self._client = cast(
                "_Client",
                OpenAI(api_key=api_key, timeout=timeout_s, max_retries=max_retries),
            )

    def transcribe(self, wav_path: Path, *, lang_hint: str | None = None) -> Transcript:
        """Любой сбой, включая AudioError, превращается в AsrError."""
        if not wav_path.is_file():
            raise AsrError(f"нет файла для распознавания: {wav_path}")
        try:
            # split_wav может вернуть [wav_path] без изменений, поэтому удалять
            # можно только весь временный каталог, но не отдельные куски.
            with tempfile.TemporaryDirectory() as tmp:
                parts = split_wav(wav_path, Path(tmp), chunk_s=self._chunk_s)
                texts = [self._one(p, lang_hint) for p in parts]
        except AudioError as exc:
            raise AsrError(f"не удалось подготовить аудио: {exc}") from exc
        except OSError as exc:
            raise AsrError(f"ошибка файловой системы: {exc}") from exc

        text = join_transcripts(texts)
        if not text:
            raise AsrError("ответ распознавания пуст")
        return Transcript(text=text, lang=lang_hint or "auto", engine=self._model)

    def _one(self, path: Path, lang_hint: str | None) -> str:
        kwargs: dict[str, object] = {"model": self._model}
        if lang_hint:
            kwargs["language"] = lang_hint
        try:
            with path.open("rb") as handle:
                kwargs["file"] = cast("BinaryIO", handle)
                response = self._client.audio.transcriptions.create(**kwargs)
        except Exception as exc:  # любой сбой SDK обязан выйти как AsrError
            raise AsrError(f"ошибка распознавания: {exc}") from exc
        return (getattr(response, "text", "") or "").strip()
