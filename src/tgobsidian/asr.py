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
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol, cast

from .audio import AudioError, join_transcripts, split_wav

_OVERLAP_S = 2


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
        deadline_s: float = 600.0,
    ) -> None:
        self._deadline_s = deadline_s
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
        started = time.monotonic()
        try:
            # split_wav может вернуть [wav_path] без изменений, поэтому удалять
            # можно только весь временный каталог, но не отдельные куски.
            with tempfile.TemporaryDirectory() as tmp:
                parts = split_wav(
                    wav_path, Path(tmp), chunk_s=self._chunk_s, overlap_s=_OVERLAP_S
                )
                texts: list[str] = []
                for index, part in enumerate(parts):
                    # Запросы идут в потоке цикла событий: общий срок не даёт
                    # длинной записи заблокировать приём сообщений на десятки минут.
                    if index and time.monotonic() - started >= self._deadline_s:
                        raise AsrError("превышен общий срок распознавания")
                    texts.append(self._one(part, lang_hint))
        except AudioError as exc:
            raise AsrError(f"не удалось подготовить аудио: {exc}") from exc
        except OSError as exc:
            raise AsrError(f"ошибка файловой системы: {exc}") from exc

        if len(texts) > 1 and any(texts):
            # Пустой кусок не выбрасываем молча: владелец должен видеть дыру.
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
        except Exception as exc:  # любой сбой SDK обязан выйти как AsrError
            raise AsrError(f"ошибка распознавания: {exc}") from exc
        return text.strip()


def _mmss(seconds: int) -> str:
    return f"{seconds // 60}:{seconds % 60:02d}"
