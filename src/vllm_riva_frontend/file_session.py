"""Complete files on the session factory's ``transcribe_file``.

A factory that declares ``supports_transcribe_file`` transcribes a whole
file as one input-driven stream and returns its per-utterance finals. When
it does, both complete-file entries, ``Recognize`` and the frontend's file
route, call it instead of core's transcription service; the file gate,
the file owner and its accounting stay the same (files leaf). This module
holds what differs on that path:

* ``select_file_path``: the path, chosen once at startup;
* ``SessionFileCall``: the owner's child task over ``transcribe_file``;
* ``route_options`` and ``decode_upload``: the route's request checks and
  its audio decode, both before a gate permit;
* ``route_response`` and ``recognize_response``: the responses built from
  the returned transcript.
"""

from __future__ import annotations

import asyncio
import io
import json
import math
import time
import uuid
from collections.abc import Callable, Coroutine, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from riva.client.proto import riva_asr_pb2 as rasr
from starlette.responses import JSONResponse, Response

from .errors import FrontendError
from .lease import supports
from .utterances import open_options

#: The file paths: the factory's ``transcribe_file`` or core's service.
SESSION = "session"
CORE = "core"

#: The rate of the samples ``transcribe_file`` takes.
SAMPLE_RATE = 16_000

#: Response formats the session path builds; core's route builds no others
#: either (``srt`` and ``vtt`` are refused there too).
SESSION_FORMATS = frozenset({"json", "text", "verbose_json"})


# @spec ING-FILE-092
def select_file_path(factory: Any, service: Any) -> str | None:
    """The complete-file path of this server, chosen once at startup.

    The factory's ``transcribe_file`` when it declares
    ``supports_transcribe_file``, else core's transcription service when
    present, else none.
    """
    if factory is not None and supports(factory, "transcribe_file"):
        return SESSION
    if service is not None:
        return CORE
    return None


# ------------------------------------------------------------------ call


class SessionFileCall:
    """The child task of one ``transcribe_file`` call.

    It offers the members the file owner reads of core's call. The call is
    self-contained: cancelling its task makes the factory end the stream
    and free its state slot, and the cancellation propagates at once, so
    the owner's abort is that cancellation and nothing has a request ID.
    """

    def __init__(
        self,
        *,
        factory: Any,
        samples: np.ndarray,
        options: dict[str, Any],
        spawn: Callable[[Coroutine[Any, Any, Any]], asyncio.Task[Any]],
    ) -> None:
        """Prepare the call; nothing runs until ``start``."""
        self._factory = factory
        self._args: tuple[np.ndarray, dict[str, Any]] | None = (
            samples,
            options,
        )
        self._spawn = spawn
        self.task: asyncio.Task[Any] | None = None
        self.exhausted = True  # no event stream to drain

    def start(self) -> asyncio.Task[Any]:
        """Call ``transcribe_file(samples, **options)``."""
        assert self._args is not None and self.task is None
        samples, options = self._args
        self._args = None
        self.task = self._spawn(
            self._factory.transcribe_file(samples, **options)
        )
        return self.task

    @property
    def returned(self) -> bool:
        """Whether the call has returned or raised."""
        return self.task is not None and self.task.done()

    @property
    def result(self) -> Any:
        """The transcript (``None`` until the call returned normally)."""
        task = self.task
        if task is None or not task.done() or task.cancelled():
            return None
        if task.exception() is not None:
            return None
        return task.result()

    @property
    def generator(self) -> None:
        """No event stream: the call returns one transcript."""
        return None

    @property
    def pulling(self) -> bool:
        """Never: the call has no pulls."""
        return False

    @property
    def settled(self) -> bool:
        """Whether the call has ended."""
        return self.returned

    def pending(self) -> set[asyncio.Task[Any]]:
        """The call's task while it runs."""
        task = self.task
        return {task} if task is not None and not task.done() else set()

    def cancel(self) -> None:
        """End the call: the factory frees its stream on the cancellation."""
        task = self.task
        if task is not None and not task.done():
            task.cancel()

    async def aclose(self) -> None:
        """Nothing to close."""


def call_options(
    factory: Any, *, locale: str, word_time_offsets: bool
) -> dict[str, Any]:
    """The ``transcribe_file`` keywords: ``open``'s, by the same rules."""
    return {
        "locale": locale,
        **open_options(
            factory, endpointing=None, word_time_offsets=word_time_offsets
        ),
    }


# ------------------------------------------------------------ the route


@dataclass(frozen=True)
class RouteOptions:
    """What the route's request asks of the session path."""

    locale: str
    language: str
    response_format: str
    words: bool
    stream: bool
    include_usage: bool
    model: str


def _refusal(name: str, detail: str) -> FrontendError:
    return FrontendError("invalid_config_field", detail, (name,))


def _set(request: Any, name: str) -> bool:
    return name in request.model_fields_set


# @spec ING-FILE-093
def route_options(
    request: Any,
    *,
    factory: Any,
    served_model: str | None,
    locale_language: Callable[[str], str | None],
) -> RouteOptions:
    """Check a validated route request for the session path.

    ``request`` is core's ``TranscriptionRequest`` after the guard. The
    locale is ``vllm_xargs.locale``, else the factory's default; a
    ``language`` must name the locale's language. A ``model`` other than
    the served one, a non-empty ``prompt`` or ``hotwords``, a response
    format other than ``json``, ``text`` or ``verbose_json``, and word
    timestamps from a factory without word offsets are refused.

    Raises:
        FrontendError: The first refusal.
    """
    model = request.model
    if _set(request, "model") and model and model != served_model:
        raise FrontendError(
            "invalid_config_field",
            f"the model {model!r} is not served",
            ("model",),
        )
    xargs = request.vllm_xargs if _set(request, "vllm_xargs") else None
    locale = (xargs or {}).get("locale") or str(factory.default_locale)
    language = locale_language(locale) or ""
    asked = request.language
    if _set(request, "language") and asked and asked != language:
        raise _refusal(
            "language",
            f"language {asked!r} does not match the locale {locale!r}",
        )
    for name in ("prompt", "hotwords"):
        if _set(request, name) and getattr(request, name, None):
            raise _refusal(name, f"{name} is not supported for this model")
    form = request.response_format
    if form not in SESSION_FORMATS:
        raise _refusal(
            "response_format",
            f"response_format {form!r} is not supported for this model",
        )
    granularities = set(request.timestamp_granularities or ())
    words = "word" in granularities
    if granularities and form != "verbose_json":
        raise _refusal(
            "timestamp_granularities",
            "timestamp_granularities needs response_format verbose_json",
        )
    if words and not supports(factory, "word_time_offsets"):
        raise _refusal(
            "timestamp_granularities",
            "word timestamps are not supported for this model",
        )
    stream = bool(request.stream)
    if stream and form == "verbose_json":
        raise _refusal(
            "stream", "verbose_json format doesn't support streaming"
        )
    return RouteOptions(
        locale=locale,
        language=language,
        response_format=form,
        words=words,
        stream=stream,
        include_usage=bool(request.stream_include_usage),
        model=model or served_model or "",
    )


# @spec ING-FILE-094
def decode_upload(
    audio: bytes, *, max_duration_s: float, max_decode_bytes: int | None
) -> np.ndarray:
    """Decode an upload to mono float32 at 16 kHz with core's decoder.

    The decoder is the one core's own route uses, in memory, with core's
    container fallback; the duration bound is the frontend's file bound.

    Raises:
        ValueError: The audio is invalid or exceeds a bound, with core's
            messages (projected like core's own decoder failures).
    """
    from vllm.multimodal.media.audio import load_audio

    try:
        with io.BytesIO(audio) as buffer:
            samples, _ = load_audio(
                buffer,
                sr=SAMPLE_RATE,
                mono=True,
                max_duration_s=max_duration_s,
                max_decode_bytes=max_decode_bytes,
            )
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("Invalid or unsupported audio file.") from error
    samples = np.ascontiguousarray(samples, dtype=np.float32)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("Invalid or corrupted audio data")
    return samples


def _seconds(samples: int) -> float:
    return samples / SAMPLE_RATE


def _segments(finals: Iterable[Any]) -> list[dict[str, Any]]:
    """One verbose segment per final, in core's segment shape.

    A segment runs from the previous final's end to its own. The fields core
    derives from decoder log-probabilities have no counterpart in a
    transducer's finals and carry neutral values.
    """
    segments: list[dict[str, Any]] = []
    start = 0.0
    for index, final in enumerate(finals):
        end = _seconds(int(final.processed_samples))
        segments.append(
            {
                "id": index,
                "seek": 0,
                "start": start,
                "end": end,
                "text": str(final.text),
                "tokens": [],
                "temperature": 0.0,
                "avg_logprob": 0.0,
                "compression_ratio": 0.0,
                "no_speech_prob": None,
            }
        )
        start = end
    return segments


def _words(transcript: Any) -> list[dict[str, Any]]:
    return [
        {
            "word": str(word.word),
            "start": int(word.start_ms) / 1000,
            "end": int(word.end_ms) / 1000,
        }
        for word in transcript.words or ()
    ]


# @spec ING-FILE-095
def route_response(options: RouteOptions, transcript: Any) -> Response:
    """The route's response for a transcript, in core's shapes.

    ``json`` and ``text`` answer core's ``{"text", "usage"}`` object;
    ``verbose_json`` answers core's verbose object with one segment per
    final and, when asked, the words; ``stream=true`` answers one event
    with the whole text, then usage when asked, then ``[DONE]``.
    """
    duration = _seconds(int(transcript.processed_samples))
    text = str(transcript.text)
    usage = {"type": "duration", "seconds": int(math.ceil(duration))}
    if options.stream:
        return _event_stream(options, text)
    if options.response_format == "verbose_json":
        body: dict[str, Any] = {
            "duration": duration,
            "language": options.language,
            "text": text,
            "segments": _segments(transcript.finals),
            "words": _words(transcript) if options.words else None,
        }
        return JSONResponse(content=body)
    return JSONResponse(content={"text": text, "usage": usage})


def _event_stream(options: RouteOptions, text: str) -> Response:
    chunk_id = f"trsc-{uuid.uuid4().hex}"
    created = int(time.time())
    base = {
        "id": chunk_id,
        "object": "transcription.chunk",
        "created": created,
        "model": options.model,
    }
    events = [
        {
            **base,
            "choices": [{"delta": {"content": text}, "finish_reason": "stop"}],
        }
    ]
    if options.include_usage:
        events.append(
            {
                **base,
                "choices": [],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            }
        )
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    body += "data: [DONE]\n\n"
    return Response(content=body, media_type="text/event-stream")


# ------------------------------------------------------------- Recognize


# @spec ING-FILE-096
def recognize_response(transcript: Any) -> rasr.RecognizeResponse:
    """One result per final, in order, as streaming finals are projected.

    Each result has one alternative with the final's text (confidence at
    the proto's unset sentinel, 0.0), its words when the call returned
    them, and ``audio_processed`` the audio processed when the utterance
    closed. A file with no final answers one empty result over the whole
    file.
    """
    response = rasr.RecognizeResponse()
    finals = tuple(transcript.finals)
    if not finals:
        result = response.results.add()
        result.alternatives.add()
        result.audio_processed = _seconds(int(transcript.processed_samples))
        return response
    for final in finals:
        result = response.results.add()
        alternative = result.alternatives.add()
        alternative.transcript = str(final.text)
        for word in getattr(final, "words", None) or ():
            alternative.words.add(
                word=str(word.word),
                start_time=int(word.start_ms),
                end_time=int(word.end_ms),
                confidence=float(word.confidence),
            )
        result.audio_processed = _seconds(int(final.processed_samples))
    return response
