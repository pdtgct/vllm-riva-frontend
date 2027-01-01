"""The Riva gRPC surface: the ``RivaSpeechRecognition`` servicer and listener.

The servicer speaks the public protocol with the generated stubs of the
``nvidia-riva-client`` package (``riva.client.proto``). ``StreamingRecognize``
drives one ``lease.StreamOwner`` per stream; ``Recognize`` validates and
converts a complete request here and hands it to the files leaf's execution
path; ``GetRivaSpeechRecognitionConfig`` is a static description.

The private helpers under "stream owner" are shared with ``nim_ws``: both
streaming surfaces read client input through the owner's bounded
``receive`` and hand every terminal cause to the owner.
"""

from __future__ import annotations

import asyncio
import functools
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NoReturn, TypeVar

import grpc
import grpc.aio
import numpy as np
from grpc_health.v1 import health, health_pb2_grpc
from grpc_reflection.v1alpha import reflection, reflection_pb2_grpc
from riva.client.proto import riva_asr_pb2 as rasr
from riva.client.proto import riva_asr_pb2_grpc as rasr_grpc
from riva.client.proto import riva_audio_pb2 as raudio

# Modules, not names: ``lifecycle`` imports this module while it loads.
from vllm_riva_frontend import (
    admission,
    errors,
    file_session,
    frontend,
    lease,
    surfaces,
    utterances,
)

if TYPE_CHECKING:
    from vllm_riva_frontend.config import FrontendConfig

T = TypeVar("T")

RIVA_SERVICE_NAME: str = rasr.DESCRIPTOR.services_by_name[
    "RivaSpeechRecognition"
].full_name

#: The proto encodings the accept-matrix serves, by the audio leaf's names.
ENCODING_NAMES: Mapping[int, str] = MappingProxyType(
    {
        raudio.AudioEncoding.Value("LINEAR_PCM"): "LINEAR_PCM",
        raudio.AudioEncoding.Value("MULAW"): "MULAW",
        raudio.AudioEncoding.Value("ALAW"): "ALAW",
    }
)
_UNSPECIFIED = raudio.AudioEncoding.Value("ENCODING_UNSPECIFIED")

#: The disposition of every ``RecognitionConfig`` field of the pinned stubs:
#: ``honoured``, ``model_intrinsic`` (accepted under either value, output
#: unchanged), ``rejected`` (``invalid_config_field`` when set) or
#: ``capability`` (``unsupported_capability`` when set). A ``speech_contexts``
#: in which no context lists a phrase and a ``diarization_config`` with
#: ``enable_speaker_diarization`` false ask for nothing and count as unset.
#: ``enable_word_time_offsets`` and ``endpointing_config`` are honoured on
#: ``StreamingRecognize`` when the session factory supports them, and
#: rejected otherwise and on ``Recognize``. ``enable_automatic_punctuation``
#: is honoured on ``StreamingRecognize`` when the factory supports
#: ``strip_punctuation`` (false strips punctuation and lowercases); on
#: ``Recognize``, and for a factory without the option, either value is
#: accepted and the output follows the checkpoint.
FIELD_DISPOSITIONS: Mapping[str, str] = MappingProxyType(
    {
        "encoding": "honoured",
        "sample_rate_hertz": "honoured",
        "language_code": "honoured",
        "max_alternatives": "honoured",
        "profanity_filter": "rejected",
        "speech_contexts": "capability",
        "audio_channel_count": "honoured",
        "enable_word_time_offsets": "honoured",
        "enable_automatic_punctuation": "honoured",
        "enable_separate_recognition_per_channel": "rejected",
        "model": "honoured",
        "verbatim_transcripts": "model_intrinsic",
        "diarization_config": "capability",
        "custom_configuration": "rejected",
        "endpointing_config": "honoured",
    }
)

#: The audio leaf's neutral format fields by their Riva names.
_RIVA_FORMAT_FIELDS = MappingProxyType(
    {
        "encoding": "encoding",
        "sample_rate_hz": "sample_rate_hertz",
        "channels": "audio_channel_count",
    }
)
_MODEL_INTRINSIC_NOTE = (
    "on streams, enable_automatic_punctuation=false (the default) removes"
    " punctuation and lowercases the text where the model supports it;"
    " otherwise punctuation follows the checkpoint. verbatim_transcripts is"
    " model-intrinsic: either value is accepted, and transcripts are never"
    " re-normalized"
)


# ================================================================ validation


def _format_error(
    error: frontend.FormatError, names: Mapping[str, str]
) -> errors.FrontendError:
    return errors.FrontendError(
        "unsupported_format",
        error.detail,
        fields=tuple(dict.fromkeys(names[f] for f in error.fields)),
    )


def _primary(rejections: list[errors.FrontendError]) -> errors.FrontendError:
    """One gRPC status for every rejection of one message.

    The first rejection's code leads; every field rejected with that code is
    named, and the rest are listed in the detail, so nothing is silent.
    """
    first = rejections[0]
    same = [e for e in rejections if e.code == first.code]
    fields = tuple(dict.fromkeys(f for e in same for f in e.fields))
    detail = "; ".join(e.detail for e in same if e.detail)
    others = [e for e in rejections if e.code != first.code]
    if others:
        listed = ", ".join(
            f"{e.code} ({', '.join(e.fields)})" if e.fields else e.code
            for e in others
        )
        detail = f"{detail}; also rejected: {listed}"
    return errors.FrontendError(first.code, detail, fields=fields)


# @spec ING-GRPC-005, ING-GRPC-006, ING-GRPC-017, ING-GRPC-018, ING-GRPC-022
# @spec ING-GRPC-023, ING-GRPC-024, ING-EP-026
def validate_recognition_config(
    config: rasr.RecognitionConfig,
    *,
    served_model: str,
    locales: frozenset[str],
    default_locale: str | None,
    supports_endpointing: bool = False,
    supports_word_time_offsets: bool = False,
    streaming: bool = True,
) -> list[errors.FrontendError]:
    """Every rejection of one ``RecognitionConfig``, each naming its field.

    Zero ``audio_channel_count`` and ``max_alternatives`` are unset (1).
    ``enable_word_time_offsets`` and ``endpointing_config`` are dispositioned
    by what the session factory supports (``supports_*``; ``Recognize``
    passes neither).
    Under ``ENCODING_UNSPECIFIED`` a zero rate or channel count is
    unconstrained and a non-zero one is a constraint the header must match
    later; under a concrete encoding they are the cell itself.
    """
    rejections: list[errors.FrontendError] = []
    rate = config.sample_rate_hertz
    channels = config.audio_channel_count or 1
    if config.encoding == _UNSPECIFIED:
        if rate not in (0, 8_000, 16_000):
            rejections.append(
                errors.FrontendError(
                    "unsupported_format",
                    f"no accepted cell has a sample rate of {rate} Hz",
                    fields=("sample_rate_hertz",),
                )
            )
        if channels != 1:
            rejections.append(
                errors.FrontendError(
                    "unsupported_format",
                    "only mono audio is accepted",
                    fields=("audio_channel_count",),
                )
            )
    else:
        name = ENCODING_NAMES.get(config.encoding) or _encoding_label(
            config.encoding
        )
        problem = frontend.validate_format(name, rate, channels)
        if problem is not None:
            rejections.append(_format_error(problem, _RIVA_FORMAT_FIELDS))
    locale = surfaces.locale_error(
        config.language_code,
        field="language_code",
        locales=locales,
        default_locale=default_locale,
    )
    if locale is not None:
        rejections.append(locale)
    if config.max_alternatives > 1:
        rejections.append(
            _field_error(
                "invalid_config_field",
                "max_alternatives",
                "greedy decoding has one hypothesis",
            )
        )
    rejected = ["profanity_filter", "enable_separate_recognition_per_channel"]
    if not supports_word_time_offsets:
        rejected.insert(1, "enable_word_time_offsets")
    for name in rejected:
        if getattr(config, name):
            rejections.append(
                _field_error(
                    "invalid_config_field", name, "is not supported when true"
                )
            )
    if config.model and config.model != served_model:
        rejections.append(
            _field_error(
                "invalid_config_field",
                "model",
                f"this server serves {served_model!r}",
            )
        )
    # NVIDIA's public streaming client always sends one context without
    # phrases and a disabled diarization section; neither asks for anything.
    if any(len(context.phrases) for context in config.speech_contexts):
        rejections.append(
            _field_error(
                "unsupported_capability", "speech_contexts", "word boosting"
            )
        )
    if config.diarization_config.enable_speaker_diarization:
        rejections.append(
            _field_error(
                "unsupported_capability",
                "diarization_config",
                "speaker diarization",
            )
        )
    if len(config.custom_configuration):
        rejections.append(
            _field_error(
                "invalid_config_field",
                "custom_configuration",
                "no custom configuration key is accepted",
            )
        )
    values = endpointing_values(config.endpointing_config)
    if streaming:
        _, refused = utterances.resolve_endpointing(
            values,
            supported=supports_endpointing,
            section="endpointing_config",
        )
        rejections.extend(refused)
    elif any(value != 0 for value in values.values()):
        rejections.append(
            _field_error(
                "unsupported_capability",
                "endpointing_config",
                "endpointing applies to streams only",
            )
        )
    return rejections


def endpointing_values(section: Any) -> dict[str, Any]:
    """The set fields of an ``EndpointingConfig`` by their names."""
    return {
        descriptor.name: value for descriptor, value in section.ListFields()
    }


def _field_error(code: str, field: str, detail: str) -> errors.FrontendError:
    return errors.FrontendError(code, f"{field}: {detail}", fields=(field,))


def _encoding_label(value: int) -> str:
    try:
        return str(raudio.AudioEncoding.Name(value))
    except ValueError:
        return f"encoding {value}"


# ============================================================== description


# @spec ING-GRPC-014, ING-GRPC-006
def config_response(plugin: Any) -> rasr.RivaSpeechRecognitionConfigResponse:
    """The static ``GetRivaSpeechRecognitionConfig`` description.

    One entry per type and locale: ``online`` for every locale while live
    streams are served, then ``offline`` for every locale while complete
    files are enabled. Each entry
    carries one ``language_code``, the shape the stock ``--list-models``
    scripts group by.
    """
    types = ["online"] if plugin.streams_enabled else []
    if plugin.files_enabled:
        types.append("offline")
    locales = sorted(plugin.factory.locales)
    response = rasr.RivaSpeechRecognitionConfigResponse()
    for kind in types:
        for locale in locales:
            entry = response.model_config.add()
            entry.model_name = plugin.served_model
            entry.parameters["type"] = kind
            entry.parameters["language_code"] = locale
            entry.parameters["sample_rates"] = "8000,16000"
            entry.parameters["encodings"] = "LINEAR_PCM,MULAW,ALAW"
            entry.parameters["notes"] = _MODEL_INTRINSIC_NOTE
    return response


# =============================================================== listener


# @spec ING-EP-074
class NonOwnerCalls:
    """The listener's long-lived RPCs that own nothing, ended on request.

    A health ``Watch`` and a server reflection stream stay open for as long
    as their client keeps them, so they would hold the listener's graceful
    stop to the end of its grace. ``end`` ends each one still open with
    ``UNAVAILABLE`` and makes one arriving afterwards end at once in the
    same way; gRPC's graceful stop then waits only for the other RPCs.
    """

    def __init__(self) -> None:
        """No call is open and the calls have not been ended."""
        self.ended = False
        self._signals: set[asyncio.Future[None]] = set()

    def end(self) -> None:
        """End every call still open, and each one arriving afterwards."""
        self.ended = True
        for signal in list(self._signals):
            if not signal.done():
                signal.set_result(None)

    async def serve(
        self, handler: Callable[[], Awaitable[None]], context: Any
    ) -> None:
        """Run ``handler`` for one call until it returns or ``end`` comes.

        On ``end`` the handler is cancelled and awaited, and the call ends
        with ``UNAVAILABLE``, even when the handler has ended in the same
        turn. A cancellation of the call cancels the handler and awaits its
        end through any further cancellations, then re-raises; an exception
        the handler ends with is taken on every path, so asyncio never
        reports it as unretrieved.
        """
        if not self.ended:
            signal = asyncio.get_running_loop().create_future()
            self._signals.add(signal)
            work = asyncio.ensure_future(handler())
            interrupted = False
            try:
                await asyncio.wait(
                    {work, signal}, return_when=asyncio.FIRST_COMPLETED
                )
            except asyncio.CancelledError:
                interrupted = True
            self._signals.discard(signal)
            if not work.done():
                work.cancel()
            while not work.done():
                try:
                    await asyncio.wait({work})
                except asyncio.CancelledError:
                    interrupted = True
            if interrupted:
                if not work.cancelled():
                    # The call's cancellation wins; the handler's own
                    # exception is taken so it is not reported unretrieved.
                    work.exception()
                raise asyncio.CancelledError
            if not signal.done():
                return work.result()
            if not work.cancelled():
                # The handler ended in the turn ``end`` came: its exception
                # is taken, so asyncio does not report it as unretrieved.
                work.exception()
        await context.abort(
            grpc.StatusCode.UNAVAILABLE, "the server is shutting down"
        )


class _HealthServicer(health.aio.HealthServicer):  # type: ignore[misc]
    """gRPC's health servicer, its ``Watch`` calls ended by ``calls``."""

    def __init__(self, calls: NonOwnerCalls) -> None:
        super().__init__()
        self.non_owner_calls = calls

    async def Watch(self, request: Any, context: Any) -> None:  # noqa: D102
        await self.non_owner_calls.serve(
            functools.partial(super().Watch, request, context), context
        )


class _ReflectionServicer(reflection.aio.ReflectionServicer):  # type: ignore[misc]
    """gRPC's reflection servicer, its streams ended by ``calls``."""

    def __init__(self, service_names: Any, calls: NonOwnerCalls) -> None:
        super().__init__(service_names)
        self.non_owner_calls = calls

    async def ServerReflectionInfo(  # noqa: D102
        self, request_iterator: Any, context: Any
    ) -> None:
        replies = super().ServerReflectionInfo(request_iterator, context)

        async def send() -> None:
            async for reply in replies:
                await context.write(reply)

        try:
            await self.non_owner_calls.serve(send, context)
        finally:
            await replies.aclose()


# @spec ING-EP-074
class _RpcEnds(grpc.aio.ServerInterceptor):  # type: ignore[misc]
    """Tells the owner registry when each RPC of the Riva service ends.

    gRPC calls an RPC's done callbacks once it has sent the RPC's status,
    which is later than the handler's return, or once nothing more will be
    sent: the RPC was cancelled, or its handler abandoned a send its client
    did not take in time.
    """

    def __init__(self, plugin: Any) -> None:
        self.plugin = plugin

    async def intercept_service(  # noqa: D102
        self, continuation: Any, details: Any
    ) -> Any:
        handler = await continuation(details)
        if handler is None or not details.method.startswith(
            f"/{RIVA_SERVICE_NAME}/"
        ):
            return handler
        kind = "stream_stream" if handler.request_streaming else "unary_unary"
        serve = getattr(handler, kind)

        async def counted(request: Any, context: Any) -> Any:
            registry = self.plugin.registry
            if registry is not None:
                registry.rpc_began(context)
                context.add_done_callback(lambda _: registry.rpc_ended(context))
            return await serve(request, context)

        return handler._replace(**{kind: counted})


# @spec ING-GRPC-001, ING-EP-074
def register_aio_services(
    server: grpc.aio.Server, servicer: RivaServicer
) -> tuple[health.aio.HealthServicer, NonOwnerCalls]:
    """Register the Riva servicer, standard health and reflection.

    Returns the health servicer and the ``NonOwnerCalls`` that ends the
    health ``Watch`` calls and the reflection streams when the drain asks
    for it.
    """
    rasr_grpc.add_RivaSpeechRecognitionServicer_to_server(servicer, server)
    calls = NonOwnerCalls()
    health_servicer = _HealthServicer(calls)
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
    reflection_pb2_grpc.add_ServerReflectionServicer_to_server(
        _ReflectionServicer(
            (RIVA_SERVICE_NAME, health.SERVICE_NAME, reflection.SERVICE_NAME),
            calls,
        ),
        server,
    )
    return health_servicer, calls


# @spec ING-GRPC-034
def build_server(
    config: FrontendConfig, servicer: RivaServicer
) -> tuple[grpc.aio.Server, health.aio.HealthServicer, NonOwnerCalls]:
    """An unbound ``grpc.aio`` server carrying the frontend's services.

    The receive cap is ``grpc_receive_max_bytes`` for every request message
    of both RPCs; keepalive is on only when ``grpc_keepalive_seconds`` is
    set. The caller binds the address and starts the server. The server
    applies neither ``--api-key`` nor ``VLLM_API_KEY``.
    """
    # @spec ING-EP-090
    options: list[tuple[str, Any]] = [
        ("grpc.max_receive_message_length", int(config.grpc_receive_max_bytes)),
    ]
    keepalive = getattr(config, "grpc_keepalive_seconds", None)
    if keepalive is not None:
        options.append(("grpc.keepalive_time_ms", int(keepalive * 1000)))
    server = grpc.aio.server(
        options=options, interceptors=[_RpcEnds(servicer._plugin)]
    )
    health_servicer, calls = register_aio_services(server, servicer)
    return server, health_servicer, calls


def _rpc_deadline(clock: Any, context: Any) -> float | None:
    """The RPC's absolute deadline, read once at servicer entry."""
    remaining = context.time_remaining()
    if remaining is None:
        return None
    return float(clock.monotonic()) + max(0.0, float(remaining))


class _Abandoned(Exception):
    """A write or the status exceeded its send bound: nothing more is sent."""


async def _abort(
    plugin: Any,
    context: Any,
    error: errors.FrontendError,
    *,
    rpc_deadline: float | None,
    record: Any = None,
) -> NoReturn:
    """End the RPC with ``error``'s status under the send bound.

    Raises what ``context.abort`` raises; a status the transport does not
    take within the bound raises ``_Abandoned`` instead. A status is
    terminal: past its bound it still gets one attempt that adds no wait.
    """
    status = plugin.catalog.grpc_status(error.code)
    try:
        await surfaces.bounded_send(
            plugin,
            context.abort(status, error.grpc_details()),
            record=record,
            rpc_deadline=rpc_deadline,
            terminal=True,
        )
    except TimeoutError:
        raise _Abandoned from None
    raise RuntimeError("context.abort returned")  # pragma: no cover


_TRANSPORT_GONE = errors.FrontendError("internal", "the transport is gone")


# ================================================================ servicer

_HALF_CLOSE = object()  # what a read returns at the client's half-close
_TRIGGER = object()  # what a read returns once the shutdown trigger is seen


# @spec ING-GRPC-026
def _streaming_result(
    text: str,
    *,
    final: bool,
    audio_processed: float,
    confidence: float,
    words: tuple[tuple[str, int, int, float], ...] | None = None,
) -> rasr.StreamingRecognitionResult:
    """Project one segment's text, its audio and its confidence.

    ``audio_processed`` is the real audio the model has processed when the
    report was made. ``confidence`` is the alternative-level value: 1.0 on
    an interim and on a final with text, 0.0 on an empty terminal final. A
    final carries, when the stream asked for them, its words with start,
    end (ms) and confidence. ``stability`` stays 0.0 and ``speaker_tag`` is
    unset.
    """
    alternative = rasr.SpeechRecognitionAlternative(
        transcript=text, confidence=confidence
    )
    if final and words is not None:
        alternative.words.extend(
            rasr.WordInfo(
                word=word, start_time=start, end_time=end, confidence=conf
            )
            for word, start, end, conf in words
        )
    result = rasr.StreamingRecognitionResult(
        alternatives=[alternative], audio_processed=audio_processed
    )
    if final:
        result.is_final = True
    return result


def _recognize_response(
    text: str, audio_processed: float
) -> rasr.RecognizeResponse:
    return rasr.RecognizeResponse(
        results=[
            rasr.SpeechRecognitionResult(
                alternatives=[
                    rasr.SpeechRecognitionAlternative(transcript=text)
                ],
                audio_processed=audio_processed,
            )
        ]
    )


class _ClientGone(Exception):
    """The client cancelled the RPC: no response is produced."""


class _RivaStream:
    """One ``StreamingRecognize`` call over its ``StreamOwner``.

    The handler reads the request iterator only between owner operations,
    one message at a time, through the owner's bounded ``receive``, and
    writes each response with ``context.write`` under the send bound. The
    client's cancellation reaches the owner at once through the context's
    done callback and ``fail``, which interrupts a running call.
    """

    def __init__(
        self,
        plugin: Any,
        owner: Any,
        record: Any,
        context: Any,
        requests: AsyncIterator[rasr.StreamingRecognizeRequest],
    ) -> None:
        self._plugin = plugin
        self._config = plugin.config
        self._owner = owner
        self.record = record
        self._context = context
        self._requests = requests.__aiter__()
        self._interim = True
        self._options: dict[str, Any] = {}
        self._projection = utterances.SegmentProjection()
        self._tasks: list[asyncio.Future[Any]] = []
        self.gone = False
        # Deferred RIFF header: the declared constraints and the bytes so far.
        self._riff: bytearray | None = None
        self._declared_rate = 0
        self._declared_channels = 0
        self._remaining: int | None = None

    # ------------------------------------------------------------ signals

    # @spec ING-LIFE-039, ING-LIFE-038
    def arm(self) -> None:
        self._context.add_done_callback(self._on_done)

    # @spec ING-LIFE-064, ING-ERR-062
    def _on_done(self, context: Any) -> None:
        """The RPC was terminated: a client disconnect, or the plugin's stop.

        A termination observed after the plugin began stopping the gRPC
        listener (its graceful or forced stop) is the plugin's cancellation
        of the owner and takes the shutdown abort row, never a client
        disconnect; the owner keeps a cause it already selected.
        """
        if self.gone or not context.cancelled():
            return
        self.gone = True
        if self._owner.state != "terminal":
            if getattr(self._plugin, "listener_stopping", False):
                cause = lease.Cause("service_unavailable", "shutdown", None)
            else:
                cause = lease.Cause("internal", "transport", None)
            self._tasks.append(
                surfaces.child(self.record, self._owner.fail(cause))
            )

    async def close(self) -> None:
        await surfaces.join(self._tasks)

    # ------------------------------------------------------------- writes

    async def _write(self, response: rasr.StreamingRecognizeResponse) -> None:
        """One response under the send bound; past it, the transport path.

        A response is an ordinary send: due after its bound, it is not
        started.
        """
        if self.gone:
            raise _ClientGone
        try:
            await surfaces.bounded_send(
                self._plugin,
                self._context.write(response),
                record=self.record,
                rpc_deadline=self._owner.rpc_deadline,
            )
        except Exception as failure:  # beyond the bound, or the write failed
            self.gone = True
            raise _Abandoned from failure

    async def abort(self, error: errors.FrontendError) -> NoReturn:
        """Project the owner's terminal error as the RPC's status."""
        await _abort(
            self._plugin,
            self._context,
            error,
            rpc_deadline=self._owner.rpc_deadline,
            record=self.record,
        )

    # -------------------------------------------------------------- reads

    async def _next_request(self) -> Any:
        try:
            return await self._requests.__anext__()
        except StopAsyncIteration:
            return _HALF_CLOSE

    async def _read(self) -> Any:
        """The next request, ``_HALF_CLOSE``, or ``_TRIGGER``."""
        if self.gone:
            raise _ClientGone
        try:
            return await self._call(self._owner.receive(self._next_request()))
        except lease.ShutdownObserved:
            return _TRIGGER

    async def _terminal(
        self, error: errors.FrontendError, phase: str
    ) -> errors.FrontendError:
        await surfaces.settle(self._owner, error, phase)
        return surfaces.selected_error(self._owner, error)

    async def _call(self, operation: Awaitable[T]) -> T:
        """One owner operation; a failure has already been cleaned up."""
        try:
            return await operation
        except errors.FrontendError:
            if self.gone:
                raise _ClientGone from None
            raise

    # --------------------------------------------------------------- flow

    # @spec ING-GRPC-002, ING-GRPC-016, ING-GRPC-019, ING-GRPC-020
    # @spec ING-GRPC-026, ING-GRPC-027, ING-GRPC-028, ING-GRPC-033
    # @spec ING-CORE-021, ING-LIFE-001, ING-LIFE-002, ING-LIFE-008
    # @spec ING-LIFE-024, ING-EOU-007
    # @spec ING-ERR-016, ING-VEH-007
    async def run(self) -> None:
        """Configure, stream and finalize; raise the terminal error."""
        owner = self._owner
        first = await self._read()
        if first is _TRIGGER:  # pragma: no cover - the owner ends it itself
            raise await self._terminal(
                errors.FrontendError("service_unavailable"), "shutdown"
            )
        if first is _HALF_CLOSE or not first.HasField("streaming_config"):
            raise await self._terminal(
                errors.FrontendError(
                    "protocol_order",
                    "the first message must carry streaming_config",
                ),
                "protocol",
            )
        locale, audio = await self._configure(first)
        await self._call(owner.open(locale=locale, **self._options))
        if audio is not None:
            owner.attach_frontend(audio)
        # One response per audio message, written once every ``feed`` for
        # it has returned, results possibly empty; NVIDIA's public streaming
        # client pairs response i with message i.
        while True:
            message = await self._read()
            if message is _HALF_CLOSE or message is _TRIGGER:
                break
            if message.HasField("streaming_config"):
                raise await self._terminal(
                    errors.FrontendError(
                        "protocol_order",
                        "streaming_config is allowed only as the first message",
                    ),
                    "protocol",
                )
            force, refused = utterances.force_eou(
                message.runtime_config, field_name="runtime_config"
            )
            if refused:
                raise await self._terminal(refused[0], "protocol")
            reports = await self._audio(message.audio_content, force=force)
            await self._respond(reports, interims=True)
        if self._riff:
            raise await self._terminal(
                errors.FrontendError(
                    "unsupported_format",
                    "the stream ended inside its RIFF/WAVE header",
                    fields=("encoding",),
                ),
                "protocol",
            )
        report = await self._call(owner.finalize())
        await self._respond([*owner.tail_reports, report], interims=False)

    async def _respond(self, reports: list[Any], *, interims: bool) -> None:
        """Write one response holding the results of ``reports``.

        Each final carries its own segment's text, in the session's order.
        One interim follows when the client asked for them, the stream is
        not finalizing, and the last report is open with text, changed or
        not. The response has no results when neither applies.
        """
        events = self._projection.project(reports)
        results = [
            _streaming_result(
                event.text,
                final=True,
                audio_processed=event.seconds,
                confidence=event.confidence,
                words=event.words,
            )
            for event in events
            if isinstance(event, utterances.Final)
        ]
        last = reports[-1] if reports else None
        interim = events[-1] if events else None
        if (
            interims
            and self._interim
            and last is not None
            and last.reason is None
            and str(last.text).strip()
            and isinstance(interim, utterances.Interim)
        ):
            results.append(
                _streaming_result(
                    interim.text,
                    final=False,
                    audio_processed=interim.seconds,
                    confidence=1.0,
                )
            )
        await self._write(rasr.StreamingRecognizeResponse(results=results))

    async def _configure(
        self, message: rasr.StreamingRecognizeRequest
    ) -> tuple[str, frontend.StreamingAudioFrontend | None]:
        """Validate the first message completely.

        Returns the locale and, for a concrete cell, the stream's audio
        frontend (``None`` while a deferred header is still to resolve).
        """
        plugin = self._plugin
        factory = plugin.factory
        streaming = message.streaming_config
        config = streaming.config
        rejections = validate_recognition_config(
            config,
            served_model=plugin.served_model,
            locales=frozenset(factory.locales),
            default_locale=factory.default_locale,
            supports_endpointing=lease.supports(factory, "endpointing"),
            supports_word_time_offsets=lease.supports(
                factory, "word_time_offsets"
            ),
        )
        if len(message.runtime_config):
            rejections.append(
                _field_error(
                    "invalid_config_field",
                    "runtime_config",
                    "the request-level rider is not supported",
                )
            )
        if rejections:
            raise await self._terminal(_primary(rejections), "protocol")
        self._interim = bool(streaming.interim_results)
        endpointing, _ = utterances.resolve_endpointing(
            endpointing_values(config.endpointing_config),
            supported=lease.supports(factory, "endpointing"),
            section="endpointing_config",
        )
        self._options = utterances.open_options(
            factory,
            endpointing=endpointing,
            word_time_offsets=config.enable_word_time_offsets,
            automatic_punctuation=config.enable_automatic_punctuation,
        )
        locale = config.language_code or str(factory.default_locale)
        if config.encoding == _UNSPECIFIED:
            self._riff = bytearray()
            self._declared_rate = config.sample_rate_hertz
            self._declared_channels = config.audio_channel_count
            return locale, None
        return locale, frontend.StreamingAudioFrontend(
            encoding=ENCODING_NAMES[config.encoding],
            sample_rate_hz=config.sample_rate_hertz,
        )

    # @spec ING-CORE-019, ING-LIFE-065, ING-GRPC-016, ING-FE-023
    async def _audio(self, data: bytes, *, force: bool = False) -> list[Any]:
        """Decode one message in bounded slices and feed each in turn.

        Returns the segment reports of every ``feed`` call, in order; a
        message that calls no ``feed`` returns none.

        A forced end-of-utterance follows the message's audio as a ``feed``
        of its own carrying the resampler's flushed lookahead (no samples
        at 16 kHz), so the forced segment holds every sample the client
        sent; a factory without endpointing ignores it, so it is not
        passed. Reads stay paused while a slice is fed. A message already
        read and validated when the shutdown trigger arrives is fed to its
        end, each slice under its bound clipped to ``D``; the next read then
        observes the trigger and the stream enters shutdown finalization,
        reading no further message.
        """
        owner = self._owner
        if self._riff is not None:
            resolved = await self._resolve_header(data)
            if resolved is None:
                return []
            data = resolved
        if self._remaining is not None:
            data = data[: self._remaining]
            self._remaining -= len(data)
        audio = owner.frontend
        force = force and lease.supports(self._plugin.factory, "endpointing")
        if audio is None or (not data and not force):
            return []
        bound = int(self._config.pre_submit_max_samples)
        reports: list[Any] = []
        for piece in audio.decode(data, max_samples=bound):
            reports.extend(await self._call(owner.feed(piece)))
        if force:
            reports.extend(
                await self._call(
                    owner.feed(audio.end_segment(), force_segment=True)
                )
            )
        return reports

    async def _resolve_header(self, data: bytes) -> bytes | None:
        """Buffer deferred-header bytes; return the audio once resolved."""
        assert self._riff is not None
        bound = int(self._config.max_riff_header_bytes)
        buffered = bytes(self._riff) + bytes(data)
        header = frontend.sniff_riff(buffered, max_header_bytes=bound)
        if header is None:
            self._riff = bytearray(buffered)
            return None
        problem = surfaces.header_problem(
            header, self._declared_rate, self._declared_channels
        )
        if problem is not None:
            raise await self._terminal(
                _format_error(problem, _RIVA_FORMAT_FIELDS), "protocol"
            )
        assert isinstance(header, frontend.RiffFormat)
        self._riff = None
        self._remaining = header.data_length
        self._owner.attach_frontend(
            frontend.StreamingAudioFrontend(
                encoding=header.encoding, sample_rate_hz=header.sample_rate_hz
            )
        )
        return buffered[header.data_offset :]


class RivaServicer(rasr_grpc.RivaSpeechRecognitionServicer):  # type: ignore[misc]
    """``nvidia.riva.asr.RivaSpeechRecognition`` over the plugin's seams."""

    def __init__(self, plugin: Any) -> None:
        """Serve ``plugin``'s factory, gate, registry, clock and catalog."""
        self._plugin = plugin

    # @spec ING-GRPC-001, ING-GRPC-015, ING-ERR-064, ING-ERR-060
    async def StreamingRecognize(  # noqa: N802 - the generated stub's name
        self,
        request_iterator: AsyncIterator[rasr.StreamingRecognizeRequest],
        context: Any,
    ) -> None:
        """One stream: admission, its owner, then the wire projection.

        Every terminal outcome is the owner's one selected cause, projected
        with ``context.abort``; a client cancellation produces no response,
        and a final is sent only after ``finish`` and ``release`` succeeded.
        After a write or status fails its send bound the handler ends with
        no status: nothing more is written, and the HTTP/2 stream stays open
        until the client cancels, its deadline passes, keepalive finds the
        peer dead or the server stops.
        """
        try:
            await self._streaming(request_iterator, context)
        except _Abandoned:
            raise asyncio.CancelledError from None

    # @spec ING-EP-095, ING-ADM-018, ING-LIFE-063, ING-GRPC-035
    async def _streaming(
        self,
        request_iterator: AsyncIterator[rasr.StreamingRecognizeRequest],
        context: Any,
    ) -> None:
        plugin = self._plugin
        clock = plugin.clock
        rpc_deadline = _rpc_deadline(clock, context)
        if context.cancelled():
            return
        if not plugin.streams_enabled:
            await _abort(
                plugin,
                context,
                surfaces.no_streams(),
                rpc_deadline=rpc_deadline,
            )
        admitted = plugin.ingress.try_admit(admission.OwnerKind.stream)
        if admitted is None:
            # A refusal that creates no owner: its handler awaits the status
            # inline (ING-EP-095).
            await _abort(
                plugin,
                context,
                plugin.ingress.refusal(admission.OwnerKind.stream),
                rpc_deadline=rpc_deadline,
            )
        registry = plugin.registry
        record = registry.register(
            admission.OwnerKind.stream, asyncio.current_task()
        )
        surfaces.hold(record)
        stream: _RivaStream | None = None
        try:
            owner = lease.StreamOwner(
                lease_opener=plugin.factory.open,
                surface="riva",
                config=plugin.config,
                clock=clock,
                registry=registry,
                record=record,
                catalog=plugin.catalog,
            )
            owner.rpc_deadline = rpc_deadline
            stream = _RivaStream(
                plugin, owner, record, context, request_iterator
            )
            stream.arm()
            try:
                await self._serve(stream, owner, context)
            except _Abandoned:
                # Cleaned up as for a disconnect; nothing further is sent.
                await surfaces.settle_shielded(
                    record, owner, _TRANSPORT_GONE, "transport"
                )
                raise
        finally:
            try:
                if stream is not None:
                    await stream.close()
            finally:
                surfaces.release_owner(registry, record, admitted)

    async def _serve(
        self, stream: _RivaStream, owner: Any, context: Any
    ) -> None:
        """Run the stream, then project its one terminal error, if any."""
        error: errors.FrontendError | None = None
        try:
            await stream.run()
        except errors.FrontendError as raised:
            error = raised
        except _ClientGone:
            return
        except _Abandoned:
            raise
        except asyncio.CancelledError:
            error = await self._cancelled(stream, owner, context)
        except Exception as unexpected:  # a bug here, not the client's
            error = errors.FrontendError(
                "internal", f"unexpected failure: {unexpected!r}"
            )
            await surfaces.settle_shielded(
                stream.record, owner, error, "transport"
            )
            error = surfaces.selected_error(owner, error)
        if error is not None and not stream.gone:
            await stream.abort(error)

    # @spec ING-LIFE-064, ING-LIFE-061, ING-ERR-062
    async def _cancelled(
        self, stream: _RivaStream, owner: Any, context: Any
    ) -> errors.FrontendError | None:
        """The handler's task was cancelled: clean up, then decide the end.

        Cleanup is joined through any further cancellation, so the record
        and admission outlive it (unless ``stop`` tore the plugin down). A
        client cancellation re-raises with no response. Otherwise the plugin
        cancelled the owner (``drain`` within the engine reserve, or
        ``stop``): the stream ends with the shutdown abort row.
        """
        shutdown = errors.FrontendError(
            "service_unavailable", "the server is shutting down"
        )
        await surfaces.settle_shielded(
            stream.record, owner, shutdown, "shutdown"
        )
        if context.cancelled() or stream.gone:
            raise asyncio.CancelledError
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            task.uncancel()
        return surfaces.selected_error(owner, shutdown)

    # @spec ING-GRPC-001, ING-GRPC-010, ING-GRPC-029, ING-GRPC-021
    # @spec ING-GRPC-032, ING-FILE-014, ING-ADM-018, ING-ADM-011
    async def Recognize(  # noqa: N802 - the generated stub's name
        self, request: rasr.RecognizeRequest, context: Any
    ) -> rasr.RecognizeResponse:
        """Validate and convert a complete request, then run it as a file.

        Every validation, the encoded-size and decoded-duration bounds and
        header inference finish before a file-gate permit is taken; at each
        boundary a cancellation or an already expired RPC deadline wins. A
        status that fails its send bound ends the handler with no status.
        The response itself is written by ``grpc.aio`` after the handler
        returns, so the frontend does not bound its delivery.
        """
        try:
            return await self._recognize(request, context)
        except _Abandoned:
            raise asyncio.CancelledError from None

    async def _recognize(
        self, request: rasr.RecognizeRequest, context: Any
    ) -> rasr.RecognizeResponse:
        plugin = self._plugin
        clock = plugin.clock
        deadline = _rpc_deadline(clock, context)
        await self._unary_boundary(context, deadline)
        if not plugin.files_enabled:
            await _abort(
                plugin,
                context,
                errors.FrontendError(
                    "unsupported_capability",
                    "complete files are not served by this deployment",
                ),
                rpc_deadline=deadline,
            )
        kind = admission.OwnerKind.recognize
        admitted = plugin.ingress.try_admit(kind)
        if admitted is None:
            await _abort(
                plugin,
                context,
                plugin.ingress.refusal(kind),
                rpc_deadline=deadline,
            )
        registry = plugin.registry
        record = registry.register(kind, asyncio.current_task())
        handed_over = False
        try:
            try:
                locale, audio, words = self._prepare(request)
            except errors.FrontendError as rejected:
                await self._unary_boundary(context, deadline)
                await _abort(plugin, context, rejected, rpc_deadline=deadline)
            await self._unary_boundary(context, deadline)
            from vllm_riva_frontend import files  # the files leaf's path

            # From here the file owner releases the admission and the record
            # exactly once, from its cleanup continuation if that outlasts
            # the call.
            handed_over = True
            try:
                seconds = _audio_seconds(audio)
                result = await files.recognize_file(
                    plugin,
                    audio,
                    locale,
                    word_time_offsets=words,
                    context=context,
                    deadline=deadline,
                    admission=admitted,
                    record=record,
                )
            except errors.FrontendError as failed:
                await _abort(plugin, context, failed, rpc_deadline=deadline)
        finally:
            if not handed_over:
                surfaces.unregister(registry, record)
                admitted.release()
        if isinstance(result, rasr.RecognizeResponse):
            return result
        return _recognize_response(str(result), seconds)

    async def _unary_boundary(
        self, context: Any, deadline: float | None
    ) -> None:
        if context.cancelled():
            raise asyncio.CancelledError
        if deadline is not None and self._plugin.clock.monotonic() >= deadline:
            await _abort(
                self._plugin,
                context,
                errors.FrontendError(
                    "request_timeout", "the RPC deadline expired"
                ),
                rpc_deadline=deadline,
            )

    def _prepare(
        self, request: rasr.RecognizeRequest
    ) -> tuple[str, np.ndarray | bytes, bool]:
        """The locale, the audio for the file path and the word-offset request.

        The audio is the 16 kHz mono samples on the session path and their
        WAV on core's path, so only one form outlives this call. Word
        offsets are accepted only when the file runs on the factory's
        ``transcribe_file`` and the factory supports them.

        Sizes are checked on the encoded bytes and the fixed-width cell
        before anything is decoded, so conversion never makes an unbounded
        second copy; nothing touches the filesystem.
        """
        plugin = self._plugin
        config = request.config
        settings = plugin.config
        factory = plugin.factory
        session = getattr(plugin, "file_path", None) == file_session.SESSION
        words = session and lease.supports(factory, "word_time_offsets")
        rejections = validate_recognition_config(
            config,
            served_model=plugin.served_model,
            locales=frozenset(factory.locales),
            default_locale=factory.default_locale,
            supports_word_time_offsets=words,
            streaming=False,
        )
        if rejections:
            raise _primary(rejections)
        locale = config.language_code or str(factory.default_locale)
        audio = memoryview(request.audio)
        limit = int(settings.unary_max_encoded_audio_bytes)
        if len(audio) > limit:
            raise errors.FrontendError(
                "request_too_large",
                f"the encoded audio is {len(audio)} bytes; limit {limit}",
                fields=("audio",),
            )
        if config.encoding == _UNSPECIFIED:
            encoding, rate, audio = _unary_header(
                audio,
                bound=int(settings.max_riff_header_bytes),
                declared_rate=config.sample_rate_hertz,
                declared_channels=config.audio_channel_count,
            )
        else:
            encoding = ENCODING_NAMES[config.encoding]
            rate = config.sample_rate_hertz
        seconds = frontend.duration_from_bytes(encoding, rate, len(audio))
        maximum = float(settings.unary_max_decoded_duration_seconds)
        if seconds > maximum:
            raise errors.FrontendError(
                "request_too_large",
                f"the audio lasts {seconds:.3f} s; the limit is {maximum:g} s",
                fields=("audio",),
            )
        samples = _decode_complete(
            audio, encoding, rate, int(settings.pre_submit_max_samples)
        )
        # The accessor's copy of the encoded audio is not needed once it is
        # decoded; dropping it keeps it and the WAV from being held together.
        del audio
        offsets = bool(config.enable_word_time_offsets)
        if session:
            return locale, samples, offsets
        return locale, frontend.encode_wav16(samples), offsets

    # @spec ING-GRPC-001, ING-GRPC-014
    async def GetRivaSpeechRecognitionConfig(  # noqa: N802 - the stub's name
        self, request: rasr.RivaSpeechRecognitionConfigRequest, context: Any
    ) -> rasr.RivaSpeechRecognitionConfigResponse:
        """The static description of the served model (``config_response``)."""
        del request, context
        return config_response(self._plugin)


def _audio_seconds(audio: np.ndarray | bytes) -> float:
    """The duration of a ``Recognize`` file's samples or WAV."""
    if isinstance(audio, np.ndarray):
        return len(audio) / frontend.OUTPUT_RATE
    from vllm_riva_frontend import files

    return files.wav_seconds(audio)


def _decode_complete(
    audio: memoryview, encoding: str, rate: int, slice_samples: int
) -> np.ndarray:
    """Decode a complete request into one preallocated 16 kHz array.

    The audio frontend decodes in bounded slices, each copied into place,
    so the decoded audio exists once (no list of slices joined afterwards).
    Resampling 8 kHz doubles the sample count; the drained tail is part of
    that count.
    """
    decoder = frontend.StreamingAudioFrontend(
        encoding=encoding, sample_rate_hz=rate
    )
    count = frontend.duration_from_bytes(encoding, rate, len(audio)) * rate
    capacity = int(round(count)) * (frontend.OUTPUT_RATE // rate) + 64
    samples = np.empty(capacity, dtype=np.float32)
    filled = 0

    def place(piece: np.ndarray) -> None:
        nonlocal samples, filled
        end = filled + len(piece)
        if end > samples.size:  # pragma: no cover - the count is exact
            samples = np.concatenate([samples[:filled], piece])
        else:
            samples[filled:end] = piece
        filled = end

    for piece in decoder.decode(audio, max_samples=slice_samples):
        place(piece)
    place(decoder.drain())
    return samples[:filled]


def _unary_header(
    audio: memoryview,
    *,
    bound: int,
    declared_rate: int,
    declared_channels: int,
) -> tuple[str, int, memoryview]:
    """Resolve, validate and strip a complete request's RIFF/WAVE header."""
    header = frontend.sniff_riff(audio, max_header_bytes=bound)
    if header is None:
        header = frontend.FormatError(
            ("encoding",), "the request ends inside its RIFF/WAVE header"
        )
    problem = surfaces.header_problem(header, declared_rate, declared_channels)
    if problem is not None:
        raise _format_error(problem, _RIVA_FORMAT_FIELDS)
    assert isinstance(header, frontend.RiffFormat)
    payload = audio[header.data_offset :]
    if header.data_length is not None:
        if len(payload) < header.data_length:
            raise errors.FrontendError(
                "invalid_audio",
                f"the RIFF data chunk declares {header.data_length} bytes and "
                f"the request carries {len(payload)}",
                fields=("audio",),
            )
        payload = payload[: header.data_length]
    return header.encoding, header.sample_rate_hz, payload


__all__ = [
    "ENCODING_NAMES",
    "FIELD_DISPOSITIONS",
    "RIVA_SERVICE_NAME",
    "NonOwnerCalls",
    "RivaServicer",
    "build_server",
    "config_response",
    "register_aio_services",
    "validate_recognition_config",
]
