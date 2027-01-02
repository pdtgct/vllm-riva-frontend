"""The session seam and the per-stream owner that drives it.

The model plugin publishes a session factory under the entry-point group
``vllm_riva_frontend.session_factories``; the frontend reaches it only
through the structural protocols below and reads seam errors only through
their ``session_error`` and ``reason`` attributes. ``StreamOwner`` is the one
serialized owner of a live stream on either streaming surface: it makes
every lease call, bounds every call and every wait for client input through
the plugin's clock, selects exactly one terminal cause and runs the
state-aware cleanup.

How a surface drives an owner:

1. Register the owner task, then build ``StreamOwner``; the
   preconfiguration bound starts at construction and the owner attaches
   itself to its record as the shutdown observer.
2. Bound each wait for client input: either through ``receive(awaitable)``,
   which applies the owner's current bound and, after the shutdown trigger,
   reads nothing and raises ``ShutdownObserved``; or by reading ``bounds``
   and handing an expiry to ``fail``.
3. ``open``, ``attach_frontend``, then ``feed`` each decoded slice and
   ``update_locale`` as the dialect asks; ``feed`` returns the session's
   segment reports.
4. End the stream with ``finalize()`` (the terminal report, only after
   ``finish`` and ``release`` succeeded) or ``fail(cause)``.
5. A surface sets ``record.held_by_handler``, so the record outlives the
   owner's cleanup while the handler still sends. When the handler ends, a
   ``record.continuation`` that is still running (or a send left
   unsettled) holds the stream's admission and record: release them from
   its done callback, not before.

Every owner method that ends the stream raises ``FrontendError`` carrying
the one selected cause, so the surface projects that cause and nothing
else. ``finalization`` tells a surface whether a final belongs to a
client-selected or a shutdown finalization.
"""

from __future__ import annotations

import asyncio
import contextlib
import enum
import inspect
import math
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar, runtime_checkable

import numpy as np
import numpy.typing as npt

from .engine_exit import EngineExit
from .errors import (
    FrontendError,
    engine_dead,
    project_seam_error,
    seam_error,
)

T = TypeVar("T")

#: The entry-point group this package owns for session factories.
SESSION_FACTORIES_GROUP = "vllm_riva_frontend.session_factories"

# ------------------------------------------------------------------ protocol


# @spec ING-CORE-033
@runtime_checkable
class WordTiming(Protocol):
    """One word of a closed segment, as the session reports it."""

    word: str
    start_ms: int
    end_ms: int
    confidence: float


# @spec ING-CORE-033
@runtime_checkable
class SegmentReport(Protocol):
    """The session's view of one segment after a completion report.

    ``reason`` is ``None`` while the segment is open and ``"model"``,
    ``"forced"`` or ``"terminal"`` once it is closed; ``text`` is the
    segment's own text, not the stream's (every final after the stream's
    first keeps its leading space, so the finals concatenate into the
    stream's transcript); ``processed_samples`` counts the real 16 kHz
    samples of every completed unit; ``words`` is set on closed reports
    only, when the stream asked for word times.
    """

    generation: int
    text: str
    reason: str | None
    processed_samples: int
    words: tuple[WordTiming, ...] | None


@dataclass(frozen=True)
class EndpointingOptions:
    """The end-of-utterance options the frontend hands to ``open``.

    Each field is in milliseconds or a fraction; ``None`` means the server
    default. The model plugin reads them by attribute name.
    """

    start_history_ms: int | None = None
    start_threshold: float | None = None
    stop_history_ms: int | None = None
    stop_threshold: float | None = None
    early_stop_history_ms: int | None = None
    early_stop_threshold: float | None = None


# @spec ING-CORE-033
@runtime_checkable
class SessionLease(Protocol):
    """One engine stream the model plugin's factory opened."""

    async def feed(
        self,
        samples: npt.NDArray[np.float32],
        *,
        on_accepted: Callable[[int], object],
        force_segment: bool = False,
    ) -> list[SegmentReport]:
        """Hand over one piece; returns its segment reports in unit order.

        One report per unit after which the open segment has text, changed
        or not, and one per segment the piece closes.
        """

    async def update_locale(self, locale: str) -> None:
        """Apply a locale to every unit packed after the call."""

    async def flush(self) -> SegmentReport:
        """Send the final tail; returns the terminal report."""

    async def finish(self) -> None:
        """End the engine stream normally."""

    async def abort(self) -> None:
        """End the engine stream abnormally."""

    async def release(self) -> None:
        """Return the slot; returns once the generation task has ended."""


# @spec ING-CORE-033
@runtime_checkable
class SessionFactory(Protocol):
    """What the frontend uses of the model plugin's session factory.

    A factory may also declare ``supports_endpointing``,
    ``supports_word_time_offsets``, ``supports_punctuation_cleanup`` and
    ``supports_strip_punctuation``, which say which ``open`` options it
    takes. They are not protocol members, because a factory may omit them:
    the frontend reads them only through ``supports``, which takes an absent
    flag as false, and passes an option only when its flag is true, so it
    never passes an option a factory lacks.

    A factory that declares ``supports_transcribe_file`` also offers
    ``async transcribe_file(samples, *, locale, endpointing=None,
    word_time_offsets=False, punctuation_cleanup=False)``: one complete file
    as one stream, returning a transcript with ``finals`` (the closed,
    non-empty reports in order), ``text``, ``words`` and
    ``processed_samples``. It refuses and fails as ``open`` and the lease
    do, and a cancellation of the awaiting task ends its stream. Both
    complete-file entries call it when declared (files leaf); it is not a
    protocol member either.

    A factory that declares ``supports_long_files`` offers
    ``async transcribe_file(samples, *, locale)`` for audio of any length,
    with ``word_time_offsets`` and ``punctuation_cleanup`` where it declares
    them. ``samples`` is a read-only memory map; the file route's long files
    go there (files leaf), whatever ``supports_transcribe_file`` says.
    """

    locales: frozenset[str]
    default_locale: str | None

    async def open(
        self,
        *,
        locale: str,
        endpointing: EndpointingOptions | None = None,
        word_time_offsets: bool = False,
        punctuation_cleanup: bool = False,
        strip_punctuation: bool = False,
        leading_space: bool = True,
    ) -> SessionLease:
        """Open one lease; may raise a refusal or a failure.

        The frontend never passes ``leading_space``: every final after the
        stream's first keeps its leading space.
        """

    async def drain(self, deadline: float) -> list[BaseException]:
        """Await orphan cleanup until ``deadline``; return faults once."""

    def teardown_all(self) -> set[asyncio.Task[Any]]:
        """Terminal close; returns the cancelled tasks."""


# @spec ING-CORE-033
def supports(factory: Any, option: str) -> bool:
    """Whether ``factory`` declares ``supports_<option>`` true."""
    return getattr(factory, f"supports_{option}", False) is True


#: What a closed report's ``reason`` may be.
CLOSED_REASONS = frozenset({"model", "forced", "terminal"})


# @spec ING-CORE-033, ING-LIFE-017
def check_report(report: Any, *, terminal: bool = False) -> str | None:
    """What is wrong with one report of the session, or ``None``.

    The owner reads only the attributes of ``SegmentReport``; a report that
    lacks one or carries a wrong type is a failed call. A terminal report
    (``flush``'s) must have ``reason`` ``"terminal"``, and only it may.
    """
    generation = getattr(report, "generation", None)
    if not _count(generation):
        return "a report has no generation"
    if not isinstance(getattr(report, "text", None), str):
        return "a report has no text"
    reason = getattr(report, "reason", "missing")
    if terminal and reason != "terminal":
        return "flush returned no terminal report"
    if not terminal and reason == "terminal":
        return "feed returned a terminal report"
    if reason is not None and reason not in CLOSED_REASONS:
        return f"a report has an unknown reason {reason!r}"
    if not _count(getattr(report, "processed_samples", None)):
        return "a report has no processed_samples"
    words = getattr(report, "words", None)
    if words is None:
        return None
    if reason is None:
        return "an open report carries words"
    if not isinstance(words, Sequence) or isinstance(words, str | bytes):
        return "a report's words are not a sequence"
    for word in words:
        if not isinstance(getattr(word, "word", None), str):
            return "a word has no text"
        if not (
            _count(getattr(word, "start_ms", None))
            and _count(getattr(word, "end_ms", None))
        ):
            return "a word has no times"
        confidence = getattr(word, "confidence", None)
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, float | int)
            or not math.isfinite(confidence)
        ):
            return "a word has no confidence"
    return None


def _count(value: Any) -> bool:
    """Whether ``value`` is a non-negative ``int`` (``bool`` is not one)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


# ----------------------------------------------------------------- discovery


def _startup_error(failures: list[str]) -> Exception:
    # Imported here: lifecycle imports this module.
    from .lifecycle import StartupError

    return StartupError(failures)


def _no_factory_error(failure: str) -> Exception:
    from .config import NoSessionFactoryError

    return NoSessionFactoryError([failure])


# @spec ING-CORE-012, ING-CORE-017, ING-CORE-014
def discover_session_factory(
    engine_client: Any,
    *,
    selected: str | None,
    entry_points: Callable[..., Iterable[Any]],
    discard: Callable[[object], None],
) -> object:
    """Find the one session factory that serves the engine's model.

    Every constructor in the group is called with ``(engine_client,
    engine_client.model_config)`` unchanged, whether or not ``selected``
    names one: a constructor's raise is the engine-capability check, so any
    raise fails startup with its message. ``None`` means it does not serve
    the model. Exactly one must accept, unless ``selected`` names an entry
    point, whose result alone is then used. Every failure is a
    ``StartupError`` naming the entry points (``NoSessionFactoryError`` when
    every constructor declined and ``selected`` is unset); a factory built
    and then not used is handed to ``discard``, which the plugin uses to
    settle it (ING-EP-069).
    """
    points = list(entry_points(group=SESSION_FACTORIES_GROUP))
    names = ", ".join(point.name for point in points) or "none"
    model_config = engine_client.model_config

    accepted: list[tuple[str, object]] = []
    failures: list[str] = []
    first_error: BaseException | None = None
    for point in points:
        try:
            factory = point.load()(engine_client, model_config)
        except Exception as error:
            failures.append(
                f"session factory {point.name!r} failed to construct: {error}"
            )
            first_error = first_error or error
            continue
        if factory is not None:
            accepted.append((point.name, factory))
    if selected is not None and all(point.name != selected for point in points):
        failures.append(
            f"riva_frontend.session_factory names {selected!r}, which is "
            f"not an entry point of {SESSION_FACTORIES_GROUP} "
            f"(entry points: {names})"
        )

    if failures:
        for _, factory in accepted:
            discard(factory)
        raise _startup_error(failures) from first_error
    if selected is not None:
        unused = [factory for name, factory in accepted if name != selected]
        accepted = [item for item in accepted if item[0] == selected]
        for factory in unused:
            discard(factory)
    if len(accepted) != 1:
        for _, factory in accepted:
            discard(factory)
        if selected is not None and not accepted:
            problem = f"session factory {selected!r} does not serve this model"
        elif selected is not None:
            problem = (
                f"several entry points named {selected!r} serve this model "
                f"(entry points: {names})"
            )
        elif not accepted:
            raise _no_factory_error(
                f"no session factory in {SESSION_FACTORIES_GROUP} serves "
                f"this model (entry points: {names})"
            )
        else:
            serving = ", ".join(name for name, _ in accepted)
            problem = (
                f"several session factories serve this model: {serving} "
                f"(entry points: {names}); set "
                "riva_frontend.session_factory to select one"
            )
        raise _startup_error([problem])

    return accepted[0][1]


# @spec ING-CORE-015
def resolve_locale(
    client_locale: str | None, factory: Any, *, field: str
) -> str:
    """The stream's locale: the client's, validated, or the default.

    ``field`` is the dialect's locale field, named in a refusal: a locale
    outside the factory's ``locales`` is ``unknown_locale``; naming none while
    the factory has no ``default_locale`` is ``invalid_config_field``.
    """
    if client_locale:
        if client_locale in factory.locales:
            return client_locale
        raise FrontendError(
            "unknown_locale",
            detail=(
                f"locale {client_locale!r} is not served; served locales: "
                f"{', '.join(sorted(factory.locales))}"
            ),
            fields=(field,),
        )
    default = factory.default_locale
    if default is None:
        raise FrontendError(
            "invalid_config_field",
            detail="the model has no default locale, so a locale is required",
            fields=(field,),
        )
    return str(default)


# ------------------------------------------------------------ owner shapes


class OwnerState(enum.StrEnum):
    """The stream owner's states (session design, The stream owner)."""

    awaiting_configuration = "awaiting_configuration"
    configured = "configured"
    streaming = "streaming"
    finalizing = "finalizing"
    terminal = "terminal"


class LeaseState(enum.StrEnum):
    """The owner's view of its lease's state."""

    open = "open"
    flushed = "flushed"
    failed = "failed"
    aborted = "aborted"
    released = "released"


#: Phases that are deadlines; ``Cause.deadline`` is set for these.
DEADLINE_PHASES = frozenset(
    {
        "preconfiguration",
        "first_audio",
        "idle",
        "lease_call",
        "duration",
        "finalization",
        "cleanup",
        "rpc_deadline",
        "drain",
    }
)
#: Phases of causes that are not deadlines.
EVENT_PHASES = frozenset(
    {"transport", "protocol", "input", "engine", "factory", "shutdown"}
)

#: The catalog code a deadline phase selects when it expires first.
# @spec ING-ERR-017, ING-ERR-018, ING-ERR-019, ING-ERR-020, ING-ERR-048
_EXPIRY_CODES = {
    "preconfiguration": "configuration_timeout",
    "first_audio": "idle_timeout",
    "idle": "idle_timeout",
    "lease_call": "service_unavailable",
    "duration": "request_timeout",
    "finalization": "finalization_timeout",
    "cleanup": "internal",
    "rpc_deadline": "request_timeout",
    "drain": "service_unavailable",
}
_EXPIRY_DETAILS = {
    "preconfiguration": "configuration and open exceeded the "
    "preconfiguration bound",
    "first_audio": "no audio was accepted within the first-audio bound",
    "idle": "no audio was accepted within the idle bound",
    "lease_call": "a session call exceeded its bound",
    "duration": "the session exceeded max_session_duration",
    "finalization": "finalization exceeded its bound",
    "cleanup": "session cleanup exceeded its bound",
    "rpc_deadline": "the RPC deadline passed",
    "drain": "the server is shutting down",
}


@dataclass(frozen=True)
class Cause:
    """The one terminal cause an owner selected.

    ``phase`` is a deadline phase (``DEADLINE_PHASES``) or an event phase
    (``EVENT_PHASES``); ``deadline`` is the absolute ``clock.monotonic()``
    deadline for a deadline phase and ``None`` otherwise. ``error`` keeps a
    projected seam error (its detail, fields and authority) when the cause
    came from one.
    """

    code: str
    phase: str
    deadline: float | None = None
    error: FrontendError | None = field(default=None, compare=False, repr=False)


@dataclass
class Timer:
    """One owner bound.

    ``deadline`` is the running absolute deadline (``None`` while disarmed
    or suspended); ``suspended`` is the remaining time of a client-idle
    timer held while a lease call is outstanding.
    """

    name: str
    seconds: float | None
    deadline: float | None = None
    suspended: float | None = None

    @property
    def armed(self) -> bool:
        """Whether the timer runs or is held suspended."""
        return self.deadline is not None or self.suspended is not None

    def arm(self, now: float) -> None:
        """Start the full bound from ``now`` (no-op for an unset bound)."""
        self.suspended = None
        self.deadline = None if self.seconds is None else now + self.seconds

    def disarm(self) -> None:
        """Stop the timer."""
        self.deadline = None
        self.suspended = None

    def suspend(self, now: float) -> None:
        """Hold the remaining time while a lease call is outstanding."""
        if self.deadline is not None:
            self.suspended = max(0.0, self.deadline - now)
            self.deadline = None

    def resume(self, now: float) -> None:
        """Run again from ``now`` with the time it kept."""
        if self.suspended is not None:
            self.deadline = now + self.suspended
            self.suspended = None


# @spec ING-LIFE-062
@dataclass
class Bounds:
    """The owner's timers (session design, Bounds)."""

    preconfiguration: Timer
    first_audio: Timer
    idle: Timer
    lease_call: Timer
    duration: Timer
    finalization: Timer
    cleanup: Timer

    @classmethod
    def from_config(cls, config: Any) -> Bounds:
        """The bounds a ``FrontendConfig`` sets (``None`` for an unset one)."""
        return cls(
            preconfiguration=Timer(
                "preconfiguration", config.preconfiguration_timeout
            ),
            first_audio=Timer("first_audio", config.first_audio_timeout),
            idle=Timer("idle", config.session_idle_timeout),
            lease_call=Timer("lease_call", config.lease_call_timeout),
            duration=Timer("duration", config.max_session_duration),
            finalization=Timer(
                "finalization", config.session_finalization_timeout
            ),
            cleanup=Timer("cleanup", config.session_cleanup_timeout),
        )

    def timers(self) -> tuple[Timer, ...]:
        """Every timer, in the layout's order."""
        return (
            self.preconfiguration,
            self.first_audio,
            self.idle,
            self.lease_call,
            self.duration,
            self.finalization,
            self.cleanup,
        )


class ShutdownObserved(Exception):
    """``receive`` after the shutdown trigger: read nothing, finalize.

    A surface's main loop answers it with ``finalize()`` (the shutdown
    finalization); a receive observer of a running client-selected
    finalization simply stops.
    """

    def __init__(self, trigger: Any) -> None:
        """Carry the trigger the owner observed."""
        super().__init__("the server is shutting down")
        self.trigger = trigger


def _trigger_of(error: BaseException) -> Any:
    """The shutdown trigger a cancellation carries as its message, if any."""
    from .lifecycle import ShutdownTrigger

    for arg in error.args:
        if isinstance(arg, ShutdownTrigger):
            return arg
        if type(arg).__name__ == "ShutdownTrigger":
            return arg
    return None


def _uncancel() -> None:
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        task.uncancel()


def _close(awaitable: object) -> None:
    """Close an unawaited coroutine so it never warns."""
    if inspect.iscoroutine(awaitable):
        awaitable.close()


# -------------------------------------------------------------------- owner


def _engine_dead(phase: str) -> Cause:
    """The cause of a call that the dead engine left waiting."""
    error = engine_dead()
    return Cause(error.code, phase, error=error)


# @spec ING-LIFE-063, ING-LIFE-056, ING-CORE-009, ING-CORE-032, ING-CORE-018
class StreamOwner:
    """The one serialized owner of one live stream.

    It makes every lease call itself, one at a time, each as a child task of
    its registry record so a call can be cancelled without cancelling the
    surface. Exactly one terminal cause is selected; cleanup runs once, in
    one shielded task, as the lease's state allows (never the lease's
    ``teardown()``, whether or not the plugin is stopping), and it
    unregisters the record when it ends, unless the surface's handler holds
    the record (``held_by_handler``) and removes it itself. A cancelled call
    that has not settled when the cleanup bound expires does not hold the
    stream's answer: the cleanup task becomes the record's continuation,
    which waits for the call before it makes any other lease call and runs
    the rest of the cleanup.
    """

    def __init__(
        self,
        *,
        lease_opener: Callable[..., Awaitable[Any]],
        surface: str,
        config: Any,
        clock: Any,
        registry: Any,
        record: Any,
        catalog: Any,
    ) -> None:
        """Bind one registered stream; its preconfiguration bound starts."""
        self._opener = lease_opener
        self.surface = surface
        self._config = config
        self._clock = clock
        self._registry = registry
        self._record = record
        self._catalog = catalog
        self.bounds = Bounds.from_config(config)
        self.bounds.preconfiguration.arm(clock.monotonic())
        #: The lease-method names called, in order.
        self.calls: list[str] = []
        #: Failures with reason ``engine_dead`` this owner met (escalations).
        self.escalations: list[BaseException] = []
        #: Called with each escalation, when set.
        self.on_escalation: Callable[[BaseException], object] | None = None
        #: Secondary failures recorded during cleanup.
        self.cleanup_errors: list[BaseException] = []
        self._state = OwnerState.awaiting_configuration
        self._lease: Any = None
        self._lease_state: LeaseState | None = None
        self._cause: Cause | None = None
        self._frontend: Any = None
        self._outstanding = 0
        self._fed = 0  # 16 kHz samples the lease accepted, tail included
        self._call: asyncio.Future[Any] | None = None
        self._call_name: str | None = None
        self._cleanup: asyncio.Future[None] | None = None
        # Resolved once the stream may be answered: the cleanup ended, or
        # its bound expired with a cancelled call still unsettled.
        self._answer: asyncio.Future[None] | None = None
        self._detached = False
        self._changed = asyncio.Event()
        self._receiving: set[asyncio.Future[Any]] = set()
        self._trigger: Any = None
        # Resolved once the owner has acted on the trigger (ING-EP-074).
        self._trigger_taken: asyncio.Future[None] | None = None
        self._shutdown = False
        self._finalization: str | None = None
        self._transcript: Any = None
        self._rpc_deadline: float | None = None
        self._clients_suspended = False
        self._handed_over = False
        #: Reports the ``feed`` of finalization's drained tail returned.
        self.tail_reports: list[Any] = []
        # The record names this owner as its shutdown observer, so the
        # vehicle can raise the trigger on it.
        attach = getattr(registry, "attach_owner", None)
        if callable(attach):
            attach(record, self)
        else:
            with contextlib.suppress(AttributeError, TypeError):
                record.owner = self

    # -- observable state ---------------------------------------------------

    @property
    def state(self) -> OwnerState:
        """``awaiting_configuration`` ... ``terminal``."""
        return self._state

    @property
    def lease_state(self) -> LeaseState | None:
        """The owner's view of the lease; ``None`` before ``open`` returns."""
        return self._lease_state

    @property
    def cause(self) -> Cause | None:
        """The one selected terminal cause, or ``None``."""
        return self._cause

    @property
    def frontend(self) -> Any:
        """The stream's audio frontend, ``None`` until attached."""
        return self._frontend

    @property
    def outstanding_samples(self) -> int:
        """Samples handed to ``feed`` whose ``on_accepted`` has not fired."""
        return self._outstanding

    @property
    def finalization(self) -> str | None:
        """``"client"`` or ``"shutdown"`` once finalization was accepted."""
        return self._finalization

    @property
    def drain_deadline(self) -> float | None:
        """The drain deadline ``D`` once the trigger was observed."""
        return None if self._trigger is None else self._trigger.deadline

    @property
    def samples_fed(self) -> int:
        """The 16 kHz samples handed to ``feed`` whose call succeeded.

        It counts every handoff, the drained resampler tail of finalization
        included, so after a successful ``finalize`` it is all the audio the
        model has processed.
        """
        return self._fed

    @property
    def shutdown_observed(self) -> bool:
        """Whether the shutdown trigger reached this owner."""
        return self._trigger is not None

    @property
    def shutdown_mode(self) -> bool:
        """Whether the trigger came before any cause and finalization."""
        return self._shutdown

    @property
    def trigger_taken(self) -> asyncio.Future[None] | None:
        """Resolved once the owner has acted on the shutdown trigger.

        ``None`` before the trigger. Resolved when the owner's finalization
        has a lease call in flight, a cause is selected, or the stream is
        terminal, so the vehicle's graceful listener stop finds every stream
        owner inside its shutdown finalization (ING-EP-074, ING-LIFE-064).
        """
        return self._trigger_taken

    def _mark_taken(self) -> None:
        taken = self._trigger_taken
        if taken is None or taken.done():
            return
        if (
            self._cause is not None
            or self._state is OwnerState.terminal
            or (self._finalization is not None and self._call is not None)
        ):
            taken.set_result(None)

    @property
    def handed_over(self) -> bool:
        """Whether a cancelled ``release`` left the session to the factory."""
        return self._handed_over

    @property
    def rpc_deadline(self) -> float | None:
        """The RPC's absolute deadline, when the surface has one."""
        return self._rpc_deadline

    @rpc_deadline.setter
    def rpc_deadline(self, deadline: float | None) -> None:
        self._rpc_deadline = deadline
        self._notify()

    def attach_frontend(self, frontend: Any) -> None:
        """Attach the stream's audio frontend once its cell is known."""
        self._frontend = frontend

    # -- surface operations -------------------------------------------------

    # @spec ING-CORE-011, ING-LIFE-022, ING-LIFE-032, ING-LIFE-036
    # @spec ING-CORE-014
    async def open(self, locale: str, **options: Any) -> None:
        """Open the lease under the preconfiguration bound.

        ``options`` are the further ``open`` keywords the surface resolved
        (``endpointing``, ``word_time_offsets``, ``punctuation_cleanup``),
        passed unchanged. On success the owner is ``configured`` and the
        first-audio and duration bounds start. A refusal or failure ends the
        stream with its projected code; a bound that expires cancels
        ``open``, and a lease the owner never received is the factory's to
        clean up.
        """
        await self._guarded(self._open(locale, options))

    # @spec ING-FE-007, ING-FE-015, ING-LIFE-040, ING-LIFE-041
    # @spec ING-LIFE-042, ING-LIFE-021
    async def feed(
        self, samples: npt.ArrayLike, *, force_segment: bool = False
    ) -> list[Any]:
        """Hand one decoded piece to the lease; returns its segment reports.

        ``force_segment`` goes with the last ``feed`` call of the piece
        only. The piece's credit is taken when ``feed`` is called and released
        once, by that call's ``on_accepted``, which also resets the idle
        bound; client-idle timing is suspended while the call is outstanding
        and the call runs under ``lease_call_timeout``.
        """
        return await self._guarded(self._feed(samples, force_segment))

    # @spec ING-LIFE-007, ING-LIFE-042
    async def update_locale(self, locale: str) -> None:
        """Run a validated locale change through the serialized lease.

        A refusal leaves the stream and the prior locale unchanged; any other
        failure, or ``lease_call_timeout``, ends the stream.
        """
        await self._guarded(self._update_locale(locale))

    # @spec ING-LIFE-002, ING-LIFE-003, ING-LIFE-017, ING-LIFE-025, ING-FE-009
    # @spec ING-LIFE-027, ING-LIFE-028, ING-LIFE-029, ING-LIFE-044
    # @spec ING-ERR-023
    async def finalize(self) -> Any:
        """Run the one finalization sequence and return the terminal report.

        The audio frontend's drained tail is fed, then ``flush`` (always,
        zero audio included; a result that is not a terminal report is a
        failed ``flush``), then ``finish`` and ``release``. Reports the tail's
        ``feed`` returned are kept in ``tail_reports``. The report is returned
        only
        after both succeeded and no cause was selected meanwhile; otherwise
        the selected cause is raised as ``FrontendError``.
        """
        return await self._guarded(self._finalize())

    # @spec ING-NIMWS-031
    async def end_unflushed(self) -> None:
        """End a stream that fed no audio, with no ``flush`` and no final.

        The open lease takes ``abort`` then ``release`` under the cleanup
        bound, as any lease that was never flushed does, with no cause
        selected, so no final-tail unit runs. A cause selected before or
        meanwhile is raised as ``FrontendError``, as ``finalize`` raises it;
        so is a failed ``abort`` or ``release`` (``service_unavailable`` for
        ``engine_dead``, else ``internal``), a cancelled ``abort`` or a
        cleanup-bound expiry (``internal``), as on any otherwise normal end,
        the first one observed standing.
        """
        await self._guarded(self._end_unflushed())

    # @spec ING-NIMWS-030
    def audio_held(self) -> None:
        """Count audio the surface holds unfed as accepted audio.

        A Realtime connection holds its audio until its first ``commit``;
        the held audio ends the first-audio bound and restarts the idle
        bound as audio handed to ``feed`` would.
        """
        self._audio_accepted()

    # @spec ING-LIFE-026, ING-LIFE-035, ING-LIFE-036, ING-LIFE-038
    # @spec ING-ERR-014, ING-LIFE-064
    async def fail(self, cause: Cause) -> None:
        """Select ``cause`` (unless one is already selected) and clean up.

        The current ``open``, ``feed``, ``update_locale``, ``flush`` or
        ``finish`` is cancelled and settles before the shielded cleanup runs;
        a running ``release`` is never cancelled. Returns after cleanup, or
        once the cleanup bound expired with a cancelled call unsettled; the
        record's continuation then owns the rest.
        """
        self._select(cause)
        await self._join_cleanup()

    # @spec ING-LIFE-062, ING-LIFE-022, ING-LIFE-040, ING-LIFE-043
    # @spec ING-ERR-056, ING-LIFE-034, ING-LIFE-052
    async def receive(self, awaitable: Awaitable[T]) -> T:
        """Wait for one client message under the owner's current bound.

        Before ``open`` the bound is the preconfiguration bound; after it,
        the first-audio or idle bound and the duration bound; during a
        client-selected finalization (the receive observer), the
        finalization bound; and always the RPC deadline. Expiry selects the
        earliest deadline's cause, cleans up and raises ``FrontendError``.
        After the shutdown trigger nothing is read: the pending read is
        cancelled and ``ShutdownObserved`` is raised (an owner with no lease
        ends with the shutdown code instead). Transport exceptions propagate.
        """
        return await self._guarded(self._receive(awaitable))

    # @spec ING-LIFE-053, ING-LIFE-054, ING-LIFE-055, ING-LIFE-031
    # @spec ING-LIFE-048, ING-ERR-062
    def observe_shutdown(self, trigger: Any) -> None:
        """Observe the drain's shutdown trigger (deadline ``D``).

        An owner with neither a client-selected finalization nor an abnormal
        cause selects provisional shutdown mode: any later failure or
        deadline takes the shutdown abort row. A pending client read is
        cancelled (never a lease call); an outstanding call settles under its
        own deadline with the wait clipped to ``D``.
        """
        if self._trigger is not None or self._state is OwnerState.terminal:
            return
        self._trigger = trigger
        self._trigger_taken = asyncio.get_running_loop().create_future()
        if self._cause is None and self._finalization is None:
            self._shutdown = True
        for task in list(self._receiving):
            task.cancel()
        self._notify()
        self._mark_taken()

    # -- operation bodies ---------------------------------------------------

    async def _open(self, locale: str, options: dict[str, Any]) -> None:
        await self._check_live()
        if self._lease is not None or self._call is not None:
            raise RuntimeError("a stream owner opens exactly one lease")
        if self._trigger is not None:
            await self._end_with(Cause("service_unavailable", "shutdown"))
        task = await self._invoke(
            "open", "open", lambda: self._opener(locale=locale, **options)
        )
        if self._cause is None and task.cancelled():
            self._select(self._cancelled_inside("factory"))
        elif self._cause is None and task.exception() is not None:
            error = task.exception()
            assert error is not None
            if self._retryable_refusal(error):
                # ING-ERR-063: the session stays unconfigured, under its
                # original preconfiguration bound, for a corrected update.
                self._call = self._call_name = None
                raise project_seam_error(error)
            self._select(self._failure(error, "factory"))
        if self._cause is not None:
            await self._join_cleanup()
            raise self._error()
        now = self._clock.monotonic()
        self._state = OwnerState.configured
        self.bounds.preconfiguration.disarm()
        self.bounds.first_audio.arm(now)
        self.bounds.duration.arm(now)
        self._notify()

    # @spec ING-ERR-063, ING-NIMWS-022
    def _retryable_refusal(self, error: BaseException) -> bool:
        """A Realtime ``open`` refused for its configuration: retry open.

        A refusal of the locale or of an end-of-utterance option leaves no
        cause: on the Realtime adapter the client may correct it with a
        further ``transcription_session.update``; on gRPC the refusal ends
        the stream like any other.
        """
        return self.surface == "realtime" and seam_error(error) in (
            ("refused", "locale"),
            ("refused", "endpointing"),
        )

    async def _feed(self, samples: npt.ArrayLike, force: bool) -> list[Any]:
        await self._check_streaming()
        pieces = np.asarray(samples, dtype=np.float32)
        if pieces.ndim != 1:
            pieces = pieces.reshape(-1)
        limit = int(self._config.pre_submit_max_samples)
        reports: list[Any] = []
        starts = list(range(0, pieces.size, limit))
        if force and not starts:
            starts = [0]  # a force with no audio still reaches the session
        for index, start in enumerate(starts):
            last = index == len(starts) - 1
            reports.extend(
                await self._feed_piece(
                    pieces[start : start + limit],
                    "call",
                    force=force and last,
                )
            )
        return reports

    async def _update_locale(self, locale: str) -> None:
        await self._check_streaming()
        task = await self._lease_call("update_locale", "call", locale)
        if self._cause is None and not task.cancelled():
            error = task.exception()
            if error is not None and seam_error(error)[0] == "refused":
                raise project_seam_error(error)
        await self._raise_on_failure(task)

    async def _finalize(self) -> Any:
        if self._transcript is not None and self._cause is None:
            return self._transcript
        await self._check_live()
        if self._lease is None:
            code = "service_unavailable" if self._trigger else "protocol_order"
            await self._end_with(
                Cause(code, "shutdown" if self._trigger else "protocol")
            )
        if self._finalization is None:
            self._begin_finalization()

        if self._frontend is not None:
            tail = np.asarray(self._frontend.drain(), dtype=np.float32)
            if tail.size:
                self.tail_reports.extend(await self._feed_piece(tail, "final"))

        task = await self._lease_call("flush", "final")
        await self._raise_on_failure(task)
        report = task.result()
        problem = check_report(report, terminal=True)
        if problem is not None:
            await self._end_with(
                Cause(
                    "internal",
                    "engine",
                    error=FrontendError(
                        "internal", detail=f"the session's {problem}"
                    ),
                )
            )

        task = await self._lease_call("finish", "final")
        await self._raise_on_failure(task)

        # Terminal cleanup goes on to ``release`` only; the final is
        # exposed only after it succeeded.
        await self._join_cleanup()
        if self._cause is not None:
            raise self._error()
        if self._lease_state is not LeaseState.released:
            self._select(Cause("internal", "cleanup"))
            raise self._error()
        self._transcript = report
        return report

    async def _end_unflushed(self) -> None:
        await self._check_live()
        if self._lease is None:
            raise RuntimeError("the stream has no open lease")
        if self._finalization is None:
            self._begin_finalization()
        await self._join_cleanup()
        if self._cause is None and self._lease_state is not LeaseState.released:
            # An unreleased lease is the stream's cause (a cleanup-bound
            # expiry, a failed or cancelled ``abort`` and a failed
            # ``release`` selected their own as they were observed).
            self._select(Cause("internal", "cleanup"))
        if self._cause is not None:
            raise self._error()

    async def _receive(self, awaitable: Awaitable[T]) -> T:
        if self._cause is not None:
            _close(awaitable)
            await self._join_cleanup()
            raise self._error()
        if self._state is OwnerState.terminal:
            _close(awaitable)
            raise RuntimeError("the stream has ended; nothing is read")
        if self._trigger is not None:
            _close(awaitable)
            await self._shutdown_receive()
        task: asyncio.Future[T] = self._child(awaitable)
        self._receiving.add(task)
        try:
            while not task.done():
                due = self._due("input")
                await self._until({task}, None if due is None else due[0])
                if task.done():
                    break
                if self._cause is not None or self._trigger is not None:
                    break
                if due is not None and self._clock.monotonic() >= due[0]:
                    self._select(self._expired(due))
                    break
        except BaseException:
            task.cancel()
            raise
        finally:
            self._receiving.discard(task)
        if not task.done():
            task.cancel()
            await asyncio.wait({task})
        if self._cause is not None:
            await self._join_cleanup()
            raise self._error()
        if self._trigger is not None:
            if not task.cancelled():
                task.exception()  # unread traffic is not classified
            await self._shutdown_receive()
        if task.cancelled() and self._has_ended():
            # The stream ended normally while the read was pending (the
            # receive observer's read at the end of a finalization): no
            # cause, as for a read that starts after the end.
            raise RuntimeError("the stream has ended; nothing is read")
        message = task.result()
        if self._state is OwnerState.configured:
            self._state = OwnerState.streaming
        return message

    def _has_ended(self) -> bool:
        """Whether the stream is terminal now (it may change at any await)."""
        return self._state is OwnerState.terminal

    async def _shutdown_receive(self) -> Any:
        if self._lease is None:
            await self._end_with(Cause("service_unavailable", "shutdown"))
        raise ShutdownObserved(self._trigger)

    # -- lease calls ----------------------------------------------------------

    async def _feed_piece(
        self, piece: npt.NDArray[np.float32], kind: str, *, force: bool = False
    ) -> list[Any]:
        count = int(piece.size)
        if count == 0 and not force:
            return []
        self._outstanding += count
        credited = True

        def on_accepted(accepted: int) -> None:
            nonlocal credited
            if credited:
                credited = False
                self._outstanding -= count
                # An empty forced feed carries no audio: it neither arms
                # nor resets the audio timers.
                if count:
                    self._audio_accepted()

        extra = {"force_segment": True} if force else {}
        try:
            task = await self._lease_call(
                "feed", kind, piece, on_accepted=on_accepted, **extra
            )
        finally:
            if credited:
                credited = False
                self._outstanding -= count
        await self._raise_on_failure(task)
        self._fed += count
        reports = list(task.result() or ())
        for report in reports:
            problem = check_report(report)
            if problem is not None:
                await self._end_with(
                    Cause(
                        "internal",
                        "engine",
                        error=FrontendError(
                            "internal", detail=f"the session's {problem}"
                        ),
                    )
                )
        return reports

    async def _lease_call(
        self, name: str, kind: str, *args: Any, **kwargs: Any
    ) -> asyncio.Future[Any]:
        """Run one lease call under ``kind``'s bounds; returns its task."""
        method = getattr(self._lease, name)
        client_call = kind == "call"
        if client_call:
            now = self._clock.monotonic()
            self.bounds.lease_call.arm(now)
            self._suspend_client_timers(now)
        try:
            return await self._invoke(
                name, kind, lambda: method(*args, **kwargs)
            )
        finally:
            if client_call:
                self.bounds.lease_call.disarm()
                if self._state not in (
                    OwnerState.finalizing,
                    OwnerState.terminal,
                ):
                    self._resume_client_timers(self._clock.monotonic())

    async def _invoke(
        self, name: str, kind: str, start: Callable[[], Awaitable[Any]]
    ) -> asyncio.Future[Any]:
        """Run ``start()`` as the owner's one in-flight call and settle it."""
        if name != "open":
            self.calls.append(name)

        async def started() -> Any:
            # ``start()`` runs inside the task, so a call that raises while
            # its arguments bind (a factory whose ``open`` requires another
            # argument) fails the call like any other raise.
            return await start()

        task = self._spawn(name, started())
        self._call, self._call_name = task, name
        self._mark_taken()
        await self._settle(task, kind)
        return task

    def _spawn(self, name: str, call: Awaitable[Any]) -> asyncio.Future[Any]:
        """Start one call as a child task of the record.

        The call's outcome updates the owner's view of the lease inside the
        task, at the instant it completes, so whoever sees the task done
        sees the lease state it left.
        """
        recorded = False

        async def tracked() -> Any:
            nonlocal recorded
            try:
                result = await call
            except BaseException as error:
                recorded = True
                self._outcome(name, None, error)
                raise
            recorded = True
            self._outcome(name, result, None)
            return result

        def settled(task: asyncio.Future[Any]) -> None:
            if self._call is task:
                self._call = self._call_name = None
            if not recorded:
                # Cancelled before it started: the call never ran.
                _close(call)
                self._outcome(name, None, asyncio.CancelledError())

        task = self._child(tracked())
        task.add_done_callback(settled)
        return task

    async def _settle(self, task: asyncio.Future[Any], kind: str) -> None:
        """Wait for the in-flight call under the deadlines of ``kind``.

        The first deadline to expire selects its cause and the cleanup task
        cancels the call; a cause selected elsewhere does the same. The
        shutdown trigger only clips the wait to ``D``. A call that the dead
        engine left waiting selects its cause in the same way (ING-EP-120).
        Once a cause stands, the call's settlement is awaited only until the
        cleanup answers the stream, so the caller may return with the call
        still running.
        """
        engine = EngineExit(self._registry, self._clock)
        while not task.done():
            if self._cause is not None:
                answer = self._start_cleanup()
                if answer.done():
                    return
                await self._until({task, answer}, None)
                continue
            due = self._due(kind)
            await self._until(
                {task, *engine.pending},
                engine.clip(None if due is None else due[0]),
            )
            if task.done():
                return
            if (
                self._cause is None
                and due is not None
                and self._clock.monotonic() >= due[0]
            ):
                self._select(self._expired(due))
            elif engine.expired:
                phase = "factory" if kind == "open" else "engine"
                self._select(_engine_dead(phase))

    def _outcome(
        self, name: str, result: Any, error: BaseException | None
    ) -> None:
        """Track the lease's state from one call's outcome."""
        if self._call is asyncio.current_task():
            self._call = self._call_name = None
        cancelled = isinstance(error, asyncio.CancelledError)
        if error is not None and seam_error(error)[1] == "engine_dead":
            self._escalate(error)
        if name == "open":
            if error is None:
                self._lease = result
                self._lease_state = LeaseState.open
            return
        state = self._lease_state
        if name in ("feed", "update_locale"):
            refused = error is not None and seam_error(error)[0] == "refused"
            if error is not None and not refused and state is LeaseState.open:
                self._lease_state = LeaseState.failed
        elif name == "flush":
            if error is None:
                self._lease_state = LeaseState.flushed
            elif state is LeaseState.open:
                self._lease_state = LeaseState.failed
        elif name == "abort":
            self._lease_state = LeaseState.aborted
        elif name == "release":
            if error is None:
                self._lease_state = LeaseState.released
            elif cancelled:
                self._handed_over = True

    async def _raise_on_failure(self, task: asyncio.Future[Any]) -> None:
        """Turn a failed call, or a cause selected meanwhile, into the end."""
        if self._cause is None:
            if task.cancelled():
                self._select(self._cancelled_inside("engine"))
            elif task.exception() is not None:
                self._select(self._failure(task.exception(), "engine"))
        if self._cause is not None:
            await self._join_cleanup()
            raise self._error()

    # -- cause and cleanup ----------------------------------------------------

    def _select(self, cause: Cause) -> bool:
        """Record ``cause`` unless a cause stands; an abnormal cause is final.

        In provisional shutdown mode every cause but a transport failure
        becomes the shutdown abort row (``service_unavailable``, phase
        ``shutdown``): the session is being shut down. A cause selected after
        the stream ended normally is recorded too; it suppresses a final whose
        send has not begun.
        """
        if self._cause is not None:
            return False
        if self._shutdown and cause.phase not in (
            "transport",
            "shutdown",
            "drain",
        ):
            cause = Cause("service_unavailable", "shutdown")
        self._cause = cause
        self._notify()
        self._mark_taken()
        return True

    async def _end_with(self, cause: Cause) -> None:
        """Select ``cause``, clean up and raise the selected cause."""
        self._select(cause)
        await self._join_cleanup()
        raise self._error()

    def _start_cleanup(self) -> asyncio.Future[None]:
        """Start the one cleanup task; return the future of the answer."""
        if self._answer is None:
            self._answer = asyncio.get_running_loop().create_future()
        if self._cleanup is None:
            self._cleanup = self._child(self._terminate())
            self._cleanup.add_done_callback(lambda _: self._mark_answered())
        return self._answer

    def _mark_answered(self) -> None:
        if self._answer is not None and not self._answer.done():
            self._answer.set_result(None)

    async def _join_cleanup(self) -> None:
        """Start the cleanup if needed and wait, shielded, for the answer.

        That is the end of the cleanup, or the expiry of its bound with a
        cancelled call unsettled (the record's continuation goes on).
        """
        answer = self._start_cleanup()
        while not answer.done():
            try:
                await asyncio.shield(answer)
            except asyncio.CancelledError as error:
                if answer.done():
                    break
                trigger = _trigger_of(error)
                if trigger is None:
                    raise
                self.observe_shutdown(trigger)
                _uncancel()
        cleanup = self._cleanup
        if cleanup is not None and cleanup.done() and not cleanup.cancelled():
            failure = cleanup.exception()
            if failure is not None:
                raise failure

    # @spec ING-LIFE-059, ING-LIFE-060, ING-LIFE-035, ING-LIFE-020
    # @spec ING-LIFE-027, ING-LIFE-064, ING-ERR-005, ING-ERR-035
    async def _terminate(self) -> None:
        """The one terminal cleanup, as the lease's state allows.

        The current call is cancelled and settles first. An open or failed
        lease takes ``abort`` then ``release``; a flushed or aborted one
        ``release`` only; a pending ``open`` is cancelled with no lease
        call. The lease's ``teardown()`` is never called, also while the
        plugin stops. The settlement, ``abort`` and ``release`` share one
        cleanup bound fixed now (``_arm_cleanup``). A call the bound cannot
        wait for is still started and runs to its first suspension before
        it is cancelled, so a cancelled ``release`` hands the session to the
        factory's cleanup, and it is awaited. A cancelled call still
        unsettled when the bound ends detaches this task as the record's
        continuation: the stream is answered, and the task waits for the
        call before the next lease call, until the cleanup ends.
        """
        try:
            self._arm_cleanup()
            await self._quiesce()
            if self._lease is None or self._lease_state is LeaseState.released:
                return
            if self._lease_state in (LeaseState.open, LeaseState.failed):
                await self._cleanup_call("abort")
            await self._cleanup_call("release")
            # Read through the property: the calls above changed the state.
            if self.lease_state is not LeaseState.released:
                self._select(Cause("internal", "cleanup"))
        finally:
            self._end()

    def _arm_cleanup(self) -> None:
        """Fix the cleanup bound once, as cleanup begins.

        While a ``drain`` call runs its graceful work (``D`` set and not
        passed) it is the time remaining to ``D``, not capped by
        ``session_cleanup_timeout``; at any other time (core draining with
        no ``drain`` call, after ``D``, in the settlement, in ``stop``) it is
        ``session_cleanup_timeout`` from now. Neither ``D`` passing nor a
        later cancellation of the owner moves it.
        """
        now = self._clock.monotonic()
        timer = self.bounds.cleanup
        drain_deadline = self._graceful_deadline()
        if drain_deadline is not None and now < drain_deadline:
            timer.suspended = None
            timer.deadline = drain_deadline
        else:
            timer.arm(now)

    def _graceful_deadline(self) -> float | None:
        """``D`` while a ``drain`` call runs its graceful work, or ``None``."""
        registry = self._registry
        if bool(getattr(registry, "send_bounds_passed", False)):
            return None
        deadline = getattr(registry, "drain_deadline", None)
        return None if deadline is None else float(deadline)

    async def _quiesce(self) -> None:
        """Cancel the in-flight call and wait until it settled."""
        while True:
            task = self._call
            if task is None or task.done():
                return
            task.cancel()
            await self._settle_cancelled(task)

    async def _settle_cancelled(self, task: asyncio.Future[Any]) -> None:
        """Wait for a cancelled call to settle; answer at the cleanup bound.

        Within the bound the wait holds the stream's answer. Past it the
        stream is answered and the wait goes on unbounded in the record's
        continuation, so no other lease call overlaps the unsettled one.
        """
        if not await self._settled_within_bound(task):
            self._detach()
            await self._shielded(asyncio.wait({task}))

    async def _settled_within_bound(self, task: asyncio.Future[Any]) -> bool:
        """Whether a cancelled call settles before the cleanup deadline.

        The death of the engine shortens the wait (ING-EP-120).
        An expired deadline still gives the call one turn of the loop to
        act on its cancellation, so a call that settles at once is never
        reported unsettled.
        """
        engine = EngineExit(self._registry, self._clock)
        while not task.done():
            deadline = self._cleanup_deadline()
            await self._shielded(
                self._until({task, *engine.pending}, engine.clip(deadline))
            )
            if task.done():
                break
            if engine.expired or (
                deadline is not None and self._clock.monotonic() >= deadline
            ):
                return False
        return True

    def _detach(self) -> None:
        """Answer the stream while a cancelled call is still unsettled.

        The cleanup task becomes the record's continuation, which keeps the
        record registered until the cleanup ends (the vehicle's settlement
        awaits it). On an otherwise normal path the expiry is the cleanup
        cause.
        """
        if self._detached:
            return
        self._detached = True
        self._select(Cause("internal", "cleanup"))
        cleanup = self._cleanup
        if cleanup is not None:
            attach = getattr(self._registry, "attach_continuation", None)
            if callable(attach):
                attach(self._record, cleanup)
            else:
                with contextlib.suppress(AttributeError, TypeError):
                    self._record.continuation = cleanup
        self._conclude(keep_cleanup=True)
        self._mark_answered()

    async def _shielded(self, awaitable: Awaitable[Any]) -> None:
        """Await one cleanup step, shielded from cancellation.

        Every cancellation is absorbed, the plugin's settlement included:
        cleanup ends by its own bound, never by a cancellation.
        """
        step = self._child(awaitable)
        while not step.done():
            try:
                await asyncio.wait({step})
            except asyncio.CancelledError:
                _uncancel()

    async def _cleanup_call(self, name: str) -> None:
        self.calls.append(name)
        task = self._spawn(name, getattr(self._lease, name)())
        self._call, self._call_name = task, name
        # Let the call start and run to its first suspension, whatever the
        # budget left: a spent budget must still hand the session over.
        await self._shielded(asyncio.sleep(0))
        engine = EngineExit(self._registry, self._clock)
        while not task.done() and not engine.expired:
            deadline = self._cleanup_deadline()
            if deadline is not None and self._clock.monotonic() >= deadline:
                break
            await self._shielded(
                self._until({task, *engine.pending}, engine.clip(deadline))
            )
        if not task.done():
            if engine.expired:
                self._select(_engine_dead("engine"))
            # The expiry is the cause as it is observed, so a later cleanup
            # failure never replaces it; an already selected cause stands.
            self._select(Cause("internal", "cleanup"))
            task.cancel()
            await self._settle_cancelled(task)
        error = None if task.cancelled() else task.exception()
        if error is not None:
            self.cleanup_errors.append(error)
        if name in ("release", "abort") and error is not None:
            # Selected as it is observed, so a later cleanup failure never
            # replaces it; an already selected cause stands.
            projected = project_seam_error(error, call=name)
            self._select(Cause(projected.code, "engine", error=projected))
        elif task.cancelled() and engine.dead:
            self._select(_engine_dead("engine"))  # core cancelled the call
        elif name == "abort" and task.cancelled():
            # An abort cancelled from outside the owner did not end the
            # session (one the cleanup bound cut short selected above).
            self._select(Cause("internal", "cleanup"))

    def _cleanup_deadline(self) -> float | None:
        """The cleanup bound fixed at its start; never clipped afterwards."""
        return self.bounds.cleanup.deadline

    def _conclude(self, *, keep_cleanup: bool = False) -> None:
        """Make the stream terminal: timers stopped, pending reads cancelled.

        ``keep_cleanup`` leaves the cleanup bound armed for a continuation,
        whose spent budget still applies to the calls it makes.
        """
        if self._state is OwnerState.terminal:
            return
        self._state = OwnerState.terminal
        self._mark_taken()
        for timer in self.bounds.timers():
            if not (keep_cleanup and timer is self.bounds.cleanup):
                timer.disarm()
        for task in list(self._receiving):
            task.cancel()
        self._notify()

    def _end(self) -> None:
        """The cleanup ended: the stream is terminal.

        The record goes with it unless the surface's handler holds it
        (``held_by_handler``): the handler may still be sending its final,
        error or close, which the drain and ``stop`` must reach, so the
        handler's end removes the record instead.
        """
        self._conclude()
        self.bounds.cleanup.disarm()
        if not getattr(self._record, "held_by_handler", False):
            with contextlib.suppress(KeyError, ValueError):
                self._registry.unregister(self._record)
        self._mark_answered()

    def _escalate(self, error: BaseException) -> None:
        self.escalations.append(error)
        hooks = (
            self.on_escalation,
            getattr(self._registry, "escalate", None),
        )
        for hook in hooks:
            if callable(hook):
                with contextlib.suppress(Exception):
                    hook(error)
                return

    def _failure(self, error: BaseException | None, phase: str) -> Cause:
        """The cause a failed seam call selects (errors leaf mapping)."""
        if error is None:
            return Cause("internal", phase)
        projected = project_seam_error(error)
        return Cause(projected.code, phase, error=projected)

    def _cancelled_inside(self, phase: str) -> Cause:
        """The cause of a call that was cancelled, but not by its owner.

        Core cancels what waits on its sockets when its engine dies;
        otherwise only the server does it, as it shuts down.
        """
        if EngineExit(self._registry, self._clock).dead:
            return _engine_dead(phase)
        return Cause("service_unavailable", "shutdown")

    def _expired(self, due: tuple[float, str]) -> Cause:
        deadline, phase = due
        return Cause(_EXPIRY_CODES[phase], phase, deadline)

    def _error(self) -> FrontendError:
        cause = self._cause
        if cause is None:
            return FrontendError("internal", detail="the stream ended")
        if cause.error is not None and cause.error.code == cause.code:
            return cause.error
        detail = _EXPIRY_DETAILS.get(
            cause.phase, f"the stream ended ({cause.phase})"
        )
        return FrontendError(cause.code, detail=detail)

    # -- timing ---------------------------------------------------------------

    def _due(self, kind: str) -> tuple[float, str] | None:
        """The earliest deadline of a wait of ``kind``, with its phase.

        Ties go to the phase timer over the RPC deadline and ``D``.
        """
        b = self.bounds
        timers: tuple[Timer, ...]
        if kind == "open":
            timers = (b.preconfiguration,)
        elif kind == "call":
            timers = (b.lease_call, b.duration)
        elif kind == "final":
            timers = (b.finalization,)
        elif self._state is OwnerState.awaiting_configuration:
            timers = (b.preconfiguration,)
        elif self._state is OwnerState.finalizing:
            timers = (b.finalization,)
        else:
            timers = (b.first_audio, b.idle, b.duration)
        candidates = [
            (timer.deadline, 0, timer.name)
            for timer in timers
            if timer.deadline is not None
        ]
        if self._rpc_deadline is not None:
            candidates.append((self._rpc_deadline, 1, "rpc_deadline"))
        if self._clipped_to_d():
            candidates.append((self._trigger.deadline, 2, "drain"))
        if not candidates:
            return None
        deadline, _, phase = min(candidates)
        return deadline, phase

    def _clipped_to_d(self) -> bool:
        """Whether the owner's waits clip to the trigger's ``D``.

        From the trigger until the vehicle's settlement begins, when the
        clipping ends for the rest of the ``drain`` call (ING-EP-110).
        """
        return self._trigger is not None and not bool(
            getattr(self._registry, "send_bounds_passed", False)
        )

    async def _until(
        self, futures: set[asyncio.Future[Any]], deadline: float | None
    ) -> None:
        """Wait for one of ``futures``, a state change, or ``deadline``.

        The deadline is a ``clock.sleep`` in a child task, so the wait
        creates no task outside the owner's record. A cancellation carrying
        the shutdown trigger is observed, not propagated.
        """
        helpers = [self._child(self._changed.wait())]
        if deadline is not None:
            remaining = max(0.0, deadline - self._clock.monotonic())
            helpers.append(self._child(self._clock.sleep(remaining)))
        try:
            await asyncio.wait(
                {*futures, *helpers}, return_when=asyncio.FIRST_COMPLETED
            )
        except asyncio.CancelledError as error:
            trigger = _trigger_of(error)
            if trigger is None:
                raise
            self.observe_shutdown(trigger)
            _uncancel()
        finally:
            for helper in helpers:
                helper.cancel()

    def _child(self, awaitable: Awaitable[T]) -> asyncio.Future[T]:
        """A task kept under the owner's record until it ends."""
        task = asyncio.ensure_future(awaitable)
        children = getattr(self._record, "children", None)
        if isinstance(children, set):
            children.add(task)
            task.add_done_callback(children.discard)
        return task

    def _notify(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    def _begin_finalization(self) -> None:
        now = self._clock.monotonic()
        self._finalization = "shutdown" if self._shutdown else "client"
        self._state = OwnerState.finalizing
        b = self.bounds
        for timer in (b.first_audio, b.idle, b.duration, b.lease_call):
            timer.disarm()
        b.finalization.arm(now)
        self._notify()

    def _suspend_client_timers(self, now: float) -> None:
        self.bounds.first_audio.suspend(now)
        self.bounds.idle.suspend(now)
        self._clients_suspended = True

    def _resume_client_timers(self, now: float) -> None:
        self.bounds.first_audio.resume(now)
        self.bounds.idle.resume(now)
        self._clients_suspended = False

    def _audio_accepted(self) -> None:
        """Accepted audio replaces first-audio timing and resets idle."""
        b = self.bounds
        b.first_audio.disarm()
        if self._state in (OwnerState.finalizing, OwnerState.terminal):
            return
        if b.idle.seconds is None:
            return
        if self._clients_suspended:
            b.idle.deadline = None
            b.idle.suspended = b.idle.seconds
        else:
            b.idle.arm(self._clock.monotonic())

    # -- guards ---------------------------------------------------------------

    async def _check_live(self) -> None:
        if self._cause is not None:
            await self._join_cleanup()
            raise self._error()
        if self._state is OwnerState.terminal:
            raise RuntimeError("the stream has ended")

    async def _check_streaming(self) -> None:
        await self._check_live()
        if self._lease is None:
            raise RuntimeError("the stream has no open lease")
        if self._state is OwnerState.finalizing:
            await self._end_with(Cause("session_terminal", "protocol"))
        if self._state is OwnerState.configured:
            self._state = OwnerState.streaming

    # @spec ING-LIFE-064
    async def _guarded(self, operation: Awaitable[T]) -> T:
        """Run one owner operation; the owner's own cancellation ends it.

        A cancellation the owner did not ask for is the plugin's (the
        vehicle's settlement in ``drain`` or ``stop``): the owner keeps a
        cause it already selected and otherwise takes the shutdown abort
        row, and cleans up by lease state under its cleanup bound.
        """
        try:
            return await operation
        except asyncio.CancelledError:
            self._select(Cause("service_unavailable", "shutdown"))
            await self._join_cleanup()
            # The cancellation became the stream's cause; it is consumed.
            _uncancel()
            raise self._error() from None
