"""A scriptable session factory and lease.

They satisfy the structural protocol of the HLD's "Session-factory seam" and
the model plugin's session design (``SessionFactory``: ``locales``,
``default_locale``, the ``supports_*`` flags, ``open(*, locale, ...)``,
``drain(deadline) -> list``, ``teardown_all() -> set``; ``SessionLease``:
``feed(samples, *, on_accepted, force_segment=False) -> list[Report]``,
``update_locale(locale) -> None``, ``flush() -> Report``, ``finish()``,
``abort()``, ``release()`` and the synchronous ``teardown()``).

Reports. A scripted ``feed`` may return strings, each the open segment's
text so far, which the lease turns into open ``Report`` values; a scripted
``flush`` may return a string, the text of the terminal ``Report``. Report
values pass through unchanged. Unscripted, both come from the lease's small
session model: ``script_unit(labels, eou=False)`` queues the labels the
engine reports for the lease's next unit of ``UNIT_SAMPLES`` samples (each
``(piece, frame, confidence)``, ``frame`` within the unit), followed by an
end-of-utterance when ``eou``; the model then closes segments, pads a forced
end-of-utterance's remainder (keeping labels before the real-audio frame),
decodes ``▁`` pieces to spaces and groups words as the session protocol
describes, in the simplest form the conformance suite needs. With nothing
queued, ``feed`` returns no report and ``flush`` the terminal report of
``factory.final_text``.

Every call is recorded with its arguments in one global order
(``factory.calls``; a lease also keeps its own ``calls``). Each operation can
be scripted per call with ``script(name, *behaviours)``:

* ``Return(value)``: return ``value`` (``Return()`` returns the default);
* ``Raise(exc)``: raise ``exc``;
* ``Block()``: park until the test calls ``release()``, then do ``then``;
  ``Block(delay_cancel=True)`` is a call that delays its cancellation until
  ``release()``.

``lease.after(name, callback)`` runs ``callback()`` synchronously when a call
of ``name`` succeeds, just before it returns, so a test can act at the
instant a call completes (for example deliver client traffic the moment
``release`` succeeds).

Outstanding credit: a lease counts the samples handed to ``feed`` and not
yet acknowledged through ``on_accepted`` (``outstanding``) and keeps the
largest such count (``peak_outstanding``), so a test can check the
pre-submit bound from the lease's side. As the model plugin's session design
requires, ``on_accepted`` always fires before ``feed`` returns successfully:
by default ``feed`` acknowledges at once, before its scripted behaviour;
with ``defer_acceptance`` set, ``feed`` stays pending until the test calls
``acknowledge()``, which fires the callback while ``feed`` is still running
(``running == "feed"``), and only then performs its behaviour and returns.
So a test can observe the caller's credit at the instant of the callback,
with ``feed`` still blocked.

The factory's tasks model the factory obligations of the session design
("Seam conformance", "Factory obligations" 1 to 11), so a settlement test
sees factory work that outlives the owner that handed a session over:

* **Generation task.** ``open`` starts one per session (``generation``)
  before its own scripted wait. Its first step records the engine call
  ``generate``; it then runs until ``flush`` succeeds (normal end),
  ``fail_generation`` ends it with an exception, or it is cancelled. Its
  cancellation handler records ``abort`` as an engine call and awaits the
  lease's scripted ``"engine_abort"`` behaviour (``Return()`` by default; a
  ``Block`` keeps the handler awaiting the engine's abort; a ``Raise`` makes
  the handler raise), then ends cancelled.
* **Who cancels it.** The factory requests its cancellation at most once:
  ``abort`` requests it before its own scripted behaviour, then awaits the
  task's end, cancelling nothing more when the behaviour or the wait is
  cancelled or raises; a lease failure while the task runs requests it at
  the failure (obligation 10); a cancelled ``open`` requests it and hands a
  started session to a cleanup task (one whose generation task never started
  is dropped, untracked: it never runs its body and ends at the next loop
  turn). ``cancel_requests`` counts these requests. ``teardown_all`` and
  ``teardown()`` cancel unconditionally. No other factory code cancels it
  (obligation 5). Every request is logged (``cancel_log``); a request made
  after the handler began is in ``late_cancellations``, and a cancellation
  the factory did not request (someone else cancelled a factory task) is in
  ``foreign_cancellations``.
* **Retirement.** These ends of a generation task do not establish
  retirement: an engine abort that a cancellation other than
  ``teardown_all``'s interrupted, an engine abort that raised anything but
  core's ``EngineDeadError``, and a ``fail_generation`` end with
  ``establishes=False``. For such an end the factory retains one fault and
  refuses every later ``open`` with ``retirement_failed`` (obligation 11).
  Every other end establishes retirement and leaves admission open.
* **release.** Awaits the generation task's end, suspending only while the
  task runs (obligation 9), then performs its scripted behaviour. A
  ``release`` cancelled at any suspension after it began (it has no earlier
  one, obligation 6) hands the session to one cleanup task. A scripted
  ``release`` behaviour (a ``Block`` that keeps it suspended after the
  generation task ended, or a ``Raise``) models a non-conforming factory, so
  that owner tests can check the owner's bounds against it; the seam
  conformance suite scripts none.
* **Cleanup task.** A cancelled ``release`` or a cancelled ``open`` of a
  started session hands the session to one cleanup task, which awaits the
  generation task's end without cancelling it (obligation 2) and then ends.
* **Faults.** Retained (``faults``) and returned by ``drain`` exactly once,
  at most one per end of a generation task: a cleanup task's exception; a
  generation task's exception that no lease call surfaced (any but one
  ``fail_generation`` delivered while the owner still held the session,
  which fails the lease with the exception's ``reason`` instead); and, for
  an end that does not establish retirement and leaves no such exception,
  an error stating that the stream's abort may not have been sent. A
  ``CancelledError`` is never retained.
* **drain(deadline).** Awaits the cleanup tasks that exist when it is
  called until they end or the absolute ``deadline`` on the factory's
  ``clock`` passes (``math.inf`` waits until they end), cancelling none
  (obligation 1), then returns the retained faults and clears them.
  ``active_drains`` and ``max_concurrent_drains`` show whether callers
  serialized their calls.
* **teardown_all().** Closes the factory, cancels every owned task not yet
  done and returns every task it owns (``owned_tasks()``, plus anything a
  test put in ``tasks``). A closed factory starts no task (obligation 7):
  a hand-over after it is recorded in ``refused_after_close`` instead. A
  later ``teardown_all`` returns only ended tasks and raises nothing, and a
  later ``drain`` returns at once (obligation 8).

``events`` records the task lifecycle in one order (``("generation.start",
n)``, ``("generation.handler", n)``, ``("generation.end", n)``,
``("cleanup.start", n)``, ``("cleanup.end", n)``, ``("teardown_all",
None)``), and ``owns(lease)`` tells whether a cleanup task still owns a
session. ``aclose()`` cancels whatever is left at the end of a test.
``start_generation=False`` turns generation tasks off: a lease then has no
generation task, so ``release`` and ``abort`` await nothing.

``Return``, ``Raise``, ``Block``, ``SeamError``, ``refused`` and ``failed``
come from ``vllm_riva_frontend_dev`` and are re-exported here, so the fake
and a real factory's adapter share one set of types. Seam errors are
``SeamError`` instances carrying ``session_error`` and ``reason``; no
model-plugin class is involved.

The lease enforces the model plugin's rules on the caller: overlapping calls
raise ``RuntimeError``, calls after ``teardown_all`` raise
``SeamError("failed", "cancelled")`` and calls not allowed in the lease's
state raise ``SeamError("failed", <reason>)``. Disable with ``strict=False``.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from vllm.v1.engine.exceptions import EngineDeadError
from vllm_riva_frontend_dev import _DEFAULT
from vllm_riva_frontend_dev import Block as Block
from vllm_riva_frontend_dev import Raise as Raise
from vllm_riva_frontend_dev import Report as Report
from vllm_riva_frontend_dev import Return as Return
from vllm_riva_frontend_dev import SeamError as SeamError
from vllm_riva_frontend_dev import Word as Word
from vllm_riva_frontend_dev import failed as failed
from vllm_riva_frontend_dev import refused as refused

from support.clock import RealClock


def _establishes(error: BaseException) -> bool:
    """Whether an exception the engine's abort raised establishes retirement.

    Only a dead engine's (core's ``EngineDeadError``) does.
    """
    return isinstance(error, EngineDeadError)


REFUSED_REASONS = frozenset(
    {
        "capacity",
        "active_limit",
        "engine_paused",
        "engine_shutting_down",
        "retirement_failed",
        "request_id_in_use",
        "locale",
    }
)
FAILED_REASONS = frozenset(
    {
        "rejected_input",
        "abnormal_end",
        "expired",
        "engine_dead",
        "cancelled",
        "output_capacity",
        "input_capacity",
        "state",
    }
)

#: Allowed lease calls per state (model plugin session design, "Lease
#: states"). ``teardown`` is allowed everywhere.
ALLOWED_CALLS: dict[str, frozenset[str]] = {
    "open": frozenset({"feed", "update_locale", "flush", "abort"}),
    "flushed": frozenset({"finish", "release"}),
    "failed": frozenset({"abort", "finish", "release"}),
    "aborted": frozenset({"finish", "release"}),
    "released": frozenset(),
    "torn_down": frozenset(),
}


#: The session model's frame duration (ms) and frames per unit.
FRAME_MS = 80
FRAMES_PER_UNIT = 4
FRAME_SAMPLES = 16 * FRAME_MS
#: Real 16 kHz samples that complete one unit of the session model.
UNIT_SAMPLES = FRAMES_PER_UNIT * FRAME_SAMPLES
#: Pieces the session model treats as punctuation.
PUNCTUATION = frozenset({".", ",", "?", "!"})
#: The word-boundary marker of the tokenizer's pieces.
MARK = "\u2581"

Label = tuple[str, int, float]


@dataclass
class Unit:
    """One scripted completion report of the session model."""

    labels: list[Label]
    eou: bool = False
    misaligned: bool = False


def decode(pieces: Iterable[str], *, leading: bool = False) -> str:
    """The text of pieces: ``▁`` is a space; the leading one is dropped.

    With ``leading`` the leading space is kept, as the session keeps it on
    every report after the stream's first final with text.
    """
    text = "".join(pieces).replace(MARK, " ")
    return text if leading or not text.startswith(" ") else text[1:]


def group_words(labels: list[Label]) -> tuple[Word, ...]:
    """Words of labels with stream frames: a ``▁`` piece starts a word.

    A punctuation label takes the frame of the label before it.
    """
    moved: list[Label] = []
    for piece, frame, confidence in labels:
        if piece in PUNCTUATION and moved:
            frame = moved[-1][1]
        moved.append((piece, frame, confidence))
    groups: list[list[Label]] = []
    for label in moved:
        piece = label[0]
        if piece == MARK:
            continue
        if piece in PUNCTUATION and groups:
            groups[-1].append(label)
        elif piece.startswith(MARK) or not groups:
            groups.append([label])
        else:
            groups[-1].append(label)
    return tuple(
        Word(
            word="".join(p for p, _, _ in group).replace(MARK, ""),
            start_ms=group[0][1] * FRAME_MS,
            end_ms=group[-1][1] * FRAME_MS,
            confidence=min(
                1.0, max(1.17549435e-38, sum(c for *_, c in group) / len(group))
            ),
        )
        for group in groups
    )


# --------------------------------------------------------------- behaviours


Behaviour = Return | Raise | Block


@dataclass
class Call:
    """One recorded call."""

    order: int
    target: str
    name: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


class _Scripts:
    def __init__(self) -> None:
        self._queues: dict[str, deque[Behaviour]] = {}

    def script(self, name: str, *behaviours: Behaviour) -> None:
        self._queues.setdefault(name, deque()).extend(behaviours)

    def next(self, name: str) -> Behaviour:
        queue = self._queues.get(name)
        if queue:
            return queue.popleft()
        return Return()

    def pending(self, name: str) -> int:
        return len(self._queues.get(name, ()))


async def _perform(behaviour: Behaviour, default: Any) -> Any:
    if isinstance(behaviour, Block):
        await behaviour.park()
        behaviour = behaviour.then
    if isinstance(behaviour, Raise):
        raise behaviour.exc
    return default if behaviour.value is _DEFAULT else behaviour.value


# -------------------------------------------------------------------- lease


class FakeLease:
    """One scriptable lease. See the module docstring."""

    def __init__(
        self,
        factory: FakeSessionFactory,
        index: int,
        *,
        locale: str,
        strict: bool = True,
        options: dict[str, Any] | None = None,
    ) -> None:
        self.factory = factory
        self.index = index
        self.locale = locale
        #: The ``open`` keywords beyond ``locale``.
        self.options: dict[str, Any] = dict(options or {})
        #: ``force_segment`` of each ``feed`` call, in order.
        self.forces: list[bool] = []
        # The session model (see the module docstring).
        self.units: deque[Unit] = deque()
        self.scripted_units = False
        self.generation_index = 0
        self.processed = 0
        self._pending = 0
        self._origin = 0
        self._segment: list[Label] = []
        self._sent_text = ""
        #: Whether the stream has closed a segment with text (leading space).
        self._spoken = False
        self.strict = strict
        self.state = "open"
        self.failure_reason: str | None = None
        self.calls: list[Call] = []
        self.accepted: list[int] = []
        self.fed: list[np.ndarray] = []
        self.teardown_calls = 0
        #: Keep ``feed`` pending until ``acknowledge()`` (see module doc).
        self.defer_acceptance = False
        self.peak_outstanding = 0
        self._outstanding = 0
        self._deferred: deque[
            tuple[int, Callable[[int], Any], asyncio.Event]
        ] = deque()
        self._after: dict[str, list[Callable[[], Any]]] = {}
        self._scripts = _Scripts()
        self._running: str | None = None
        #: The session's generation task (``None`` when not modelled).
        self.generation: asyncio.Task[Any] | None = None
        #: Engine calls the generation task made (``generate``, ``abort``).
        self.engine_calls: list[str] = []
        self.generation_started = False
        self.handler_began = False
        #: Whether the factory requested the generation task's cancellation.
        self.cancel_requested = False
        #: Whether a cancellation other than ``teardown_all``'s reached the
        #: generation task's handler while it awaited the engine's abort.
        self.abort_interrupted = False
        #: Whether ``teardown_all`` interrupted the engine's abort.
        self.ended_by_teardown_all = False
        #: Whether the generation task's end established retirement
        #: (``None`` until the task ends).
        self.retirement_established: bool | None = None
        self._generation_end = asyncio.Event()
        #: Set when the generation task may take its first engine step.
        self._start_gate = asyncio.Event()
        self._start_gate.set()
        self._generation_error: BaseException | None = None
        self._generation_establishes = True
        #: Cancellation requests of the generation task the factory made,
        #: other than ``teardown_all``'s and ``teardown()``'s.
        self.cancel_requests = 0
        self._surfaced = False

    @property
    def target(self) -> str:
        return f"lease:{self.index}"

    def script(self, name: str, *behaviours: Behaviour) -> None:
        """Queue behaviours for the next calls of ``name``."""
        self._scripts.script(name, *behaviours)

    def pending(self, name: str) -> int:
        return self._scripts.pending(name)

    def after(self, name: str, callback: Callable[[], Any]) -> None:
        """Run ``callback()`` when the next call of ``name`` succeeds."""
        self._after.setdefault(name, []).append(callback)

    @property
    def outstanding(self) -> int:
        """Samples handed to ``feed`` and not yet acknowledged."""
        return self._outstanding

    @property
    def running(self) -> str | None:
        """The name of the lease call in progress, or ``None``."""
        return self._running

    def acknowledge(self, count: int | None = None) -> int:
        """Fire held ``on_accepted`` callbacks, oldest first.

        Each callback runs synchronously, while its ``feed`` call is still
        pending; that ``feed`` then goes on to its scripted behaviour.
        ``count`` limits how many; returns how many ran.
        """
        ran = 0
        while self._deferred and (count is None or ran < count):
            samples, on_accepted, acknowledged = self._deferred.popleft()
            self._accept(samples, on_accepted)
            acknowledged.set()
            ran += 1
        return ran

    @property
    def fed_samples(self) -> np.ndarray:
        """Every sample ``feed`` received, concatenated (float32)."""
        if not self.fed:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate([np.asarray(piece) for piece in self.fed])

    def names(self) -> list[str]:
        """The names of this lease's calls, in order."""
        return [call.name for call in self.calls]

    def fail_generation(
        self,
        exc: BaseException,
        *,
        surfaced: bool | None = None,
        establishes: bool = True,
    ) -> None:
        """End the generation task with ``exc`` (a generation failure).

        While the owner still holds the session (``surfaced`` defaults to
        "not handed to a cleanup task") the failure is surfaced:
        the lease fails with ``exc.reason`` (``abnormal_end`` when absent)
        and the exception is not retained. Otherwise the exception is a
        retained fault (obligation 3). ``establishes`` says whether the end
        establishes retirement: by default it does, as a dead engine's
        exception does; ``False`` models an unexpected end for which the
        engine gives no evidence.
        """
        self._generation_establishes = establishes
        if surfaced is None:
            surfaced = not self.factory.owns(self) and (
                self not in self.factory.handed_over
            )
        if surfaced:
            self._surfaced = True
            self._fail(
                getattr(exc, "reason", None) or "abnormal_end", cancel=False
            )
        self._generation_error = exc
        self._generation_end.set()

    @property
    def generation_done(self) -> bool:
        return self.generation is None or self.generation.done()

    # -- protocol ---------------------------------------------------------

    def script_unit(
        self, labels: Iterable[Label], *, eou: bool = False
    ) -> None:
        """Queue the labels of the session model's next unit."""
        self.scripted_units = True
        self.units.append(Unit(list(labels), eou=eou))

    def script_misaligned_unit(self) -> None:
        """Make the next unit's report carry one value row too few."""
        self.scripted_units = True
        self.units.append(Unit([], misaligned=True))

    async def feed(
        self,
        samples: np.ndarray,
        *,
        on_accepted: Callable[[int], Any],
        force_segment: bool = False,
    ) -> list[Report]:
        kwargs: dict[str, Any] = {"on_accepted": on_accepted}
        if force_segment:
            kwargs["force_segment"] = True
        self._record("feed", (samples,), kwargs)
        self.forces.append(force_segment)
        behaviour = self._scripts.next("feed")
        async with self._call("feed"):
            if not (isinstance(behaviour, Raise) and behaviour.skip_accept):
                piece = np.asarray(samples)
                self.fed.append(piece)
                count = int(piece.shape[0])
                self._outstanding += count
                self.peak_outstanding = max(
                    self.peak_outstanding, self._outstanding
                )
                if self.defer_acceptance:
                    await self._await_acknowledgement(count, on_accepted)
                else:
                    self._accept(count, on_accepted)
            try:
                if (
                    isinstance(behaviour, Return)
                    and behaviour.value is _DEFAULT
                ):
                    result = self._model_feed(
                        int(np.asarray(samples).shape[0]), force_segment
                    )
                else:
                    self.processed += int(np.asarray(samples).shape[0])
                    result = self._reports(await _perform(behaviour, []))
            except asyncio.CancelledError:
                self._fail("cancelled")
                raise
            except SeamError as exc:
                if exc.session_error == "failed":
                    self._fail(exc.reason)
                raise
            self._succeeded("feed")
            return result

    async def update_locale(self, locale: str) -> None:
        self._record("update_locale", (locale,), {})
        behaviour = self._scripts.next("update_locale")
        async with self._call("update_locale"):
            try:
                await _perform(behaviour, None)
            except SeamError as exc:
                if exc.session_error == "failed":
                    self._fail(exc.reason)
                raise
            self.locale = locale
            self._succeeded("update_locale")

    async def flush(self) -> Report:
        self._record("flush", (), {})
        behaviour = self._scripts.next("flush")
        async with self._call("flush"):
            try:
                text = await _perform(behaviour, self.factory.final_text)
                if (
                    isinstance(behaviour, Return)
                    and behaviour.value is _DEFAULT
                ):
                    text = self._model_flush(text)
                elif isinstance(text, str):
                    text = Report(
                        generation=self.generation_index,
                        text=text,
                        reason="terminal",
                        processed_samples=self.processed,
                    )
                # The close: the stream ends normally, and ``flush`` awaits
                # its end.
                self._generation_end.set()
                await self.factory._await_generation(self, "flush")
            except asyncio.CancelledError:
                self._fail("cancelled")
                raise
            except SeamError as exc:
                if exc.session_error == "failed":
                    self._fail(exc.reason)
                raise
            self.state = "flushed"
            self._succeeded("flush")
            return text  # type: ignore[no-any-return]

    async def finish(self) -> None:
        self._record("finish", (), {})
        behaviour = self._scripts.next("finish")
        if self.state == "released":
            return None
        async with self._call("finish"):
            # ``finish`` awaits the generation task's end, never cancelling it.
            await self.factory._await_generation(self, "finish")
            result = await _perform(behaviour, None)
            self._succeeded("finish")
            return result

    async def abort(self) -> None:
        self._record("abort", (), {})
        behaviour = self._scripts.next("abort")
        async with self._call("abort"):
            # As the model's lease does, ``abort`` requests the generation
            # task's cancellation and marks the lease ``aborted`` before any
            # suspension, so the cancellation stands even when the scripted
            # behaviour is cancelled or raises, and a caller whose bound
            # cancels ``abort`` can still ``release``.
            generation = self.generation
            self._request_cancel("abort")
            self.state = "aborted"
            result = await _perform(behaviour, None)
            if generation is not None and not generation.done():
                # A cancelled wait leaves the generation task running and
                # cancels it no further (obligation 5).
                await asyncio.wait({generation})
            self._succeeded("abort")
            return result

    async def release(self) -> None:
        self._record("release", (), {})
        behaviour = self._scripts.next("release")
        if self.state == "released":
            return None
        async with self._call("release"):
            # Hand-over coverage is in place before the first suspension
            # (obligation 6): ``_call`` does not suspend, and the wait for
            # the generation task suspends only while that task runs
            # (obligation 9).
            try:
                await self.factory._await_generation(self, "release")
                result = await _perform(behaviour, None)
            except asyncio.CancelledError:
                # A cancelled release hands the session to the factory.
                self.factory._hand_over(self)
                raise
            self.state = "released"
            self.factory.released.append(self)
            self._succeeded("release")
            return result

    def teardown(self) -> None:
        self._record("teardown", (), {})
        self.teardown_calls += 1
        self.state = "torn_down"
        if self.generation is not None and not self.generation.done():
            self.factory._cancel(self.generation, "teardown", self)

    # -- session model ------------------------------------------------------

    def _reports(self, result: Any) -> Any:
        """Scripted strings as open reports; reports pass through."""
        if not isinstance(result, list):
            return result
        reports: list[Any] = []
        for item in result:
            if isinstance(item, str):
                item = Report(
                    generation=self.generation_index,
                    text=item,
                    reason=None,
                    processed_samples=self.processed,
                )
            elif getattr(item, "reason", None) is not None:
                self.generation_index = item.generation + 1
            reports.append(item)
        return reports

    def _model_feed(self, count: int, force: bool) -> list[Report]:
        self._pending += count
        reports: list[Report] = []
        while self._pending >= UNIT_SAMPLES:
            self._pending -= UNIT_SAMPLES
            reports.extend(self._unit(UNIT_SAMPLES, FRAMES_PER_UNIT))
        if force and self.factory.supports_endpointing:
            if self._pending:
                real, self._pending = self._pending, 0
                frames = -(-real // FRAME_SAMPLES)
                reports.extend(self._unit(real, frames, padded=True))
            reports.append(self._close("forced"))
        return reports

    def _model_flush(self, final_text: str) -> Report:
        if self._pending:
            real, self._pending = self._pending, 0
            # The terminal report carries the tail's labels: the final-tail
            # unit never closes a model segment.
            self._unit(real, -(-real // FRAME_SAMPLES), tail=True)
        if not self._segment and final_text and not self.scripted_units:
            self._segment = [(MARK + final_text, self._origin, 1.0)]
        return self._close("terminal")

    def _unit(
        self,
        real: int,
        frames: int,
        *,
        padded: bool = False,
        tail: bool = False,
    ) -> list[Report]:
        unit = self.units.popleft() if self.units else Unit([])
        if unit.misaligned:
            raise failed("abnormal_end", "a report's values do not align")
        kept = [
            (piece, self._origin + frame, confidence)
            for piece, frame, confidence in unit.labels
            if not padded or frame < frames
        ]
        self._segment.extend(kept)
        self._origin += frames
        self.processed += real
        text = self._text()
        if unit.eou and not padded and not tail and text.strip():
            return [self._close("model")]
        if not text.strip():
            return []
        # A report per unit once the segment has text, changed or not.
        self._sent_text = text
        return [self._report(None)]

    def _text(self) -> str:
        """The open segment's text by the session's rules.

        Every report after the stream's first final with text keeps the
        leading space; ``strip_punctuation`` removes punctuation pieces and
        lowercases.
        """
        pieces = [piece for piece, *_ in self._segment]
        if self.options.get("strip_punctuation"):
            pieces = [p.lower() for p in pieces if p not in PUNCTUATION]
        return decode(pieces, leading=self._spoken)

    def _report(self, reason: str | None) -> Report:
        text = self._text()
        words = None
        if reason is not None and self.options.get("word_time_offsets"):
            words = group_words(self._segment)
        return Report(
            generation=self.generation_index,
            text=text,
            reason=reason,
            processed_samples=self.processed,
            words=words,
        )

    def _close(self, reason: str) -> Report:
        report = self._report(reason)
        if report.text.strip():
            self._spoken = True
        self._segment = []
        self._sent_text = ""
        self.generation_index += 1
        return report

    # -- internals ----------------------------------------------------------

    def _record(self, name: str, args: tuple, kwargs: dict) -> None:
        call = self.factory._record(self.target, name, args, kwargs)
        self.calls.append(call)

    def _accept(self, count: int, on_accepted: Callable[[int], Any]) -> None:
        self._outstanding -= count
        on_accepted(count)
        self.accepted.append(count)

    async def _await_acknowledgement(
        self, count: int, on_accepted: Callable[[int], Any]
    ) -> None:
        """Keep ``feed`` pending until ``acknowledge()`` fires its callback.

        Cancelled first, the samples were never accepted: the entry is
        dropped, its count leaves ``outstanding`` and the lease is broken
        (``cancelled``), as a cancelled ``feed`` breaks the model's lease.
        """
        acknowledged = asyncio.Event()
        entry = (count, on_accepted, acknowledged)
        self._deferred.append(entry)
        try:
            await acknowledged.wait()
        except asyncio.CancelledError:
            if entry in self._deferred:
                self._deferred.remove(entry)
                self._outstanding -= count
            self._fail("cancelled")
            raise

    def _succeeded(self, name: str) -> None:
        for callback in self._after.pop(name, []):
            callback()

    def _fail(self, reason: str, *, cancel: bool = True) -> None:
        """Fail the lease; entering ``failed`` cancels generation.

        A failure while the generation task runs requests its cancellation
        (obligation 10), unless the failure is that task's own end
        (``cancel=False``).
        """
        if self.state in ("open", "failed"):
            entering = self.state == "open"
            self.state = "failed"
            self.failure_reason = reason
            if entering and cancel:
                self._request_cancel("failure")

    def _request_cancel(self, source: str) -> None:
        """Request the generation task's cancellation, at most once."""
        generation = self.generation
        if (
            generation is None
            or generation.done()
            or self.cancel_requested
            or self.handler_began
        ):
            return
        self.factory._cancel(generation, source, self)

    def _call(self, name: str) -> _CallGuard:
        return _CallGuard(self, name)

    def _check(self, name: str) -> None:
        if not self.strict:
            return
        if self._running is not None:
            raise RuntimeError(
                f"lease call {name} while {self._running} is running"
            )
        if self.factory.closed:
            raise failed("cancelled", "factory torn down")
        allowed = ALLOWED_CALLS[self.state]
        if name not in allowed:
            reason = (
                self.failure_reason
                if self.state == "failed" and self.failure_reason
                else "state"
            )
            raise failed(reason, f"{name} not allowed in state {self.state}")


class _CallGuard:
    def __init__(self, lease: FakeLease, name: str) -> None:
        self.lease = lease
        self.name = name

    async def __aenter__(self) -> None:
        self.lease._check(self.name)
        self.lease._running = self.name

    async def __aexit__(self, *exc: object) -> None:
        self.lease._running = None


# ------------------------------------------------------------------ factory


class FakeEntryPoint:
    """What ``importlib.metadata.entry_points(group=...)`` yields."""

    def __init__(self, name: str, constructor: Callable[..., Any]) -> None:
        self.name = name
        self.group = "vllm_riva_frontend.session_factories"
        self.value = f"tests.support.fake_session:{name}"
        self._constructor = constructor

    def load(self) -> Callable[..., Any]:
        return self._constructor


def fake_entry_points(
    **constructors: Callable[..., Any],
) -> Callable[..., list[FakeEntryPoint]]:
    """A stand-in for ``importlib.metadata.entry_points``.

    ``fake_entry_points(nemotron=lambda engine, model_config: factory)``
    returns a callable; ``callable(group=GROUP)`` yields one entry point per
    keyword, in order. Any other group yields nothing.
    """
    points = [
        FakeEntryPoint(name, constructor)
        for name, constructor in constructors.items()
    ]

    def entry_points(**params: Any) -> list[FakeEntryPoint]:
        group = params.get("group")
        if group not in (None, "vllm_riva_frontend.session_factories"):
            return []
        return list(points)

    return entry_points


class FakeSessionFactory:
    """A scriptable, recording session factory. See the module docstring."""

    def __init__(
        self,
        *,
        locales: Iterable[str] = ("en-US", "de-DE", "auto"),
        default_locale: str | None = "auto",
        final_text: str = "",
        strict: bool = True,
        validate: bool = True,
        clock: Any = None,
        start_generation: bool = True,
        supports_endpointing: bool = False,
        supports_word_time_offsets: bool = False,
        supports_punctuation_cleanup: bool = False,
        supports_strip_punctuation: bool = False,
    ) -> None:
        self.clock = clock if clock is not None else RealClock()
        self.locales: frozenset[str] = frozenset(locales)
        self.default_locale = default_locale
        self.final_text = final_text
        self.strict = strict
        self.validate = validate
        self.start_generation = start_generation
        self.supports_endpointing = supports_endpointing
        self.supports_word_time_offsets = supports_word_time_offsets
        self.supports_punctuation_cleanup = supports_punctuation_cleanup
        self.supports_strip_punctuation = supports_strip_punctuation
        #: When set, the next ``open`` holds its generation task before its
        #: first engine step until the scripted wait of ``open`` ends, so a
        #: cancelled ``open`` finds a task that never started.
        self.gate_next_open = False
        #: When set, the engine-abort behaviour of the next ``open``'s
        #: session (the generation task's cancellation handler), so a test
        #: can keep the engine abort of a session a cancelled ``open`` gives
        #: up pending.
        self.next_open_engine_abort: Behaviour | None = None
        #: Every session a cancelled or failed ``open`` gave up, in order.
        self.abandoned: list[FakeLease] = []
        self.calls: list[Call] = []
        self.leases: list[FakeLease] = []
        self.released: list[FakeLease] = []
        self.handed_over: list[FakeLease] = []
        #: Faults the next ``drain`` returns (a test may append to it).
        self.faults: list[BaseException] = []
        self.drains: list[float] = []
        self.teardown_calls = 0
        self.closed = False
        #: Extra tasks ``teardown_all`` cancels and returns (a test adds).
        self.tasks: set[asyncio.Task[Any]] = set()
        #: The generation task of each session ``open`` started.
        self.generation: dict[FakeLease, asyncio.Task[Any]] = {}
        #: The cleanup task of each session handed to the factory.
        self.cleanup: dict[FakeLease, asyncio.Task[Any]] = {}
        #: Why each session went to a cleanup task (``cancelled_release``,
        #: ``cancelled_open``).
        self.cleanup_because: dict[FakeLease, str] = {}
        #: Hand-overs requested after ``teardown_all``.
        self.refused_after_close: list[tuple[str, FakeLease]] = []
        #: Sessions whose generation task's end did not establish
        #: retirement; any closes admission (``retirement_failed``).
        self.unestablished: list[FakeLease] = []
        #: ``(source, kind, lease index)`` per cancellation the factory
        #: requested; ``late_cancellations`` holds those made after the
        #: generation task's handler began; ``foreign_cancellations`` the
        #: ``(kind, lease index)`` of cancellations nobody here requested.
        self.cancel_log: list[tuple[str, str, int]] = []
        self.late_cancellations: list[tuple[str, int]] = []
        self.foreign_cancellations: list[tuple[str, int]] = []
        self.events: list[tuple[str, int | None]] = []
        #: Every task ``teardown_all`` returned, over all its calls.
        self.returned: set[asyncio.Task[Any]] = set()
        self.active_drains = 0
        self.max_concurrent_drains = 0
        self._requested: dict[asyncio.Task[Any], int] = {}
        self._collected: set[asyncio.Future[Any]] = set()
        self._scripts = _Scripts()
        self._order = 0

    def constructor(self, engine_client: Any, model_config: Any) -> Any:
        """An entry-point constructor that accepts this factory's model.

        Records the arguments it was called with on ``constructed_with``
        and starts nothing (``ING-CORE-031``).
        """
        self.constructed_with = (engine_client, model_config)
        return self

    def script(self, name: str, *behaviours: Behaviour) -> None:
        """Queue behaviours for the next calls of ``name``.

        ``name`` is ``open`` or ``drain``.
        """
        self._scripts.script(name, *behaviours)

    def names(self, target: str | None = None) -> list[str]:
        """Call names in global order, optionally for one target.

        ``target`` is ``"factory"`` or ``"lease:<n>"``.
        """
        return [
            call.name
            for call in self.calls
            if target is None or call.target == target
        ]

    def owned_tasks(self) -> set[asyncio.Task[Any]]:
        """Every generation and cleanup task, done or not."""
        return set(self.generation.values()) | set(self.cleanup.values())

    def running_tasks(self) -> set[asyncio.Task[Any]]:
        """The owned tasks (and ``tasks``) not yet done."""
        return {t for t in self.owned_tasks() | self.tasks if not t.done()}

    def owns(self, lease: FakeLease) -> bool:
        """Whether a cleanup task still owns ``lease``."""
        task = self.cleanup.get(lease)
        return task is not None and not task.done()

    @property
    def admission_closed(self) -> bool:
        """Whether an unestablished retirement closed admission."""
        return bool(self.unestablished)

    async def aclose(self) -> None:
        """Cancel and await what is still running (test teardown only)."""
        running = self.running_tasks()
        for task in running:
            self._cancel(task, "aclose", None)
        if running:
            await asyncio.wait(running)

    # -- protocol ---------------------------------------------------------

    async def open(self, *, locale: str, **options: Any) -> FakeLease:
        accepted = {
            "endpointing": self.supports_endpointing,
            "word_time_offsets": self.supports_word_time_offsets,
            "punctuation_cleanup": self.supports_punctuation_cleanup,
            "strip_punctuation": self.supports_strip_punctuation,
        }
        for name in options:
            if not accepted.get(name, False):
                raise TypeError(f"open() got an unexpected keyword {name!r}")
        self._record("factory", "open", (), {"locale": locale, **options})
        if self.closed:
            raise failed("cancelled", "factory torn down")
        if self.admission_closed:
            raise refused(
                "retirement_failed", "a stream's retirement is unknown"
            )
        if self.validate and locale not in self.locales:
            raise refused("locale", f"locale {locale!r} unknown")
        behaviour = self._scripts.next("open")
        if isinstance(behaviour, Raise):
            # A refusal before any session exists starts nothing.
            raise behaviour.exc
        lease = FakeLease(
            self,
            len(self.leases),
            locale=locale,
            strict=self.strict,
            options=options,
        )
        if self.next_open_engine_abort is not None:
            lease.script("engine_abort", self.next_open_engine_abort)
            self.next_open_engine_abort = None
        if self.start_generation:
            if self.gate_next_open:
                self.gate_next_open = False
                lease._start_gate.clear()
            self._start_generation(lease)
        try:
            result = await _perform(behaviour, lease)
        except BaseException:
            self._abandon_open(lease)
            raise
        lease._start_gate.set()
        if isinstance(result, FakeLease):
            self.leases.append(result)
        return result

    async def drain(self, deadline: float) -> list[BaseException]:
        self._record("factory", "drain", (deadline,), {})
        self.drains.append(deadline)
        self.active_drains += 1
        self.max_concurrent_drains = max(
            self.max_concurrent_drains, self.active_drains
        )
        try:
            behaviour = self._scripts.next("drain")
            pending = {
                task for task in self.cleanup.values() if not task.done()
            }
            if pending:
                # ``asyncio.wait`` leaves the tasks running when it is
                # cancelled or times out, so the wait cancels no task.
                if deadline == math.inf:
                    await asyncio.wait(pending)
                else:
                    with contextlib.suppress(TimeoutError):
                        await self.clock.wait_for(
                            asyncio.wait(pending), deadline
                        )
            for lease, task in list(self.generation.items()):
                if task.done():
                    self._generation_fault(lease, task)
            for task in list(self.cleanup.values()):
                if task.done():
                    self._collect(task)
            faults = list(self.faults)
            self.faults.clear()
            return await _perform(behaviour, faults)
        finally:
            self.active_drains -= 1

    def teardown_all(self) -> set[asyncio.Task[Any]]:
        self._record("factory", "teardown_all", (), {})
        self.events.append(("teardown_all", None))
        self.teardown_calls += 1
        self.closed = True
        tasks = self.owned_tasks() | set(self.tasks)
        for task in tasks:
            if not task.done():
                self._cancel(task, "teardown_all", None)
        self.returned |= tasks
        return tasks

    # -- internals ----------------------------------------------------------

    def _lease_of(self, task: asyncio.Task[Any]) -> tuple[str, int]:
        for kind, table in (
            ("generation", self.generation),
            ("cleanup", self.cleanup),
        ):
            for lease, owned in table.items():
                if owned is task:
                    return kind, lease.index
        return "extra", -1

    def _cancel(
        self, task: asyncio.Task[Any], source: str, lease: FakeLease | None
    ) -> None:
        """Request ``task``'s cancellation, logged with its source."""
        kind, index = self._lease_of(task)
        self.cancel_log.append((source, kind, index))
        if kind == "generation" and lease is None:
            lease = next(
                (le for le, t in self.generation.items() if t is task), None
            )
        if kind == "generation" and lease is not None:
            lease.cancel_requested = True
            if source not in ("teardown_all", "teardown", "aclose"):
                lease.cancel_requests += 1
            if lease.handler_began:
                self.late_cancellations.append((source, index))
                if source in ("teardown_all", "aclose"):
                    lease.ended_by_teardown_all = True
                else:
                    lease.abort_interrupted = True
        self._requested[task] = self._requested.get(task, 0) + 1
        task.cancel()

    def _check_foreign(self, kind: str, index: int) -> None:
        """Record cancellations of the current task nobody here requested."""
        task = asyncio.current_task()
        if task is None:
            return
        foreign = task.cancelling() - self._requested.get(task, 0)
        if foreign > 0:
            self.foreign_cancellations.append((kind, index))
            self._requested[task] = task.cancelling()

    def _start_generation(self, lease: FakeLease) -> None:
        task = asyncio.ensure_future(self._generation_body(lease))
        lease.generation = task
        self.generation[lease] = task
        task.add_done_callback(lambda t: self._generation_done(lease, t))

    async def _generation_body(self, lease: FakeLease) -> None:
        if not lease._start_gate.is_set():
            # Not yet started: a cancellation here ends the task at once,
            # before its body (no engine call, no handler).
            await lease._start_gate.wait()
        lease.generation_started = True
        self.events.append(("generation.start", lease.index))
        lease.engine_calls.append("generate")
        try:
            await lease._generation_end.wait()
        except asyncio.CancelledError:
            self._check_foreign("generation", lease.index)
            lease.handler_began = True
            self.events.append(("generation.handler", lease.index))
            lease.engine_calls.append("abort")
            behaviour = lease._scripts.next("engine_abort")
            try:
                await _perform(behaviour, None)
            except asyncio.CancelledError:
                # A cancellation while awaiting the engine's abort: the
                # abort may not have been sent, so the end does not
                # establish retirement (``teardown_all``'s is exempt).
                self._check_foreign("generation", lease.index)
                lease.retirement_established = not lease.abort_interrupted
                raise
            except BaseException as error:
                lease.retirement_established = _establishes(error)
                raise
            lease.retirement_established = True
            raise
        error = lease._generation_error
        lease.retirement_established = (
            error is None or lease._generation_establishes
        )
        if error is not None:
            raise error

    def _generation_done(self, lease: FakeLease, task: asyncio.Task) -> None:
        self.events.append(("generation.end", lease.index))
        self._generation_fault(lease, task)

    def _generation_fault(self, lease: FakeLease, task: asyncio.Task) -> None:
        """Retain at most one fault for the generation task's end, once.

        An unsurfaced exception other than ``CancelledError`` is retained
        whether or not the end established retirement. An end that does not
        establish it, other than one ``teardown_all`` caused, closes
        admission (obligation 11) and, when it leaves no unsurfaced
        exception, retains a separate error saying the stream's abort may
        not have been sent (obligation 3).
        """
        if task in self._collected:
            return
        self._collected.add(task)
        error = None if task.cancelled() else task.exception()
        unsurfaced = error is not None and not (
            lease._surfaced and error is lease._generation_error
        )
        established = lease.retirement_established is not False
        if lease.ended_by_teardown_all:
            established = True
        if not established:
            self.unestablished.append(lease)
            if not unsurfaced:
                error = RuntimeError(
                    f"the engine abort of session {lease.index} may not "
                    "have been sent"
                )
                unsurfaced = True
        if unsurfaced and error is not None:
            self.faults.append(error)

    def _abandon_open(self, lease: FakeLease) -> None:
        """A cancelled or failed ``open`` gives its session up.

        The factory requests the generation task's cancellation once; a
        task that already took its first step is covered by a cleanup task,
        one that has not is dropped and never runs its body.
        """
        self.abandoned.append(lease)
        generation = lease.generation
        if generation is None or generation.done():
            return
        lease._request_cancel("open")
        if lease.generation_started:
            self._start_cleanup(lease, "cancelled_open")
        else:
            del self.generation[lease]

    def _hand_over(self, lease: FakeLease) -> None:
        """A cancelled ``release`` hands the session to the factory."""
        if self.closed:
            self.refused_after_close.append(("cleanup", lease))
            return
        self.handed_over.append(lease)
        self._start_cleanup(lease, "cancelled_release")

    def _start_cleanup(self, lease: FakeLease, why: str) -> None:
        if self.closed:
            self.refused_after_close.append(("cleanup", lease))
            return
        self.cleanup_because[lease] = why
        task = asyncio.ensure_future(self._cleanup_body(lease))
        task.add_done_callback(self._collect)
        self.cleanup[lease] = task

    async def _cleanup_body(self, lease: FakeLease) -> None:
        self.events.append(("cleanup.start", lease.index))
        try:
            await self._await_generation(lease, "cleanup")
        finally:
            self.events.append(("cleanup.end", lease.index))

    async def _await_generation(self, lease: FakeLease, kind: str) -> None:
        """Wait for the generation task's end, never cancelling it.

        Suspends only while the task runs.
        """
        generation = lease.generation
        if generation is None or generation.done():
            return
        try:
            await asyncio.wait({generation})
        except asyncio.CancelledError:
            if kind not in ("release", "flush", "finish"):
                self._check_foreign(kind, lease.index)
            raise

    def _collect(self, task: asyncio.Future[Any]) -> None:
        """Retain a finished cleanup task's exception, once."""
        if task in self._collected:
            return
        if not task.done():
            return
        self._collected.add(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            self.faults.append(error)

    def _record(
        self, target: str, name: str, args: tuple, kwargs: dict
    ) -> Call:
        call = Call(self._order, target, name, args, dict(kwargs))
        self._order += 1
        self.calls.append(call)
        return call
