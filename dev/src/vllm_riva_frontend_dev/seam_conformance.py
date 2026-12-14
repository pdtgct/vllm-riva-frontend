"""The seam conformance suite: what the stream owner relies on in a factory.

Every test takes the ``seam`` fixture, which the consumer's test module
defines (this module defines none): an adapter that provides the factory,
the clock its ``drain`` deadline is measured on and the hooks the package
docstring of ``vllm_riva_frontend_dev`` lists (inject a retained fault, keep
a lease call, the next ``open`` or a generation task's engine abort
suspended, make that abort raise, end a generation task with an exception,
and observe the factory's tasks, hand-overs and cancellations). A session's
retirement is held and failed only through its generation task's engine
abort. Each test
carries its own ``asyncio`` mark. Frontend modules are imported inside the
tests, so collecting the suite needs no vLLM tree.

The suite checks the seam the session design states (``SESS-OWN-003`` to
``SESS-OWN-006``, ``SESS-OWN-012``, ``SESS-ABORT-002``, ``SESS-REL-001``,
``SESS-REL-003``, ``SESS-LEASE-008``, ``SESS-LEASE-009``), the call order
the owner relies on, the error attributes, each factory obligation (Factory
obligations 1 to 11, ``ING-CORE-023`` to ``ING-CORE-029``, ``ING-CORE-034``
and ``ING-CORE-037`` to ``ING-CORE-039``) and the tests ``ING-CORE-030``
lists, and the segment reports the surfaces project as utterance finals
(``ING-CORE-033``, ``ING-EOU-006``): the adapter scripts the engine's
completion reports, labels with their ``token_values`` rows and the model's
end-of-utterance token, through ``script_unit`` and
``script_misaligned_unit``.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
from typing import Any

import numpy as np
import pytest

from vllm_riva_frontend_dev import failed, settle

#: Real-time allowance around ``drain``'s deadline for loop scheduling.
EARLY = 0.05
LATE = 0.5
#: The longest real time a wait the suite expects to end may take.
LIMIT = 5.0


# ------------------------------------------------------------------ helpers


def _locale(factory: Any) -> str:
    locale: str = factory.default_locale or sorted(factory.locales)[0]
    return locale


async def _open(factory: Any) -> Any:
    lease = await factory.open(locale=_locale(factory))
    # The generation task takes its first step.
    await settle()
    return lease


def _attrs(exc: BaseException) -> tuple[str | None, str | None]:
    from vllm_riva_frontend.errors import seam_error

    return seam_error(exc)


async def _elapse(seam: Any, seconds: float) -> None:
    """Let ``seconds`` pass on the seam's clock, virtual or real."""
    advance = getattr(seam.clock, "advance", None)
    if advance is not None:
        await advance(seconds)
    else:
        await asyncio.sleep(seconds)
    await settle()


async def _cancelled(task: asyncio.Future[Any]) -> None:
    """Cancel ``task`` and await it; it must end cancelled."""
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, LIMIT)


async def _cancel_abort_in_handler(
    seam: Any, lease: Any, engine_abort: Any = None
) -> Any:
    """Cancel an ``abort`` while the generation task awaits the engine.

    ``engine_abort`` is the ``Block`` of ``fail_engine_abort`` when the
    handler is to raise; by default ``slow_engine_abort`` provides one.
    Returns the ``Block`` that keeps the generation task's cancellation
    handler awaiting the engine's abort.
    """
    if engine_abort is None:
        engine_abort = seam.slow_engine_abort(lease)
    abort = asyncio.create_task(lease.abort())
    await asyncio.wait_for(engine_abort.entered.wait(), LIMIT)
    await _cancelled(abort)
    generation = seam.generation(lease)
    assert generation is not None and not generation.done()
    return engine_abort


async def _cancel_release(seam: Any, lease: Any) -> None:
    """Run ``release`` as a task, let it suspend, cancel and await it.

    The generation task must still run (its engine abort held), because
    ``release`` suspends only while it does.
    """
    generation = seam.generation(lease)
    assert generation is not None and not generation.done()
    release = asyncio.create_task(lease.release())
    await settle()
    assert not release.done(), "release returned while generation runs"
    await _cancelled(release)
    assert seam.handed_over(lease)


async def _hand_over(seam: Any) -> tuple[Any, Any]:
    """A session a cancelled ``release`` handed to the factory's cleanup.

    Its ``abort`` was cancelled while the generation task awaited the
    engine's abort, which stays held. Returns the lease and the ``Block``
    that holds that abort.
    """
    lease = await _open(seam.factory)
    engine_abort = await _cancel_abort_in_handler(seam, lease)
    await _cancel_release(seam, lease)
    return lease, engine_abort


async def _abandon_open(seam: Any) -> tuple[Any, Any]:
    """A session a cancelled ``open`` gave up after its generation started.

    The generation task, once cancelled, awaits the engine's abort, which
    stays held. Returns the session and the ``Block`` that holds that abort.
    """
    factory = seam.factory
    engine_abort = seam.slow_abandoned_engine_abort()
    block = seam.slow_open()
    opening = asyncio.create_task(factory.open(locale=_locale(factory)))
    await asyncio.wait_for(block.entered.wait(), LIMIT)
    await settle()  # the generation task has taken its first step
    await _cancelled(opening)
    session = seam.abandoned()
    assert session is not None, "the cancelled open gave up no session"
    await settle()
    return session, engine_abort


async def _break(seam: Any, lease: Any) -> None:
    """Fail an open lease by cancelling a suspended ``feed``."""
    block = seam.slow(lease, "feed")
    # One whole unit, so the suspended feed awaits its unit's outcome at any
    # geometry.
    samples = np.zeros(seam.unit_samples(lease), dtype=np.float32)
    feed = asyncio.create_task(lease.feed(samples, on_accepted=lambda n: None))
    await asyncio.wait_for(block.entered.wait(), LIMIT)
    await _cancelled(feed)


async def _ended(task: asyncio.Task[Any]) -> None:
    """Await ``task``'s end without reading its result."""
    await asyncio.wait_for(asyncio.wait({task}), LIMIT)


async def _factory_settlement(
    seam: Any,
) -> tuple[list[BaseException], list[asyncio.Task[Any]]]:
    """The vehicle's factory settlement steps (``ING-EP-096``).

    ``drain(math.inf)``, ``teardown_all()``, an await of every returned
    task, ``drain(now)``. Returns the faults both drains returned and the
    tasks still running when ``teardown_all`` returned.
    """
    factory = seam.factory
    faults = list(await asyncio.wait_for(factory.drain(math.inf), LIMIT))
    returned = factory.teardown_all()
    still_running = [task for task in returned if not task.done()]
    if returned:
        await asyncio.wait_for(asyncio.wait(returned), LIMIT)
    faults.extend(await factory.drain(seam.clock.monotonic()))
    return faults, still_running


# ------------------------------------------------------- protocol and order


# @spec ING-CORE-022, ING-CORE-033
@pytest.mark.asyncio
async def test_factory_and_lease_satisfy_the_structural_protocol(seam):
    from vllm_riva_frontend.lease import SessionFactory, SessionLease

    factory = seam.factory
    assert isinstance(factory.locales, frozenset)
    for member in ("open", "drain", "teardown_all"):
        assert callable(getattr(factory, member))
    lease = await _open(factory)
    for member in (
        "feed",
        "update_locale",
        "flush",
        "finish",
        "abort",
        "release",
    ):
        assert callable(getattr(lease, member))
    if getattr(SessionFactory, "_is_runtime_protocol", False):
        assert isinstance(factory, SessionFactory)
    if getattr(SessionLease, "_is_runtime_protocol", False):
        assert isinstance(lease, SessionLease)
    await lease.abort()
    await lease.release()


# @spec ING-CORE-022, ING-CORE-026
@pytest.mark.asyncio
async def test_drain_takes_an_absolute_deadline_and_returns_faults_once(seam):
    factory = seam.factory
    fault = RuntimeError("an unsurfaced generation failure")
    seam.inject_fault(fault)
    deadline = seam.clock.monotonic() + 5.0

    first = await factory.drain(deadline)
    second = await factory.drain(deadline)

    assert first == [fault]
    assert second == []


# @spec ING-CORE-022
@pytest.mark.asyncio
async def test_normal_call_order_feed_flush_finish_release(seam):
    lease = await _open(seam.factory)
    credits: list[int] = []
    samples = np.zeros(1600, dtype=np.float32)

    transcripts = await lease.feed(samples, on_accepted=credits.append)
    assert isinstance(transcripts, list)
    assert credits == [1600]
    assert await lease.update_locale(_locale(seam.factory)) is None
    final = await lease.flush()
    assert isinstance(final.text, str)
    assert final.reason == "terminal"
    await lease.finish()
    await lease.release()


# @spec ING-CORE-022
@pytest.mark.asyncio
async def test_abnormal_call_order_abort_release_and_flushed_rejects_abort(
    seam,
):
    lease = await _open(seam.factory)
    await lease.abort()
    await lease.release()

    flushed = await _open(seam.factory)
    await flushed.flush()
    with pytest.raises(Exception) as info:
        await flushed.abort()
    assert _attrs(info.value)[0] == "failed"
    await flushed.release()


# @spec ING-CORE-022, ING-CORE-037
@pytest.mark.asyncio
async def test_a_release_after_a_cancelled_abort_awaits_the_generation_task(
    seam,
):
    """``SESS-ABORT-002``, ``SESS-REL-001``: owned until generation ends."""
    lease = await _open(seam.factory)
    engine_abort = await _cancel_abort_in_handler(seam, lease)

    release = asyncio.create_task(lease.release())
    await settle()
    assert not release.done(), "release returned before generation ended"

    engine_abort.release()
    assert await asyncio.wait_for(release, LIMIT) is None
    assert seam.generation(lease).done()
    assert seam.cancellation_requests(lease) == 1  # the abort's
    assert not seam.handed_over(lease) and not seam.owns(lease)
    assert seam.running_tasks() == set()
    assert await seam.factory.drain(seam.clock.monotonic()) == []


# @spec ING-CORE-022
@pytest.mark.asyncio
async def test_a_cancelled_release_leaves_the_session_to_the_factory(seam):
    """``SESS-REL-003``, ``SESS-OWN-003``."""
    lease, engine_abort = await _hand_over(seam)

    assert seam.handed_over(lease)
    assert seam.owns(lease)
    engine_abort.release()
    assert await asyncio.wait_for(seam.factory.drain(math.inf), LIMIT) == []
    assert not seam.owns(lease)
    assert seam.generation(lease).done()


# @spec ING-CORE-022
@pytest.mark.asyncio
async def test_teardown_all_closes_and_returns_every_task_it_owns(seam):
    """``SESS-OWN-005`` and ``SESS-OWN-006``."""
    factory = seam.factory
    # A session whose ``abort`` was cancelled: its generation task runs.
    aborted = await _open(factory)
    await _cancel_abort_in_handler(seam, aborted)
    # A session whose ``release`` was cancelled: its cleanup task runs.
    await _hand_over(seam)
    # A session still open.
    live = await _open(factory)
    running = seam.running_tasks()
    assert seam.generation(aborted) in running

    tasks = factory.teardown_all()

    assert isinstance(tasks, set)
    assert running <= tasks, "teardown_all left a task out"
    await asyncio.wait_for(asyncio.wait(tasks), LIMIT)
    assert seam.running_tasks() == set()
    with pytest.raises(Exception) as refused:
        await factory.open(locale=_locale(factory))
    assert _attrs(refused.value)[0] == "failed"
    samples = np.zeros(1600, dtype=np.float32)
    with pytest.raises(Exception) as fed:
        await live.feed(samples, on_accepted=lambda n: None)
    assert _attrs(fed.value)[0] == "failed"
    with pytest.raises(Exception) as aborting:
        await live.abort()
    assert _attrs(aborting.value)[0] == "failed"
    live.teardown()  # the one lease call a closed factory accepts
    # The ends ``teardown_all`` caused are not faults.
    assert await factory.drain(seam.clock.monotonic()) == []


# @spec ING-CORE-022
@pytest.mark.asyncio
async def test_error_attributes_are_read_structurally_including_unknown(seam):
    from vllm_riva_frontend.errors import project_seam_error

    factory = seam.factory
    with pytest.raises(Exception) as refused:
        await factory.open(locale="no-such-locale")
    assert _attrs(refused.value) == ("refused", "locale")

    class Unknown(Exception):
        session_error = "failed"
        reason = "a_reason_this_frontend_does_not_know"

    assert _attrs(Unknown()) == (
        "failed",
        "a_reason_this_frontend_does_not_know",
    )
    assert project_seam_error(Unknown()).code == "internal"
    assert _attrs(ValueError("bare")) == (None, None)
    assert project_seam_error(ValueError("bare")).code == "internal"


# --------------------------------------------------- factory obligations


# @spec ING-CORE-023
@pytest.mark.asyncio
async def test_drain_inf_awaits_cleanup_tasks_cancelling_none(seam):
    factory = seam.factory
    handed, handed_abort = await _hand_over(seam)
    abandoned, abandoned_abort = await _abandon_open(seam)
    assert seam.owns(handed) and seam.owns(abandoned)

    drain = asyncio.create_task(factory.drain(math.inf))
    await _elapse(seam, 0.2)
    assert not drain.done(), "drain(math.inf) returned with tasks running"
    handed_abort.release()
    await settle()
    assert not drain.done(), "drain(math.inf) left a cleanup task"
    abandoned_abort.release()

    assert await asyncio.wait_for(drain, LIMIT) == []
    assert not seam.owns(handed) and not seam.owns(abandoned)
    assert seam.foreign_cancellations() == []
    assert seam.late_cancellations() == []


# @spec ING-CORE-023
@pytest.mark.asyncio
async def test_finite_drain_returns_at_deadline_cancelling_none(seam):
    lease, engine_abort = await _hand_over(seam)
    assert seam.owns(lease)

    budget = 0.2
    deadline = seam.clock.monotonic() + budget
    drain = asyncio.create_task(seam.factory.drain(deadline))
    await settle()
    assert not drain.done(), "drain gave up before its deadline"
    await _elapse(seam, budget + 0.05)
    faults = await asyncio.wait_for(drain, LIMIT)
    returned = seam.clock.monotonic()

    assert returned >= deadline - EARLY, "drain gave up before its deadline"
    assert returned <= deadline + LATE, "drain overran its absolute deadline"
    assert faults == []
    assert seam.owns(lease), "the deadline cancelled the cleanup"
    # The current time as the deadline returns at once.
    now = asyncio.create_task(seam.factory.drain(seam.clock.monotonic()))
    assert await asyncio.wait_for(now, LIMIT) == []
    assert seam.owns(lease)
    assert seam.foreign_cancellations() == []

    engine_abort.release()
    assert await asyncio.wait_for(seam.factory.drain(math.inf), LIMIT) == []
    assert not seam.owns(lease)


# @spec ING-CORE-024
@pytest.mark.parametrize("handed_over_by", ["release", "open"])
@pytest.mark.asyncio
async def test_a_cleanup_task_ends_after_its_generation_task(
    seam, handed_over_by
):
    if handed_over_by == "release":
        lease, engine_abort = await _hand_over(seam)
    else:
        lease, engine_abort = await _abandon_open(seam)
    generation = seam.generation(lease)
    await settle()
    assert seam.owns(lease), "the cleanup task ended before generation"

    engine_abort.release()
    for _ in range(1_000):
        if not seam.owns(lease):
            break
        await asyncio.sleep(0)
    # At the first turn the session is no longer owned, generation is over.
    assert not seam.owns(lease)
    assert generation.done(), "the cleanup task ended first"
    assert seam.late_cancellations() == []
    assert seam.foreign_cancellations() == []
    assert await seam.factory.drain(seam.clock.monotonic()) == []


# @spec ING-CORE-024
@pytest.mark.asyncio
async def test_teardown_all_returns_the_cleanup_tasks_it_cancels(seam):
    handed, _ = await _hand_over(seam)
    abandoned, _ = await _abandon_open(seam)
    running = seam.running_tasks()
    assert seam.owns(handed) and seam.owns(abandoned)

    returned = seam.factory.teardown_all()

    assert running <= returned
    await asyncio.wait_for(asyncio.wait(returned), LIMIT)
    assert not seam.owns(handed) and not seam.owns(abandoned)
    # The last-resort cancellations are the vehicle's to report, not faults.
    assert await seam.factory.drain(seam.clock.monotonic()) == []


# @spec ING-CORE-025
@pytest.mark.asyncio
async def test_retained_fault_kinds_and_exclusions(seam):
    factory = seam.factory
    # Excluded: a refusal ``open`` raises (an ordinary capacity refusal).
    seam.refuse_next_open("capacity")
    with pytest.raises(Exception) as refused:
        await factory.open(locale=_locale(factory))
    assert _attrs(refused.value) == ("refused", "capacity")
    # Every session opens before the first retained fault, because an end
    # that does not establish retirement closes the factory's admission.
    surfaced = await _open(factory)
    raised_in_handler = await _open(factory)
    interrupted = await _open(factory)
    last_resort = await _open(factory)

    # Excluded: a generation failure the owner sees as a lease reason.
    seam.fail_generation(surfaced, failed("engine_dead"))
    await settle()
    samples = np.zeros(1600, dtype=np.float32)
    with pytest.raises(Exception) as fed:
        await surfaced.feed(samples, on_accepted=lambda n: None)
    assert _attrs(fed.value) == ("failed", "engine_dead")
    await surfaced.abort()
    await surfaced.release()
    assert await factory.drain(seam.clock.monotonic()) == []

    # Retained: a generation exception after the session was handed over.
    raised = RuntimeError("the engine abort failed after the hand-over")
    handler = seam.fail_engine_abort(raised_in_handler, raised)
    await _cancel_abort_in_handler(seam, raised_in_handler, handler)
    await _cancel_release(seam, raised_in_handler)
    handler.release()
    # Retained: an engine abort that a further cancellation interrupted.
    await _cancel_abort_in_handler(seam, interrupted)
    interrupted.teardown()
    await _ended(seam.generation(interrupted))

    faults = await asyncio.wait_for(factory.drain(math.inf), LIMIT)
    assert len(faults) == 2, faults
    assert sum(fault is raised for fault in faults) == 1
    assert not any(isinstance(f, asyncio.CancelledError) for f in faults)

    # Excluded: the ends of tasks ``teardown_all`` cancels as a last resort.
    await _cancel_abort_in_handler(seam, last_resort)
    await _cancel_release(seam, last_resort)
    returned = factory.teardown_all()
    await asyncio.wait_for(asyncio.wait(returned), LIMIT)
    assert await factory.drain(seam.clock.monotonic()) == []


# @spec ING-CORE-026
@pytest.mark.asyncio
async def test_each_fault_returned_once_across_callers(seam):
    factory = seam.factory
    first_fault = RuntimeError("first")
    second_fault = RuntimeError("second")
    seam.inject_fault(first_fault)
    seam.inject_fault(second_fault)
    _, engine_abort = await _hand_over(seam)

    callers = [asyncio.create_task(factory.drain(math.inf)) for _ in range(2)]
    await settle()
    engine_abort.release()
    results = await asyncio.wait_for(asyncio.gather(*callers), LIMIT)

    returned = [id(fault) for result in results for fault in result]
    assert sorted(returned) == sorted([id(first_fault), id(second_fault)])
    assert len(set(returned)) == len(returned), "a fault reached two callers"
    assert await factory.drain(seam.clock.monotonic()) == []


# @spec ING-CORE-027
@pytest.mark.asyncio
async def test_no_cancellation_reaches_a_generation_task_in_its_handler(seam):
    factory = seam.factory
    # A cancelled ``abort`` and then ``release``, which awaits generation.
    held = await _open(factory)
    held_abort = await _cancel_abort_in_handler(seam, held)
    releasing = asyncio.create_task(held.release())
    # A cancelled ``abort`` and then a cancelled ``release``: a cleanup task.
    _, handed_abort = await _hand_over(seam)
    # A failed lease and then ``abort``, which only awaits generation.
    broken = await _open(factory)
    broken_abort = seam.slow_engine_abort(broken)
    await _break(seam, broken)
    await asyncio.wait_for(broken_abort.entered.wait(), LIMIT)
    aborting = asyncio.create_task(broken.abort())
    # A cancelled ``open`` after its generation task started.
    _, abandoned_abort = await _abandon_open(seam)
    await settle()

    for block in (held_abort, handed_abort, broken_abort, abandoned_abort):
        block.release()
    assert await asyncio.wait_for(releasing, LIMIT) is None
    assert await asyncio.wait_for(aborting, LIMIT) is None
    await broken.release()
    assert await asyncio.wait_for(factory.drain(math.inf), LIMIT) == []

    assert seam.late_cancellations() == []
    assert seam.foreign_cancellations() == []


# @spec ING-CORE-028
@pytest.mark.parametrize("at", ["first_step", "settled"])
@pytest.mark.asyncio
async def test_release_cancelled_at_any_suspension_hands_over(seam, at):
    lease = await _open(seam.factory)
    engine_abort = await _cancel_abort_in_handler(seam, lease)
    release = asyncio.create_task(lease.release())
    if at == "first_step":
        # The call runs to its first suspension and no further.
        await asyncio.sleep(0)
    else:
        await settle()
    assert not release.done()

    await _cancelled(release)

    assert seam.handed_over(lease)
    assert seam.owns(lease)
    engine_abort.release()
    assert await asyncio.wait_for(seam.factory.drain(math.inf), LIMIT) == []
    assert not seam.owns(lease)


# @spec ING-CORE-029
@pytest.mark.asyncio
async def test_closed_factory_starts_no_task(seam):
    factory = seam.factory
    lease = await _open(factory)
    await _cancel_abort_in_handler(seam, lease)
    release = asyncio.create_task(lease.release())
    await settle()
    assert not release.done()

    returned = factory.teardown_all()
    # A hand-over after ``teardown_all`` starts no cleanup task.
    release.cancel()
    with contextlib.suppress(BaseException):
        await asyncio.wait_for(release, LIMIT)
    if returned:
        await asyncio.wait_for(asyncio.wait(returned), LIMIT)
    await settle()
    assert seam.running_tasks() == set()
    assert not seam.owns(lease)
    # Nor does an ``open`` after it.
    with pytest.raises(Exception) as info:
        await factory.open(locale=_locale(factory))
    assert _attrs(info.value)[0] == "failed"
    await settle()
    assert seam.running_tasks() == set()


# @spec ING-CORE-034
@pytest.mark.asyncio
async def test_repeated_settlement_returns_at_once(seam):
    factory = seam.factory
    await _hand_over(seam)  # never released: cancelled as a last resort
    returned = factory.teardown_all()
    await asyncio.wait_for(asyncio.wait(returned), LIMIT)

    # Whatever the deadline, every later ``drain`` returns at once.
    assert await asyncio.wait_for(factory.drain(math.inf), 1.0) == []
    far = seam.clock.monotonic() + 3600
    assert await asyncio.wait_for(factory.drain(far), 1.0) == []
    again = factory.teardown_all()  # raises nothing
    assert all(task.done() for task in again)
    # Only the retained faults not yet returned, once.
    fault = RuntimeError("not yet returned")
    seam.inject_fault(fault)
    assert await asyncio.wait_for(factory.drain(math.inf), 1.0) == [fault]
    assert await asyncio.wait_for(factory.drain(math.inf), 1.0) == []


# @spec ING-CORE-037
@pytest.mark.parametrize("ended_by", ["abort", "flush"])
@pytest.mark.asyncio
async def test_release_completes_in_its_first_step_once_generation_ended(
    seam, ended_by
):
    lease = await _open(seam.factory)
    if ended_by == "abort":
        await lease.abort()
    else:
        await lease.flush()
        await lease.finish()
    generation = seam.generation(lease)
    assert generation is None or generation.done()

    release = asyncio.create_task(lease.release())
    await asyncio.sleep(0)  # one turn: the call's first step

    assert release.done(), "release suspended after generation ended"
    assert release.result() is None
    assert not seam.handed_over(lease) and not seam.owns(lease)
    assert seam.running_tasks() == set()


# @spec ING-CORE-038
@pytest.mark.asyncio
async def test_a_lease_failure_cancels_its_generation_task_once(seam):
    lease = await _open(seam.factory)
    engine_abort = seam.slow_engine_abort(lease)

    await _break(seam, lease)

    # The failure requested the cancellation: the handler awaits the abort.
    await asyncio.wait_for(engine_abort.entered.wait(), LIMIT)
    assert seam.engine_calls(lease) == ["generate", "abort"]
    generation = seam.generation(lease)
    assert generation is not None and not generation.done()
    aborting = asyncio.create_task(lease.abort())
    await settle()
    assert not aborting.done(), "abort returned before generation ended"
    engine_abort.release()
    assert await asyncio.wait_for(aborting, LIMIT) is None
    await lease.release()
    assert generation.done()
    assert seam.engine_calls(lease) == ["generate", "abort"]
    # One request: the failure's; the ``abort`` that follows adds none.
    assert seam.cancellation_requests(lease) == 1
    assert seam.late_cancellations() == []
    assert seam.foreign_cancellations() == []
    assert not seam.owns(lease)
    assert await seam.factory.drain(seam.clock.monotonic()) == []


# @spec ING-CORE-039, ING-CORE-025
@pytest.mark.parametrize("end", ["raised", "interrupted", "surfaced"])
@pytest.mark.asyncio
async def test_an_unestablished_retirement_closes_admission(seam, end):
    """One fault per end, then every ``open`` is refused.

    ``raised``: the engine abort raised an exception no caller received,
    which is the fault. ``interrupted``: a further cancellation interrupted
    the abort. ``surfaced``: an unexpected generation exception the lease
    took as its failure reason. The last two leave no unsurfaced exception,
    so the fault is a separate error.
    """
    factory = seam.factory
    lease = await _open(factory)
    raised = RuntimeError("the engine abort failed")
    if end == "raised":
        handler = seam.fail_engine_abort(lease, raised)
        aborting = asyncio.create_task(lease.abort())
        await asyncio.wait_for(handler.entered.wait(), LIMIT)
        handler.release()
        assert await asyncio.wait_for(aborting, LIMIT) is None
        await lease.release()
    elif end == "interrupted":
        await _cancel_abort_in_handler(seam, lease)
        lease.teardown()  # a further cancellation interrupts the abort
        await _ended(seam.generation(lease))
    else:
        raised = RuntimeError("the generation ended unexpectedly")
        seam.fail_generation_unexpectedly(lease, raised)
        await settle()
        samples = np.zeros(1600, dtype=np.float32)
        with pytest.raises(Exception) as fed:
            await lease.feed(samples, on_accepted=lambda n: None)
        assert _attrs(fed.value) == ("failed", "abnormal_end")
        await lease.abort()
        await lease.release()
    await settle()

    faults = await factory.drain(seam.clock.monotonic())
    assert len(faults) == 1, faults
    assert not isinstance(faults[0], asyncio.CancelledError)
    if end == "raised":
        assert faults[0] is raised
    else:
        assert faults[0] is not raised
    assert await factory.drain(seam.clock.monotonic()) == []
    # Every later ``open`` is refused, before any engine call.
    for _ in range(2):
        with pytest.raises(Exception) as refused:
            await factory.open(locale=_locale(factory))
        assert _attrs(refused.value) == ("refused", "retirement_failed")
        await settle()
        assert seam.running_tasks() == set()
    assert seam.late_cancellations() == []
    assert seam.foreign_cancellations() == []


# @spec ING-CORE-025, ING-CORE-039
@pytest.mark.asyncio
async def test_an_established_end_retains_its_exception_and_keeps_admission(
    seam,
):
    """A dead engine's abort after the hand-over: one fault, admission open.

    Core's ``EngineDeadError`` ends the generation task and establishes
    retirement; no caller received it, so it is the one retained fault, the
    same object, and ``open`` still admits.
    """
    from vllm.v1.engine.exceptions import EngineDeadError

    factory = seam.factory
    lease = await _open(factory)
    dead = EngineDeadError()
    handler = seam.fail_engine_abort(lease, dead)
    await _cancel_abort_in_handler(seam, lease, handler)
    await _cancel_release(seam, lease)
    handler.release()

    faults = await asyncio.wait_for(factory.drain(math.inf), LIMIT)
    assert len(faults) == 1, faults
    assert faults[0] is dead
    assert await factory.drain(seam.clock.monotonic()) == []
    further = await _open(factory)
    await further.abort()
    await further.release()
    assert await factory.drain(seam.clock.monotonic()) == []
    assert seam.late_cancellations() == []
    assert seam.foreign_cancellations() == []


# ------------------------------------------------- the ING-CORE-030 tests


# @spec ING-CORE-030
@pytest.mark.asyncio
async def test_an_ordinary_refusal_and_generation_failure_leave_no_fault(
    seam,
):
    factory = seam.factory
    seam.refuse_next_open("capacity")
    with pytest.raises(Exception) as refused:
        await factory.open(locale=_locale(factory))
    assert _attrs(refused.value) == ("refused", "capacity")
    assert seam.running_tasks() == set(), "a refusal started a task"
    lease = await _open(factory)
    seam.fail_generation(lease, failed("engine_dead"))
    await settle()
    samples = np.zeros(1600, dtype=np.float32)
    with pytest.raises(Exception) as fed:
        await lease.feed(samples, on_accepted=lambda n: None)
    assert _attrs(fed.value) == ("failed", "engine_dead")
    await lease.abort()
    await lease.release()

    assert await asyncio.wait_for(factory.drain(math.inf), LIMIT) == []


# @spec ING-CORE-030
@pytest.mark.asyncio
async def test_a_handler_raising_after_the_hand_over_yields_one_fault(seam):
    lease = await _open(seam.factory)
    raised = RuntimeError("engine abort failed after the hand-over")
    handler = seam.fail_engine_abort(lease, raised)
    await _cancel_abort_in_handler(seam, lease, handler)
    await _cancel_release(seam, lease)

    handler.release()
    faults = await asyncio.wait_for(seam.factory.drain(math.inf), LIMIT)

    assert faults == [raised]
    assert not seam.owns(lease), "the cleanup task has not dropped it"
    assert await seam.factory.drain(math.inf) == []
    assert await seam.factory.drain(seam.clock.monotonic()) == []


# @spec ING-CORE-030
@pytest.mark.asyncio
async def test_a_handler_raising_under_an_uncancelled_abort_yields_one_fault(
    seam,
):
    lease = await _open(seam.factory)
    raised = RuntimeError("engine abort failed under abort")
    handler = seam.fail_engine_abort(lease, raised)
    abort = asyncio.create_task(lease.abort())
    await asyncio.wait_for(handler.entered.wait(), LIMIT)

    handler.release()
    assert await asyncio.wait_for(abort, LIMIT) is None  # returns normally

    await lease.release()
    assert await seam.factory.drain(seam.clock.monotonic()) == [raised]
    assert await seam.factory.drain(seam.clock.monotonic()) == []
    assert await seam.factory.drain(math.inf) == []


# @spec ING-CORE-030
@pytest.mark.asyncio
async def test_a_cancelled_open_after_its_generation_started_is_covered(seam):
    factory = seam.factory
    session, engine_abort = await _abandon_open(seam)
    generation = seam.generation(session)
    assert generation is not None
    try:
        # The intermediate state: the generation task, cancelled, awaits the
        # engine's abort; a cleanup task covers the session, and
        # ``drain(math.inf)`` waits on that cleanup task.
        assert seam.engine_calls(session) == ["generate", "abort"]
        assert not generation.done(), "the engine abort is still pending"
        assert seam.owns(session), "no cleanup task covers it"
        drain = asyncio.create_task(factory.drain(math.inf))
        await settle()
        assert not drain.done(), "drain(math.inf) did not wait on the cover"
        assert seam.late_cancellations() == []
    finally:
        engine_abort.release()
    assert await asyncio.wait_for(drain, LIMIT) == []
    assert generation.done() and not seam.owns(session)
    assert seam.cancellation_requests(session) == 1  # the open's

    faults, still_running = await _factory_settlement(seam)
    assert faults == [] and still_running == []
    assert seam.running_tasks() == set()
    assert seam.late_cancellations() == []
    assert seam.foreign_cancellations() == []


# @spec ING-CORE-030
@pytest.mark.asyncio
async def test_a_cancelled_open_before_the_first_step_never_runs(seam):
    factory = seam.factory
    opener: dict[str, asyncio.Task[Any]] = {}

    def cancel_opener() -> None:
        opener["task"].cancel()

    seam.slow_open(before_generation=True, on_enter=cancel_opener)
    opener["task"] = asyncio.create_task(factory.open(locale=_locale(factory)))
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(opener["task"], LIMIT)
    session = seam.abandoned()
    assert session is not None, "the cancelled open gave up no session"
    generation = seam.generation(session)

    await asyncio.sleep(0)  # one turn of the event loop

    assert generation is None or generation.done(), "it outlived one turn"
    assert seam.engine_calls(session) == [], "the generation task ran"
    assert not seam.owns(session)
    assert seam.running_tasks() == set()
    assert seam.late_cancellations() == []
    assert seam.foreign_cancellations() == []
    assert await factory.drain(seam.clock.monotonic()) == []


# @spec ING-CORE-030, ING-LIFE-060
@pytest.mark.asyncio
async def test_the_release_hand_over_runs_through_the_owners_cancellation(
    seam,
):
    """The owner's own mechanism, not a fake hook, cancels ``release``."""
    from vllm_riva_frontend.admission import OwnerKind
    from vllm_riva_frontend.config import parse_config
    from vllm_riva_frontend.errors import catalog
    from vllm_riva_frontend.lease import Cause, StreamOwner
    from vllm_riva_frontend.lifecycle import OwnerRegistry

    budget = 0.5
    opened: list[Any] = []

    async def opener(**kwargs: Any) -> Any:
        lease = await seam.factory.open(**kwargs)
        opened.append(lease)
        return lease

    registry = OwnerRegistry()
    current = asyncio.current_task()
    assert current is not None
    record = registry.register(OwnerKind.stream, current)
    owner = StreamOwner(
        lease_opener=opener,
        surface="riva",
        config=parse_config(
            {"riva_frontend": {"session_cleanup_timeout": budget}}
        ),
        clock=seam.clock,
        registry=registry,
        record=record,
        catalog=catalog(),
    )
    await owner.open(_locale(seam.factory))
    (lease,) = opened
    await settle()
    # The owner's ``abort`` outlives its cleanup bound: the generation task
    # awaits the engine's abort, so ``release`` suspends too.
    engine_abort = seam.slow_engine_abort(lease)

    failing = asyncio.create_task(
        owner.fail(Cause(code="internal", phase="transport"))
    )
    await asyncio.wait_for(engine_abort.entered.wait(), LIMIT)
    assert not failing.done()
    await _elapse(seam, budget + 0.1)
    await asyncio.wait_for(failing, LIMIT)

    # The owner cancelled its ``abort``, then its ``release`` task after the
    # call's first step, and awaited it: the session is with the factory's
    # cleanup while the generation task still awaits the engine's abort.
    assert seam.handed_over(lease)
    assert seam.owns(lease)
    assert not seam.generation(lease).done()
    assert len(registry.records) == 0
    engine_abort.release()
    faults, still_running = await _factory_settlement(seam)
    assert faults == [] and still_running == []
    assert seam.late_cancellations() == []
    assert seam.foreign_cancellations() == []


# ------------------------------------------------------- segment reports

#: The pieces the segment-report cases script: each is one piece of the
#: served model's tokenizer, so an adapter maps it to one token ID.
WE, GO, TO, WORK, ING, DOT, IT, IS, TIME, SPACE = (
    "\u2581we",
    "\u2581go",
    "\u2581to",
    "\u2581work",
    "ing",
    ".",
    "\u2581it",
    "\u2581is",
    "\u2581time",
    "\u2581",
)


def _require(factory: Any, option: str) -> None:
    """Skip a test of ``option`` on a factory that does not declare it.

    A factory without the flag closes segments only at ``flush`` (or gives
    no words), so the test does not apply to it.
    """
    if getattr(factory, f"supports_{option}", False) is not True:
        pytest.skip(f"the factory does not declare supports_{option}")


def _at(seam: Any, lease: Any, frame: int) -> int:
    """In-unit ``frame``, clamped to the lease's next unit.

    A later unit holds ``unit_samples / (16 * frame_ms)`` frames (one at an
    80 ms cadence, more at longer ones); a stream's first unit may hold one
    fewer, so the clamp errs low. The segment cases place labels on later
    frames where the unit has them and on its last frame otherwise.
    """
    frames = max(1, int(seam.unit_samples(lease)) // (16 * int(seam.frame_ms)))
    return min(frame, frames - 1)


async def _open_with(factory: Any, **options: Any) -> Any:
    lease = await factory.open(locale=_locale(factory), **options)
    await settle()
    return lease


async def _feed(
    lease: Any, samples: int, *, force_segment: bool = False
) -> list[Any]:
    audio = np.zeros(samples, dtype=np.float32)
    if force_segment:
        reports = await lease.feed(
            audio, on_accepted=lambda n: None, force_segment=True
        )
    else:
        reports = await lease.feed(audio, on_accepted=lambda n: None)
    return list(reports)


def _shape(report: Any) -> tuple[int, str, str | None]:
    return (report.generation, report.text, report.reason)


async def _end(lease: Any) -> Any:
    terminal = await lease.flush()
    await lease.finish()
    await lease.release()
    return terminal


# @spec ING-CORE-033, ING-EOU-006
@pytest.mark.asyncio
async def test_factory_declares_its_session_options(seam):
    """Each declared flag is a ``bool``; an absent one reads as false."""
    factory = seam.factory
    for flag in (
        "supports_endpointing",
        "supports_word_time_offsets",
        "supports_punctuation_cleanup",
        "supports_strip_punctuation",
    ):
        assert isinstance(getattr(factory, flag, False), bool), flag


# @spec ING-CORE-033, ING-EOU-006, ING-LIFE-002
@pytest.mark.asyncio
async def test_a_model_eou_closes_the_segment_and_the_next_opens(seam):
    _require(seam.factory, "endpointing")
    lease = await _open_with(seam.factory)
    unit = seam.unit_samples(lease)
    seam.script_unit(lease, [(WE, 0, 0.9), (GO, _at(seam, lease, 1), 0.8)])
    first = await _feed(lease, unit)
    late = _at(seam, lease, 1)
    seam.script_unit(
        lease,
        [(TO, 0, 0.9), (WORK, late, 0.9), (ING, late, 0.9), (DOT, late, 0.9)],
        eou=True,
    )
    second = await _feed(lease, seam.unit_samples(lease))
    seam.script_unit(lease, [(IT, 0, 0.9)])
    third = await _feed(lease, seam.unit_samples(lease))

    assert [_shape(r) for r in first] == [(0, "we go", None)]
    assert first[0].words is None
    assert _shape(second[-1]) == (0, "we go to working.", "model")
    assert all(r.reason is None for r in second[:-1])
    assert second[-1].words is None, "no words unless the stream asks"
    # Every report after the stream's first final keeps its leading space,
    # so the finals concatenate into the stream's transcript.
    assert [_shape(r) for r in third] == [(1, " it", None)]
    counts = [r.processed_samples for r in (*first, *second, *third)]
    assert counts == sorted(counts)
    terminal = await _end(lease)
    assert _shape(terminal) == (1, " it", "terminal")
    assert terminal.processed_samples >= counts[-1]


# @spec ING-CORE-033, ING-EOU-006, ING-GRPC-002
@pytest.mark.asyncio
async def test_every_unit_reports_an_open_segment_with_text(seam):
    """A unit with no new label still reports the segment, its audio on."""
    _require(seam.factory, "endpointing")
    lease = await _open_with(seam.factory)
    unit = seam.unit_samples(lease)
    silent = await _feed(lease, unit)
    seam.script_unit(lease, [(WE, 0, 0.9)])
    spoken = await _feed(lease, seam.unit_samples(lease))
    again = await _feed(lease, seam.unit_samples(lease))

    assert silent == []
    assert [_shape(r) for r in spoken] == [(0, "we", None)]
    assert [_shape(r) for r in again] == [(0, "we", None)]
    assert again[0].processed_samples > spoken[0].processed_samples
    await _end(lease)


# @spec ING-CORE-033, ING-EOU-006, ING-EOU-009
@pytest.mark.asyncio
async def test_strip_punctuation_removes_marks_and_lowercases(seam):
    _require(seam.factory, "endpointing")
    _require(seam.factory, "strip_punctuation")
    lease = await _open_with(seam.factory, strip_punctuation=True)
    seam.script_unit(lease, [(WE, 0, 0.9), (GO, 0, 0.9), (DOT, 0, 0.9)])
    await _feed(lease, seam.unit_samples(lease))
    terminal = await _end(lease)

    assert _shape(terminal) == (0, "we go", "terminal")


# @spec ING-CORE-033, ING-EOU-006
@pytest.mark.asyncio
async def test_an_eou_on_an_empty_segment_closes_nothing(seam):
    _require(seam.factory, "endpointing")
    lease = await _open_with(seam.factory)
    seam.script_unit(lease, [], eou=True)
    silent = await _feed(lease, seam.unit_samples(lease))
    seam.script_unit(lease, [(SPACE, 0, 0.9)], eou=True)
    blank = await _feed(lease, seam.unit_samples(lease))
    seam.script_unit(lease, [(WE, 0, 0.9)])
    spoken = await _feed(lease, seam.unit_samples(lease))

    assert all(r.reason is None for r in (*silent, *blank))
    assert not [r for r in (*silent, *blank) if r.text.strip()]
    # The dropped boundary kept its labels, so the text may keep a space.
    last = spoken[-1]
    assert (last.generation, last.text.strip(), last.reason) == (0, "we", None)
    terminal = await _end(lease)
    assert (terminal.generation, terminal.text.strip()) == (0, "we")


# @spec ING-CORE-033, ING-EOU-006, ING-GRPC-016, ING-NIMWS-023
@pytest.mark.asyncio
async def test_a_forced_eou_pads_closes_and_counts_only_real_audio(seam):
    factory = seam.factory
    _require(factory, "endpointing")
    lease = await _open_with(factory)
    unit = seam.unit_samples(lease)
    seam.script_unit(lease, [(WE, 0, 0.9)])
    opened = await _feed(lease, unit)
    # Half a frame of real audio is left over, so the padded unit keeps the
    # labels of its first frame only; a label on a later frame, where the
    # unit has one, is dropped.
    remainder = 8 * seam.frame_ms
    labels = [(GO, 0, 0.9)]
    if _at(seam, lease, 1) == 1:
        labels.append((TIME, 1, 0.9))
    seam.script_unit(lease, labels)
    forced = await _feed(lease, remainder, force_segment=True)
    # A force with nothing left still closes the (empty) segment.
    empty = await _feed(lease, 0, force_segment=True)
    seam.script_unit(lease, [(IT, 0, 0.9)])
    later = seam.unit_samples(lease)
    after = await _feed(lease, later)

    assert [_shape(r) for r in opened] == [(0, "we", None)]
    assert _shape(forced[-1]) == (0, "we go", "forced")
    assert forced[-1].processed_samples == unit + remainder
    assert [_shape(r) for r in empty] == [(1, "", "forced")]
    assert [_shape(r) for r in after] == [(2, " it", None)]
    assert after[-1].processed_samples == unit + remainder + later
    terminal = await _end(lease)
    assert _shape(terminal) == (2, " it", "terminal")


# @spec ING-CORE-033, ING-EOU-006, ING-GRPC-022, ING-NIMWS-023
@pytest.mark.asyncio
async def test_word_times_and_confidence_come_on_closed_reports_only(seam):
    factory = seam.factory
    _require(factory, "endpointing")
    _require(factory, "word_time_offsets")
    lease = await _open_with(factory, word_time_offsets=True)
    seam.script_unit(lease, [(WE, 0, 0.5)])
    opened = await _feed(lease, seam.unit_samples(lease))
    # Frame 0 of a later unit: only a session that adds the stream origin
    # gives the word a later time than the first unit's word.
    seam.script_unit(lease, [(GO, 0, 1.0)])
    opened += await _feed(lease, seam.unit_samples(lease))
    # The mark arrives a unit later, on a later frame than its word at any
    # geometry, so only a session that moves it to its word's frame passes.
    seam.script_unit(lease, [(DOT, 0, 0.75)], eou=True)
    closed = await _feed(lease, seam.unit_samples(lease))

    assert opened and all(r.words is None for r in opened)
    report = closed[-1]
    assert report.reason == "model"
    words = report.words
    assert [w.word for w in words] == ["we", "go."]
    assert "".join(w.word for w in words) == "".join(report.text.split())
    d = seam.frame_ms
    for word in words:
        assert word.start_ms % d == 0 and word.end_ms % d == 0
        assert word.start_ms <= word.end_ms
        assert 0.0 < word.confidence <= 1.0
    # Words are in order and do not overlap (adjacent words may share a
    # frame), and none ends after the real audio the report covers.
    for previous, word in zip(words, words[1:], strict=False):
        assert previous.start_ms <= word.start_ms
        assert previous.end_ms <= word.start_ms
    assert words[0].end_ms < words[1].start_ms
    assert words[-1].end_ms <= report.processed_samples * 1000 // 16000
    # The mark takes its word's frame; the word's value is the labels' mean.
    assert words[1].start_ms == words[1].end_ms
    assert words[0].confidence == pytest.approx(0.5, abs=1e-6)
    assert words[1].confidence == pytest.approx(0.875, abs=1e-6)
    terminal = await _end(lease)
    assert terminal.reason == "terminal"
    assert isinstance(terminal.words, tuple)


# @spec ING-CORE-033, ING-EOU-006, ING-LIFE-017
@pytest.mark.asyncio
async def test_the_final_tail_never_closes_a_model_segment(seam):
    _require(seam.factory, "endpointing")
    lease = await _open_with(seam.factory)
    # The stream's first unit, which may be shorter than later ones, passes
    # with no label.
    first = await _feed(lease, seam.unit_samples(lease))
    seam.script_unit(lease, [(WE, 0, 0.9)], eou=True)
    # One sample short of the next unit: the labels arrive only with the
    # final tail, which is long enough to hold at least one frame.
    opened = await _feed(lease, seam.unit_samples(lease) - 1)
    terminal = await _end(lease)

    assert first == [] and opened == []
    assert _shape(terminal) == (0, "we", "terminal")


# @spec ING-CORE-033, ING-EOU-006
@pytest.mark.asyncio
async def test_a_report_whose_values_do_not_align_fails_the_lease(seam):
    _require(seam.factory, "endpointing")
    lease = await _open_with(seam.factory)
    seam.script_misaligned_unit(lease)
    with pytest.raises(BaseException) as info:
        await _feed(lease, seam.unit_samples(lease))
    assert _attrs(info.value)[0] == "failed"
    await lease.abort()
    await lease.release()
