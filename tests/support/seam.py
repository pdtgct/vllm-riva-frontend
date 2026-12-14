"""The seam conformance suite's hooks over a session factory.

The suite (``vllm_riva_frontend_dev.seam_conformance``, run by
``tests/session/test_seam_conformance.py``) runs against a ``seam`` fixture:
an adapter that provides the factory, the clock its ``drain`` deadline is
measured on and the hooks the suite needs to arrange each obligation of the
session design ("Factory obligations" 1 to 11, ``ING-CORE-022`` to
``ING-CORE-039``). ``FakeSeam`` is that adapter over ``FakeSessionFactory``.
The model plugin's repository defines its own ``seam`` fixture with an
adapter of the same shape over its real factory, on the RFC 1 + RFC 2
build. The hooks and what each must do are documented once, in the package
docstring of ``vllm_riva_frontend_dev``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from support.clock import Clock
from support.fake_session import (
    FRAME_MS,
    UNIT_SAMPLES,
    Block,
    FakeLease,
    FakeSessionFactory,
    Raise,
    refused,
)

#: Cancellation sources that cancel unconditionally by contract.
UNCONDITIONAL = frozenset({"teardown_all", "teardown", "aclose"})


@dataclass
class FakeSeam:
    """The suite's hooks over ``FakeSessionFactory``."""

    factory: FakeSessionFactory
    #: The clock of ``factory.drain``'s absolute deadline.
    clock: Clock

    def inject_fault(self, fault: BaseException) -> None:
        """Retain ``fault`` as an unsurfaced generation exception would be."""
        self.factory.faults.append(fault)

    def slow(self, lease: FakeLease, name: str) -> Block:
        """Keep the next ``feed`` or ``flush`` of ``lease`` suspended."""
        block = Block()
        lease.script(name, block)
        return block

    def slow_open(
        self,
        *,
        before_generation: bool = False,
        on_enter: Callable[[], Any] | None = None,
    ) -> Block:
        """Keep the next ``open`` suspended until the block is released.

        By default its generation task has taken its first step by then;
        ``before_generation=True`` holds that task before its first step for
        as long as ``open`` is suspended, so cancelling the opener cancels a
        generation task that never started.
        """
        block = Block(on_enter=on_enter)
        self.factory.script("open", block)
        self.factory.gate_next_open = before_generation
        return block

    def refuse_next_open(self, reason: str = "capacity") -> None:
        """Make the next ``open`` refuse with ``reason``, starting nothing."""
        self.factory.script("open", Raise(refused(reason)))

    def slow_abandoned_engine_abort(self) -> Block:
        """Keep the engine abort of the next abandoned session pending."""
        block = Block()
        self.factory.next_open_engine_abort = block
        return block

    #: The session model's frame duration in milliseconds.
    frame_ms = FRAME_MS

    def unit_samples(self, lease: FakeLease) -> int:
        """The real samples that complete the lease's next unit."""
        return UNIT_SAMPLES

    def script_unit(
        self,
        lease: FakeLease,
        labels: list[tuple[str, int, float]],
        *,
        eou: bool = False,
    ) -> None:
        lease.script_unit(labels, eou=eou)

    def script_misaligned_unit(self, lease: FakeLease) -> None:
        lease.script_misaligned_unit()

    def abandoned(self) -> FakeLease | None:
        """The session the last cancelled ``open`` gave up, if any."""
        return self.factory.abandoned[-1] if self.factory.abandoned else None

    def slow_engine_abort(self, lease: FakeLease) -> Block:
        block = Block()
        lease.script("engine_abort", block)
        return block

    def fail_engine_abort(self, lease: FakeLease, exc: BaseException) -> Block:
        block = Block(then=Raise(exc))
        lease.script("engine_abort", block)
        return block

    def fail_generation(self, lease: FakeLease, exc: BaseException) -> None:
        lease.fail_generation(exc)

    def fail_generation_unexpectedly(
        self, lease: FakeLease, exc: BaseException
    ) -> None:
        lease.fail_generation(exc, establishes=False)

    def cancellation_requests(self, lease: FakeLease) -> int:
        return lease.cancel_requests

    def generation(self, lease: FakeLease) -> asyncio.Task[Any] | None:
        return lease.generation

    def engine_calls(self, lease: FakeLease) -> list[str]:
        return list(lease.engine_calls)

    def handed_over(self, lease: FakeLease) -> bool:
        return lease in self.factory.handed_over

    def owns(self, lease: FakeLease) -> bool:
        return self.factory.owns(lease)

    def running_tasks(self) -> set[asyncio.Task[Any]]:
        return self.factory.running_tasks()

    def late_cancellations(self) -> list[tuple[str, int]]:
        return [
            (source, index)
            for source, index in self.factory.late_cancellations
            if source not in UNCONDITIONAL
        ]

    def foreign_cancellations(self) -> list[tuple[str, int]]:
        return list(self.factory.foreign_cancellations)


async def reference_settlement(
    factory: Any, clock: Clock
) -> tuple[list[BaseException], list[asyncio.Task[Any]]]:
    """The factory settlement steps of ``ING-EP-096``, for support tests.

    ``drain(math.inf)``, ``teardown_all()``, await every returned task
    (not stopping at an exception, reading none), note each task not done
    when ``teardown_all`` returned, ``drain(now)``. Returns the faults both
    drains returned and the tasks found still running. Only
    ``tests/test_support.py`` uses it, to check the fake against the
    obligations; the frontend's tests exercise the plugin's own settlement.
    """
    import math

    faults = list(await factory.drain(math.inf))
    returned = factory.teardown_all()
    still_running = [task for task in returned if not task.done()]
    if returned:
        await asyncio.wait(returned)
    faults.extend(await factory.drain(clock.monotonic()))
    return faults, still_running
