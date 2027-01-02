"""Work that waits for an engine that has died (ING-EP-120).

Core fails only the requests it has registered when its engine dies. A call
that waits for another answer of the engine, such as the admission of a file
or a stream, never ends by itself.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from vllm_riva_frontend.clock import Clock

__all__ = ["ENGINE_GRACE", "EngineExit", "EngineWatch"]

#: How often, in seconds, the plugin asks whether the engine is dead.
WATCH_PERIOD = 1.0
#: How long, in seconds, a call may still run once the engine is known to be
#: dead. Core may hold results that the engine sent before it died.
ENGINE_GRACE = 1.0


# @spec ING-EP-120
class EngineWatch:
    """Learns that the engine is dead, once, and tells who waits for it.

    ``dead()`` asks at any time; between two questions a timer of the clock
    asks every ``WATCH_PERIOD``. It starts no task. ``gone`` is done, and
    ``on_death`` has been called, as soon as either finds the engine dead.
    """

    def __init__(
        self,
        errored: Callable[[], bool],
        on_death: Callable[[], None],
        clock: Clock,
    ) -> None:
        """Bind the question, what the first yes calls, and the clock."""
        self._errored = errored
        self._on_death = on_death
        self._clock = clock
        self._timer: asyncio.Future[None] | None = None
        self._ended = False
        self.gone: asyncio.Future[None] = (
            asyncio.get_running_loop().create_future()
        )

    def dead(self) -> bool:
        """Whether the engine is dead."""
        if not self._ended and self._errored():
            self.stop()
            self.gone.set_result(None)
            self._on_death()
        return self.gone.done()

    def start(self) -> None:
        """Ask now and every ``WATCH_PERIOD`` until the engine is dead."""
        if self.dead() or self._ended:
            return
        self._timer = self._clock.timer(self._clock.monotonic() + WATCH_PERIOD)
        self._timer.add_done_callback(self._fired)

    def _fired(self, timer: asyncio.Future[None]) -> None:
        if not timer.cancelled() and timer is self._timer:
            self.start()

    def stop(self) -> None:
        """Ask no more: the answer stays what it is."""
        self._ended = True
        timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()


# @spec ING-EP-120
class EngineExit:
    """The bound that the engine's death puts on one call.

    The wait for the call watches ``pending`` while the engine lives and ends
    at ``deadline`` once it is dead.
    """

    def __init__(self, registry: Any, clock: Clock) -> None:
        """Take the plugin's watch from ``registry``; the call starts now."""
        self._watch: EngineWatch | None = getattr(
            registry, "engine_watch", None
        )
        self._clock = clock
        self._deadline: float | None = None

    @property
    def dead(self) -> bool:
        """Whether the engine is dead."""
        return self._watch is not None and self._watch.dead()

    @property
    def pending(self) -> set[asyncio.Future[Any]]:
        """What to wait on besides the call: the death, until it is known."""
        return set() if self._watch is None or self.dead else {self._watch.gone}

    @property
    def deadline(self) -> float | None:
        """When the call counts as left waiting; ``None`` while it does not.

        It is fixed the first time this is read after the death.
        """
        if self._deadline is None and self.dead:
            self._deadline = self._clock.monotonic() + ENGINE_GRACE
        return self._deadline

    def clip(self, deadline: float | None) -> float | None:
        """The earlier of ``deadline`` and this bound."""
        bounds = [d for d in (deadline, self.deadline) if d is not None]
        return min(bounds, default=None)

    @property
    def expired(self) -> bool:
        """Whether the dead engine left the call waiting."""
        deadline = self.deadline
        return deadline is not None and self._clock.monotonic() >= deadline
