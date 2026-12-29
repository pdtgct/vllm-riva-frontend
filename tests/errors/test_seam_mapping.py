"""Seam reason mapping: each ``SessionRefused`` and ``SessionFailed`` reason.

The seam errors are ``support.fake_session.SeamError`` instances, which carry
only the two attributes the frontend reads with ``getattr``.
"""

from __future__ import annotations

import pytest
from support.fake_session import Raise, SeamError, failed, refused

REFUSED = {
    "locale": "unknown_locale",
    "capacity": "busy",
    "active_limit": "busy",
    "engine_paused": "service_unavailable",
    "engine_shutting_down": "service_unavailable",
    "retirement_failed": "service_unavailable",
    "request_id_in_use": "internal",
}

FAILED = {
    "expired": "idle_timeout",
    "engine_dead": "service_unavailable",
    "rejected_input": "internal",
    "abnormal_end": "internal",
    "state": "internal",
    "input_capacity": "buffer_overflow",
    "output_capacity": "buffer_overflow",
}


def _project(exc: BaseException):
    from vllm_riva_frontend.errors import project_seam_error

    return project_seam_error(exc)


# @spec ING-ERR-008
@pytest.mark.parametrize("reason", sorted(REFUSED))
def test_each_refused_reason_maps_on_its_own(reason) -> None:
    assert _project(refused(reason)).code == REFUSED[reason]


# @spec ING-ERR-008
@pytest.mark.parametrize("reason", ["capacity", "active_limit"])
def test_engine_capacity_refusal_is_busy_with_provider_authority(
    reason,
) -> None:
    error = _project(refused(reason))
    assert error.code == "busy"
    assert error.authority == "provider"


# @spec ING-ERR-013
@pytest.mark.parametrize("reason", sorted(FAILED))
def test_each_failed_reason_maps_on_its_own(reason) -> None:
    assert _project(failed(reason)).code == FAILED[reason]


# @spec ING-ERR-013, ING-FE-015
@pytest.mark.parametrize("reason", ["input_capacity", "output_capacity"])
def test_capacity_failures_are_buffer_overflow_naming_the_layer(
    reason,
) -> None:
    error = _project(failed(reason))
    assert error.code == "buffer_overflow"
    named = " ".join([error.detail, *error.fields]).lower()
    layer = "input" if reason == "input_capacity" else "output"
    assert layer in named
    other = "output" if layer == "input" else "input"
    assert other not in named


# @spec ING-ERR-014
def test_cancelled_with_no_selected_cause_is_internal() -> None:
    assert _project(failed("cancelled")).code == "internal"


# @spec ING-ERR-010
def test_exception_without_session_error_is_internal() -> None:
    assert _project(RuntimeError("boom")).code == "internal"
    assert _project(ValueError("bad samples")).code == "internal"


# @spec ING-ERR-063, ING-ERR-008, ING-ERR-010
def test_a_cadence_refusal_takes_the_generic_internal_fallback() -> None:
    # No seam reason names a cadence: one that arrives is an unknown
    # refusal reason, with the generic detail.
    error = _project(refused("cadence"))
    assert error.code == "internal"
    assert error.detail == "the factory refused the stream: cadence"


# @spec ING-ERR-063, ING-CORE-014
def test_no_frontend_module_dispatches_on_a_cadence_reason() -> None:
    # The behavioral check above cannot tell the generic fallback from a
    # special case that copies its detail; no source string equals
    # ``cadence``, so no branch can compare a reason against it.
    import ast
    from pathlib import Path

    import vllm_riva_frontend_dev

    import vllm_riva_frontend

    # The development distribution's package obeys the same rule.
    roots = [
        Path(package.__file__).parent
        for package in (vllm_riva_frontend, vllm_riva_frontend_dev)
    ]
    offenders = [
        f"{path.relative_to(root.parent)}:{node.lineno}"
        for root in roots
        for path in sorted(root.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.strip().lower() == "cadence"
    ]
    assert offenders == []


# @spec ING-ERR-010
@pytest.mark.parametrize(
    "exc",
    [
        SeamError("failed", "unheard_of"),
        SeamError("refused", "unheard_of"),
    ],
)
def test_unknown_reason_is_internal(exc) -> None:
    assert _project(exc).code == "internal"


# @spec ING-ERR-010, ING-CORE-033
def test_seam_attributes_are_read_with_getattr() -> None:
    from vllm_riva_frontend.errors import seam_error

    assert seam_error(failed("expired")) == ("failed", "expired")
    assert seam_error(refused("capacity")) == ("refused", "capacity")
    assert seam_error(RuntimeError("x")) == (None, None)

    class OnlyReason(Exception):
        reason = "engine_dead"

    assert seam_error(OnlyReason()) == (None, "engine_dead")


# @spec ING-ERR-010
def test_engine_dead_is_the_escalating_reason() -> None:
    from vllm_riva_frontend.errors import ESCALATES

    assert frozenset({"engine_dead"}) == ESCALATES


# ------------------------------------------- refusals by reason, per surface

#: ``(code, gRPC status, Realtime close)`` for each non-capacity reason;
#: ``None`` for ``locale`` on the Realtime adapter, which does not close.
BY_REASON = {
    "engine_paused": ("service_unavailable", "UNAVAILABLE", 1013),
    "engine_shutting_down": ("service_unavailable", "UNAVAILABLE", 1013),
    "retirement_failed": ("service_unavailable", "UNAVAILABLE", 1013),
    "request_id_in_use": ("internal", "INTERNAL", 1011),
    "locale": ("unknown_locale", "INVALID_ARGUMENT", None),
}


async def _refused_open(surface, plugin, stream, helpers):
    """Configure a stream whose ``open`` raises the scripted refusal."""
    drv = stream(surface, plugin)
    if surface == "grpc":
        await drv.send_first(helpers.config_request())
    else:
        assert await drv.connect()
        assert (await drv.receive())["type"] == "conversation.created"
        await drv.ws.send_json(
            {"type": "transcription_session.update", "session": drv.session()}
        )
    return drv


@pytest.mark.parametrize("surface", ["grpc", "realtime"])
@pytest.mark.parametrize("reason", sorted(BY_REASON))
# @spec ING-ERR-063
async def test_non_capacity_refusals_by_reason(
    surface, reason, started, stream, fake_factory, helpers
) -> None:
    code, status, close = BY_REASON[reason]
    fake_factory.script("open", Raise(refused(reason)))
    drv = await _refused_open(surface, started, stream, helpers)
    if surface == "realtime" and close is None:
        event = await drv.receive()
        assert event is not None and event["type"] == "error", event
        assert helpers.event_code(event) == code
        assert drv.close is None
        return
    outcome = await drv.outcome()
    helpers.assert_row(outcome, code, status, "error", close)
    if surface == "realtime":
        types = [e["type"] for e in outcome.events]
        assert "transcription_session.updated" not in types
    # the owner ends without a lease
    assert fake_factory.leases == []
    await helpers.until(lambda: not started.registry.records)


# @spec ING-ERR-063
async def test_realtime_locale_refusal_accepts_a_corrected_update(
    started, stream, clock, fake_factory, helpers
) -> None:
    fake_factory.script("open", Raise(refused("locale")))
    drv = stream("realtime", started)
    assert await drv.connect()
    assert (await drv.receive())["type"] == "conversation.created"
    await clock.advance(10)
    refusal = await drv.update(drv.session())
    assert refusal is not None and refusal["type"] == "error", refusal
    assert helpers.event_code(refusal) == "unknown_locale"
    assert drv.close is None
    assert fake_factory.leases == []
    await clock.advance(10)  # still within the original 30 s bound
    updated = await drv.update(drv.session())
    assert updated is not None, drv.events
    assert updated["type"] == "transcription_session.updated", updated
    assert len(fake_factory.leases) == 1


# @spec ING-ERR-063
async def test_realtime_locale_refusal_keeps_the_original_bound(
    started, stream, clock, fake_factory, helpers
) -> None:
    fake_factory.script("open", Raise(refused("locale")))
    drv = stream("realtime", started)
    assert await drv.connect()
    assert (await drv.receive())["type"] == "conversation.created"
    await clock.advance(20)
    refusal = await drv.update(drv.session())
    assert refusal is not None and refusal["type"] == "error", refusal
    assert helpers.event_code(refusal) == "unknown_locale"
    # 31 s after the connection: the original preconfiguration bound, not
    # one restarted by the refusal (that one would end at 50 s)
    await clock.advance(11)
    outcome = await drv.outcome()
    helpers.assert_row(
        outcome, "configuration_timeout", "DEADLINE_EXCEEDED", "error", 1011
    )
    assert fake_factory.leases == []
