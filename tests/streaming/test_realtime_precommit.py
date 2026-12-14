"""Realtime audio before the first ``commit``, and the transcript bound.

Transcription starts at the first answered ``input_audio_buffer.commit``:
until then the owner holds the decoded audio and the force offsets, and a
session that ends before it sends no transcription event. The cumulative
transcript the terminal ``completed`` carries is bounded.
"""

from __future__ import annotations

import asyncio
import base64

import numpy as np
import pytest
from support.app import drain_plugin
from support.audio import float_from_pcm16, pcm16_bytes, pcm16_ramp
from support.fake_session import FakeSessionFactory, Report, Return
from support.realtime import (
    COMPLETED,
    DELTA,
    RealtimeClient,
    default_session,
    error_code,
    error_fields,
)

from .conftest import (
    PRE_SUBMIT,
    lease_names,
    opens,
    riva_options,
    served_lease,
    serving,
    until,
)

AUDIO = b"\x00\x00" * 320  # 320 samples
DONE = {"type": "input_audio_buffer.done"}
COMMIT = {"type": "input_audio_buffer.commit"}
CLEAR = {"type": "input_audio_buffer.clear"}
COMMITTED = "input_audio_buffer.committed"
CLEARED = "input_audio_buffer.cleared"
FAILED = "conversation.item.input_audio_transcription.failed"


def _append(data: bytes, **runtime_config: str) -> dict:
    event = {
        "type": "input_audio_buffer.append",
        "audio": base64.b64encode(data).decode(),
    }
    if runtime_config:
        event["runtime_config"] = runtime_config
    return event


def _factory(clock, **kwargs) -> FakeSessionFactory:
    return FakeSessionFactory(
        clock=clock,
        supports_endpointing=True,
        supports_strip_punctuation=True,
        **kwargs,
    )


async def _client(served, session=None) -> RealtimeClient:
    client = RealtimeClient(served.app, served.clock)
    await client.open_session(session)
    return client


def _transcription_events(client: RealtimeClient) -> list[str]:
    return [t for t in client.types() if t in (DELTA, COMPLETED)]


# --------------------------------------------------------------- the hold


# @spec ING-NIMWS-030, ING-NIMWS-005
async def test_audio_is_held_until_the_first_commit_then_fed_in_order(clock):
    count = 2 * PRE_SUBMIT + 7
    samples = pcm16_ramp(count, start=-2000, step=1)
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served)
        lease = served_lease(served)
        data = pcm16_bytes(samples)
        await client.send(_append(data[:1000]))
        await client.send(_append(data[1000:]))
        await client.settle()
        assert "feed" not in lease_names(served)
        await client.send(COMMIT)
        await client.until_type(COMMITTED)
        await until(lambda: sum(lease.accepted) >= count, what="held audio")
        assert all(n <= PRE_SUBMIT for n in lease.accepted), lease.accepted
        np.testing.assert_array_equal(
            lease.fed_samples, float_from_pcm16(samples)
        )
        # After the first commit an append is fed as it arrives.
        await client.send(_append(AUDIO))
        await until(lambda: sum(lease.accepted) >= count + 320, what="feed")
        await client.send(DONE)
        await client.assert_closes(1000)


# @spec ING-NIMWS-005, ING-NIMWS-030
async def test_a_commit_before_any_audio_is_not_answered(clock):
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served)
        await client.send(COMMIT)
        await client.settle()
        assert client.of_type(COMMITTED) == []
        assert "feed" not in lease_names(served)
        # The next append is still held: the unanswered commit started
        # nothing.
        await client.send(_append(AUDIO))
        await client.settle()
        assert "feed" not in lease_names(served)
        await client.send(COMMIT)
        await client.until_type(COMMITTED)
        assert len(client.of_type(COMMITTED)) == 1
        await client.send(DONE)
        await client.assert_closes(1000)
        assert lease_names(served)[0] == "feed"


# @spec ING-NIMWS-030
async def test_held_audio_past_the_bound_is_buffer_overflow(clock):
    options = riva_options(realtime_precommit_max_samples=640)
    async with serving(
        clock=clock, factory=_factory(clock), options=options
    ) as served:
        client = await _client(served)
        await client.send(_append(AUDIO))
        await client.send(_append(AUDIO))  # exactly at the bound
        await client.settle()
        assert client.of_type("error") == []
        await client.send(_append(b"\x00\x00"))  # one sample past it
        await client.outcome()
        assert error_code(client.terminal) == "buffer_overflow"
        assert client.close_code == 1011
        names = lease_names(served)
        assert "feed" not in names
        assert names[-2:] == ["abort", "release"]


# @spec ING-NIMWS-030, ING-ERR-018
async def test_held_audio_counts_as_first_audio_for_the_idle_bounds(clock):
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served)
        await client.send(_append(AUDIO))
        await client.settle()
        # Past the first-audio bound (10 s): the held audio counted.
        await served.clock.advance(11)
        await client.settle()
        assert client.of_type("error") == []
        assert not client.done
        # Past the idle bound (45 s) since that audio: idle_timeout.
        await served.clock.advance(35)
        await client.outcome()
        assert error_code(client.terminal) == "idle_timeout"
        assert client.close_code == 1011


# @spec ING-NIMWS-024, ING-NIMWS-030
async def test_clear_before_the_commit_discards_held_audio_and_forces(clock):
    samples = pcm16_ramp(320, start=500, step=2)
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served)
        lease = served_lease(served)
        await client.send(_append(AUDIO, force_eou="true"))
        await client.send(CLEAR)
        await client.until_type(CLEARED)
        await client.send(_append(pcm16_bytes(samples)))
        await client.send(COMMIT)
        await client.send(DONE)
        await client.assert_closes(1000)
        assert lease.forces == [False]
        np.testing.assert_array_equal(
            lease.fed_samples, float_from_pcm16(samples)
        )


# @spec ING-NIMWS-030, ING-NIMWS-023
async def test_a_force_on_an_empty_held_append_marks_the_audio_before_it(
    clock,
):
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served)
        lease = served_lease(served)
        await client.send(_append(AUDIO))
        await client.send(_append(b"", force_eou="true"))
        await client.send(_append(b"", force_eou="true"))  # coalesces
        await client.send(_append(AUDIO))
        await client.send(COMMIT)
        await client.send(DONE)
        await client.assert_closes(1000)
        assert lease.forces == [True, False]
        assert [piece.size for piece in lease.fed] == [320, 320]


# @spec ING-NIMWS-030, ING-NIMWS-005
async def test_audio_the_resampler_still_delays_is_held_audio(clock):
    session = default_session(
        input_audio_params={"sample_rate_hz": 8_000, "num_channels": 1}
    )
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served, session)
        lease = served_lease(served)
        # Ten samples at 8 kHz: the resampler emits none of them yet.
        await client.send(_append(b"\x01\x00" * 10))
        await client.send(COMMIT)
        await client.until_type(COMMITTED)
        await client.send(DONE)
        await client.assert_closes(1000)
        names = lease_names(served)
        assert names[-3:] == ["flush", "finish", "release"]
        # The resampler's delayed output is fed as the final tail.
        assert sum(piece.size for piece in lease.fed) > 0


# @spec ING-NIMWS-030
async def test_the_bound_is_checked_before_the_append_is_decoded(
    clock, monkeypatch
):
    from vllm_riva_frontend.frontend import StreamingAudioFrontend

    decoded: list[int] = []
    original = StreamingAudioFrontend.decode

    def counting(self, data, *, max_samples):
        decoded.append(len(data))
        return original(self, data, max_samples=max_samples)

    monkeypatch.setattr(StreamingAudioFrontend, "decode", counting)
    options = riva_options(realtime_precommit_max_samples=640)
    async with serving(
        clock=clock, factory=_factory(clock), options=options
    ) as served:
        client = await _client(served)
        await client.send(_append(b"\x00\x00" * 2000))
        await client.outcome()
        assert error_code(client.terminal) == "buffer_overflow"
        assert client.close_code == 1011
        assert decoded == []


# ----------------------------------------------------- ending before commit


# @spec ING-NIMWS-031, ING-LIFE-002
async def test_done_before_any_commit_closes_1000_with_no_event(clock):
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served)
        await client.send(_append(AUDIO, force_eou="true"))
        await client.send(DONE)
        await client.assert_closes(1000)
        assert _transcription_events(client) == []
        assert client.of_type("error") == []
        assert lease_names(served) == ["abort", "release"]


# @spec ING-NIMWS-031, ING-ERR-057
async def test_traffic_after_an_uncommitted_done_is_session_terminal(clock):
    from support.fake_session import Block

    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served)
        lease = served_lease(served)
        abort = Block()
        lease.script("abort", abort)
        await client.send(_append(AUDIO))
        await client.send(DONE)
        await asyncio.wait_for(abort.entered.wait(), 2)
        await client.send(COMMIT)
        await client.settle()
        abort.release()
        await client.outcome()
        assert error_code(client.terminal) == "session_terminal"
        assert client.close_code == 1008
        assert _transcription_events(client) == []
        assert "flush" not in lease_names(served)
        assert lease_names(served).count("release") == 1


# @spec ING-NIMWS-031
async def test_done_with_nothing_held_closes_1000_with_no_event(clock):
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served)
        await client.send(DONE)
        await client.assert_closes(1000)
        assert _transcription_events(client) == []
        assert lease_names(served) == ["abort", "release"]


# @spec ING-NIMWS-031, ING-NIMWS-017
async def test_shutdown_before_any_commit_closes_1001_with_no_event(clock):
    options = riva_options(session_idle_timeout=59)
    async with serving(
        clock=clock, factory=_factory(clock), options=options
    ) as served:
        client = await _client(served)
        await client.send(_append(AUDIO))
        await client.settle()
        drain = asyncio.create_task(
            drain_plugin(served.plugin, served.state, 60.0)
        )
        await served.clock.advance(49.5)
        await client.assert_closes(1001)
        assert _transcription_events(client) == []
        assert client.of_type("error") == []
        assert lease_names(served) == ["abort", "release"]
        await served.clock.advance(10)
        await asyncio.wait_for(drain, 5.0)


# ------------------------------------------------------ the transcript bound


# @spec ING-NIMWS-032
async def test_a_transcript_past_its_bound_is_buffer_overflow(clock):
    options = riva_options(realtime_transcript_max_bytes=8)
    factory = _factory(clock, final_text="")
    async with serving(clock=clock, factory=factory, options=options) as served:
        client = await _client(served)
        lease = served_lease(served)
        lease.script(
            "feed",
            Return(
                [
                    Report(0, "we go.", "model", 320),  # 6 bytes: within
                    Report(1, " now.", "model", 640),  # 11 in all: past
                ]
            ),
        )
        await client.send(_append(AUDIO))
        await client.send(COMMIT)
        await client.outcome()
        completed = client.of_type(COMPLETED)
        assert [c["transcript"] for c in completed] == ["we go."]
        assert error_code(client.terminal) == "buffer_overflow"
        assert client.close_code == 1011


# @spec ING-NIMWS-032
async def test_the_transcript_bound_counts_utf8_bytes(clock):
    options = riva_options(realtime_transcript_max_bytes=4)
    factory = _factory(clock, final_text="")
    async with serving(clock=clock, factory=factory, options=options) as served:
        client = await _client(served)
        lease = served_lease(served)
        # Two characters, four UTF-8 bytes: at the bound.
        lease.script("feed", Return([Report(0, "éé", "model", 320)]))
        await client.send(_append(AUDIO))
        await client.send(COMMIT)
        await client.send(DONE)
        await client.assert_closes(1000)
        completed = client.of_type(COMPLETED)
        assert [(c["transcript"], c["is_last_result"]) for c in completed] == [
            ("éé", False),
            ("éé", True),
        ]


# ------------------------------------------------------------ punctuation


# @spec ING-EOU-009, ING-NIMWS-022
async def test_automatic_punctuation_is_honoured_and_echoed(clock):
    async with serving(clock=clock, factory=_factory(clock)) as served:
        session = default_session()
        session["recognition_config"]["enable_automatic_punctuation"] = True
        client = await _client(served, session)
        updated = client.of_type("transcription_session.updated")[0]
        recognition = updated["session"]["recognition_config"]
        assert recognition["enable_automatic_punctuation"] is True
        assert "strip_punctuation" not in opens(served)[0]
        assert "leading_space" not in opens(served)[0]


# @spec ING-EOU-009
async def test_without_automatic_punctuation_the_text_is_stripped(clock):
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served)
        assert opens(served)[0]["strip_punctuation"] is True
        assert "leading_space" not in opens(served)[0]
        lease = served_lease(served)
        lease.script_unit([("▁We", 0, 0.9), ("▁go", 0, 0.9), (".", 0, 0.9)])
        await client.send(_append(b"\x00\x00" * 1600))
        await client.send(COMMIT)
        await client.send(DONE)
        await client.assert_closes(1000)
        completed = client.of_type(COMPLETED)
        assert completed[-1]["transcript"] == "we go"


# @spec ING-NIMWS-031, ING-NIMWS-009
async def test_done_inside_an_unresolved_header_before_commit_is_quiet(clock):
    from support.audio import wav_pcm16

    session = default_session(
        input_audio_format="none",
        input_audio_params={"sample_rate_hz": 16_000, "num_channels": 1},
    )
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served, session)
        await client.send(_append(wav_pcm16(pcm16_ramp(64))[:20]))
        await client.send(DONE)
        await client.assert_closes(1000)
        assert _transcription_events(client) == []
        assert client.of_type("error") == []
        assert lease_names(served) == ["abort", "release"]


# @spec ING-NIMWS-032, ING-ERR-057
async def test_a_terminal_segment_past_the_transcript_bound_is_overflow(clock):
    # The receive observer's read, cancelled when the stream ended normally,
    # selects no cause: the overflow after release is the one on the wire.
    options = riva_options(realtime_transcript_max_bytes=8)
    factory = _factory(clock, final_text="")
    async with serving(clock=clock, factory=factory, options=options) as served:
        client = await _client(served)
        lease = served_lease(served)
        lease.script("feed", Return([Report(0, "we go.", "model", 320)]))
        lease.script("flush", Return(Report(1, " now.", "terminal", 640)))
        await client.send(_append(AUDIO))
        await client.send(COMMIT)
        await client.send(DONE)
        await client.outcome()
        assert [c["transcript"] for c in client.of_type(COMPLETED)] == [
            "we go."
        ]
        assert error_code(client.terminal) == "buffer_overflow"
        assert client.close_code == 1011
        # The bound fires after release: no lease call follows it.
        assert lease_names(served)[-3:] == ["flush", "finish", "release"]


# @spec ING-NIMWS-022, ING-EOU-009
async def test_a_changed_automatic_punctuation_is_config_change_rejected(
    clock,
):
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served)
        changed = default_session()
        changed["recognition_config"]["enable_automatic_punctuation"] = True
        await client.update(changed)
        event = await client.next()
        assert error_code(event) == "config_change_rejected"
        assert "enable_automatic_punctuation" in event["error"]["message"]
        assert len(opens(served)) == 1


# ------------------------------------------- cleanup of an uncommitted done


async def _uncommitted_done(
    served, call: str, behaviour, **more
) -> RealtimeClient:
    client = await _client(served)
    lease = served_lease(served)
    lease.script(call, behaviour)
    for name, then in more.items():
        lease.script(name, then)
    await client.send(_append(AUDIO))
    await client.send(DONE)
    return client


# @spec ING-NIMWS-031, ING-ERR-005, ING-LIFE-020
async def test_a_failed_abort_at_an_uncommitted_done_is_the_streams_cause(
    clock,
):
    from support.fake_session import Raise, failed

    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _uncommitted_done(
            served, "abort", Raise(failed("engine_dead"))
        )
        await client.outcome()
        assert error_code(client.terminal) == "service_unavailable"
        assert client.terminal["type"] == FAILED
        assert client.close_code == 1011
        assert lease_names(served) == ["abort", "release"]


# @spec ING-NIMWS-031, ING-ERR-005, ING-LIFE-020
async def test_a_release_failure_at_an_uncommitted_done_is_internal(clock):
    from support.fake_session import Raise, failed

    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _uncommitted_done(
            served, "release", Raise(failed("other"))
        )
        await client.outcome()
        assert error_code(client.terminal) == "internal"
        assert client.terminal["type"] == FAILED
        assert client.close_code == 1011


# @spec ING-NIMWS-031, ING-ERR-005, ING-LIFE-020
async def test_an_abort_past_the_cleanup_bound_at_an_uncommitted_done(clock):
    from support.fake_session import Block

    # The cleanup bound passes first; the finalization bound would select
    # finalization_timeout instead.
    options = riva_options(
        session_cleanup_timeout=5, session_finalization_timeout=60
    )
    factory = _factory(clock)
    async with serving(clock=clock, factory=factory, options=options) as served:
        block = Block()
        client = await _uncommitted_done(served, "abort", block)
        await until(block.entered.is_set, what="abort")
        bound = served.plugin.config.session_cleanup_timeout
        await served.clock.advance(bound + 1)
        await client.outcome()
        assert error_code(client.terminal) == "internal"
        assert client.terminal["type"] == FAILED
        assert client.close_code == 1011
        assert lease_names(served) == ["abort", "release"]


# ------------------------------------------------ held forces, more cases


# @spec ING-NIMWS-030, ING-FE-023
async def test_a_held_force_at_8_khz_includes_the_flushed_lookahead(clock):
    session = default_session(
        input_audio_params={"sample_rate_hz": 8_000, "num_channels": 1}
    )
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served, session)
        lease = served_lease(served)
        await client.send(_append(AUDIO, force_eou="true"))
        await client.send(COMMIT)
        await client.send(DONE)
        await client.assert_closes(1000)
        # 320 samples at 8 kHz are 640 at 16 kHz, all before the force.
        assert lease.forces[0] is True
        assert lease.fed[0].size == 640
        assert sum(piece.size for piece in lease.fed) == 640


# @spec ING-NIMWS-030
async def test_a_held_force_past_the_pre_submit_bound_rides_its_own_slice(
    clock,
):
    count = 2 * PRE_SUBMIT + 7
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served)
        lease = served_lease(served)
        data = pcm16_bytes(pcm16_ramp(count))
        await client.send(_append(data, force_eou="true"))
        await client.send(COMMIT)
        await client.send(DONE)
        await client.assert_closes(1000)
        assert [piece.size for piece in lease.fed] == [
            PRE_SUBMIT,
            PRE_SUBMIT,
            7,
        ]
        assert lease.forces == [False, False, True]


# @spec ING-NIMWS-005, ING-NIMWS-030
async def test_the_committed_answer_does_not_wait_for_the_held_feed(clock):
    from support.fake_session import Block

    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served)
        block = Block()
        served_lease(served).script("feed", block)
        await client.send(_append(AUDIO))
        await client.send(COMMIT)
        await client.until_type(COMMITTED)
        assert not block.released.is_set()
        block.release()
        await client.send(DONE)
        await client.assert_closes(1000)


# @spec ING-NIMWS-032
async def test_the_cumulative_completed_has_an_item_id_of_its_own(clock):
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _client(served)
        lease = served_lease(served)
        lease.script("feed", Return([Report(0, "we go.", "model", 320)]))
        lease.script("flush", Return(Report(1, " now.", "terminal", 640)))
        await client.send(_append(AUDIO))
        await client.send(COMMIT)
        await client.send(DONE)
        await client.assert_closes(1000)
        ids = [c["item_id"] for c in client.of_type(COMPLETED)]
        assert len(ids) == 3
        assert len(set(ids)) == 3


# @spec ING-NIMWS-031, ING-ERR-005, ING-LIFE-020
async def test_an_abort_cancelled_by_another_hand_is_not_a_normal_end(clock):
    from support.fake_session import Raise

    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = await _uncommitted_done(
            served, "abort", Raise(asyncio.CancelledError())
        )
        await client.outcome()
        assert error_code(client.terminal) == "internal"
        assert client.terminal["type"] == FAILED
        assert client.close_code == 1011
        assert lease_names(served) == ["abort", "release"]


# @spec ING-NIMWS-031, ING-ERR-024, ING-LIFE-056
async def test_the_first_cleanup_failure_of_an_uncommitted_done_stands(clock):
    from support.fake_session import Raise, failed

    cases = [
        ("engine_dead", "other", "service_unavailable"),
        ("other", "engine_dead", "internal"),
    ]
    for abort_reason, release_reason, expected in cases:
        async with serving(clock=clock, factory=_factory(clock)) as served:
            client = await _uncommitted_done(
                served,
                "abort",
                Raise(failed(abort_reason)),
                release=Raise(failed(release_reason)),
            )
            await client.outcome()
            assert error_code(client.terminal) == expected, abort_reason
            assert client.close_code == 1011
            assert lease_names(served) == ["abort", "release"]


# @spec ING-NIMWS-031, ING-LIFE-020
async def test_an_abort_failing_after_the_trigger_is_the_shutdown_row(
    clock,
):
    from support.fake_session import Raise, failed

    options = riva_options(session_idle_timeout=59)
    factory = _factory(clock)
    async with serving(clock=clock, factory=factory, options=options) as served:
        client = await _client(served)
        served_lease(served).script("abort", Raise(failed("engine_dead")))
        await client.send(_append(AUDIO))
        await client.settle()
        drain = asyncio.create_task(
            drain_plugin(served.plugin, served.state, 60.0)
        )
        await served.clock.advance(49.5)
        await client.outcome()
        assert client.terminal["type"] == "error"
        assert error_code(client.terminal) == "service_unavailable"
        assert client.close_code == 1012
        assert lease_names(served) == ["abort", "release"]
        await served.clock.advance(10)
        await asyncio.wait_for(drain, 5.0)


# @spec ING-NIMWS-031, ING-LIFE-020
async def test_an_expiry_stands_over_a_later_release_failure(clock):
    from support.fake_session import failed

    options = riva_options(
        session_cleanup_timeout=5, session_finalization_timeout=60
    )
    factory = _factory(clock)
    async with serving(clock=clock, factory=factory, options=options) as served:
        client = await _client(served)
        lease = served_lease(served)
        parked = asyncio.Event()

        async def abort_that_swallows_its_cancellation() -> None:
            # A non-conforming abort: cut short by the cleanup bound, it
            # returns instead of propagating the cancellation.
            parked.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return

        async def release_of_a_dead_engine() -> None:
            raise failed("engine_dead")

        lease.abort = abort_that_swallows_its_cancellation
        lease.release = release_of_a_dead_engine
        await client.send(_append(AUDIO))
        await client.send(DONE)
        await until(parked.is_set, what="abort")
        await served.clock.advance(6)
        await client.outcome()
        assert error_code(client.terminal) == "internal"
        assert client.close_code == 1011


# @spec ING-NIMWS-022, ING-EOU-008
async def test_a_malformed_stop_history_on_a_later_update_is_a_field_error(
    clock,
):
    for value in (None, False, True, [], "800", -80, 80.5, 2**31):
        factory = _factory(clock)
        async with serving(clock=clock, factory=factory) as served:
            client = await _client(served)
            later = default_session()
            later["endpointing_config"] = {"stop_history": value}
            await client.update(later)
            event = await client.next()
            assert error_code(event) == "invalid_config_field", value
            assert error_fields(event) == ["stop_history"], value
            # One rejection, then the one acknowledgement (ING-LIFE-009).
            ack = await client.next()
            assert ack["type"] == "transcription_session.updated", value
            assert len(opens(served)) == 1


# @spec ING-NIMWS-022, ING-EOU-008
async def test_an_unknown_key_named_stop_history_does_not_mask_a_change(
    clock,
):
    # An unknown key that happens to be called ``stop_history`` is its own
    # ``invalid_config_field``; a real endpointing change still answers
    # ``config_change_rejected``.
    strays = (
        {"stop_history": 1},
        {
            "recognition_config": {
                **default_session()["recognition_config"],
                "stop_history": 1,
            }
        },
    )
    for stray in strays:
        factory = _factory(clock)
        async with serving(clock=clock, factory=factory) as served:
            client = await _client(served)
            later = default_session()
            later.update(stray)
            later["endpointing_config"] = {"stop_history": 1600}
            await client.update(later)
            unknown = await client.next()
            assert error_code(unknown) == "invalid_config_field", stray
            assert error_fields(unknown) == ["stop_history"], stray
            change = await client.next()
            assert error_code(change) == "config_change_rejected", stray
            assert error_fields(change) == ["endpointing_config"], stray
            ack = await client.next()
            assert ack["type"] == "transcription_session.updated", stray
            assert len(opens(served)) == 1


# @spec ING-NIMWS-022, ING-EOU-008
async def test_a_malformed_stop_history_is_not_also_a_change(clock):
    factory = _factory(clock)
    async with serving(clock=clock, factory=factory) as served:
        client = await _client(served)
        later = default_session()
        later["endpointing_config"] = {
            "stop_history": "800",
            "stop_threshold": 0.9,
        }
        await client.update(later)
        event = await client.next()
        assert error_code(event) == "invalid_config_field"
        assert error_fields(event) == ["stop_history"]
        ack = await client.next()
        assert ack["type"] == "transcription_session.updated"


# @spec ING-LIFE-020, ING-NIMWS-031
async def test_a_release_that_swallows_the_cleanup_bound_sends_no_final(clock):
    options = riva_options(
        session_cleanup_timeout=5, session_finalization_timeout=60
    )
    factory = _factory(clock)
    async with serving(clock=clock, factory=factory, options=options) as served:
        client = await _client(served)
        lease = served_lease(served)
        lease.script("feed", Return([Report(0, "we go.", "model", 320)]))
        lease.script("flush", Return(Report(1, "", "terminal", 320)))
        parked = asyncio.Event()

        async def release_that_swallows_its_cancellation() -> None:
            # A non-conforming release: cut short by the cleanup bound, it
            # returns instead of propagating the cancellation.
            parked.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return

        lease.release = release_that_swallows_its_cancellation
        await client.send(_append(AUDIO))
        await client.send(COMMIT)
        await client.send(DONE)
        await until(parked.is_set, what="release")
        await served.clock.advance(6)
        await client.outcome()
        assert error_code(client.terminal) == "internal"
        assert client.close_code == 1011
        assert not [
            c for c in client.of_type(COMPLETED) if c.get("is_last_result")
        ]


# @spec ING-NIMWS-022, ING-EOU-008
async def test_ignored_fields_are_neither_echoed_nor_compared(clock):
    import json

    deep: object = 0
    for _ in range(900):
        deep = [deep]
    session = default_session()
    session["endpointing_config"] = {
        "stop_threshold": float("inf"),
        "start_history": deep,
        "start_threshold": {"x": float("nan")},
        "stop_threshold_eou": 0.5,
    }
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = RealtimeClient(served.app, served.clock)
        await client.open_session(session)
        updated = client.of_type("transcription_session.updated")[-1]
        json.dumps(updated, allow_nan=False)
        assert updated["session"]["endpointing_config"] == {}
        # A later update that changes only ignored fields changes nothing.
        later = default_session()
        later["endpointing_config"] = {
            "stop_threshold": 0.9,
            "start_history": deep,
        }
        await client.update(later)
        assert (await client.next())["type"] == "transcription_session.updated"
        assert len(opens(served)) == 1
        await client.send(_append(AUDIO))
        await client.send(COMMIT)
        await client.send(DONE)
        await client.assert_closes(1000)


# @spec ING-NIMWS-022, ING-EOU-008
async def test_ignored_fields_alone_leave_a_set_stop_history_unchanged(clock):
    # A field absent from a later update is unchanged, ``stop_history``
    # inside ``endpointing_config`` included; an explicit zero is a change.
    session = default_session()
    session["endpointing_config"] = {"stop_history": 800}
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = RealtimeClient(served.app, served.clock)
        await client.open_session(session)
        for section in ({"stop_threshold": 0.9}, {}):
            later = default_session()
            later["endpointing_config"] = section
            await client.update(later)
            ack = await client.next()
            assert ack["type"] == "transcription_session.updated", ack
            assert ack["session"]["endpointing_config"] == {"stop_history": 800}
        later = default_session()
        later["endpointing_config"] = {"stop_history": 0}
        await client.update(later)
        change = await client.next()
        assert error_code(change) == "config_change_rejected"
        assert error_fields(change) == ["endpointing_config"]
        assert (await client.next())["type"] == "transcription_session.updated"
        assert len(opens(served)) == 1


# @spec ING-NIMWS-022, ING-EOU-008
@pytest.mark.parametrize("stop", [800, 800.0])
async def test_a_set_stop_history_is_echoed_alone(clock, stop):
    session = default_session()
    session["endpointing_config"] = {
        "stop_history": stop,
        "stop_threshold": 0.5,
    }
    async with serving(clock=clock, factory=_factory(clock)) as served:
        client = RealtimeClient(served.app, served.clock)
        await client.open_session(session)
        updated = client.of_type("transcription_session.updated")[-1]
        echoed = updated["session"]["endpointing_config"]
        assert echoed == {"stop_history": 800}
        # A whole number of milliseconds is echoed as an integer.
        assert type(echoed["stop_history"]) is int
