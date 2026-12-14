"""Realtime utterance finals: segments, ``words_info``, ``force_eou``.

The route is the Riva Realtime WebSocket ``/plugins/riva/v1/realtime``,
which follows the NIM Realtime reference; the fake factory declares every
session option, as the model plugin's does.
"""

from __future__ import annotations

import asyncio
import base64
import json

import pytest
from support.app import drain_plugin
from support.fake_session import (
    UNIT_SAMPLES,
    FakeSessionFactory,
    Raise,
    Report,
    Return,
    Word,
    refused,
)
from support.realtime import (
    COMPLETED,
    DELTA,
    RealtimeClient,
    default_session,
    error_code,
    error_fields,
)

from vllm_riva_frontend.lease import EndpointingOptions

from .conftest import opens, riva_options, served_lease, serving, until

AUDIO = b"\x00\x00" * 320  # 320 samples
UNIT = b"\x00\x00" * UNIT_SAMPLES
DONE = {"type": "input_audio_buffer.done"}
COMMIT = {"type": "input_audio_buffer.commit"}
COMMITTED = "input_audio_buffer.committed"
ERROR = "error"


@pytest.fixture
async def finals(clock):
    factory = FakeSessionFactory(
        final_text="",
        clock=clock,
        supports_endpointing=True,
        supports_word_time_offsets=True,
        supports_punctuation_cleanup=True,
        supports_strip_punctuation=True,
    )
    async with serving(clock=clock, factory=factory) as result:
        yield result


def _append(data: bytes, **runtime_config: str) -> dict:
    event = {
        "type": "input_audio_buffer.append",
        "audio": base64.b64encode(data).decode(),
    }
    if runtime_config:
        event["runtime_config"] = runtime_config
    return event


async def _client(served, session=None) -> RealtimeClient:
    client = RealtimeClient(served.app, served.clock)
    await client.open_session(session)
    return client


async def _started(client: RealtimeClient) -> None:
    """Commit one append, so later appends are fed as they arrive."""
    await client.send(_append(AUDIO))
    await client.send(COMMIT)
    await client.until_type(COMMITTED)


def _words(**recognition) -> dict:
    session = default_session()
    session["recognition_config"].update(recognition)
    return session


# @spec ING-NIMWS-022, ING-EOU-007, ING-EOU-008, ING-EOU-009
async def test_the_first_update_opens_with_the_session_options(finals):
    session = _words(enable_word_time_offsets=True)
    session["endpointing_config"] = {
        "stop_history": 800,
        "stop_threshold": 0.98,
    }
    client = await _client(finals, session)
    updated = client.of_type("transcription_session.updated")[0]["session"]
    # The ignored stop_threshold is not echoed.
    assert updated["endpointing_config"] == {"stop_history": 800}
    assert updated["recognition_config"]["enable_word_time_offsets"] is True
    assert opens(finals) == [
        {
            "locale": "en-US",
            # Only stop_history reaches the session.
            "endpointing": EndpointingOptions(stop_history_ms=800),
            "word_time_offsets": True,
            "punctuation_cleanup": True,
            # enable_automatic_punctuation is false in the session.
            "strip_punctuation": True,
        }
    ]
    # A later change of the end-of-utterance options is refused.
    changed = _words(enable_word_time_offsets=True)
    changed["endpointing_config"] = {"stop_history": 1600}
    await client.update(changed)
    event = await client.next()
    assert error_code(event) == "config_change_rejected"
    assert error_fields(event) == ["endpointing_config"]


# @spec ING-NIMWS-022, ING-EOU-008
@pytest.mark.parametrize("value", [True, False, "800", None])
async def test_a_stop_history_that_is_not_a_number_is_a_field_rejection(
    finals, value
):
    client = RealtimeClient(finals.app, finals.clock)
    assert await client.connect()
    await client.next()
    session = default_session()
    session["endpointing_config"] = {"stop_history": value}
    await client.update(session)
    event = await client.next()
    assert error_code(event) == "invalid_config_field"
    assert error_fields(event) == ["stop_history"]
    assert opens(finals) == []
    await client.update(default_session())
    assert (await client.next())["type"] == "transcription_session.updated"


# @spec ING-NIMWS-022, ING-EOU-008
async def test_endpointing_fields_other_than_stop_history_are_ignored(finals):
    client = RealtimeClient(finals.app, finals.clock)
    assert await client.connect()
    await client.next()
    session = default_session()
    session["endpointing_config"] = {
        "stop_threshold": 0.5,
        "stop_history_eou": 1,
        "start_history": -3,
        # Ignored whatever their JSON type.
        "start_threshold": "high",
        "stop_threshold_eou": [1],
    }
    await client.update(session)
    assert (await client.next())["type"] == "transcription_session.updated"
    assert "endpointing" not in opens(finals)[0]


# @spec ING-NIMWS-022, ING-EOU-008
@pytest.mark.parametrize("literal", ["1e309", "1" + "0" * 400])
async def test_an_overflowing_stop_history_is_a_field_rejection(
    finals, literal
):
    client = RealtimeClient(finals.app, finals.clock)
    assert await client.connect()
    await client.next()
    session = default_session()
    session["endpointing_config"] = {"stop_history": 0}
    text = json.dumps(
        {"type": "transcription_session.update", "session": session}
    )
    await client.send_text(
        text.replace('"stop_history": 0', f'"stop_history": {literal}')
    )
    event = await client.next()
    assert error_code(event) == "invalid_config_field"
    assert error_fields(event) == ["stop_history"]
    assert opens(finals) == []
    await client.update(default_session())
    assert (await client.next())["type"] == "transcription_session.updated"


# @spec ING-NIMWS-022, ING-ERR-063, ING-EOU-008
async def test_an_endpointing_refusal_of_open_can_be_corrected(finals):
    error = refused("endpointing", "stop_history is above 64 frames")
    error.field = "stop_history"
    finals.factory.script("open", Raise(error))
    client = RealtimeClient(finals.app, finals.clock)
    assert await client.connect()
    await client.next()
    session = default_session()
    session["endpointing_config"] = {"stop_history": 5160}
    await client.update(session)
    event = await client.next()
    assert error_code(event) == "unsupported_capability"
    assert error_fields(event) == ["stop_history"]
    session["endpointing_config"] = {"stop_history": 160}
    await client.update(session)
    assert (await client.next())["type"] == "transcription_session.updated"


# @spec ING-NIMWS-023, ING-LIFE-002
async def test_each_segment_is_one_item_with_deltas_then_one_completed(finals):
    client = await _client(finals)
    lease = served_lease(finals)
    lease.script(
        "feed",
        Return(
            [
                Report(0, "we go", None, 0),
                Report(0, "we go.", "model", 5120),
                Report(1, " it", None, 5120),
            ]
        ),
    )
    lease.script("flush", Return(Report(1, " it is", "terminal", 6400)))
    await client.send(_append(AUDIO))
    await client.send(COMMIT)
    await client.send(DONE)
    events = await client.outcome()

    assert client.close_code == 1000
    kinds = [e["type"] for e in events if e["type"] in (DELTA, COMPLETED)]
    assert kinds == [DELTA, COMPLETED, DELTA, COMPLETED, COMPLETED]
    deltas = client.of_type(DELTA)
    completed = client.of_type(COMPLETED)
    assert [d["delta"] for d in deltas] == ["we go", " it"]
    # Each segment's own completed, then the cumulative transcript: the
    # session's leading space makes the finals concatenate.
    assert [c["transcript"] for c in completed] == [
        "we go.",
        " it is",
        "we go. it is",
    ]
    assert [c["is_last_result"] for c in completed] == [False, False, True]
    assert [c["usage"] for c in completed] == [
        {"type": "duration", "seconds": 5120 / 16000},
        {"type": "duration", "seconds": 6400 / 16000},
        {"type": "duration", "seconds": 6400 / 16000},
    ]
    assert deltas[0]["item_id"] == completed[0]["item_id"]
    assert deltas[1]["item_id"] == completed[1]["item_id"]
    assert completed[0]["item_id"] != completed[1]["item_id"]
    assert all("words_info" not in c for c in completed)


# @spec ING-NIMWS-023, ING-LIFE-002
async def test_the_last_result_is_cumulative_after_an_empty_segment(finals):
    client = await _client(finals)
    lease = served_lease(finals)
    lease.script("feed", Return([Report(0, "hi.", "model", 5120)]))
    lease.script("flush", Return(Report(1, "", "terminal", 5120)))
    await client.send(_append(AUDIO))
    await client.send(COMMIT)
    await client.send(DONE)
    await client.outcome()
    completed = client.of_type(COMPLETED)
    assert [(c["transcript"], c["is_last_result"]) for c in completed] == [
        ("hi.", False),
        ("hi.", True),
    ]


# @spec ING-NIMWS-023
async def test_completed_events_carry_words_info_when_asked(finals):
    client = await _client(finals, _words(enable_word_time_offsets=True))
    lease = served_lease(finals)
    words = (Word("we", 0, 80, 0.5), Word("go.", 160, 160, 0.875))
    lease.script(
        "feed", Return([Report(0, "we go.", "model", 5120, words=words)])
    )
    lease.script("flush", Return(Report(1, "", "terminal", 5120, words=())))
    await client.send(_append(AUDIO))
    await client.send(COMMIT)
    await client.send(DONE)
    await client.outcome()
    first, last = client.of_type(COMPLETED)
    assert first["words_info"] == {
        "words": [
            {
                "word": "we",
                "start_time": 0.0,
                "end_time": 80.0,
                "confidence": 0.5,
                "speaker_tag": 0,
            },
            {
                "word": "go.",
                "start_time": 160.0,
                "end_time": 160.0,
                "confidence": 0.875,
                "speaker_tag": 0,
            },
        ]
    }
    assert last["words_info"] == {"words": []}


# @spec ING-NIMWS-023
async def test_force_eou_on_append_forces_a_feed_after_its_audio(finals):
    client = await _client(finals)
    lease = served_lease(finals)
    lease.script_unit([("▁we", 0, 0.9)])
    await client.send(_append(UNIT[:-640]))
    await client.send(_append(b"", force_eou="true"))
    await client.send({"type": "input_audio_buffer.commit"})
    await client.until_type(COMPLETED)
    await client.send(DONE)
    await client.outcome()
    # Held before the commit: the force rides on the last slice of the
    # held audio, which ends where the forced message ended.
    assert lease.forces[-1] is True and not any(lease.forces[:-1])
    assert sum(piece.size for piece in lease.fed) == UNIT_SAMPLES - 320
    completed = client.of_type(COMPLETED)
    assert [(c["transcript"], c["is_last_result"]) for c in completed] == [
        ("we", False),
        ("we", True),
    ]
    assert completed[0]["usage"]["seconds"] == pytest.approx(
        (UNIT_SAMPLES - 320) / 16000
    )
    assert client.of_type("input_audio_buffer.committed")


# @spec ING-NIMWS-023
async def test_another_runtime_config_is_an_error_and_feeds_nothing(finals):
    client = await _client(finals)
    lease = served_lease(finals)
    await client.send(_append(AUDIO, force_eou="yes"))
    event = await client.next()
    assert event["type"] == ERROR
    assert error_code(event) == "invalid_config_field"
    assert error_fields(event) == ["runtime_config"]
    assert lease.fed == []
    await client.send(_append(AUDIO))
    await client.send(COMMIT)
    await client.send(DONE)
    await client.outcome()
    assert client.close_code == 1000
    assert len(lease.fed) == 1


# @spec ING-NIMWS-023, ING-EOU-009
async def test_a_force_eou_that_is_not_a_string_is_a_field_error(finals):
    client = await _client(finals)
    lease = served_lease(finals)
    event = _append(AUDIO)
    event["runtime_config"] = {"force_eou": True}
    await client.send(event)
    error = await client.next()
    assert error_code(error) == "invalid_config_field"
    assert error_fields(error) == ["runtime_config"]
    assert lease.fed == []
    await client.send(_append(AUDIO))
    await client.send(COMMIT)
    await client.send(DONE)
    await client.outcome()
    assert client.close_code == 1000
    assert lease.forces == [False]


# @spec ING-NIMWS-023
async def test_a_runtime_config_that_is_not_an_object_is_an_invalid_event(
    finals,
):
    client = await _client(finals)
    event = _append(AUDIO)
    event["runtime_config"] = ["force_eou"]
    await client.send(event)
    await client.outcome()
    assert error_code(client.terminal) == "invalid_event"
    assert client.close_code == 1008


# @spec ING-LIFE-002, ING-NIMWS-023, ING-FE-010
async def test_finals_the_tail_closes_precede_the_last_result(finals):
    session = default_session()
    session["input_audio_params"] = {"sample_rate_hz": 8_000, "num_channels": 1}
    client = await _client(finals, session)
    lease = served_lease(finals)
    lease.script(
        "feed",
        Return([Report(0, "we", None, 0)]),
        Return([Report(0, "we go", "model", 320), Report(1, "i", None, 320)]),
    )
    lease.script("flush", Return(Report(1, " it", "terminal", 340)))
    await client.send(_append(b"\x01\x00" * 160))
    await client.send(COMMIT)
    await client.send(DONE)
    await client.outcome()

    assert lease.fed[-1].size == 20  # the resampler's lookahead
    assert [e["delta"] for e in client.of_type(DELTA)] == ["we"]
    completed = client.of_type(COMPLETED)
    assert [(c["transcript"], c["is_last_result"]) for c in completed] == [
        ("we go", False),
        (" it", False),
        ("we go it", True),
    ]
    assert completed[0]["item_id"] != completed[1]["item_id"]


# @spec ING-NIMWS-023
async def test_an_empty_forced_report_keeps_the_item(finals):
    client = await _client(finals)
    lease = served_lease(finals)
    lease.script(
        "feed",
        Return([Report(0, "", "forced", 320)]),
        Return([Report(1, "it", None, 640)]),
    )
    lease.script("flush", Return(Report(1, "it", "terminal", 640)))
    await client.send(_append(AUDIO, force_eou="true"))
    await client.send(_append(AUDIO))
    await client.send(COMMIT)
    await client.send(DONE)
    await client.outcome()

    completed = client.of_type(COMPLETED)
    assert [(c["transcript"], c["is_last_result"]) for c in completed] == [
        ("it", False),
        ("it", True),
    ]
    # The empty forced segment sends nothing and opens no item.
    items = {e["item_id"] for e in (*client.of_type(DELTA), completed[0])}
    assert len(items) == 1


# @spec ING-NIMWS-023, ING-NIMWS-030
async def test_two_forced_appends_in_a_row_each_force(finals):
    client = await _client(finals)
    lease = served_lease(finals)
    await client.send(_append(AUDIO, force_eou="true"))
    await client.send(_append(AUDIO, force_eou="true"))
    await client.send(COMMIT)
    await client.send(DONE)
    await client.outcome()
    # Held: each force rides on the slice that ends its message.
    assert lease.forces == [True, True]
    assert [piece.size for piece in lease.fed] == [320, 320]


# @spec ING-NIMWS-023
async def test_after_the_commit_a_force_is_a_feed_of_its_own(finals):
    client = await _client(finals)
    lease = served_lease(finals)
    await _started(client)
    await client.send(_append(AUDIO, force_eou="true"))
    await client.send(_append(AUDIO, force_eou="true"))
    await client.send(DONE)
    await client.outcome()
    assert lease.forces == [False, False, True, False, True]
    assert [piece.size for piece in lease.fed] == [320, 320, 0, 320, 0]


# @spec ING-NIMWS-023
async def test_force_eou_false_is_no_force(finals):
    client = await _client(finals)
    lease = served_lease(finals)
    await _started(client)
    await client.send(_append(AUDIO, force_eou="false"))
    await client.send(DONE)
    await client.outcome()
    assert client.of_type(ERROR) == []
    assert lease.forces == [False, False]


# @spec ING-NIMWS-023
async def test_force_eou_without_endpointing_is_not_passed(clock):
    factory = FakeSessionFactory(final_text="", clock=clock)
    async with serving(clock=clock, factory=factory) as served:
        client = await _client(served)
        lease = served_lease(served)
        await client.send(_append(AUDIO, force_eou="true"))
        await client.send(COMMIT)
        await client.send(DONE)
        await client.outcome()
        assert lease.forces == [False]
        assert client.of_type("error") == []


# @spec ING-NIMWS-022
async def test_a_later_word_offsets_change_is_rejected(finals):
    client = await _client(finals)
    await client.update(_words(enable_word_time_offsets=True))
    event = await client.next()
    assert error_code(event) == "config_change_rejected"
    assert opens(finals) and len(opens(finals)) == 1


# @spec ING-NIMWS-017, ING-LIFE-002
async def test_shutdown_finalization_after_segment_finals(clock):
    factory = FakeSessionFactory(
        final_text="", clock=clock, supports_endpointing=True
    )
    options = riva_options(session_idle_timeout=59)
    async with serving(clock=clock, factory=factory, options=options) as served:
        client = await _client(served)
        lease = served_lease(served)
        lease.script("feed", Return([Report(0, "we go.", "model", 320)]))
        lease.script("flush", Return(Report(1, " it", "terminal", 640)))
        await client.send(_append(AUDIO))
        await client.send(COMMIT)
        await until(lambda: lease.accepted, what="feed")
        drain = asyncio.create_task(
            drain_plugin(served.plugin, served.state, 60.0)
        )
        await served.clock.advance(49.5)
        before = await client.assert_closes(1001)
        completed = [e for e in before if e["type"] == COMPLETED]
        assert [(c["transcript"], c["is_last_result"]) for c in completed] == [
            ("we go.", False),
            (" it", False),
            ("we go. it", True),
        ]
        assert before[-1] is completed[-1]
        await served.clock.advance(10)
        await asyncio.wait_for(drain, 5.0)


# @spec ING-NIMWS-023, ING-FE-023
async def test_force_eou_at_8_khz_feeds_the_resampler_lookahead(finals):
    session = default_session()
    session["input_audio_params"] = {"sample_rate_hz": 8_000, "num_channels": 1}
    client = await _client(finals, session)
    lease = served_lease(finals)
    await client.send(_append(b"\x01\x00" * 160, force_eou="true"))
    await client.send(_append(b"\x01\x00" * 160))
    await client.send(COMMIT)
    await client.send(DONE)
    await client.outcome()
    # Held before the commit: the force rides on the slice that ends the
    # forced message, whose resampler lookahead is flushed into it, so the
    # forced segment holds all 320 samples the message resamples to.
    assert lease.forces == [True, False, False]
    assert [piece.size for piece in lease.fed] == [320, 300, 20]
