"""``StreamingRecognize`` utterance finals: segments, words, end-of-utterance.

The fake factory here declares every session option, as the model plugin's
does; its lease returns scripted ``Report`` values, or runs its session
model over scripted unit labels (``support.fake_session``).
"""

from __future__ import annotations

import asyncio

import grpc
import pytest
from riva.client.proto import riva_asr_pb2 as rasr
from support.app import drain_plugin
from support.fake_session import (
    UNIT_SAMPLES,
    Block,
    FakeSessionFactory,
    Raise,
    Report,
    Return,
    Word,
    refused,
)
from support.riva import audio_request, config_request, recognition_config

from vllm_riva_frontend.lease import EndpointingOptions

from .conftest import (
    opened,
    opens,
    riva_options,
    serving,
    start_stream,
    until,
)

AUDIO = b"\x00\x00" * 320  # 320 samples, below the pre-submit bound
UNIT = b"\x00\x00" * UNIT_SAMPLES


def _factory(clock, **flags) -> FakeSessionFactory:
    options = {
        "supports_endpointing": True,
        "supports_word_time_offsets": True,
        "supports_punctuation_cleanup": True,
        "supports_strip_punctuation": True,
        **flags,
    }
    return FakeSessionFactory(final_text="", clock=clock, **options)


@pytest.fixture
async def finals(clock):
    async with serving(clock=clock, factory=_factory(clock)) as result:
        yield result


@pytest.fixture
async def plain(clock):
    """A factory that declares no session option."""
    factory = FakeSessionFactory(final_text="hello world", clock=clock)
    async with serving(clock=clock, factory=factory) as result:
        yield result


def _endpointing(**fields) -> rasr.RecognitionConfig:
    return recognition_config(
        endpointing_config=rasr.EndpointingConfig(**fields)
    )


# --------------------------------------------------------------- open options


# @spec ING-EOU-007, ING-EOU-009
async def test_both_routes_open_with_punctuation_cleanup_when_supported(
    finals, plain
):
    # The proto default of enable_automatic_punctuation is false, so the
    # text is stripped when the factory declares the option.
    for served, expected in (
        (
            finals,
            [
                {
                    "locale": "en-US",
                    "punctuation_cleanup": True,
                    "strip_punctuation": True,
                }
            ],
        ),
        (plain, [{"locale": "en-US"}]),
    ):
        call = start_stream(served, [config_request()])
        await opened(served, call)
        call.half_close()
        await call.wait()
        call.assert_ok()
        assert opens(served) == expected


# @spec ING-GRPC-024, ING-EOU-009
async def test_automatic_punctuation_keeps_the_marks(finals):
    config = recognition_config(enable_automatic_punctuation=True)
    call = start_stream(finals, [config_request(config)])
    lease = await opened(finals, call)
    lease.script_unit([("▁We", 0, 0.9), ("▁go", 0, 0.9), (".", 0, 0.9)])
    call.push(audio_request(UNIT))
    call.half_close()
    await call.wait()
    call.assert_ok()
    assert "strip_punctuation" not in opens(finals)[0]
    assert call.finals[-1] == "We go."


# @spec ING-GRPC-024, ING-EOU-009
async def test_without_automatic_punctuation_the_text_is_stripped(finals):
    call = start_stream(finals, [config_request()])
    lease = await opened(finals, call)
    lease.script_unit([("▁We", 0, 0.9), ("▁go", 0, 0.9), (".", 0, 0.9)])
    call.push(audio_request(UNIT))
    call.half_close()
    await call.wait()
    call.assert_ok()
    assert call.finals[-1] == "we go"


# @spec ING-GRPC-022, ING-GRPC-023, ING-EOU-008
async def test_word_offsets_and_stop_history_reach_open(finals):
    config = recognition_config(
        enable_word_time_offsets=True,
        endpointing_config=rasr.EndpointingConfig(
            stop_history=800, stop_threshold=0.98, start_history=300
        ),
    )
    call = start_stream(finals, [config_request(config)])
    await opened(finals, call)
    call.half_close()
    await call.wait()
    call.assert_ok()
    assert opens(finals) == [
        {
            "locale": "en-US",
            # Only stop_history reaches the session.
            "endpointing": EndpointingOptions(stop_history_ms=800),
            "word_time_offsets": True,
            "punctuation_cleanup": True,
            # enable_automatic_punctuation is false by default.
            "strip_punctuation": True,
        }
    ]


# @spec ING-GRPC-023, ING-EOU-008
@pytest.mark.parametrize(
    "fields",
    [
        {"stop_threshold": 0.5},
        {"start_history": 200},
        {"start_threshold": 0.3},
        {"stop_history_eou": 240},
        {"stop_threshold_eou": 0.9},
        {"stop_history": 0, "stop_threshold_eou": -1.0},
    ],
)
async def test_endpointing_fields_other_than_stop_history_are_ignored(
    finals, fields
):
    call = start_stream(finals, [config_request(_endpointing(**fields))])
    await opened(finals, call)
    call.half_close()
    await call.wait()
    call.assert_ok()
    assert "endpointing" not in opens(finals)[0]


# @spec ING-GRPC-023, ING-EOU-008
async def test_a_negative_stop_history_is_an_invalid_field(finals):
    call = start_stream(
        finals, [config_request(_endpointing(stop_history=-80))]
    )
    await call.wait()
    assert call.code == "invalid_config_field", call.details
    assert "stop_history" in call.details
    assert opens(finals) == []


# @spec ING-GRPC-023, ING-GRPC-022
async def test_a_factory_without_the_options_refuses_them(plain):
    call = start_stream(plain, [config_request(_endpointing(stop_history=800))])
    await call.wait()
    assert call.status == grpc.StatusCode.UNIMPLEMENTED
    assert call.code == "unsupported_capability"
    assert "endpointing_config" in call.details
    call = start_stream(plain, [config_request(enable_word_time_offsets=True)])
    await call.wait()
    assert call.status == grpc.StatusCode.INVALID_ARGUMENT
    assert "enable_word_time_offsets" in call.details
    assert opens(plain) == []


# @spec ING-GRPC-023, ING-EOU-008
async def test_the_sessions_endpointing_refusal_names_the_field(finals):
    error = refused("endpointing", "stop_history is above 64 frames")
    error.field = "stop_history"
    finals.factory.script("open", Raise(error))
    call = start_stream(
        finals, [config_request(_endpointing(stop_history=5160))]
    )
    await call.wait()
    assert call.status == grpc.StatusCode.UNIMPLEMENTED
    assert call.code == "unsupported_capability"
    assert "stop_history" in call.details


# ------------------------------------------------------------------ finals


# @spec ING-LIFE-002, ING-GRPC-002, ING-GRPC-026
async def test_each_closed_segment_is_one_final_and_the_stream_goes_on(finals):
    call = start_stream(finals, [config_request()])
    lease = await opened(finals, call)
    lease.script(
        "feed",
        Return([Report(0, "we go", None, 0)]),
        Return(
            [
                Report(0, "we go to work", None, 5120),
                Report(0, "we go to work.", "model", 10240),
                Report(1, "it is", None, 10240),
            ]
        ),
        Return([Report(1, "it is time", None, 15360)]),
    )
    lease.script("flush", Return(Report(1, "it is time.", "terminal", 16000)))
    for _ in range(3):
        call.push(audio_request(AUDIO))
    call.half_close()
    await call.wait()

    call.assert_ok()
    # One response per audio message, then one finalization response; a
    # message's interim is its last report's, when that report is open.
    assert [
        [(x.alternatives[0].transcript, x.is_final) for x in r.results]
        for r in call.responses
    ] == [
        [("we go", False)],
        [("we go to work.", True), ("it is", False)],
        [("it is time", False)],
        [("it is time.", True)],
    ]
    first, last = (x for r in call.responses for x in r.results if x.is_final)
    assert first.audio_processed == pytest.approx(10240 / 16000)
    assert last.audio_processed == pytest.approx(16000 / 16000)
    assert lease.names()[-3:] == ["flush", "finish", "release"]


# @spec ING-LIFE-002, ING-GRPC-002, ING-GRPC-026
async def test_an_empty_terminal_after_a_final_is_an_empty_final(finals):
    call = start_stream(finals, [config_request(interim_results=False)])
    lease = await opened(finals, call)
    lease.script("feed", Return([Report(0, "hello.", "model", 5120)]))
    lease.script("flush", Return(Report(1, "", "terminal", 6400)))
    call.push(audio_request(AUDIO))
    call.half_close()
    await call.wait()
    call.assert_ok()
    assert call.interims == []
    # Every stream ends with one terminal final, empty if it has no text.
    assert call.finals == ["hello.", ""]
    assert [
        r.results[0].alternatives[0].confidence for r in call.final_responses
    ] == [1.0, 0.0]


# @spec ING-LIFE-002, ING-LIFE-003
async def test_a_stream_with_no_final_still_ends_with_one(finals):
    call = start_stream(finals, [config_request()])
    lease = await opened(finals, call)
    lease.script("flush", Return(Report(0, "", "terminal", 0)))
    call.half_close()
    await call.wait()
    call.assert_ok()
    assert call.finals == [""]


# @spec ING-LIFE-002, ING-GRPC-002
async def test_an_empty_forced_report_sends_nothing(finals):
    call = start_stream(finals, [config_request()])
    lease = await opened(finals, call)
    lease.script("feed", Return([Report(0, " ", "forced", 320)]))
    call.push(audio_request(AUDIO))
    call.half_close()
    await call.wait()
    call.assert_ok()
    assert call.finals == [""]
    assert call.interims == []


# @spec ING-GRPC-022, ING-GRPC-026
async def test_finals_carry_words_and_interims_carry_none(finals):
    config = recognition_config(enable_word_time_offsets=True)
    call = start_stream(finals, [config_request(config)])
    lease = await opened(finals, call)
    words = (Word("we", 0, 80, 0.5), Word("go.", 160, 160, 0.875))
    lease.script(
        "feed",
        Return(
            [
                Report(0, "we", None, 0),
                Report(0, "we go.", "model", 5120, words=words),
                Report(1, "it", None, 5120),
            ]
        ),
    )
    lease.script("flush", Return(Report(1, "", "terminal", 5120, words=())))
    call.push(audio_request(AUDIO))
    call.half_close()
    await call.wait()

    call.assert_ok()
    final, interim_result = call.final_responses[0].results
    assert not interim_result.is_final
    interim = interim_result.alternatives[0]
    assert (interim.transcript, len(interim.words)) == ("it", 0)
    alternative = final.alternatives[0]
    assert [
        (w.word, w.start_time, w.end_time, w.confidence)
        for w in alternative.words
    ] == [("we", 0, 80, 0.5), ("go.", 160, 160, 0.875)]
    assert all(w.speaker_tag == 0 for w in alternative.words)
    assert alternative.confidence == 1.0
    last = call.final_responses[-1].results[0].alternatives[0]
    assert (last.transcript, last.confidence, len(last.words)) == ("", 0.0, 0)
    assert len(call.final_responses) == 2


# --------------------------------------------------------------- forced EOU


# @spec ING-GRPC-016
async def test_force_eou_follows_every_slice_of_its_message(finals):
    call = start_stream(finals, [config_request()])
    lease = await opened(finals, call)
    request = audio_request(UNIT + AUDIO)  # above the pre-submit bound
    request.runtime_config["force_eou"] = "true"
    call.push(request)
    call.push(audio_request(AUDIO))
    slices = (UNIT_SAMPLES + 320 + 1599) // 1600
    await until(lambda: len(lease.forces) >= slices + 2)
    call.half_close()
    await call.wait()

    call.assert_ok()
    # Every slice is fed without the force; the force goes in a feed of its
    # own, which at 16 kHz carries no samples.
    assert lease.forces[: slices + 2] == [False] * slices + [True, False]
    assert lease.fed[slices].size == 0
    assert sum(piece.size for piece in lease.fed[:slices]) == UNIT_SAMPLES + 320


# @spec ING-GRPC-016, ING-FE-023
async def test_force_eou_at_8_khz_feeds_the_resampler_lookahead(finals):
    config = recognition_config(sample_rate_hertz=8_000)
    call = start_stream(finals, [config_request(config)])
    lease = await opened(finals, call)
    request = audio_request(b"\x01\x00" * 160)  # 20 ms at 8 kHz
    request.runtime_config["force_eou"] = "true"
    call.push(request)
    call.push(audio_request(b"\x01\x00" * 160))
    await until(lambda: len(lease.forces) >= 3)
    call.half_close()
    await call.wait()

    call.assert_ok()
    assert lease.forces[:3] == [False, True, False]
    # The filter's 20-sample delay is withheld from the first piece and
    # flushed into the forced feed, so the forced segment holds all 320
    # samples the first message resamples to.
    assert [piece.size for piece in lease.fed[:2]] == [300, 20]
    # The next message starts a new resampler segment.
    assert lease.fed[2].size == 300


# @spec ING-GRPC-016
async def test_force_eou_on_an_empty_message_still_reaches_the_session(finals):
    call = start_stream(finals, [config_request()])
    lease = await opened(finals, call)
    lease.script_unit([("▁we", 0, 0.9)])
    call.push(audio_request(UNIT[:-640]))
    forced = audio_request(b"")
    forced.runtime_config["force_eou"] = "true"
    call.push(forced)
    call.half_close()
    await call.wait()

    call.assert_ok()
    assert lease.forces[-1] is True
    assert lease.fed[-1].size == 0
    assert call.finals == ["we", ""]
    # The padded final covers the real audio only.
    assert call.final_responses[0].results[0].audio_processed == pytest.approx(
        (UNIT_SAMPLES - 320) / 16000
    )


# @spec ING-GRPC-016
async def test_a_factory_without_endpointing_gets_no_force(plain):
    call = start_stream(plain, [config_request()])
    lease = await opened(plain, call)
    request = audio_request(AUDIO)
    request.runtime_config["force_eou"] = "true"
    call.push(request)
    call.half_close()
    await call.wait()
    call.assert_ok()
    assert lease.forces == [False]
    # The message and half-close each get one response.
    assert len(call.responses) == 2


# @spec ING-GRPC-016
async def test_force_eou_false_feeds_without_a_force(finals):
    call = start_stream(finals, [config_request()])
    lease = await opened(finals, call)
    request = audio_request(AUDIO)
    request.runtime_config["force_eou"] = "false"
    call.push(request)
    call.half_close()
    await call.wait()
    call.assert_ok()
    assert lease.forces == [False]


# @spec ING-GRPC-016
@pytest.mark.parametrize(
    "rider", [{"force_eou": "no"}, {"force_eou": "true", "other": "1"}]
)
async def test_any_other_runtime_config_is_refused(finals, rider):
    call = start_stream(finals, [config_request()])
    lease = await opened(finals, call)
    request = audio_request(AUDIO)
    request.runtime_config.update(rider)
    call.push(request)
    await call.wait()
    assert call.code == "invalid_config_field"
    assert "runtime_config" in call.details
    assert lease.fed == []
    assert lease.names()[-2:] == ["abort", "release"]


# ------------------------------------------------------- finalization tail


# @spec ING-LIFE-002, ING-LIFE-017, ING-FE-010
async def test_finals_the_tail_closes_precede_the_terminal_final(finals):
    config = recognition_config(sample_rate_hertz=8_000)
    call = start_stream(finals, [config_request(config)])
    lease = await opened(finals, call)
    lease.script(
        "feed",
        Return([Report(0, "we", None, 0)]),
        # The drained resampler tail closes the segment and opens the next.
        Return([Report(0, "we go", "model", 320), Report(1, "i", None, 320)]),
    )
    lease.script("flush", Return(Report(1, "it", "terminal", 340)))
    call.push(audio_request(b"\x01\x00" * 160))
    call.half_close()
    await call.wait()

    call.assert_ok()
    assert lease.fed[-1].size == 20  # the resampler's lookahead
    # The tail's interim is not sent; its final precedes the terminal one.
    assert call.interims == ["we"]
    assert call.finals == ["we go", "it"]
    # Both finals travel in the one finalization response.
    assert len(call.final_responses) == 1
    seconds = [x.audio_processed for x in call.final_responses[0].results]
    assert seconds == pytest.approx([0.02, 340 / 16000])


# @spec ING-GRPC-028, ING-LIFE-002
async def test_shutdown_finalization_after_segment_finals(clock):
    options = riva_options(session_idle_timeout=59)
    async with serving(
        clock=clock, options=options, factory=_factory(clock)
    ) as served:
        call = start_stream(served, [config_request()])
        lease = await opened(served, call)
        lease.script("feed", Return([Report(0, "we go.", "model", 320)]))
        lease.script("flush", Return(Report(1, "it", "terminal", 640)))
        call.push(audio_request(AUDIO))
        await until(lambda: lease.accepted, what="feed")
        drain = asyncio.create_task(
            drain_plugin(served.plugin, served.state, 60.0)
        )
        await served.clock.advance(49.5)
        await call.wait()
        assert call.status == grpc.StatusCode.OK, call.details
        assert call.finals == ["we go.", "it"]
        assert call.responses[-1] is call.final_responses[-1]
        assert _framing(call) == [[("we go.", True)], [("it", True)]]
        await served.clock.advance(10)
        await asyncio.wait_for(drain, 5.0)


# @spec ING-FE-011, ING-FE-023, ING-GRPC-019
async def test_decoding_waits_for_each_slice_to_be_fed(finals, monkeypatch):
    from vllm_riva_frontend import frontend

    decoded: list[int] = []
    expanded: list[int] = []
    decode = frontend.StreamingAudioFrontend.decode
    expand = frontend.StreamingAudioFrontend._expand

    def counting_expand(self, chunk):
        expanded.append(len(chunk))
        return expand(self, chunk)

    monkeypatch.setattr(
        frontend.StreamingAudioFrontend, "_expand", counting_expand
    )

    def counting(self, data, *, max_samples):
        for piece in decode(self, data, max_samples=max_samples):
            decoded.append(piece.size)
            yield piece

    monkeypatch.setattr(frontend.StreamingAudioFrontend, "decode", counting)
    call = start_stream(finals, [config_request()])
    lease = await opened(finals, call)
    block = Block()
    lease.script("feed", block)
    request = audio_request(UNIT + AUDIO)  # several slices
    request.runtime_config["force_eou"] = "true"
    call.push(request)
    await until(lambda: block.entered.is_set(), what="feed")

    # While the first slice's feed is suspended, no later slice is decoded,
    # not even eagerly inside the decoder, and the message has no response.
    assert decoded == [1600]
    assert len(expanded) == 1
    assert call.responses == []
    block.release()
    call.half_close()
    await call.wait()
    call.assert_ok()
    assert sum(decoded) == UNIT_SAMPLES + 320
    # One response for the message after all its feeds, one for half-close.
    assert len(call.responses) == 2


# @spec ING-GRPC-002, ING-LIFE-002
async def test_n_messages_with_interims_off_get_n_plus_one_responses(finals):
    """NVIDIA's public streaming client pairs response i with message i."""
    call = start_stream(finals, [config_request(interim_results=False)])
    lease = await opened(finals, call)
    lease.script(
        "feed",
        Return([Report(0, "we", None, 320)]),
        Return([Report(0, "we go.", "model", 640), Report(1, "it", None, 640)]),
        Return([]),
    )
    lease.script("flush", Return(Report(1, "it is", "terminal", 1280)))
    for _ in range(3):
        call.push(audio_request(AUDIO))
    call.half_close()
    await call.wait()
    call.assert_ok()
    assert [
        [(x.alternatives[0].transcript, x.is_final) for x in r.results]
        for r in call.responses
    ] == [[], [("we go.", True)], [], [("it is", True)]]


# @spec ING-GRPC-002, ING-GRPC-016
async def test_a_forced_feed_without_reports_keeps_the_audio_results(finals):
    call = start_stream(finals, [config_request()])
    lease = await opened(finals, call)
    lease.script(
        "feed",
        Return([Report(0, "we go.", "model", 320), Report(1, "it", None, 320)]),
        Return([]),
    )
    lease.script("flush", Return(Report(1, "", "terminal", 320)))
    request = audio_request(AUDIO)
    request.runtime_config["force_eou"] = "true"
    call.push(request)
    call.half_close()
    await call.wait()
    call.assert_ok()
    # The forced feed returned nothing, so the audio feed's last report
    # stays the message's last report.
    assert [
        [(x.alternatives[0].transcript, x.is_final) for x in r.results]
        for r in call.responses
    ] == [[("we go.", True), ("it", False)], [("", True)]]


def _framing(call):
    return [
        [(x.alternatives[0].transcript, x.is_final) for x in r.results]
        for r in call.responses
    ]


# @spec ING-GRPC-028, ING-LIFE-002, ING-LIFE-017
async def test_shutdown_finalization_sends_tail_and_terminal_finals_together(
    clock,
):
    options = riva_options(session_idle_timeout=59)
    async with serving(
        clock=clock, options=options, factory=_factory(clock)
    ) as served:
        config = recognition_config(sample_rate_hertz=8_000)
        call = start_stream(served, [config_request(config)])
        lease = await opened(served, call)
        lease.script(
            "feed",
            Return([Report(0, "we", None, 0)]),
            # The drained resampler tail closes the segment at drain.
            Return(
                [Report(0, "we go", "model", 320), Report(1, "i", None, 320)]
            ),
        )
        lease.script("flush", Return(Report(1, "it", "terminal", 340)))
        call.push(audio_request(b"\x01\x00" * 160))
        await until(lambda: lease.accepted, what="feed")
        drain = asyncio.create_task(
            drain_plugin(served.plugin, served.state, 60.0)
        )
        await served.clock.advance(49.5)
        await call.wait()
        assert call.status == grpc.StatusCode.OK, call.details
        assert _framing(call) == [
            [("we", False)],
            [("we go", True), ("it", True)],
        ]
        await served.clock.advance(10)
        await asyncio.wait_for(drain, 5.0)


# @spec ING-GRPC-002
async def test_empty_audio_gets_a_response_with_no_results(finals):
    call = start_stream(finals, [config_request()])
    lease = await opened(finals, call)
    lease.script("flush", Return(Report(0, "", "terminal", 0)))
    call.push(audio_request(b""))
    call.half_close()
    await call.wait()
    call.assert_ok()
    assert _framing(call) == [[], [("", True)]]


# @spec ING-GRPC-002, ING-CORE-019
async def test_a_blank_last_report_sends_no_interim(finals):
    call = start_stream(finals, [config_request()])
    lease = await opened(finals, call)
    lease.script(
        "feed", Return([Report(0, "we", None, 0), Report(0, " ", None, 320)])
    )
    lease.script("flush", Return(Report(0, "", "terminal", 320)))
    call.push(audio_request(AUDIO))
    call.half_close()
    await call.wait()
    call.assert_ok()
    assert _framing(call) == [[], [("", True)]]


# @spec ING-GRPC-002, ING-GRPC-016
async def test_a_forced_close_leaves_no_stale_interim(finals):
    call = start_stream(finals, [config_request()])
    lease = await opened(finals, call)
    lease.script(
        "feed",
        Return([Report(0, "we", None, 0)]),
        Return([Report(0, "we go.", "forced", 320)]),
    )
    lease.script("flush", Return(Report(1, "", "terminal", 320)))
    request = audio_request(AUDIO)
    request.runtime_config["force_eou"] = "true"
    call.push(request)
    call.half_close()
    await call.wait()
    call.assert_ok()
    assert _framing(call) == [[("we go.", True)], [("", True)]]
