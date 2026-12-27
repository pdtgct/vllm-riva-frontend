"""Complete files on the session factory's ``transcribe_file``.

A factory that declares ``supports_transcribe_file`` takes both file
entries off core's service: ``Recognize`` answers one result per final, the
route builds core's response shapes from the transcript, and the gate, the
owner and its accounting stay as on core's path.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any

import grpc
import numpy as np
import pytest
from support.audio import pcm16_bytes, pcm16_sine, wav_bytes
from support.fake_session import (
    Block,
    FakeSessionFactory,
    Raise,
    Report,
    Return,
    Word,
    failed,
    refused,
)
from support.grpc_harness import FakeServicerContext
from support.http import until
from support.riva import recognize, recognize_request


@dataclass(frozen=True)
class Transcript:
    """The shape ``transcribe_file`` returns."""

    finals: tuple[Any, ...]
    text: str
    words: tuple[Any, ...] | None
    processed_samples: int


def transcript(
    *finals: tuple[str, int, tuple[Any, ...] | None],
    processed: int = 16_000,
) -> Transcript:
    """A transcript of ``(text, processed_samples, words)`` finals."""
    reports = tuple(
        Report(
            generation=index,
            text=text,
            reason="terminal" if index == len(finals) - 1 else "model",
            processed_samples=samples,
            words=words,
        )
        for index, (text, samples, words) in enumerate(finals)
    )
    words = [w for _, _, ws in finals for w in (ws or ())]
    return Transcript(
        finals=reports,
        text=" ".join(text for text, _, _ in finals),
        words=tuple(words)
        if any(ws is not None for _, _, ws in finals)
        else None,
        processed_samples=processed,
    )


class FileFactory(FakeSessionFactory):
    """A fake factory that also transcribes complete files."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.supports_transcribe_file = True
        self.file_calls: list[tuple[np.ndarray, dict[str, Any]]] = []
        self.file_script: list[Any] = []
        self.file_cancelled = 0

    async def transcribe_file(self, samples: np.ndarray, **options: Any) -> Any:
        self.file_calls.append((samples, options))
        step = self.file_script.pop(0) if self.file_script else Return()
        try:
            if isinstance(step, Block):
                step.entered.set()
                await step.released.wait()
                step = step.then
        except asyncio.CancelledError:
            self.file_cancelled += 1
            raise
        if isinstance(step, Raise):
            raise step.exc
        value = step.value
        if value is Return().value:
            return transcript(
                ("hello world", len(samples), None), processed=len(samples)
            )
        return value


def _sine_wav(seconds: float = 1.0) -> bytes:
    return wav_bytes(pcm16_bytes(pcm16_sine(seconds)))


async def _call(env, request, context=None):
    return await asyncio.wait_for(
        recognize(
            env.plugin.servicer, request, context or FakeServicerContext()
        ),
        5,
    )


@pytest.fixture
async def session_env(files_env, clock):
    async def make(**factory: Any) -> Any:
        fake = FileFactory(clock=clock, **factory)
        env = await files_env(factory=fake)
        env.file_factory = fake
        return env

    return make


# ------------------------------------------------------------ the path


# @spec ING-FILE-092
async def test_a_factory_with_transcribe_file_is_the_file_path(
    session_env, caplog
):
    caplog.set_level(logging.INFO)
    env = await session_env()
    assert env.plugin.file_path == "session"
    assert any("transcribe_file" in r.getMessage() for r in caplog.records)


# @spec ING-FILE-092
async def test_a_factory_without_it_keeps_core_s_service(files_env):
    env = await files_env()
    assert env.plugin.file_path == "core"


# @spec ING-FILE-092
async def test_without_core_s_service_files_stay_disabled(
    files_env, clock, caplog
):
    caplog.set_level(logging.WARNING)
    env = await files_env(factory=FileFactory(clock=clock), tasks=("realtime",))
    assert env.plugin.files_enabled is False
    assert env.plugin.file_path is None
    assert any(
        "complete files are disabled" in r.getMessage() for r in caplog.records
    )


# @spec ING-FILE-081
async def test_no_startup_relation_to_model_len_on_the_session_path(
    files_env, clock, caplog
):
    # A max_model_len far too small for a 600 s file still starts the
    # session path, with no warning about it: the frontend computes no
    # token budget, and ``--max-model-len`` is the model plugin's to size.
    caplog.set_level(logging.WARNING)
    env = await files_env(
        factory=FileFactory(clock=clock), engine={"max_model_len": 128}
    )
    assert env.plugin.file_path == "session"
    assert env.plugin.files_enabled is True
    messages = [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING
        and r.name.startswith("vllm_riva_frontend")
    ]
    assert not any("max_model_len" in m for m in messages), messages


# @spec ING-FILE-081, ING-FILE-097
async def test_a_length_worded_call_error_is_no_length_refusal(session_env):
    """The frontend derives no length refusal from the call's error.

    A raised exception without ``session_error`` is projected as the seam
    projects it, ``internal``, never as ``request_too_large``.
    """
    env = await session_env()
    env.file_factory.file_script.append(
        Raise(ValueError("file exceeds max_model_len: 80000 > 76800"))
    )
    outcome = await _call(env, recognize_request(pcm16_bytes(pcm16_sine(0.2))))
    assert outcome.response is None
    assert outcome.status is grpc.StatusCode.INTERNAL, outcome.details
    assert not outcome.details.startswith("request_too_large:")
    assert env.plugin.file_gate.in_flight == 0


# ------------------------------------------------------------ Recognize


# @spec ING-FILE-096, ING-FILE-097
async def test_recognize_answers_one_result_per_final(session_env):
    env = await session_env(supports_punctuation_cleanup=True)
    words = (Word("hello", 0, 80, 0.9), Word("there", 160, 240, 0.7))
    env.file_factory.file_script.append(
        Return(
            transcript(
                ("hello there", 8_000, words),
                ("bye", 16_000, (Word("bye", 400, 480, 0.5),)),
            )
        )
    )
    audio = pcm16_bytes(pcm16_sine(1.0))
    outcome = await _call(env, recognize_request(audio, language_code="en-US"))

    assert outcome.status is grpc.StatusCode.OK, outcome.details
    samples, options = env.file_factory.file_calls[0]
    assert samples.dtype == np.float32 and samples.size == 16_000
    assert options == {"locale": "en-US", "punctuation_cleanup": True}
    assert env.service.calls == []  # core's service is not called
    results = outcome.response.results
    assert [r.alternatives[0].transcript for r in results] == [
        "hello there",
        "bye",
    ]
    assert [r.audio_processed for r in results] == [0.5, 1.0]
    assert [r.alternatives[0].confidence for r in results] == [0.0, 0.0]
    assert [w.word for w in results[0].alternatives[0].words] == [
        "hello",
        "there",
    ]
    assert results[1].alternatives[0].words[0].start_time == 400


# @spec ING-FILE-096
async def test_recognize_without_a_final_answers_one_empty_result(session_env):
    env = await session_env()
    env.file_factory.file_script.append(Return(transcript(processed=16_000)))
    outcome = await _call(env, recognize_request(pcm16_bytes(pcm16_sine(1.0))))
    assert outcome.status is grpc.StatusCode.OK, outcome.details
    (result,) = outcome.response.results
    assert result.alternatives[0].transcript == ""
    assert result.audio_processed == 1.0


# @spec ING-FILE-096, ING-GRPC-023
async def test_recognize_word_offsets_follow_the_factory(session_env):
    env = await session_env(supports_word_time_offsets=True)
    audio = pcm16_bytes(pcm16_sine(0.5))
    outcome = await _call(
        env, recognize_request(audio, enable_word_time_offsets=True)
    )
    assert outcome.status is grpc.StatusCode.OK, outcome.details
    assert env.file_factory.file_calls[0][1]["word_time_offsets"] is True

    plain = await session_env()
    refused_outcome = await _call(
        plain, recognize_request(audio, enable_word_time_offsets=True)
    )
    assert refused_outcome.status is grpc.StatusCode.INVALID_ARGUMENT
    assert "enable_word_time_offsets" in refused_outcome.details
    assert plain.file_factory.file_calls == []


# @spec ING-FILE-097
@pytest.mark.parametrize(
    ("error", "status"),
    [
        (refused("capacity"), grpc.StatusCode.RESOURCE_EXHAUSTED),
        (refused("locale"), grpc.StatusCode.INVALID_ARGUMENT),
        (failed("engine_dead"), grpc.StatusCode.UNAVAILABLE),
        (failed("abnormal_end"), grpc.StatusCode.INTERNAL),
    ],
)
async def test_recognize_projects_the_session_s_errors(
    session_env, error, status
):
    env = await session_env()
    env.file_factory.file_script.append(Raise(error))
    outcome = await _call(env, recognize_request(pcm16_bytes(pcm16_sine(0.2))))
    assert outcome.status is status, outcome.details
    assert env.plugin.file_gate.in_flight == 0


# @spec ING-FILE-097, ING-FILE-086
async def test_a_cancelled_recognize_cancels_the_call_and_releases(
    session_env,
):
    env = await session_env()
    block = Block()
    env.file_factory.file_script.append(block)
    context = FakeServicerContext()
    task = asyncio.ensure_future(
        recognize(
            env.plugin.servicer,
            recognize_request(pcm16_bytes(pcm16_sine(0.2))),
            context,
        )
    )
    await until(lambda: block.entered.is_set(), what="transcribe_file")
    assert env.plugin.file_gate.in_flight == 1
    context.cancel()
    await asyncio.wait_for(task, 5)
    await until(lambda: env.file_factory.file_cancelled == 1, what="cancel")
    await until(lambda: env.plugin.file_gate.in_flight == 0, what="permit")


# ------------------------------------------------------------ the route


async def _post(env, fields=(), file=None):
    exchange = env.request(list(fields), file=file or _sine_wav())
    return await exchange.finish()


# @spec ING-FILE-093, ING-FILE-094, ING-FILE-095
async def test_route_json_answers_core_s_shape(session_env):
    env = await session_env()
    exchange = await _post(env)
    assert exchange.status == 200, exchange.body
    assert exchange.json() == {
        "text": "hello world",
        "usage": {"type": "duration", "seconds": 1},
    }
    samples, options = env.file_factory.file_calls[0]
    assert samples.dtype == np.float32
    assert abs(samples.size - 16_000) <= 1
    assert options == {"locale": "auto"}
    assert env.service.calls == []


# @spec ING-FILE-095
async def test_route_verbose_json_has_a_segment_per_final_and_words(
    session_env,
):
    env = await session_env(supports_word_time_offsets=True)
    env.file_factory.file_script.append(
        Return(
            transcript(
                ("hello", 8_000, (Word("hello", 0, 160, 0.9),)),
                ("bye", 16_000, (Word("bye", 560, 640, 0.8),)),
            )
        )
    )
    exchange = await _post(
        env,
        [
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word"),
            ("vllm_xargs", json.dumps({"locale": "en-US"})),
        ],
    )
    assert exchange.status == 200, exchange.body
    body = exchange.json()
    assert body["language"] == "en"
    assert body["duration"] == 1.0
    assert [
        (s["id"], s["start"], s["end"], s["text"]) for s in body["segments"]
    ] == [
        (0, 0.0, 0.5, "hello"),
        (1, 0.5, 1.0, "bye"),
    ]
    import zlib

    second = body["segments"][1]
    assert second["seek"] == 0  # whole seconds, as core counts it
    assert second["compression_ratio"] == 3 / len(zlib.compress(b"bye"))
    assert (second["avg_logprob"], second["temperature"]) == (0.0, 0.0)
    assert (second["tokens"], second["no_speech_prob"]) == ([], None)
    assert body["words"] == [
        {"word": "hello", "start": 0.0, "end": 0.16},
        {"word": "bye", "start": 0.56, "end": 0.64},
    ]
    assert env.file_factory.file_calls[0][1]["word_time_offsets"] is True


# @spec ING-FILE-095
async def test_route_stream_answers_one_event_then_done(session_env):
    env = await session_env()
    exchange = await _post(
        env, [("stream", "true"), ("stream_include_usage", "true")]
    )
    assert exchange.status == 200, exchange.body
    assert exchange.response_headers["content-type"].startswith(
        "text/event-stream"
    )
    events = [
        line[len("data: ") :]
        for line in exchange.body.decode().split("\n\n")
        if line
    ]
    assert events[-1] == "[DONE]"
    first = json.loads(events[0])
    assert first["object"] == "transcription.chunk"
    assert first["choices"][0]["delta"]["content"] == "hello world"
    assert "usage" in json.loads(events[1])


# @spec ING-FILE-093
@pytest.mark.parametrize(
    ("fields", "named"),
    [
        ([("prompt", "a hint")], "prompt"),
        ([("response_format", "srt")], "response_format"),
        (
            [
                ("response_format", "verbose_json"),
                ("timestamp_granularities[]", "word"),
            ],
            "timestamp_granularities",
        ),
        (
            [
                ("language", "de"),
                ("vllm_xargs", json.dumps({"locale": "en-US"})),
            ],
            "language",
        ),
        ([("model", "another-model")], "model"),
    ],
)
async def test_route_refuses_what_the_session_path_cannot_do(
    session_env, fields, named
):
    env = await session_env()
    exchange = await _post(env, fields)
    assert exchange.status == 400, exchange.body
    assert named in json.dumps(exchange.json())
    assert env.file_factory.file_calls == []
    assert env.plugin.file_gate.in_flight == 0


# @spec ING-FILE-094
async def test_route_refuses_undecodable_audio(session_env):
    env = await session_env()
    exchange = await _post(env, file=b"not audio at all" * 8)
    assert exchange.status == 400, exchange.body
    assert env.file_factory.file_calls == []


# @spec ING-FILE-097
async def test_route_projects_a_refusal_as_busy(session_env):
    env = await session_env()
    env.file_factory.file_script.append(Raise(refused("active_limit")))
    exchange = await _post(env)
    assert exchange.status == 503, exchange.body
    assert env.plugin.file_gate.in_flight == 0


# @spec ING-FILE-097, ING-FILE-086
async def test_a_client_that_leaves_cancels_the_call(session_env):
    env = await session_env()
    block = Block()
    env.file_factory.file_script.append(block)
    exchange = env.request([], file=_sine_wav()).start()
    await until(lambda: block.entered.is_set(), what="transcribe_file")
    assert env.plugin.file_gate.in_flight == 1
    exchange.disconnect()
    await until(lambda: env.file_factory.file_cancelled == 1, what="cancel")
    await until(lambda: env.plugin.file_gate.in_flight == 0, what="permit")
    await exchange.finish()
    assert exchange.status is None  # no answer to a client that left


# ------------------------------------------------- review round 1 cases


# @spec ING-FILE-093
@pytest.mark.parametrize(
    ("fields", "named"),
    [
        ([("to_language", "de")], "to_language"),
        ([("hotwords", "riva")], "hotwords"),
        (
            [("response_format", "verbose_json"), ("stream", "true")],
            "stream",
        ),
        ([("timestamp_granularities[]", "segment")], "timestamp_granularities"),
    ],
)
async def test_route_refuses_more_fields(session_env, fields, named):
    env = await session_env()
    exchange = await _post(env, fields)
    assert exchange.status == 400, exchange.body
    assert named in json.dumps(exchange.json())
    assert env.file_factory.file_calls == []


# @spec ING-FILE-093
async def test_route_without_any_locale_names_the_missing_field(session_env):
    env = await session_env(default_locale=None)
    exchange = await _post(env)
    assert exchange.status == 400, exchange.body
    body = json.dumps(exchange.json())
    assert "vllm_xargs" in body and "locale is required" in body


# @spec ING-FILE-093
async def test_route_language_selects_the_served_locale(session_env):
    env = await session_env()  # locales en-US, de-DE, auto; default auto
    exchange = await _post(env, [("language", "de")])
    assert exchange.status == 200, exchange.body
    assert env.file_factory.file_calls[0][1]["locale"] == "de-DE"


# @spec ING-FILE-095
async def test_route_text_answers_like_json(session_env):
    env = await session_env()
    exchange = await _post(env, [("response_format", "text")])
    assert exchange.status == 200, exchange.body
    assert exchange.json()["text"] == "hello world"


# @spec ING-FILE-095
async def test_route_stream_usage_options(session_env):
    env = await session_env()
    plain = await _post(env, [("stream", "true")])
    events = [e for e in plain.body.decode().split("\n\n") if e]
    assert len(events) == 2 and events[-1] == "data: [DONE]"
    assert json.loads(events[0][6:])["choices"][0]["stop_reason"] is None

    both = await _post(
        env,
        [
            ("stream", "true"),
            ("stream_include_usage", "true"),
            ("stream_continuous_usage_stats", "true"),
        ],
    )
    events = [e for e in both.body.decode().split("\n\n") if e]
    assert json.loads(events[0][6:])["usage"]["total_tokens"] == 0
    assert json.loads(events[1][6:])["usage"]["total_tokens"] == 0


# @spec ING-FILE-097, ING-EP-111
async def test_an_engine_death_in_the_file_call_escalates(session_env):
    env = await session_env()
    env.file_factory.file_script.append(Raise(failed("engine_dead")))
    exchange = await _post(env)
    assert exchange.status == 503, exchange.body
    assert env.plugin.fault is not None


# @spec ING-FILE-097
async def test_a_synchronous_raise_is_projected_not_re_raised(session_env):
    env = await session_env()

    def broken(samples, **options):
        raise RuntimeError("eager validation")

    env.file_factory.transcribe_file = broken
    exchange = await _post(env)
    assert exchange.status == 500, exchange.body
    assert exchange.json()["error"]["code"] == 500
    assert env.plugin.file_gate.in_flight == 0


# @spec ING-FILE-097
async def test_a_malformed_transcript_is_internal_on_recognize(session_env):
    env = await session_env()
    env.file_factory.file_script.append(Return(object()))
    outcome = await _call(env, recognize_request(pcm16_bytes(pcm16_sine(0.2))))
    assert outcome.status is grpc.StatusCode.INTERNAL, outcome.details


# @spec ING-FILE-097, ING-FILE-064
async def test_the_execution_deadline_cancels_the_call(session_env):
    env = await session_env()
    block = Block()
    env.file_factory.file_script.append(block)
    exchange = env.request([], file=_sine_wav()).start()
    # The decode runs on a thread: wait without polling, which would take the
    # interpreter from it, and for as long as a slow machine may need.
    await asyncio.wait_for(block.entered.wait(), timeout=30)
    await env.clock.advance(env.plugin.config.file_execution_timeout + 0.1)
    await exchange.finish()
    assert exchange.status == 504, exchange.body
    assert env.file_factory.file_cancelled == 1
    await until(lambda: env.plugin.file_gate.in_flight == 0, what="permit")


# @spec ING-FILE-094, ING-FILE-097
async def test_the_decode_holds_the_permit_until_it_ends(
    session_env, monkeypatch
):
    import threading

    from vllm_riva_frontend import file_session

    started, release = threading.Event(), threading.Event()
    decode = file_session.decode_upload

    def slow(audio, **kwargs):
        started.set()
        release.wait(10)
        return decode(audio, **kwargs)

    monkeypatch.setattr(file_session, "decode_upload", slow)
    env = await session_env()
    exchange = env.request([], file=_sine_wav()).start()
    await until(started.is_set, what="decode")
    assert env.plugin.file_gate.in_flight == 1
    exchange.disconnect()
    await asyncio.sleep(0.05)
    # The decode thread cannot be interrupted: the permit stays held.
    assert env.plugin.file_gate.in_flight == 1
    release.set()
    await until(lambda: env.plugin.file_gate.in_flight == 0, what="permit")
    assert env.file_factory.file_calls == []  # cancelled before the call
    await exchange.finish()


# @spec ING-FILE-043
async def test_session_route_peak_memory_is_within_the_bound(session_env):
    import gc
    import tracemalloc

    env = await session_env()
    seconds = env.plugin.config.unary_max_decoded_duration_seconds
    file = _sine_wav(seconds)
    exchange = env.request([], file=file)
    del file
    gc.collect()
    tracemalloc.start()
    tracemalloc.reset_peak()
    baseline = tracemalloc.get_traced_memory()[0]
    try:
        await exchange.finish(timeout=120)
    finally:
        grown = tracemalloc.get_traced_memory()[1] - baseline
        tracemalloc.stop()
    assert exchange.status == 200, exchange.body[:200]
    assert grown <= _session_route_bound(env.plugin.config), grown
    assert grown < 128 * 1024 * 1024, grown


def _session_route_bound(config: Any) -> int:
    envelope = config.http_multipart_envelope_max_bytes
    after_drop = (
        envelope
        + 4 * 16_000 * config.unary_max_decoded_duration_seconds
        + 4 * 1024 * 1024
    )
    return max(3 * envelope, after_drop)


# @spec ING-FILE-043
async def test_session_route_ingestion_peak_is_within_the_bound(session_env):
    """A maximal encoded upload: ingestion's copies, then a decode refusal."""
    import gc
    import tracemalloc

    env = await session_env()
    payload = b"\x5a" * (25 * 1024 * 1024)  # core's default upload limit
    exchange = env.request([], file=payload)
    del payload
    gc.collect()
    tracemalloc.start()
    tracemalloc.reset_peak()
    baseline = tracemalloc.get_traced_memory()[0]
    try:
        await exchange.finish(timeout=120)
    finally:
        grown = tracemalloc.get_traced_memory()[1] - baseline
        tracemalloc.stop()
    assert exchange.status == 400, exchange.body[:200]
    assert grown <= _session_route_bound(env.plugin.config), grown
    assert grown < 128 * 1024 * 1024, grown


# @spec ING-EP-111
async def test_engine_death_escalates_when_a_disconnect_wins(session_env):
    env = await session_env()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def dies(samples, **options):
        entered.set()
        await release.wait()
        raise failed("engine_dead")

    env.file_factory.transcribe_file = dies
    exchange = env.request([], file=_sine_wav()).start()
    await asyncio.wait_for(entered.wait(), timeout=30)  # the call is awaiting
    exchange.disconnect()
    release.set()
    await until(lambda: env.plugin.file_gate.in_flight == 0, what="release")
    assert env.plugin.fault is not None


# @spec ING-FILE-095, ING-FILE-096
async def test_empty_finals_yield_no_result_or_segment(session_env):
    env = await session_env()
    env.file_factory.file_script.append(
        Return(transcript(("hello", 16_000, None), (" ", 32_000, None)))
    )
    outcome = await _call(env, recognize_request(pcm16_bytes(pcm16_sine(0.2))))
    assert [r.alternatives[0].transcript for r in outcome.response.results] == [
        "hello"
    ]
    env.file_factory.file_script.append(
        Return(transcript((" ", 16_000, None), ("bye", 32_000, None)))
    )
    exchange = await _post(env, [("response_format", "verbose_json")])
    segments = exchange.json()["segments"]
    assert [(s["id"], s["text"], s["start"]) for s in segments] == [
        (0, "bye", 1.0)
    ]
