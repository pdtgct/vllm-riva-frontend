"""Files above core's upload or duration limit, on the frontend's file route.

The limits are small here (1 MiB and 4 s), the audio is generated, and the
decoder is the real child process with PyAV, except where a test replaces its
script to make it hang, crash or answer wrongly. ``long_env`` checks after
every test that no place, budget, file, descriptor or child is left.
"""

from __future__ import annotations

import asyncio
import errno
import io
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from support.audio import pcm16_bytes, pcm16_sine, wav_bytes
from support.fake_session import Block, FakeSessionFactory, Raise, Return
from support.fake_transcription import transcription_response
from support.http import MiB, assert_core_error, multipart_body
from support.riva import recognize_request

from .helpers import start_drain, start_stop
from .test_session_path import FileFactory, _call, transcript

av = pytest.importorskip("av")
soundfile = pytest.importorskip("soundfile")

UPLOAD_LIMIT = 1 * MiB
SECONDS = 4
RATE = 16_000


# ------------------------------------------------------------ the audio


def wav(seconds: float) -> bytes:
    return wav_bytes(pcm16_bytes(pcm16_sine(seconds)))


def encoded(
    seconds: float,
    container: str,
    codec: str,
    *,
    rate: int = 48_000,
    gap: float = 0.0,
    start: float = 0.0,
) -> bytes:
    """A tone in ``container``; ``gap`` seconds are missing in its middle.

    Its first packet is at ``start`` seconds.
    """
    out = io.BytesIO()
    with av.open(out, "w", format=container) as sink:
        stream = sink.add_stream(codec, rate=rate, layout="mono")
        samples = pcm16_sine(seconds, rate=rate)[None]
        frame = av.AudioFrame.from_ndarray(samples, "s16", "mono")
        frame.sample_rate = rate
        frame.pts, frame.time_base = 0, Fraction(1, rate)
        packets = [p for p in stream.encode(frame) + stream.encode(None) if p]
        for index, packet in enumerate(packets):
            late = start + (gap if index >= len(packets) // 2 else 0.0)
            packet.pts += int(late / packet.time_base)
            packet.dts += int(late / packet.time_base)
            sink.mux(packet)
    return out.getvalue()


class LongFactory(FileFactory):
    """The factory of a model that takes files of any length.

    Its complete files go through core's service, so it does not declare
    ``supports_transcribe_file``.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.supports_transcribe_file = False
        self.supports_long_files = True

    async def transcribe_file(self, samples: np.ndarray, **options: Any) -> Any:
        assert isinstance(samples, np.memmap) and not samples.flags.writeable
        # The recorded copy keeps no map alive; the caller's frame does.
        return await super().transcribe_file(np.array(samples), **options)


# ------------------------------------------------------------ the server


async def eventually(
    condition: Callable[[], object], what: str, timeout: float = 30.0
) -> None:
    """Wait in real time: processes and threads are outside the loop."""
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, f"condition not reached: {what}"
        await asyncio.sleep(0.005)


def _descriptors() -> int:
    return len(os.listdir("/dev/fd"))


@pytest.fixture
def directory(tmp_path):
    path = tmp_path / "long"
    path.mkdir()
    return path


@pytest.fixture
def children(monkeypatch):
    """Every child process the frontend starts."""
    started: list[asyncio.subprocess.Process] = []
    real = asyncio.create_subprocess_exec

    async def record(*args: Any, **kwargs: Any) -> Any:
        process = await real(*args, **kwargs)
        started.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record)
    return started


@pytest.fixture
async def long_env(files_env, clock, monkeypatch, directory, children):
    monkeypatch.setenv("VLLM_MAX_AUDIO_CLIP_FILESIZE_MB", "1")
    monkeypatch.setenv("VLLM_MAX_AUDIO_DECODE_DURATION_S", str(SECONDS))
    envs: list[Any] = []

    async def make(
        factory: FakeSessionFactory | None = None,
        load_tracking: bool = False,
        **options: Any,
    ) -> Any:
        fake = factory or LongFactory(clock=clock)
        settings = {
            "unary_max_decoded_duration_seconds": SECONDS,
            "long_file_directory": str(directory),
            "long_file_min_free_bytes": 1,
        }
        env = await files_env(
            factory=fake,
            riva_frontend=settings | options,
            load_tracking=load_tracking,
        )
        env.file_factory = fake
        envs.append(env)
        return env

    yield make
    for env in envs:
        await released(env)
    assert os.listdir(directory) == []
    assert all(child.returncode is not None for child in children)


async def released(env: Any) -> None:
    """Every place, byte, owner and permit has come back."""
    files = env.plugin.long_files
    if files is not None:
        await eventually(
            lambda: (
                files.active == files.used_bytes == files.unwritten_bytes == 0
            ),
            "places and budget",
        )
    await eventually(
        lambda: (
            env.plugin.file_gate.in_flight == 0
            and env.plugin.ingress.file_count == 0
        ),
        "owner and permit",
    )


async def post(env: Any, file: bytes, fields: Any = (), **kwargs: Any) -> Any:
    exchange = env.request(list(fields), file=file, **kwargs)
    return await exchange.finish(timeout=60)


def child_script(monkeypatch, tmp_path: Path, body: str) -> None:
    """Replace the decoder's script with ``body``."""
    from vllm_riva_frontend import long_file_decoder

    path = tmp_path / "child.py"
    path.write_text("import json, os, sys, time\n" + body, encoding="utf-8")
    monkeypatch.setattr(long_file_decoder, "__file__", str(path))


HANG = "time.sleep(600)\n"


def slow_packets(monkeypatch) -> list[bool]:
    """Make the packet pass last until it is stopped; it says so at the end."""
    from vllm_riva_frontend import long_file_decoder

    said: list[bool] = []

    def exceeds(audio: bytes, limit: float, stopped: Any) -> None:
        said.append(False)
        while not stopped():
            time.sleep(0.005)
        said.append(True)

    monkeypatch.setattr(long_file_decoder, "exceeds", exceeds)
    return said


# ------------------------------------------------------------ both triggers


# @spec ING-FILE-100, ING-FILE-101, ING-FILE-102, ING-FILE-103
@pytest.mark.parametrize(
    ("seconds", "why"), [(40.0, "bytes"), (5.0, "duration")]
)
async def test_a_file_above_either_limit_goes_to_the_factory(
    long_env, children, seconds, why
):
    env = await long_env()
    file = wav(seconds)
    assert (len(file) > UPLOAD_LIMIT) == (why == "bytes")
    exchange = await post(env, file)
    assert exchange.status == 200, exchange.body
    assert exchange.json()["text"] == "hello world"
    assert exchange.json()["usage"]["seconds"] == seconds
    ((samples, options),) = env.file_factory.file_calls
    assert options == {"locale": "auto"}
    expected = pcm16_sine(seconds).astype(np.float32) / 32768
    np.testing.assert_array_equal(samples, expected)
    assert env.service.calls == []
    # A long file holds no permit of the ordinary file service.
    assert len(children) == 1  # one decode, and no process for the packets


# @spec ING-FILE-100
@pytest.mark.parametrize(
    ("container", "codec"),
    [("mp3", "libmp3lame"), ("flac", "flac"), ("ogg", "libopus")],
)
@pytest.mark.parametrize("seconds", [3.0, 5.0])
async def test_compressed_uploads_are_judged_by_their_packets(
    long_env, children, container, codec, seconds
):
    env = await long_env()
    exchange = await post(env, encoded(seconds, container, codec))
    assert exchange.status == 200, exchange.body
    if seconds > SECONDS:
        ((samples, _),) = env.file_factory.file_calls
        assert abs(len(samples) / RATE - seconds) < 0.1
        assert env.service.calls == []
    else:
        assert env.file_factory.file_calls == []
        assert len(env.service.calls) == 1
    assert len(children) == (1 if seconds > SECONDS else 0)


# @spec ING-FILE-100
async def test_a_short_file_whose_packets_cannot_tell_goes_to_core(
    long_env, children, directory
):
    """Its packets leave a gap, so a decode to disk decides."""
    env = await long_env()
    file = encoded(3.0, "matroska", "libopus", gap=5.0)
    # The fields are ones that only a long file would be refused for.
    exchange = await post(env, file, [("prompt", "a hint")])
    assert exchange.status == 200, exchange.body
    (call,) = env.service.calls
    assert call.audio_data == file
    assert env.file_factory.file_calls == []
    assert len(children) == 1


# @spec ING-FILE-100
async def test_a_long_file_whose_packets_cannot_tell_is_a_long_file(long_env):
    env = await long_env()
    file = encoded(6.0, "matroska", "libopus", gap=5.0)
    assert (await post(env, file)).status == 200
    assert len(env.file_factory.file_calls) == 1
    refused = await post(env, file, [("prompt", "a hint")])
    assert refused.status == 400
    assert "prompt" in json.dumps(refused.json())
    assert env.service.calls == []


# @spec ING-FILE-100
async def test_a_small_file_of_silence_is_long(long_env):
    """No bit rate is too low: 5 s of silence are a few hundred bytes."""
    env = await long_env()
    silence = io.BytesIO()
    soundfile.write(silence, np.zeros(5 * RATE), RATE, format="FLAC")
    assert len(silence.getvalue()) < SECONDS * 500
    assert (await post(env, silence.getvalue())).status == 200
    assert len(env.file_factory.file_calls) == 1


# @spec ING-FILE-100
@pytest.mark.parametrize("fault", ["fails", "stalls"])
async def test_a_failed_packet_pass_leaves_the_file_to_core(
    long_env, monkeypatch, children, caplog, fault
):
    from vllm_riva_frontend import long_file_decoder

    caplog.set_level(logging.WARNING)
    env = await long_env()
    env.service.script(Return(transcription_response("from core")))
    file = encoded(6.0, "mp3", "libmp3lame")
    said: list[bool] = []
    if fault == "fails":

        def fail(*args: Any) -> None:
            raise RuntimeError("a fault of the library")

        monkeypatch.setattr(long_file_decoder, "exceeds", fail)
    else:
        said = slow_packets(monkeypatch)
    exchange = env.request([], file=file).start()
    if fault == "stalls":
        await eventually(lambda: said, "the packet pass")
        # Its own bound, not ``long_file_decode_timeout`` (120 s).
        await env.clock.advance(9.9)
        assert not exchange.done
        await env.clock.advance(0.2)
        await eventually(lambda: said[-1], "the thread's end")
    await exchange.finish(timeout=30)
    assert exchange.status == 200, exchange.body
    assert exchange.json()["text"] == "from core"
    assert env.service.calls[0].audio_data == file
    assert children == []
    assert any("was not read" in r.getMessage() for r in caplog.records)


# @spec ING-FILE-100
async def test_stuck_packet_passes_hold_up_nothing_else(
    long_env, monkeypatch, caplog, children
):
    from vllm_riva_frontend import long_file_decoder

    caplog.set_level(logging.WARNING)
    env = await long_env(max_concurrent_files=8, max_file_owners=12)
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(2)  # fewer workers than stuck passes
    loop.set_default_executor(executor)
    real, release = long_file_decoder.exceeds, threading.Event()
    stuck: list[threading.Thread] = []

    def native(*args: Any) -> None:
        stuck.append(threading.current_thread())
        release.wait(60)

    file = encoded(6.0, "mp3", "libmp3lame")
    monkeypatch.setattr(long_file_decoder, "exceeds", native)
    try:
        first = [env.request([], file=file).start() for _ in range(4)]
        await eventually(lambda: len(stuck) == 4, "four stuck passes")
        assert all(thread.daemon for thread in stuck)
        await env.clock.advance(6)
        waits = env.request([], file=file).start()
        await env.clock.advance(3.9)
        assert not any(exchange.done for exchange in (*first, waits))
        await env.clock.advance(0.2)
        # The fifth waited for a turn; none can come, so it goes at once too.
        for exchange in (*first, waits):
            await exchange.finish(timeout=30)
        now = env.clock.monotonic()
        for _ in range(2):
            assert (await post(env, file)).status == 200
        assert env.clock.monotonic() == now and len(stuck) == 4
        assert len(env.service.calls) == 7
        said = [r.getMessage() for r in caplog.records]
        assert sum("is stuck" in message for message in said) == 1
        # The executor is free: a job, and a long upload with its disk writes.
        assert await loop.run_in_executor(None, lambda: 5) == 5
        assert children == []
        assert (await post(env, wav(40.0))).status == 200
        assert len(env.file_factory.file_calls) == 1
    finally:
        release.set()
    await eventually(lambda: not env.plugin.long_files._passes, "the turns")
    monkeypatch.setattr(long_file_decoder, "exceeds", real)
    assert (await post(env, file)).status == 200
    assert len(env.file_factory.file_calls) == 2


# @spec ING-FILE-100
async def test_a_packet_pass_waits_for_its_turn(long_env, monkeypatch):
    from vllm_riva_frontend import long_file_decoder

    env = await long_env(max_concurrent_files=8, max_file_owners=12)
    real, release = long_file_decoder.exceeds, threading.Event()
    entered: list[None] = []

    def slow(*args: Any) -> bool | None:
        entered.append(None)
        release.wait(60)
        return real(*args)

    monkeypatch.setattr(long_file_decoder, "exceeds", slow)
    file = encoded(6.0, "mp3", "libmp3lame")
    exchanges = [env.request([], file=file).start() for _ in range(6)]
    try:
        await eventually(lambda: len(entered) == 4, "four passes")
        await asyncio.sleep(0.05)
        assert len(entered) == 4
    finally:
        release.set()
    for exchange in exchanges:
        await exchange.finish(timeout=30)
        assert exchange.status == 200, exchange.body
    assert len(env.file_factory.file_calls) == 6


# @spec ING-FILE-100
async def test_a_turn_taken_by_a_later_pass_does_not_extend_the_wait(
    long_env, monkeypatch, caplog
):
    from vllm_riva_frontend import long_file_decoder

    def unexpected(*args: Any) -> None:
        raise AssertionError("a pass began after its request's own time")

    monkeypatch.setattr(long_file_decoder, "exceeds", unexpected)
    env = await long_env()
    files, clock = env.plugin.long_files, env.clock
    loop = asyncio.get_running_loop()

    def take_turn(_: Any = None) -> asyncio.Future[bool | None]:
        turn: asyncio.Future[bool | None] = loop.create_future()
        files._passes[turn] = clock.monotonic() + 10
        turn.add_done_callback(files._pass_ended)
        return turn

    turns = [take_turn() for _ in range(4)]
    await clock.advance(2)
    waits = asyncio.create_task(files.exceeds_duration(b"x"))
    for turn in turns:  # each is taken again before the waiting pass looks
        await clock.advance(2)
        turn.add_done_callback(take_turn)
        turn.set_result(False)
        await clock.settle()
        assert len(files._passes) == 4 and not waits.done()
    await clock.advance(1.9)
    assert not waits.done()
    await clock.advance(0.2)
    # Its own ten seconds; the turns that others hold last longer.
    assert waits.done() and await waits is False
    assert min(files._passes.values()) > clock.monotonic()
    assert any("(TimeoutError)" in r.getMessage() for r in caplog.records)


# @spec ING-FILE-100
def test_a_stuck_packet_pass_does_not_hold_up_the_exit(tmp_path):
    code = (
        "import asyncio, sys, time\n"
        "from vllm_riva_frontend import long_file_decoder, long_files\n"
        "from vllm_riva_frontend.clock import RealClock\n"
        "from vllm_riva_frontend.config import FrontendConfig\n"
        "long_file_decoder.exceeds = lambda *args: time.sleep(600)\n"
        "long_files._PACKET_PASS_SECONDS = 0.1\n"
        "files = long_files.LongFiles(FrontendConfig(), clock=RealClock(),\n"
        "    directory=sys.argv[1], upload_limit=1, duration_limit=1.0)\n"
        "print(asyncio.run(files.exceeds_duration(b'x')))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.endswith("False\n"), done.stderr


# @spec ING-FILE-100
@pytest.mark.parametrize("why", ["place", "budget", "space", "decoder"])
async def test_an_unknown_length_that_is_not_decoded_goes_to_core(
    long_env, monkeypatch, tmp_path, caplog, why
):
    caplog.set_level(logging.WARNING)
    options: dict[str, Any] = {
        "place": {"long_file_max_concurrent": 1},
        "budget": {"long_file_disk_bytes": 100_000},
        "space": {"long_file_min_free_bytes": 2**60},
        "decoder": {},
    }[why]
    env = await long_env(**options)
    env.service.script(Return(transcription_response("from core")))
    first = None
    if why == "place":
        block = Block()
        env.file_factory.file_script.append(block)
        first = env.request([], file=wav(5.0)).start()
        await eventually(block.entered.is_set, "the first file")
    if why == "decoder":
        child_script(monkeypatch, tmp_path, "os._exit(3)")
    file = encoded(3.0, "matroska", "libopus", gap=5.0)
    exchange = await post(env, file)
    assert exchange.status == 200, exchange.body
    assert exchange.json()["text"] == "from core"
    assert env.service.calls[0].audio_data == file
    assert any("unknown length" in r.getMessage() for r in caplog.records)
    if first is not None:
        block.release()
        await first.finish()
        assert first.status == 200


# @spec ING-FILE-100
async def test_the_session_path_also_takes_long_files(long_env, clock):
    factory = LongFactory(clock=clock)
    factory.supports_transcribe_file = True
    env = await long_env(factory)
    assert env.plugin.file_path == "session"
    assert (await post(env, wav(5.0))).status == 200
    assert len(factory.file_calls) == 1


# @spec ING-FILE-103, ING-FILE-095
async def test_a_long_file_answers_like_the_session_path(long_env, clock):
    env = await long_env(LongFactory(clock=clock))
    reply = transcript(("hello", 40_000, None), ("bye", 80_000, None))
    env.file_factory.file_script += [Return(reply), Return(reply)]
    verbose = await post(env, wav(5.0), [("response_format", "verbose_json")])
    assert [s["text"] for s in verbose.json()["segments"]] == ["hello", "bye"]
    stream = await post(env, wav(5.0), [("stream", "true")])
    events = [e for e in stream.body.decode().split("\n\n") if e]
    assert len(events) == 2 and events[-1] == "data: [DONE]"


# @spec ING-FILE-103, ING-FILE-093
@pytest.mark.parametrize("seconds", [40.0, 5.0])
async def test_a_long_file_is_refused_before_its_decode(
    long_env, children, seconds
):
    env = await long_env()
    exchange = await post(env, wav(seconds), [("prompt", "a hint")])
    assert exchange.status == 400, exchange.body
    assert "prompt" in json.dumps(exchange.json())
    assert children == []


# @spec ING-FILE-104
async def test_a_long_file_needs_no_permit_and_no_execution_bound(long_env):
    env = await long_env(max_concurrent_files=1, max_file_owners=3)
    ordinary, block = Block(), Block()
    env.service.script(ordinary)
    env.file_factory.file_script.append(block)
    first = env.request([], file=wav(1.0)).start()
    await eventually(ordinary.entered.is_set, "the ordinary file")
    long = env.request([], file=wav(5.0)).start()
    await eventually(block.entered.is_set, "the long file")
    assert env.plugin.file_gate.in_flight == 1
    ordinary.release()
    await first.finish()
    await env.clock.advance(env.plugin.config.file_execution_timeout * 3)
    assert not long.done
    block.release()
    await long.finish()
    assert long.status == 200, long.body


# ------------------------------------------------------------ switched off


def _nothing_else(monkeypatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("long files are off")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", forbidden)
    monkeypatch.setattr(tempfile, "mkstemp", forbidden)


# @spec ING-FILE-098
@pytest.mark.parametrize("how", ["option", "variable", "factory"])
async def test_switched_off_nothing_is_written_or_started(
    long_env, clock, monkeypatch, caplog, how
):
    _nothing_else(monkeypatch)
    caplog.set_level(logging.INFO)
    factory = LongFactory(clock=clock)
    options: dict[str, Any] = {}
    if how == "option":
        options["long_files"] = False
    elif how == "variable":
        monkeypatch.setenv("RIVA_FRONTEND_LONG_FILES", "false")
    else:
        factory.supports_long_files = False
    env = await long_env(factory, **options)
    assert env.plugin.long_files is None
    assert any("long files are off" in r.getMessage() for r in caplog.records)

    above = await post(env, wav(40.0))
    assert above.status == 400, above.body
    assert "Maximum file size exceeded" in json.dumps(above.json())
    # A file above the duration limit is core's to refuse.
    assert (await post(env, wav(5.0))).status == 200
    assert len(env.service.calls) == 1
    declared = env.plugin.config.http_multipart_envelope_max_bytes + 1
    huge = env.request(
        [],
        with_length=False,
        extra_headers=[("content-length", str(declared))],
    )
    await huge.finish()
    assert_core_error(huge, 413, "request_too_large")
    assert huge.receives == 0
    assert factory.file_calls == []


# @spec ING-FILE-098
async def test_recognize_keeps_its_limits(long_env, monkeypatch):
    env = await long_env()
    _nothing_else(monkeypatch)
    outcome = await _call(env, recognize_request(pcm16_bytes(pcm16_sine(1.0))))
    assert outcome.response is not None, outcome.details
    outcome = await _call(env, recognize_request(pcm16_bytes(pcm16_sine(5.0))))
    assert outcome.response is None
    assert outcome.details.startswith("request_too_large")
    assert env.file_factory.file_calls == []


# ------------------------------------------------------------ the startup


# @spec ING-FILE-099
@pytest.mark.parametrize("fault", ["missing", "file", "read-only", "memory"])
@pytest.mark.parametrize("named", [True, False])
async def test_an_unsuitable_directory(
    files_env, clock, monkeypatch, tmp_path, caplog, fault, named
):
    from vllm_riva_frontend import long_files
    from vllm_riva_frontend.config import StartupError

    path = tmp_path / "place"
    if fault == "file":
        path.write_bytes(b"")
    elif fault != "missing":
        path.mkdir()
    if fault == "read-only":
        path.chmod(0o500)
    caplog.set_level(logging.WARNING)
    if fault == "memory":
        monkeypatch.setattr(long_files, "_on_disk", lambda path: False)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(path))
    factory = LongFactory(clock=clock)
    options = {"long_file_directory": str(path)} if named else {}
    if named:
        with pytest.raises(StartupError, match="long_file_directory is not"):
            await files_env(factory=factory, riva_frontend=options)
        assert factory.closed
        return
    env = await files_env(factory=factory, riva_frontend=options)
    assert env.plugin.long_files is None
    (message,) = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "long files are off" in r.message
    ]
    assert "long_file_directory" in message and str(path) in message


# @spec ING-FILE-099
async def test_without_pyav_long_files_are_off(long_env, monkeypatch, caplog):
    import importlib.util

    caplog.set_level(logging.WARNING)
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *rest: None if name == "av" else real(name, *rest),
    )
    env = await long_env()
    assert env.plugin.long_files is None
    assert any("PyAV" in r.getMessage() for r in caplog.records)


# @spec ING-FILE-099
async def test_the_startup_log_states_what_is_on(long_env, caplog, directory):
    caplog.set_level(logging.INFO)
    env = await long_env(long_file_disk_bytes=123_456_789)
    (message,) = [
        r.getMessage()
        for r in caplog.records
        if "long files are on" in r.getMessage()
    ]
    assert str(directory) in message and "123456789" in message
    assert env.plugin.long_files.directory == str(directory)


# @spec ING-FILE-099
def test_the_default_free_space_is_a_tenth_of_the_disk(directory):
    from vllm_riva_frontend.config import FrontendConfig
    from vllm_riva_frontend.long_files import LongFiles

    files = LongFiles(
        FrontendConfig(),
        clock=None,
        directory=str(directory),
        upload_limit=1,
        duration_limit=1.0,
    )
    disk = os.statvfs(directory)
    assert files.min_free == disk.f_blocks * disk.f_frsize // 10


# @spec ING-FILE-099
@pytest.mark.parametrize(
    ("kind", "on_disk"),
    [(0x01021994, False), (0x858458F6, False), (0xEF53, True), (None, None)],
)
def test_linux_tells_a_file_system_in_memory(monkeypatch, kind, on_disk):
    """``statfs`` and the platform are substitutes: the host may differ."""
    from vllm_riva_frontend import long_files

    class Library:
        def statfs(self, path: bytes, result: Any) -> int:
            assert path == b"/some/where"
            if kind is None:
                return -1
            result.raw = kind.to_bytes(8, sys.byteorder).ljust(512, b"\0")
            return 0

    monkeypatch.setattr(
        long_files,
        "sys",
        SimpleNamespace(platform="linux", byteorder=sys.byteorder),
    )
    monkeypatch.setattr(
        long_files.ctypes, "CDLL", lambda *args, **kwargs: Library()
    )
    if kind is None:
        with pytest.raises(OSError):
            long_files._on_disk("/some/where")
    else:
        assert long_files._on_disk("/some/where") is on_disk


# @spec ING-FILE-099
@pytest.mark.skipif(sys.platform != "linux", reason="asks the Linux kernel")
def test_the_kernel_s_answer_for_shared_memory():
    from vllm_riva_frontend import long_files

    assert long_files._on_disk("/dev/shm") is False
    assert long_files._on_disk("/proc") is True


# ------------------------------------------------------------ the refusals


# @spec ING-FILE-101
async def test_the_file_is_private_and_has_no_name(long_env, monkeypatch):
    env = await long_env()
    modes: list[int] = []
    real = tempfile.mkstemp

    def record(*args: Any, **kwargs: Any) -> Any:
        descriptor, name = real(*args, **kwargs)
        modes.append(os.fstat(descriptor).st_mode & 0o777)
        return descriptor, name

    monkeypatch.setattr(tempfile, "mkstemp", record)
    block = Block()
    env.file_factory.file_script.append(block)
    exchange = env.request([], file=wav(40.0)).start()
    await eventually(block.entered.is_set, "transcribe_file")
    assert modes == [0o600, 0o600]
    assert os.listdir(env.plugin.long_files.directory) == []
    # The upload is gone; the decoded samples are what is left.
    await eventually(
        lambda: env.plugin.long_files.used_bytes == 40 * RATE * 4,
        "the upload's bytes",
    )
    block.release()
    await exchange.finish()


# @spec ING-FILE-101, ING-FILE-104
async def test_the_budget_is_refused_mid_upload(long_env):
    env = await long_env(long_file_disk_bytes=6 * MiB)
    block = Block()
    env.file_factory.file_script.append(block)
    first = env.request([], file=wav(40.0)).start()  # 2.4 MiB decoded
    await eventually(block.entered.is_set, "the first file")
    exchange = await post(env, b"\0" * (5 * MiB))
    assert_core_error(exchange, 503, "busy")
    assert "long_file_disk_bytes" in json.dumps(exchange.json())
    assert exchange.chunks_delivered < len(exchange.chunks)
    block.release()
    await first.finish()


# @spec ING-FILE-101
async def test_a_file_above_the_whole_budget_is_too_large(long_env):
    env = await long_env(long_file_disk_bytes=3 * MiB)
    body = multipart_body(file=b"\0" * (5 * MiB))
    exchange = env.request([], body=body, with_length=False)
    await exchange.finish()
    assert_core_error(exchange, 413, "request_too_large")
    assert "long_file_disk_bytes" in json.dumps(exchange.json())
    # The decoded samples count too: 1.5 MiB of upload are 3 MiB of samples.
    exchange = await post(env, wav(49.0))
    assert_core_error(exchange, 413, "request_too_large")


# @spec ING-FILE-101
async def test_a_declared_length_above_the_budget_is_not_read(long_env):
    env = await long_env(long_file_disk_bytes=3 * MiB)
    length = env.plugin.config.http_multipart_envelope_max_bytes + 3 * MiB + 1
    exchange = env.request(
        [], with_length=False, extra_headers=[("content-length", str(length))]
    )
    await exchange.finish()
    assert_core_error(exchange, 413, "request_too_large")
    assert exchange.receives == 0


# @spec ING-FILE-101
async def test_too_little_free_space_is_refused_mid_upload(long_env, caplog):
    caplog.set_level(logging.WARNING)
    env = await long_env(long_file_min_free_bytes=2**60)
    exchange = await post(env, wav(80.0))
    assert_core_error(exchange, 503, "busy")
    assert "long_file_min_free_bytes" in json.dumps(exchange.json())
    assert exchange.chunks_delivered < len(exchange.chunks)
    assert any("no room" in r.getMessage() for r in caplog.records)


# @spec ING-FILE-101
@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT, errno.EIO])
async def test_a_failed_write(long_env, monkeypatch, code):
    from vllm_riva_frontend import long_files

    env = await long_env()

    def fail(self: Any, data: bytes) -> None:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(long_files._DiskFile, "_write", fail)
    exchange = await post(env, wav(40.0))
    if code == errno.EIO:
        assert exchange.status == 500, exchange.body
    else:
        assert_core_error(exchange, 503, "busy")


# @spec ING-FILE-104
async def test_a_long_file_without_a_free_place_is_refused(long_env):
    env = await long_env(long_file_max_concurrent=1)
    block = Block()
    env.file_factory.file_script.append(block)
    first = env.request([], file=wav(5.0)).start()
    await eventually(block.entered.is_set, "the first file")
    exchange = await post(env, wav(40.0))
    assert_core_error(exchange, 503, "busy")
    assert "long_file_max_concurrent" in json.dumps(exchange.json())
    assert (await post(env, wav(1.0))).status == 200  # an ordinary one
    block.release()
    await first.finish()
    assert first.status == 200


# @spec ING-FILE-102
async def test_the_longest_duration_is_refused_while_decoding(long_env):
    env = await long_env(long_file_max_duration_seconds=30)
    exchange = await post(env, wav(60.0))
    assert_core_error(exchange, 413, "request_too_large")
    assert "long_file_max_duration_seconds" in json.dumps(exchange.json())
    assert (await post(env, wav(20.0))).status == 200


async def _first_block(env: Any) -> None:
    files = env.plugin.long_files
    await eventually(
        lambda: files.used_bytes > 0 and files.unwritten_bytes == 0,
        "the first block",
    )
    await asyncio.sleep(0.05)  # the reader learns of it


async def _next_chunk(exchange: Any) -> None:
    arrived = exchange.chunks_delivered
    exchange.stall_before = arrived + 1
    exchange.resume()
    exchange._resume.clear()
    await eventually(lambda: exchange.chunks_delivered > arrived, "a chunk")


# @spec ING-FILE-101
async def test_an_upload_that_advances_may_be_slow(long_env):
    env = await long_env(long_file_upload_timeout=50)
    exchange = env.request(
        [], file=wav(280.0), stall_before=3, chunk_size=MiB
    ).start()
    await _first_block(env)
    # ``http_body_read_timeout`` (120 s) no longer bounds the whole body.
    for _ in range(4):
        await env.clock.advance(40)
        assert not exchange.done
        await _next_chunk(exchange)
        await env.clock.settle()
        await asyncio.sleep(0.05)  # the block's write is on a thread
    await env.clock.advance(51)
    await exchange.finish()
    assert_core_error(exchange, 408, "request_timeout")
    assert "long_file_upload_timeout" in json.dumps(exchange.json())


# @spec ING-FILE-101
async def test_a_trickle_is_no_progress(long_env):
    """Chunks of 1 KiB arrive in time, but no block is written."""
    env = await long_env(long_file_upload_timeout=50)
    exchange = env.request(
        [], file=wav(80.0), stall_before=1030, chunk_size=1024
    ).start()
    await _first_block(env)
    for _ in range(2):
        await env.clock.advance(59)
        await _next_chunk(exchange)
        assert not exchange.done
    await env.clock.advance(3)  # ``http_body_read_timeout`` has passed
    await exchange.finish()
    assert_core_error(exchange, 408, "request_timeout")


# @spec ING-FILE-101
async def test_a_large_declared_length_alone_gives_no_time(long_env):
    env = await long_env(long_file_upload_timeout=500)
    length = env.plugin.config.http_multipart_envelope_max_bytes + 1
    exchange = env.request(
        [],
        file=wav(80.0),
        stall_before=1,
        with_length=False,
        extra_headers=[("content-length", str(length))],
    ).start()
    await eventually(lambda: exchange.chunks_delivered == 1, "the stall")
    await env.clock.advance(119)
    assert not exchange.done
    await env.clock.advance(2)
    await exchange.finish()
    assert_core_error(exchange, 408, "request_timeout")
    assert "http_body_read_timeout" in json.dumps(exchange.json())


# @spec ING-FILE-101
async def test_free_space_counts_what_others_may_still_write(
    monkeypatch, directory
):
    from vllm_riva_frontend import long_files
    from vllm_riva_frontend.config import FrontendConfig
    from vllm_riva_frontend.errors import FrontendError

    files = long_files.LongFiles(
        FrontendConfig(long_file_min_free_bytes=1000),
        clock=None,
        directory=str(directory),
        upload_limit=1,
        duration_limit=1.0,
    )
    free = [1150]
    monkeypatch.setattr(
        long_files.os,
        "fstatvfs",
        lambda descriptor: SimpleNamespace(f_bavail=free[0], f_frsize=1),
    )
    one, other = long_files._DiskFile(files), long_files._DiskFile(files)
    one.open()
    other.open()
    await one.reserve(100)
    with pytest.raises(FrontendError, match="long_file_min_free_bytes"):
        await other.reserve(100)  # each alone would fit
    other.close()
    free[0] = 1100
    with pytest.raises(FrontendError):
        await one.reserve(101)
    one.close()
    await eventually(lambda: files.used_bytes == 0, "the budget")
    assert files.unwritten_bytes == 0

    # A write that ends while the disk is asked is in neither number.
    one, other = long_files._DiskFile(files), long_files._DiskFile(files)
    one.open()
    other.open()
    free[0] = 1150
    await one.reserve(100)

    def ends_meanwhile(descriptor: int) -> Any:
        one.written()
        return SimpleNamespace(f_bavail=1150, f_frsize=1)

    monkeypatch.setattr(long_files.os, "fstatvfs", ends_meanwhile)
    with pytest.raises(FrontendError, match="long_file_min_free_bytes"):
        await other.reserve(100)
    one.close()
    other.close()
    await eventually(lambda: files.used_bytes == 0, "the budget")


# ------------------------------------------------------------ the decoder


# @spec ING-FILE-102
async def test_a_stalled_decoder_is_killed(
    long_env, monkeypatch, tmp_path, children
):
    env = await long_env(long_file_decode_timeout=20)
    child_script(monkeypatch, tmp_path, HANG)
    exchange = env.request([], file=wav(40.0)).start()
    await eventually(lambda: len(children) == 1, "the decoder")
    await env.clock.advance(19)
    assert not exchange.done
    await env.clock.advance(2)
    await exchange.finish(timeout=30)
    assert_core_error(exchange, 504, "request_timeout")
    assert "long_file_decode_timeout" in json.dumps(exchange.json())
    assert children[0].returncode == -signal.SIGKILL


# @spec ING-FILE-102
@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ("os._exit(3)", 500, "internal"),
        ("print('unknown', flush=True)", 500, "internal"),
        ("print('n many', flush=True)", 500, "internal"),
        ("print('d 5', flush=True)", 500, "internal"),
        ("print('d 0', flush=True)", 400, "invalid_audio"),
        ("print('e invalid', flush=True)", 400, "invalid_audio"),
        ("print('e full', flush=True)", 503, "busy"),
    ],
)
async def test_what_a_decoder_may_answer(
    long_env, monkeypatch, tmp_path, body, status, code
):
    env = await long_env()
    child_script(monkeypatch, tmp_path, body)
    exchange = await post(env, wav(40.0))
    assert_core_error(exchange, status, code)
    assert env.file_factory.file_calls == []


# @spec ING-FILE-102
async def test_a_killed_decoder_fails_the_request(
    long_env, monkeypatch, tmp_path, children
):
    env = await long_env()
    child_script(monkeypatch, tmp_path, HANG)
    exchange = env.request([], file=wav(40.0)).start()
    await eventually(lambda: len(children) == 1, "the decoder")
    children[0].kill()  # as the kernel does when memory runs out
    await exchange.finish(timeout=30)
    assert_core_error(exchange, 500, "internal")


# @spec ING-FILE-102
async def test_a_decoder_that_cannot_start(long_env, monkeypatch):
    env = await long_env()

    async def fail(*args: Any, **kwargs: Any) -> Any:
        raise OSError(errno.EAGAIN, "no more processes")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fail)
    exchange = await post(env, wav(40.0))
    assert exchange.status == 500, exchange.body


# @spec ING-FILE-102
@pytest.mark.parametrize("damage", ["noise", "cut"])
async def test_corrupt_audio_is_invalid(long_env, damage):
    env = await long_env()
    if damage == "noise":
        file = b"not audio at all" * (2 * MiB // 16)
    else:
        file = bytearray(encoded(100.0, "flac", "flac"))
        assert len(file) > UPLOAD_LIMIT
        file[len(file) // 2 : len(file) // 2 + 200_000] = b"\xff" * 200_000
    exchange = await post(env, bytes(file))
    assert_core_error(exchange, 400, "invalid_audio")
    assert env.file_factory.file_calls == []


# @spec ING-FILE-102
async def test_a_sample_that_is_not_finite_is_invalid(long_env):
    env = await long_env()
    samples = np.zeros(40 * RATE, dtype=np.float32)
    samples[-1] = np.nan
    out = io.BytesIO()
    with av.open(out, "w", format="wav") as sink:
        stream = sink.add_stream("pcm_f32le", rate=RATE, layout="mono")
        frame = av.AudioFrame.from_ndarray(samples[None], "flt", "mono")
        frame.sample_rate = RATE
        sink.mux(stream.encode(frame) + stream.encode(None))
    exchange = await post(env, out.getvalue())
    assert_core_error(exchange, 400, "invalid_audio")


def _naming(path: Path, how: str) -> bytes:
    if how == "concat":
        return f"ffconcat version 1.0\nfile '{path}'\nduration 5\n".encode()
    return (
        "#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:5,\n"
        f"file://{path}\n#EXT-X-ENDLIST\n"
    ).encode()


# @spec ING-FILE-102
@pytest.mark.parametrize("how", ["concat", "playlist"])
async def test_an_upload_cannot_name_another_file(long_env, tmp_path, how):
    env = await long_env()
    other = tmp_path / "other.wav"
    other.write_bytes(wav(5.0))
    file = _naming(other, how)
    # Within the upload limit it is core's, as before.
    assert (await post(env, file)).status == 200
    assert env.service.calls[0].audio_data == file
    exchange = await post(env, file + b"#\n" * MiB)
    assert_core_error(exchange, 400, "invalid_audio")
    assert env.file_factory.file_calls == []


# @spec ING-FILE-102
def test_the_whitelists_are_what_refuses_another_file(tmp_path):
    from vllm_riva_frontend.long_file_decoder import OPTIONS

    other = tmp_path / "other.wav"
    other.write_bytes(wav(5.0))
    file, unsafe = _naming(other, "concat"), {"safe": "0"}
    with av.open(io.BytesIO(file), format="concat", options=unsafe) as opened:
        assert opened.streams.audio
    with pytest.raises(av.error.FFmpegError):
        av.open(io.BytesIO(file), format="concat", options=unsafe | OPTIONS)


# ------------------------------------------------------------ the endings


# @spec ING-FILE-104
@pytest.mark.parametrize("phase", ["upload", "packets", "decode", "call"])
@pytest.mark.parametrize("how", ["leaves", "cancelled twice"])
async def test_an_end_in_each_phase_releases_everything(
    long_env, monkeypatch, tmp_path, children, phase, how
):
    env = await long_env(load_tracking=True)
    file_factory = env.file_factory
    # uvloop opens a descriptor of its own with the first child.
    assert (await post(env, wav(5.0))).status == 200
    await released(env)
    children.clear()
    before = _descriptors()
    options: dict[str, Any] = {}
    block = Block()
    if phase == "upload":
        options["stall_before"] = 30
    elif phase == "call":
        file_factory.file_script.append(block)
    elif phase == "packets":
        stopped = slow_packets(monkeypatch)
    else:
        child_script(monkeypatch, tmp_path, HANG)
    exchange = env.request(
        [], file=wav(5.0 if phase == "packets" else 80.0), **options
    ).start()
    if phase == "upload":
        await eventually(
            lambda: env.plugin.long_files.used_bytes >= MiB, "the spill"
        )
    elif phase == "call":
        await eventually(block.entered.is_set, "transcribe_file")
    elif phase == "packets":
        await eventually(lambda: stopped, "the packet pass")
    else:
        await eventually(lambda: len(children) == 1, "the child")
    assert env.state.server_load_metrics == 1
    if how == "leaves":
        exchange.disconnect()
        exchange.resume()
    else:
        assert exchange.task is not None
        exchange.task.cancel()
        await asyncio.sleep(0)
        exchange.task.cancel()
    await eventually(lambda: exchange.done, "the request's end")
    await released(env)
    assert exchange.status is None
    assert env.state.server_load_metrics == 0
    assert file_factory.file_cancelled == (1 if phase == "call" else 0)
    if phase == "packets":
        await eventually(lambda: stopped[-1], "the end of the packet pass")
    await eventually(lambda: _descriptors() <= before, "descriptors")
    monkeypatch.undo()
    assert (await post(env, wav(5.0))).status == 200


# @spec ING-FILE-104
@pytest.mark.parametrize("phase", ["decode", "call"])
@pytest.mark.parametrize("step", [start_drain, start_stop])
async def test_a_shutdown_ends_a_long_file(
    long_env, monkeypatch, tmp_path, children, phase, step
):
    env = await long_env()
    block = Block()
    env.file_factory.file_script.append(block)
    if phase == "decode":
        child_script(monkeypatch, tmp_path, HANG)
    exchange = env.request([], file=wav(40.0)).start()
    await eventually(
        block.entered.is_set if phase == "call" else lambda: children, phase
    )
    stopping = step(env)
    await asyncio.wait_for(stopping, 30)
    await exchange.finish(timeout=30)
    assert exchange.status in (None, 503), exchange.body
    await released(env)


# @spec ING-FILE-104
async def test_a_failed_call_gives_no_partial_transcript(long_env):
    env = await long_env()
    env.file_factory.file_script.append(Raise(RuntimeError("window 3")))
    exchange = await post(env, wav(40.0))
    assert_core_error(exchange, 500, "internal")
    assert "window" not in json.dumps(exchange.json())


# @spec ING-FILE-103
async def test_the_budget_waits_for_the_map(long_env):
    """A factory that keeps the samples keeps their disk space charged."""
    env = await long_env()
    kept: list[np.ndarray] = []

    async def keep(samples: np.ndarray, **options: Any) -> Any:
        kept.append(samples[1000:2000])
        return transcript(("text", len(samples), None))

    env.file_factory.transcribe_file = keep
    assert (await post(env, wav(40.0))).status == 200
    files = env.plugin.long_files
    await eventually(lambda: files.active == 0, "the place")
    # The encoded file is closed on a thread.
    await eventually(lambda: files.used_bytes <= 40 * RATE * 4, "the upload")
    assert files.used_bytes == 40 * RATE * 4
    np.testing.assert_array_equal(
        kept[0], pcm16_sine(40.0)[1000:2000].astype(np.float32) / 32768
    )
    kept.clear()
    await eventually(lambda: files.used_bytes == 0, "the budget")


# ------------------------------------------------------------ the child


@pytest.fixture
def in_process(monkeypatch):
    """The decoder's functions here, with substitutes for its pipes."""
    from vllm_riva_frontend import long_file_decoder as decoder

    said: list[str] = []

    class Allow:
        def ask(self, count: int) -> None:
            said.append(f"n {count}")

    monkeypatch.setattr(decoder, "say", said.append)
    monkeypatch.setattr(decoder, "close_all_but", lambda keep: None)
    monkeypatch.setattr(decoder, "Grants", Allow)

    monkeypatch.setattr(decoder, "limit_memory", lambda: None)

    def run(file: bytes, pcm: int) -> list[str]:
        said.clear()
        with tempfile.TemporaryFile() as source:
            source.write(file)
            source.flush()
            decoder.main(
                {
                    "path": list(sys.path),
                    "parent": os.getppid(),
                    "source": os.dup(source.fileno()),
                    "pcm": pcm,
                }
            )
        return list(said)

    return run


def _exceeds(file: bytes, limit: float) -> bool | None:
    from vllm_riva_frontend.long_file_decoder import exceeds

    return exceeds(file, limit, lambda: False)


# @spec ING-FILE-100
def test_the_packets_answer():
    assert _exceeds(wav(3.0), 3.0) is False
    assert _exceeds(wav(3.0), 2.99) is True
    mp3 = encoded(3.0, "mp3", "libmp3lame")
    assert (_exceeds(mp3, 3.1), _exceeds(mp3, 2.9)) == (False, True)
    gap = encoded(3.0, "matroska", "libopus", gap=5.0)
    assert _exceeds(gap, 4.0) is None
    assert _exceeds(gap, 2.0) is True  # the gap does not matter any more
    with pytest.raises(av.error.FFmpegError):
        _exceeds(b"not audio" * 100, 4.0)


# @spec ING-FILE-100
def test_a_container_that_does_not_start_at_zero_can_tell():
    file = encoded(3.0, "mpegts", "aac", start=5.0)
    with av.open(io.BytesIO(file)) as container:
        stream = container.streams.audio[0]
        first = next(container.demux(stream))
        assert float(first.pts * stream.time_base) > 1
    assert _exceeds(file, 4.0) is False


# @spec ING-FILE-100
def test_the_packet_pass_ends_early(monkeypatch):
    from vllm_riva_frontend import long_file_decoder as decoder

    asked: list[None] = []

    def stopped() -> bool:
        asked.append(None)
        return False

    file = encoded(60.0, "ogg", "libopus")  # packets of 20 ms
    assert decoder.exceeds(file, 1.0, stopped) is True
    assert len(asked) < 60
    assert decoder.exceeds(file, 100.0, lambda: True) is None
    # More packets than a file within the limit has: no answer.
    monkeypatch.setattr(decoder, "SHORTEST_PACKET", 0.1)
    asked.clear()
    assert decoder.exceeds(file, 61.0, stopped) is None
    assert len(asked) < 620


# @spec ING-FILE-102
@pytest.mark.parametrize("rate", [1, 7, 100])
def test_a_tiny_file_of_a_low_rate_grows_in_steps(rate):
    from vllm_riva_frontend import long_file_decoder as decoder

    out = io.BytesIO()
    tone = np.random.default_rng(3).normal(0, 0.1, 4000)
    soundfile.write(out, tone, rate, format="FLAC")
    longest = total = 0
    with decoder.open_audio(io.BytesIO(out.getvalue())) as container:
        for piece in decoder.samples_of(container):
            longest = max(longest, len(piece))
            total += len(piece)
            if total > 20 * decoder.BLOCK:
                break
    assert total > decoder.BLOCK and longest <= 2 * decoder.BLOCK


# @spec ING-FILE-102
def test_the_memory_bound_on_linux(monkeypatch):
    """The platform, ``resource`` and ``/proc`` are substitutes."""
    from vllm_riva_frontend import long_file_decoder as decoder

    bound: list[Any] = []
    limits = [(1, -1)]
    monkeypatch.setitem(
        sys.modules,
        "resource",
        SimpleNamespace(
            RLIMIT_AS=9,
            RLIM_INFINITY=-1,
            getpagesize=lambda: 4096,
            getrlimit=lambda which: limits[0],
            setrlimit=lambda which, pair: bound.append((which, pair)),
        ),
    )
    monkeypatch.setattr(decoder, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        "builtins.open", lambda *args, **kwargs: io.BytesIO(b"1000 5 5 1 0 9 0")
    )
    decoder.limit_memory()
    limits[0] = (1, 5_000_000)
    decoder.limit_memory()
    monkeypatch.undo()
    assert bound == [
        (9, (4_096_000 + decoder.MEMORY, -1)),
        (9, (5_000_000, 5_000_000)),
    ]


# @spec ING-FILE-102
@pytest.mark.skipif(sys.platform != "linux", reason="asks the Linux kernel")
def test_the_kernel_enforces_the_memory_bound():
    code = (
        "import av, numpy\n"
        "from vllm_riva_frontend import long_file_decoder as decoder\n"
        "decoder.limit_memory()\n"
        "bytearray(decoder.MEMORY // 4)\n"
        "try: bytearray(2 * decoder.MEMORY)\n"
        "except MemoryError: print('bounded')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.stdout == "bounded\n", done.stderr


# @spec ING-FILE-102
@pytest.mark.parametrize("container", ["WAV", "FLAC"])
@pytest.mark.parametrize("channels", [1, 2, 6])
@pytest.mark.parametrize("rate", [8_000, 16_000, 44_100])
def test_the_samples_are_those_of_core_s_decoder(
    in_process, tmp_path, channels, rate, container
):
    from vllm_riva_frontend import file_session

    rng = np.random.default_rng(7)
    noise = rng.integers(-9_000, 9_000, (rate * 3 + 17, channels), np.int16)
    out = io.BytesIO()
    soundfile.write(out, noise, rate, format=container)
    with open(tmp_path / "pcm", "w+b") as pcm:
        *asked, last = in_process(out.getvalue(), pcm.fileno())
    ours = np.fromfile(tmp_path / "pcm", "<f4")
    assert last == f"d {len(ours)}"
    assert sum(int(line[2:]) for line in asked) == ours.nbytes
    core = file_session.decode_upload(
        out.getvalue(), max_duration_s=60.0, max_decode_bytes=None
    )
    np.testing.assert_array_equal(ours, core)


# @spec ING-FILE-102
@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EIO])
def test_a_disk_error_in_the_child(in_process, monkeypatch, tmp_path, code):
    real = os.write
    with open(tmp_path / "pcm", "w+b") as pcm:

        def full(descriptor: int, data: Any) -> int:
            if descriptor == pcm.fileno():
                raise OSError(code, "no")
            return real(descriptor, data)

        monkeypatch.setattr(os, "write", full)
        if code == errno.EIO:
            with pytest.raises(OSError):
                in_process(wav(1.0), pcm.fileno())
        else:
            assert in_process(wav(1.0), pcm.fileno())[-1] == "e full"


# @spec ING-FILE-102
def test_on_linux_the_child_dies_with_the_server(monkeypatch):
    """``prctl``, the platform and ``_exit`` are substitutes."""
    import ctypes

    from vllm_riva_frontend import long_file_decoder as decoder

    calls: list[tuple[int, ...]] = []
    ended: list[int] = []
    library = SimpleNamespace(prctl=lambda *args: calls.append(args))
    monkeypatch.setattr(ctypes, "CDLL", lambda name: library)
    monkeypatch.setattr(decoder, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(decoder.os, "_exit", ended.append)
    decoder.die_with(os.getppid())
    assert calls == [(1, signal.SIGKILL, 0, 0, 0)] and ended == []
    decoder.die_with(os.getppid() + 1)  # it was gone before the call
    assert ended == [1]


SERVER = """
import json, os, subprocess, sys
from vllm_riva_frontend import long_file_decoder
source, pcm = os.open(sys.argv[1], os.O_RDONLY), os.open(sys.argv[2], os.O_RDWR)
arguments = dict(path=sys.path, parent=os.getpid(), source=source, size=0,
                 pcm=pcm)
child = subprocess.Popen(
    [sys.executable, "-I", "-S", long_file_decoder.__file__,
     json.dumps(arguments)],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, pass_fds=[source, pcm])
child.stdout.readline()  # it waits for its first permission
print(child.pid, flush=True)
sys.stdin.read()
"""


# @spec ING-FILE-102
def test_a_killed_server_leaves_no_child(tmp_path):
    (tmp_path / "a.wav").write_bytes(wav(40.0))
    (tmp_path / "pcm").write_bytes(b"")
    server = subprocess.Popen(
        [
            sys.executable,
            "-c",
            SERVER,
            str(tmp_path / "a.wav"),
            str(tmp_path / "pcm"),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert server.stdout is not None and server.stdin is not None
    child = int(server.stdout.readline())
    os.kill(child, 0)
    server.kill()
    server.wait()
    end = time.monotonic() + 30
    while True:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        assert time.monotonic() < end, "the child outlived its server"
        time.sleep(0.01)
    server.stdin.close()
    server.stdout.close()


PROBE = """
import runpy

def is_open(descriptor):
    try:
        os.fstat(descriptor)
    except OSError:
        return False
    return True

def look(message):
    names = sorted({name.partition(".")[0] for name in sys.modules})
    opened = [d for d in range(3, 256) if is_open(d)]
    with open(REPORT, "w") as report:
        json.dump([names, opened], report)
    os.write(1, (message + "\\n").encode())

main = runpy.run_path(SCRIPT)["main"]
main.__globals__["say"] = look
main(json.loads(sys.argv[1]))
"""


# @spec ING-FILE-102
async def test_the_child_has_no_vllm_and_no_socket_of_the_server(
    long_env, monkeypatch, tmp_path
):
    from vllm_riva_frontend import long_file_decoder

    script, report = long_file_decoder.__file__, tmp_path / "report.json"
    env = await long_env()  # its gRPC listener is open
    child_script(
        monkeypatch,
        tmp_path,
        f"SCRIPT, REPORT = {script!r}, {str(report)!r}\n{PROBE}",
    )
    assert (await post(env, wav(40.0))).status == 200
    names, opened = json.loads(report.read_text(encoding="utf-8"))
    assert not {"vllm", "torch", "vllm_riva_frontend"} & set(names)
    assert len(opened) == 2, opened  # the upload and the samples
