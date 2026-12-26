"""``unsupported_capability`` for streams on a server without ``realtime``.

A model that offers only the ``transcription`` task serves complete files:
``Recognize`` and the file route answer, while ``StreamingRecognize`` and the
Realtime WebSocket refuse at once, creating no owner and opening no session.
"""

from __future__ import annotations

import grpc
import pytest
from support.app import FILE_ROUTE, http_client
from support.audio import pcm16_bytes, pcm16_sine, wav_bytes
from support.fake_session import FakeSessionFactory
from support.realtime import RealtimeClient, error_code
from support.riva import (
    StreamingCall,
    config_request,
    config_rpc_request,
    recognize,
    recognize_request,
)

from .conftest import SERVED, riva_options, serving

FILES_ONLY = ("transcription",)


@pytest.fixture
async def files_only(clock):
    """A started plugin on a server whose one task is ``transcription``."""
    async with serving(clock=clock, tasks=FILES_ONLY) as served:
        yield served


def _untouched(served) -> None:
    """No owner, no ingress-cap count and no session came of the refusal."""
    assert not served.plugin.registry.records
    assert served.plugin.ingress.count == 0
    assert "open" not in served.factory.names()


async def _file_status(served) -> int:
    async with http_client(served.app) as client:
        response = await client.post(
            FILE_ROUTE[1],
            files={"file": ("a.wav", wav_bytes(pcm16_bytes(pcm16_sine(0.1))))},
            data={"model": SERVED},
        )
    return response.status_code


# @spec ING-EP-117
async def test_the_flag_follows_the_realtime_task(served, files_only) -> None:
    assert served.plugin.streams_enabled is True
    assert files_only.plugin.streams_enabled is False
    assert files_only.plugin.files_enabled is True


# @spec ING-EP-117, ING-GRPC-035
async def test_streaming_recognize_is_unimplemented(files_only) -> None:
    call = StreamingCall(
        files_only.servicer, files_only.clock, messages=[config_request()]
    )
    await call.wait()
    assert call.status is grpc.StatusCode.UNIMPLEMENTED
    assert call.details.startswith("unsupported_capability: ")
    assert "live streams" in call.details
    assert call.responses == []
    _untouched(files_only)


# @spec ING-GRPC-035
async def test_a_silent_client_is_refused_without_a_message(files_only) -> None:
    """The refusal reads nothing, so it does not wait for the client."""
    call = StreamingCall(files_only.servicer, files_only.clock)
    await call.wait()
    assert call.status is grpc.StatusCode.UNIMPLEMENTED
    _untouched(files_only)


# @spec ING-EP-117, ING-NIMWS-033
async def test_realtime_sends_one_error_and_closes_1008(files_only) -> None:
    client = RealtimeClient(files_only.app, files_only.clock)
    assert await client.connect()
    events = await client.outcome()
    assert [event["type"] for event in events if "error" in event] == ["error"]
    assert "conversation.created" not in client.types()
    assert error_code(events[0]) == "unsupported_capability"
    assert "live streams" in events[0]["error"]["message"]
    assert client.ws.close_code == 1008
    _untouched(files_only)


# @spec ING-NIMWS-033
@pytest.mark.parametrize("reason", ["draining", "closed"])
async def test_the_refusal_does_not_depend_on_admission(
    files_only, reason
) -> None:
    """The refusal precedes the ingress cap, as the file route's does."""
    if reason == "draining":
        files_only.state.draining = True
    else:
        files_only.plugin.ingress.close()
    client = RealtimeClient(files_only.app, files_only.clock)
    assert await client.connect()
    events = await client.outcome()
    assert error_code(events[0]) == "unsupported_capability"
    assert client.ws.close_code == 1008


# @spec ING-EP-117
async def test_files_are_served_before_and_after_a_refused_stream(
    files_only,
) -> None:
    request = recognize_request(pcm16_bytes(pcm16_sine(0.1)))
    for _ in range(2):
        outcome = await recognize(files_only.servicer, request)
        assert outcome.status is grpc.StatusCode.OK, outcome.details
        assert await _file_status(files_only) == 200
        call = StreamingCall(
            files_only.servicer, files_only.clock, messages=[config_request()]
        )
        await call.wait()
        assert call.status is grpc.StatusCode.UNIMPLEMENTED


# @spec ING-GRPC-014
async def test_only_offline_entries_are_listed(files_only) -> None:
    response = await files_only.servicer.GetRivaSpeechRecognitionConfig(
        config_rpc_request(), None
    )
    kinds = [entry.parameters["type"] for entry in response.model_config]
    assert kinds == ["offline"] * len(files_only.factory.locales)


# @spec ING-EP-117, ING-EP-065, ING-EP-080
async def test_health_and_readiness_are_those_of_a_serving_plugin(
    files_only,
) -> None:
    """Health of the listener over its real port, and the readiness route."""
    from grpc_health.v1 import health_pb2, health_pb2_grpc

    address = files_only.plugin.config.grpc_bind
    async with grpc.aio.insecure_channel(address) as channel:
        stub = health_pb2_grpc.HealthStub(channel)
        answer = await stub.Check(health_pb2.HealthCheckRequest(), timeout=5)
    assert answer.status == health_pb2.HealthCheckResponse.SERVING
    async with http_client(files_only.app) as client:
        ready = await client.get("/plugins/riva/v1/health/ready")
    assert ready.status_code == 200


# @spec ING-EP-117
async def test_a_refused_stream_asks_for_nothing(clock, monkeypatch) -> None:
    """The frontend refuses by itself: no admission, no ``open``."""
    asked: list[str] = []

    class FilesOnlyFactory(FakeSessionFactory):
        def open(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            asked.append("open")
            return super().open(*args, **kwargs)

    async with serving(
        clock=clock,
        factory=FilesOnlyFactory(clock=clock),
        tasks=FILES_ONLY,
        options=riva_options(),
    ) as served:
        admit = served.plugin.ingress.try_admit

        def try_admit(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            asked.append("try_admit")
            return admit(*args, **kwargs)

        monkeypatch.setattr(served.plugin.ingress, "try_admit", try_admit)
        call = StreamingCall(
            served.servicer, served.clock, messages=[config_request()]
        )
        await call.wait()
        assert call.status is grpc.StatusCode.UNIMPLEMENTED
        client = RealtimeClient(served.app, served.clock)
        assert await client.connect()
        await client.outcome()
        assert client.ws.close_code == 1008
    assert asked == []
