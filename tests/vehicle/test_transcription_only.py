"""``init_state`` on a server whose tasks have ``transcription`` only.

Core loads the frontend there since it declares both speech tasks. When a
session factory accepts the model, complete files are served. When none does
(a Whisper server that names ``riva_frontend`` in ``VLLM_PLUGINS``), the
server starts as it does without the frontend: the frontend turns itself off
with one warning.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest
from support.app import (
    PLUGIN_BASE,
    PLUGIN_PREFIX,
    RouteAddingPlugin,
    all_routes,
    build_app,
    core_app,
    http_client,
    plugins_ready,
    serve_plugin,
)
from support.state import make_args

FILES_ONLY = ("transcription",)
LOGGER = "vllm_riva_frontend.lifecycle"


@pytest.fixture(autouse=True)
def _no_ambient_api_key(monkeypatch) -> None:
    """``VLLM_API_KEY`` from the shell must not configure a key here."""
    monkeypatch.delenv("VLLM_API_KEY", raising=False)


def _declines(engine_client: Any, model_config: Any) -> None:
    """A model plugin's constructor on a model that is not its own."""
    return


def _warnings(caplog: Any) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == LOGGER and record.levelno >= logging.WARNING
    ]


async def _inactive(helpers, clock, **kw: Any) -> Any:
    plugin = helpers.make_frontend(clock, factories={"nemotron": _declines})
    engine = helpers.engine_with(tasks=FILES_ONLY, **kw.pop("engine", {}))
    return await serve_plugin(plugin, engine, tasks=FILES_ONLY, **kw)


# @spec ING-EP-118
async def test_a_model_no_factory_serves_leaves_the_server_as_without_us(
    clock, helpers, caplog
) -> None:
    with caplog.at_level(logging.INFO, logger=LOGGER):
        served = await _inactive(helpers, clock)
    try:
        assert served.plugin.active is False
        (warning,) = _warnings(caplog)
        assert "riva_frontend" in warning
        assert "nemotron" in warning  # the entry points that declined
        assert "\n" not in warning
        # No listener, no task, no session factory.
        assert served.plugin.server is None
        assert served.plugin.fault_collector is None
        assert served.plugin.factory is None
        # Core's readiness is not held down, and the namespace is empty.
        assert plugins_ready(served.state) is True
        paths = [row[1] for row in all_routes(served.app)]
        assert not [p for p in paths if p.startswith(PLUGIN_BASE)]
        async with http_client(served.app) as client:
            for path in ("health/ready", "version"):
                answer = await client.get(f"{PLUGIN_PREFIX}/{path}")
                assert answer.status_code == 404
    finally:
        await served.stop()


# @spec ING-EP-118
async def test_an_inactive_frontend_drains_and_stops_at_once(
    clock, helpers
) -> None:
    served = await _inactive(helpers, clock)
    await served.plugin.drain(served.state, 60.0)
    await served.stop()
    assert served.plugin.draining is False
    assert served.plugin.torn_down is False  # ``stop`` had nothing to end


# @spec ING-EP-118, ING-EP-091
@pytest.mark.parametrize("path", ["", PLUGIN_BASE])
async def test_a_mount_over_our_routes_does_not_stop_such_a_server(
    clock, helpers, caplog, path
) -> None:
    """The collision is the frontend's concern only where it serves."""
    earlier = RouteAddingPlugin("earlier", mounts=[path])
    plugin = helpers.make_frontend(clock, factories={"nemotron": _declines})
    engine = helpers.engine_with(tasks=FILES_ONLY)
    app = build_app([earlier, plugin], supported_tasks=FILES_ONLY)
    before = all_routes(app)
    state = helpers.prepare_state(app, engine)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        await helpers.run_init(app, engine, state)
    assert plugin.active is False
    assert len(_warnings(caplog)) == 1
    assert all_routes(app) == before
    assert ("mount", path) in [row[:2] for row in before]


# @spec ING-EP-091, ING-EP-069
async def test_a_collision_fails_a_server_whose_files_we_serve(
    clock, helpers, fake_factory
) -> None:
    from vllm_riva_frontend.lifecycle import StartupError

    earlier = RouteAddingPlugin("earlier", mounts=[PLUGIN_BASE])
    plugin = helpers.make_frontend(
        clock, factories={"nemotron": fake_factory.constructor}
    )
    engine = helpers.engine_with(tasks=FILES_ONLY)
    app = build_app([earlier, plugin], supported_tasks=FILES_ONLY)
    state = helpers.prepare_state(app, engine)
    with pytest.raises(StartupError) as info:
        await helpers.run_init(app, engine, state)
    assert helpers.mentions(info.value.failures, PLUGIN_PREFIX, "collides")
    assert fake_factory.names("factory").count("teardown_all") == 1
    assert plugin.factory is None


# @spec ING-EP-118
async def test_no_other_startup_check_can_fail_such_a_server(
    clock, helpers
) -> None:
    """Settings the frontend could not work with are core's to accept."""
    served = await _inactive(
        helpers,
        clock,
        args=make_args(api_server_count=4),
        engine=dict(data_parallel_size=2, num_gpu_blocks=None),
        models=SimpleNamespace(model_name=lambda: ""),
    )
    assert served.plugin.active is False
    await served.stop()


# @spec ING-EP-118
async def test_core_routes_are_left_as_core_built_them(clock, helpers) -> None:
    plugin = helpers.make_frontend(clock, factories={"nemotron": _declines})
    engine = helpers.engine_with(tasks=FILES_ONLY)
    app = build_app([plugin], supported_tasks=FILES_ONLY)
    before = [r for r in all_routes(app) if not r[1].startswith(PLUGIN_BASE)]
    state = helpers.prepare_state(app, engine)
    await helpers.run_init(app, engine, state)
    assert all_routes(app) == before
    assert {row[1] for row in before} <= {
        row[1] for row in all_routes(core_app(FILES_ONLY))
    }


# @spec ING-EP-118, ING-CORE-017
async def test_a_named_factory_that_declines_still_fails(
    clock, helpers
) -> None:
    from vllm_riva_frontend.lifecycle import StartupError

    plugin = helpers.make_frontend(clock, factories={"nemotron": _declines})
    engine = helpers.engine_with(
        tasks=FILES_ONLY, options={"session_factory": "nemotron"}
    )
    with pytest.raises(StartupError) as info:
        await helpers.initialize(plugin, engine, tasks=FILES_ONLY)
    assert helpers.mentions(info.value.failures, "nemotron", "does not serve")


# @spec ING-EP-118, ING-CORE-012
async def test_a_constructor_that_raises_still_fails(clock, helpers) -> None:
    from vllm_riva_frontend.lifecycle import StartupError

    def broken(engine_client: Any, model_config: Any) -> Any:
        raise RuntimeError("the engine client has no such call")

    plugin = helpers.make_frontend(clock, factories={"broken": broken})
    engine = helpers.engine_with(tasks=FILES_ONLY)
    with pytest.raises(StartupError) as info:
        await helpers.initialize(plugin, engine, tasks=FILES_ONLY)
    assert helpers.mentions(info.value.failures, "broken", "no such call")


# @spec ING-EP-118
@pytest.mark.parametrize(
    "tasks", [("realtime",), ("transcription", "realtime")]
)
async def test_a_streaming_server_without_a_factory_still_fails(
    clock, helpers, tasks
) -> None:
    from vllm_riva_frontend.lifecycle import StartupError

    plugin = helpers.make_frontend(clock, factories={"nemotron": _declines})
    engine = helpers.engine_with(tasks=tasks)
    with pytest.raises(StartupError) as info:
        await helpers.initialize(plugin, engine, tasks=tasks)
    assert helpers.mentions(info.value.failures, "nemotron")


# @spec ING-EP-117, ING-EP-068, ING-EP-069
async def test_a_later_check_that_fails_settles_the_factory(
    clock, helpers, fake_factory
) -> None:
    """Discovery comes first there, so a later failure has it to settle."""
    from vllm_riva_frontend.lifecycle import StartupError

    plugin = helpers.make_frontend(
        clock, factories={"nemotron": fake_factory.constructor}
    )
    engine = helpers.engine_with(tasks=FILES_ONLY)
    with pytest.raises(StartupError) as info:
        await serve_plugin(
            plugin,
            engine,
            tasks=FILES_ONLY,
            args=make_args(api_server_count=2),
            start=False,
        )
    assert helpers.mentions(info.value.failures, "api_server_count")
    assert fake_factory.names("factory").count("teardown_all") == 1
    assert plugin.factory is None
    assert plugin.servicer is None
