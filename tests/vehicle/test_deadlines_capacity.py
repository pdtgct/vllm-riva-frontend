"""The frontend's stream bounds against core, and capacity reading."""

from __future__ import annotations

import pytest

# ------------------------------------------------------- stream bounds


# @spec ING-EP-116
async def test_init_state_reads_no_engine_stream_setting(
    clock, fake_factory, helpers
) -> None:
    """An engine stream-deadline field or key changes no startup result."""
    plugin = helpers.make_frontend(
        clock, factories={"nemotron": fake_factory.constructor}
    )
    engine = helpers.engine_with(additional_config={"stream_admission": 0})
    engine.vllm_config.scheduler_config.stream_admission_timeouts = [-1]
    await helpers.initialize(plugin, engine)
    assert plugin.factory is not None
    assert not hasattr(plugin, "deadlines")


# @spec ING-EP-116, ING-EP-032
async def test_frontend_bounds_are_checked_against_no_core_setting(
    clock, fake_factory, helpers
) -> None:
    """Bounds above any former engine default start the plugin."""
    plugin = helpers.make_frontend(
        clock, factories={"nemotron": fake_factory.constructor}
    )
    engine = helpers.engine_with(
        options={
            "first_audio_timeout": 20,
            "session_idle_timeout": 90,
            "lease_call_timeout": 90,
            "session_finalization_timeout": 50,
        }
    )
    await helpers.initialize(plugin, engine)
    assert (
        plugin.config.first_audio_timeout,
        plugin.config.session_idle_timeout,
        plugin.config.lease_call_timeout,
        plugin.config.session_finalization_timeout,
    ) == (20, 90, 90, 50)


# --------------------------------------------------------------- capacity


# @spec ING-EP-030
def test_capacity_is_pages_minus_one_and_active_or_max_seqs() -> None:
    from support.fake_engine import FakeEngineClient

    from vllm_riva_frontend.config import Capacity, read_capacity

    engine = FakeEngineClient(num_gpu_blocks=17, max_num_seqs=16)
    assert read_capacity(engine.vllm_config) == Capacity(16, 16)
    engine.set_capacity(max_num_active_seqs=8)
    assert read_capacity(engine.vllm_config) == Capacity(16, 8)
    engine.set_capacity(num_gpu_blocks=129, max_num_active_seqs=None)
    assert read_capacity(engine.vllm_config) == Capacity(128, 16)


# @spec ING-EP-030
async def test_init_state_records_capacity(
    clock, fake_factory, helpers
) -> None:
    plugin = helpers.make_frontend(
        clock, factories={"nemotron": fake_factory.constructor}
    )
    engine = helpers.engine_with(
        num_gpu_blocks=33, max_num_seqs=64, max_num_active_seqs=20
    )
    await helpers.initialize(plugin, engine)
    assert (plugin.capacity.slots, plugin.capacity.active_limit) == (32, 20)


# @spec ING-EP-029
@pytest.mark.parametrize("pages", [None, 0])
async def test_unknown_page_count_fails_startup(
    clock, fake_factory, helpers, pages
) -> None:
    failures = await helpers.startup_failures(
        clock, fake_factory, num_gpu_blocks=pages
    )
    assert helpers.mentions(failures, "num_gpu_blocks")


# @spec ING-EP-029
async def test_unreadable_active_limit_fails_startup(
    clock, fake_factory, helpers
) -> None:
    from vllm_riva_frontend.lifecycle import StartupError

    plugin = helpers.make_frontend(
        clock, factories={"nemotron": fake_factory.constructor}
    )
    engine = helpers.engine_with()
    del engine.vllm_config.scheduler_config.max_num_seqs
    del engine.vllm_config.scheduler_config.max_num_active_seqs
    with pytest.raises(StartupError) as info:
        await helpers.initialize(plugin, engine)
    assert helpers.mentions(info.value.failures, "max_num_seqs")
    assert fake_factory.teardown_calls == 0
    assert not hasattr(fake_factory, "constructed_with")


# @spec ING-EP-028
async def test_data_parallel_above_one_fails_startup(
    clock, fake_factory, helpers
) -> None:
    failures = await helpers.startup_failures(
        clock, fake_factory, data_parallel_size=2
    )
    assert helpers.mentions(failures, "data_parallel")
    assert not hasattr(fake_factory, "constructed_with")
