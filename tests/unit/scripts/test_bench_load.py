"""The load simulation scripts: ``scripts/bench/bridge_load_sim.py`` (offline) and ``agent_load.py``.

The offline simulation runs at a small scale so a change that breaks it, or the simulator it drives,
shows up in the default suite; its timings are not asserted, since a shared test machine says nothing
about capacity. ``agent_load.py`` is tested with a stand-in for the scenario runner: no AWS call.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from scripts.bench import agent_load as al
from scripts.bench import bridge_load_sim as sim

# --------------------------------------------------------------------------- bridge_load_sim


def test_a_small_simulation_connects_every_call_and_writes_a_summary_without_text(tmp_path) -> None:
    result = sim.main(["--levels", "3", "--period", "0.6", "--duration", "1.5", "--ramp", "0.3", "--chunks", "3",
                       "--chunk-delay", "0.01", "--label", "smoke", "--out", str(tmp_path)])
    (row,) = result["levels"]
    assert row["calls"] == 3 and row["errors"] == 0 and row["turns"] > 0
    assert row["cpu_ms_per_turn"] > 0 and row["peak_rss_mb"] > 0
    (path,) = tmp_path.glob("bridge_load_sim-smoke-*.json")
    written = json.loads(path.read_text())
    assert written["conditions"]["agent"].startswith("scripted")
    assert "balance" not in path.read_text()  # the prompt the callers speak is not in the result


def test_every_simulated_hang_up_ends_the_bridge_session_like_the_app_does(monkeypatch) -> None:
    from tac_bridge.bridge import Bridge

    ended: list[str] = []
    real = Bridge.session_end

    def record(self, call_sid, reason, close_code=None):
        ended.append(call_sid)
        return real(self, call_sid, reason, close_code)

    monkeypatch.setattr(Bridge, "session_end", record)
    sim.main(["--levels", "3", "--period", "0.4", "--duration", "1", "--ramp", "0.1", "--chunks", "2",
              "--chunk-delay", "0.01", "--no-write"])
    # Without it the call's silence timer outlives the call and sends to a closed socket.
    assert len(ended) == 3 and len(set(ended)) == 3


def test_no_write_leaves_the_output_folder_empty(tmp_path) -> None:
    sim.main(["--levels", "1", "--period", "0.5", "--duration", "1", "--ramp", "0.1", "--chunks", "2",
              "--chunk-delay", "0.01", "--no-write", "--out", str(tmp_path)])
    assert list(tmp_path.iterdir()) == []


@given(st.lists(st.floats(min_value=0, max_value=1e6, allow_nan=False), min_size=1, max_size=200),
       st.floats(min_value=0, max_value=100), st.floats(min_value=0, max_value=100))
def test_percentile_stays_inside_the_samples_and_never_falls_as_p_rises(xs: list[float], p: float, q: float) -> None:
    lo, hi = sorted((p, q))
    a, b = sim.percentile(xs, lo), sim.percentile(xs, hi)
    assert min(xs) <= a <= b <= max(xs)


def test_percentile_of_no_samples_is_zero() -> None:
    assert sim.percentile([], 99) == 0.0
    assert al.percentile([], 99) is None


# --------------------------------------------------------------------------- agent_load


def _scenario(response: float, hops: int = 1) -> dict[str, Any]:
    return {"steps": [{"response_s": response, "hops": [{}] * hops}]}


def test_a_level_counts_steps_hops_and_errors_by_kind(monkeypatch) -> None:
    calls = {"n": 0}

    async def fake_run_scenario(agent, warm, name, steps, **kw):
        calls["n"] += 1
        if calls["n"] % 4 == 0:
            raise RuntimeError("ThrottlingException: Too many requests")
        if calls["n"] % 5 == 0:
            return {"steps": [{"error": "no pending handoff call to answer"}]}
        return _scenario(1.0 + calls["n"] / 100, hops=2)

    monkeypatch.setattr(al.ab, "run_scenario", fake_run_scenario)
    row = asyncio.run(al.run_level(object(), None, 4, rounds=3, think_s=0.0, settle_s=0.0))
    assert row["concurrent"] == 4 and row["scenarios"] == 12
    assert row["steps_ok"] + row["errors"] == 12
    assert row["model_hops"] == 2 * row["steps_ok"]
    assert row["errors"] >= 3 and any("Throttling" in k for k in row["error_kinds"])
    assert row["response_s_p50"] is not None and row["cpu_util_one_core"] >= 0


def test_the_scenario_mix_names_real_agent_bench_scenarios() -> None:
    assert set(al.MIX) <= set(al.ab.SCENARIOS)


def test_a_run_above_the_scenario_cap_needs_allow_large() -> None:
    assert al.plan([1, 5], 3, allow_large=False) == 18
    with pytest.raises(SystemExit, match="allow-large"):
        al.plan([100, 100], 3, allow_large=False)
    assert al.plan([100, 100], 3, allow_large=True) == 600


def test_the_parser_keeps_the_bridges_caching_default_and_agent_bench_flags() -> None:
    args = al.build_parser().parse_args(["--model-id", "m", "--levels", "2", "--no-write"])
    assert args.prompt_caching == "on" and args.model_id == "m" and args.levels == "2" and args.no_write


def test_the_run_starts_the_agent_as_the_bridge_does_before_the_first_level(monkeypatch) -> None:
    order: list[str] = []

    async def start_agent(factory, args):
        assert factory is al.ab.make_strands
        order.append("start_agent")
        return object(), None, {"model_id": "m", "max_tokens": 1, "thinking": "off", "text_release": "message",
                                "prompt_caching": True}

    async def run_level(agent, warm, n, **kw):
        order.append(f"level:{n}")
        return {"steps_ok": 1, "errors": 0}

    monkeypatch.setattr(al.ab, "start_agent", start_agent)
    monkeypatch.setattr(al, "run_level", run_level)
    monkeypatch.setattr(al, "install_io_executor", lambda loop, n: order.append("pool"))
    args = al.build_parser().parse_args(["--model-id", "m", "--levels", "2,3", "--no-write"])
    asyncio.run(al._run(args, [2, 3]))
    assert order == ["pool", "start_agent", "level:2", "level:3"]


def test_a_caller_keeps_one_session_for_each_group_of_scenarios_per_call(monkeypatch) -> None:
    seen: list[str | None] = []
    count = {"n": 0}

    async def fake_run_scenario(agent, warm, name, steps, *, session_id=None, **kw):
        seen.append(session_id)
        if session_id is None:
            count["n"] += 1
        return {"session": session_id or f"s{count['n']}", **_scenario(1.0)}

    monkeypatch.setattr(al.ab, "run_scenario", fake_run_scenario)
    row = asyncio.run(al.run_level(object(), None, 1, rounds=5, think_s=0.0, settle_s=0.0, per_call=2))
    assert seen == [None, "s1", None, "s2", None]
    assert row["scenarios"] == 5 and row["sessions"] == 3


def test_scenarios_per_call_below_one_is_refused() -> None:
    with pytest.raises(SystemExit, match="at least 1"):
        al.main(["--model-id", "m", "--levels", "1", "--scenarios-per-call", "0", "--no-write"])
