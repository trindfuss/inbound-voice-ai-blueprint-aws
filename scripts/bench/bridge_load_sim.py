"""Bridge load simulation: how much CPU, memory and event-loop delay N concurrent calls cost the bridge's own code.

N simulated Conversation Relay calls run against the real TAC library and the bridge in this process
(the component tests' simulator, ``tests/component/test_bridge_fakes.py``). The agent is scripted: a
reply of a fixed number of text chunks, one chunk every ``--chunk-delay`` seconds, so a turn takes the
time a streamed sentence takes and the model costs nothing. Callers speak about every ``--period``
seconds. Each level holds its calls for a steady-state window and reports, over that window:

* CPU use of this process (1.0 is one core) and CPU milliseconds per turn;
* how far a turn runs past the scripted stream time (the bridge's own added delay);
* event-loop lag (how late a 20 ms timer fires), peak resident memory and errors.

What it leaves out, so its CPU figures are a floor, not a capacity: the real Strands client, Bedrock,
the Gateway and AgentCore Memory (``agent_load.py`` measures those), the bridge's DynamoDB and
journal writes (the store is in memory), the WebSocket and TLS hop, and the load balancer.

Usage (repository root; offline, nothing billed)::

    uv run python scripts/bench/bridge_load_sim.py
    uv run python scripts/bench/bridge_load_sim.py --levels 50,200,800 --period 6 --label laptop
    uv run python scripts/bench/bridge_load_sim.py --levels 5 --duration 5 --no-write

The run stops early at the first level with an error or a process above 90 % of one core. The result
file (``bridge_load_sim-<label>-<UTC>.json`` in the bench output folder) holds the conditions and one
summary per level, no text.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import random
import resource
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TAC_ANALYTICS_DISABLED", "true")

import uvloop  # noqa: E402

from tac_bridge.agent_client import TextDelta, TurnEnd  # noqa: E402
from tests import strands_parity  # noqa: E402
from tests.component import test_bridge_fakes as fakes  # noqa: E402

#: Stop at the first level whose process uses more than this share of one core.
CPU_STOP = 0.90
LAG_TICK_S = 0.02


class FastSocket(fakes.SimSocket):
    """The simulator's socket, watching only for the end of a reply (no JSON parse in the harness)."""

    def __init__(self) -> None:
        super().__init__()
        self.reply_done = asyncio.Event()

    async def send_text(self, data: str) -> None:
        if self.closed:
            raise fakes.WebSocketDisconnectError("closed")
        if '"last": true' in data or '"last":true' in data:
            self.reply_done.set()


def percentile(xs: list[float], p: float) -> float:
    """The ``p``-th percentile of ``xs`` by rank (0.0 for no samples)."""
    if not xs:
        return 0.0
    ordered = sorted(xs)
    return ordered[min(len(ordered) - 1, int(p / 100 * len(ordered)))]


async def _lag_probe(samples: list[float], stop: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    while not stop.is_set():
        t = loop.time()
        await asyncio.sleep(LAG_TICK_S)
        samples.append(max(0.0, loop.time() - t - LAG_TICK_S))


async def _call(rig: fakes.Rig, i: int, start: float, period_s: float, end_s: float,
                window: tuple[float, float], latencies: list[float], turns: list[int], errors: list[str]) -> None:
    sid = "CA" + f"{i:032d}"
    rng = random.Random(i)  # noqa: S311 - pacing jitter for a benchmark, not a secret; a caller repeats run to run
    fakes.write_call_state(rig.store, sid)
    sim = rig.sim()
    sim.socket = FastSocket()
    loop = asyncio.get_running_loop()
    try:
        await sim.connect(sid)
        while True:
            await asyncio.sleep(period_s * rng.uniform(0.6, 1.4))
            if loop.time() - start >= end_s:
                break
            sim.socket.reply_done.clear()
            t0 = loop.time()
            await sim.socket.inbound.put({"type": "prompt", "voicePrompt": "What is my balance please?",
                                          "lang": "en-US", "last": True})
            await asyncio.wait_for(sim.socket.reply_done.wait(), 30)
            t1 = loop.time()
            if window[0] <= t1 - start <= window[1]:
                latencies.append(t1 - t0)
                turns[0] += 1
        await sim.hangup()
        # The app's socket handler ends the session in a ``finally`` when the socket closes, which cancels
        # the call's silence timer; this rig drives TAC directly, so the hang-up has to do the same.
        rig.bridge.session_end(sid, "closed")
    except Exception as exc:  # noqa: BLE001 - counted and reported, the level goes on
        errors.append(f"{type(exc).__name__}: {exc}"[:160])


async def run_level(n: int, *, period_s: float, duration_s: float, chunks: int, chunk_delay_s: float,
                    ramp_s: float | None = None) -> dict[str, Any]:
    """One level: ``n`` calls connect over the ramp, speak every ``period_s``, and are measured for ``duration_s``."""
    strands_parity.reset(plain=True)  # the plain scripted agent: the Strands one shares a model script across calls
    rig = fakes.make_rig(script=[])
    reply = [TextDelta("word ") for _ in range(chunks)] + [TurnEnd("end_turn")]
    rig.agent._next_step = lambda rec: list(reply)  # noqa: SLF001 - the rig builds its own agent; every turn gets this reply
    rig.agent.delay_s = chunk_delay_s
    ramp = ramp_s if ramp_s is not None else min(10.0, 2.0 + n / 40)
    warm = ramp + period_s * 1.2  # steady state starts once every call is in and has spoken
    window = (warm, warm + duration_s)
    latencies: list[float] = []
    turns = [0]
    errors: list[str] = []
    lag: list[float] = []
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    start = loop.time()
    probe = asyncio.create_task(_lag_probe(lag, stop))
    starters = [asyncio.create_task(_staggered(i, n, ramp, rig, start, period_s, window, latencies, turns, errors))
                for i in range(n)]
    await asyncio.sleep(window[0])
    lag.clear()
    cpu0, wall0 = time.process_time(), loop.time()
    await asyncio.sleep(duration_s)
    cpu1, wall1 = time.process_time(), loop.time()
    window_lag = list(lag)
    await asyncio.gather(*starters, return_exceptions=True)
    stop.set()
    await probe
    cpu, wall = cpu1 - cpu0, wall1 - wall0
    ideal = chunks * chunk_delay_s
    return {
        "calls": n, "window_s": round(wall, 1), "turns": turns[0],
        "cpu_util_one_core": round(cpu / wall, 3),
        "cpu_ms_per_turn": round(1000 * cpu / max(1, turns[0]), 2),
        "turn_s_p50": round(percentile(latencies, 50), 3), "turn_s_p99": round(percentile(latencies, 99), 3),
        "added_ms_p50": round(1000 * (percentile(latencies, 50) - ideal), 1),
        "added_ms_p99": round(1000 * (percentile(latencies, 99) - ideal), 1),
        "loop_lag_ms_p99": round(1000 * percentile(window_lag, 99), 1),
        "loop_lag_ms_max": round(1000 * max(window_lag, default=0.0), 1),
        "peak_rss_mb": round(_peak_rss_bytes() / 1e6),
        "errors": len(errors), "error_sample": errors[:3],
    }


async def _staggered(i: int, n: int, ramp_s: float, rig: fakes.Rig, start: float, period_s: float,
                     window: tuple[float, float], latencies: list[float], turns: list[int],
                     errors: list[str]) -> None:
    await asyncio.sleep(ramp_s * i / max(1, n))
    await _call(rig, i, start, period_s, window[1], window, latencies, turns, errors)


def _peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # macOS reports bytes, Linux kilobytes


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--levels", default="10,50,100,200,400", help="concurrent calls per level, comma-separated")
    ap.add_argument("--period", type=float, default=8.0, help="mean seconds between one caller's turns (default 8)")
    ap.add_argument("--duration", type=float, default=25.0, help="steady-state window per level in seconds")
    ap.add_argument("--chunks", type=int, default=20, help="text chunks in each scripted reply")
    ap.add_argument("--chunk-delay", type=float, default=0.025, help="seconds between chunks")
    ap.add_argument("--ramp", type=float, default=None, help="seconds over which a level's calls connect (default: by size)")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default=str(ROOT / "bench" / "results"), help="results directory")
    ap.add_argument("--no-write", action="store_true", help="print the summary only")
    return ap


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    levels: list[dict[str, Any]] = []
    for n in [int(x) for x in args.levels.split(",")]:
        row = await run_level(n, period_s=args.period, duration_s=args.duration, chunks=args.chunks,
                              chunk_delay_s=args.chunk_delay, ramp_s=args.ramp)
        levels.append(row)
        print(json.dumps(row), flush=True)
        if row["errors"] or row["cpu_util_one_core"] > CPU_STOP:
            print("stopping: errors, or a process above 90 % of one core", flush=True)
            break
    return {
        "label": args.label, "at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "conditions": {"python": platform.python_version(), "uvloop": uvloop.__version__, "machine": platform.machine(),
                       "cpus": os.cpu_count(), "turn_period_s": args.period, "reply_chunks": args.chunks,
                       "chunk_delay_s": args.chunk_delay, "agent": "scripted (no model, no AWS)"},
        "levels": levels,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    result: dict[str, Any] = uvloop.run(_run(args))
    if not args.no_write:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        path = out / f"bridge_load_sim-{args.label}-{stamp}.json"
        path.write_text(json.dumps(result, indent=1))
        print(f"wrote {path}")
    return result


if __name__ == "__main__":
    main()
