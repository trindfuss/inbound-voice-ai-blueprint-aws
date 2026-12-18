"""Agent load: what N concurrent callers cost the real agent path in CPU, memory and response time.

The real ``StrandsAgentClient`` runs in this process on Bedrock, with the deployed Gateway and
AgentCore Memory, exactly as ``agent_bench.py`` builds it (same flags for the model, caching and
stack outputs). Where ``agent_bench.py`` runs scenarios one after another, this runs ``--levels``
callers at once: each runs ``--rounds`` scenarios from ``agent_bench.py``'s set (greeting, a Gateway
FAQ tool, an inline tool, a hand-off with a barge-in), pausing ``--think`` seconds between them.

Per level the result holds the response-time percentiles of the answered steps, this process's CPU use
(1.0 is one core) and CPU milliseconds per model hop, event-loop lag, peak memory and the errors by
kind (a Bedrock throttle shows up here).

The agent starts as the bridge's does (``agent_bench.start_agent``): built and prewarmed in a
worker thread, with the Gateway listed there, and the objects alive after start-up frozen before the
first level, so start-up costs don't land in the first level's stalls.

What it leaves out: the bridge's DynamoDB and journal writes, Twilio's Conversation Relay and the
WebSocket and TLS hop (``bridge_load_sim.py`` covers the bridge's own code), and ``bank_tools``
(tool results are the stubs ``agent_bench.py`` uses). The callers are busier than real ones: a model
hop every one to two seconds each, against a real caller's turn every few seconds, so read CPU per
hop, not CPU per caller.

This bills Bedrock: a few model hops per scenario, ``levels x rounds`` scenarios in all. Prompts and
tool results are synthetic and fictional. Usage (repository root; AWS credentials for the stack's
account)::

    uv run python scripts/bench/agent_load.py --levels 1,5,10,20 --rounds 3
    uv run python scripts/bench/agent_load.py --levels 5 --rounds 2 --label smoke --no-write
    uv run python scripts/bench/agent_load.py --levels 40 --rounds 3 --allow-large

The run stops at the first level where more than ``--max-error-share`` of the steps fail, so a quota
wall doesn't turn into a pile of retries. The result file (``agent_load-<label>-<UTC>.json`` in the
bench output folder) holds the model settings and one summary per level, no text.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import resource
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import agent_bench as ab  # noqa: E402
import uvloop  # noqa: E402

from tac_bridge.threads import install_io_executor, io_threads_from_env  # noqa: E402

#: The scenarios the callers cycle through, from ``agent_bench.SCENARIOS``.
MIX = ("greeting", "faq_gateway", "transactions_inline", "balance_then_bargein")
#: Without ``--allow-large``, refuse a run of more scenarios than this (each one bills model calls).
SCENARIO_CAP = 300
LAG_TICK_S = 0.02


def percentile(xs: list[float], p: float) -> float | None:
    """The ``p``-th percentile of ``xs`` by rank, or None for no samples."""
    if not xs:
        return None
    ordered = sorted(xs)
    return round(ordered[min(len(ordered) - 1, int(p / 100 * len(ordered)))], 3)


async def _lag_probe(samples: list[float], stop: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    while not stop.is_set():
        t = loop.time()
        await asyncio.sleep(LAG_TICK_S)
        samples.append(max(0.0, loop.time() - t - LAG_TICK_S))


async def _caller(agent: Any, warm: Any, idx: int, rounds: int, think_s: float, settle_s: float,
                  responses: list[float], hops: list[int], errors: Counter[str], per_call: int = 1) -> None:
    """``rounds`` scenarios, ``per_call`` of them in each session, so a call has several turns and the
    session-start rate is a real call's rather than one per scenario."""
    sid: str | None = None
    for r in range(rounds):
        name = MIX[(idx + r) % len(MIX)]
        if r % per_call == 0:
            sid = None
        try:
            out = await ab.run_scenario(agent, warm, name, ab.SCENARIOS[name], cold=False, settle_s=settle_s,
                                        session_id=sid)
            sid = out.get("session", sid)
        except Exception as exc:  # noqa: BLE001 - counted by kind, the level goes on
            errors[f"{type(exc).__name__}: {str(exc)[:70]}"] += 1
            continue
        for step in out["steps"]:
            if "error" in step:
                errors[str(step["error"])[:70]] += 1
                continue
            responses.append(step["response_s"])
            hops[0] += len(step["hops"])
        await asyncio.sleep(think_s)


def _peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # macOS reports bytes, Linux kilobytes


async def run_level(agent: Any, warm: Any, n: int, *, rounds: int, think_s: float, settle_s: float = 1.0,
                    per_call: int = 1) -> dict[str, Any]:
    """``n`` callers at once, each running ``rounds`` scenarios, ``per_call`` of them per session."""
    responses: list[float] = []
    hops = [0]
    errors: Counter[str] = Counter()
    lag: list[float] = []
    stop = asyncio.Event()
    probe = asyncio.create_task(_lag_probe(lag, stop))
    cpu0, wall0 = time.process_time(), time.perf_counter()
    await asyncio.gather(*[_caller(agent, warm, i, rounds, think_s, settle_s, responses, hops, errors, per_call)
                           for i in range(n)])
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
    stop.set()
    await probe
    return {
        "concurrent": n, "scenarios": n * rounds, "sessions": n * -(-rounds // per_call), "steps_ok": len(responses), "model_hops": hops[0],
        "errors": sum(errors.values()), "error_kinds": dict(errors.most_common(3)),
        "response_s_p50": percentile(responses, 50), "response_s_p90": percentile(responses, 90),
        "response_s_p99": percentile(responses, 99),
        "wall_s": round(wall, 1), "cpu_s": round(cpu, 2), "cpu_util_one_core": round(cpu / wall, 3),
        "cpu_ms_per_model_hop": round(1000 * cpu / max(1, hops[0]), 1),
        "loop_lag_ms_p99": round(1000 * (percentile(lag, 99) or 0.0), 1),
        "loop_lag_ms_max": round(1000 * max(lag, default=0.0), 1),
        "peak_rss_mb": round(_peak_rss_bytes() / 1e6),
    }


def build_parser() -> argparse.ArgumentParser:
    ap = ab.build_parser()  # the model, caching, stack-output and --out/--label flags of agent_bench.py
    ap.description = __doc__.split("\n")[0]
    ap.set_defaults(prompt_caching="on")  # the bridge's default, unlike agent_bench.py's
    ap.add_argument("--levels", default="1,5,10,20", help="concurrent callers per level, comma-separated")
    ap.add_argument("--rounds", type=int, default=3, help="scenarios each caller runs in a level")
    ap.add_argument("--scenarios-per-call", type=int, default=1,
                    help="scenarios a caller runs in one session before hanging up (several turns per call)")
    ap.add_argument("--think", type=float, default=4.0, help="seconds a caller pauses between scenarios")
    ap.add_argument("--max-error-share", type=float, default=0.25, help="stop a ramp above this share of failed steps")
    ap.add_argument("--allow-large", action="store_true", help=f"allow more than {SCENARIO_CAP} scenarios")
    ap.add_argument("--io-threads", type=int, default=None,
                    help="threads in the loop's default pool: the bridge's (default, from "
                         "OWLBANK_BRIDGE_IO_THREADS), a number, or 0 for Python's own size")
    ap.add_argument("--no-write", action="store_true", help="print the summary only")
    return ap


def plan(levels: list[int], rounds: int, *, allow_large: bool) -> int:
    """The scenarios a run starts; refuses a run above the cap unless allowed."""
    total = sum(levels) * rounds
    if total > SCENARIO_CAP and not allow_large:
        raise SystemExit(f"{total} scenarios would bill that many conversations; pass --allow-large to run it")
    return total


async def _run(args: argparse.Namespace, levels: list[int]) -> dict[str, Any]:
    io_threads = io_threads_from_env() if args.io_threads is None else args.io_threads
    if io_threads:
        install_io_executor(asyncio.get_running_loop(), io_threads)
    agent, warm, info = await ab.start_agent(ab.make_strands, args)
    settings = {k: info[k] for k in ("model_id", "max_tokens", "thinking", "text_release", "prompt_caching")}
    settings.update(io_threads=io_threads or "python", cpus=os.cpu_count())
    print(json.dumps(settings), flush=True)
    rows: list[dict[str, Any]] = []
    for n in levels:
        row = await run_level(agent, warm, n, rounds=args.rounds, think_s=args.think,
                              per_call=args.scenarios_per_call)
        rows.append(row)
        print(json.dumps(row), flush=True)
        total = row["steps_ok"] + row["errors"]
        if total and row["errors"] / total > args.max_error_share:
            print("stopping: the share of failed steps is above the limit", flush=True)
            break
    return {"label": args.label or "run", "at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "conditions": {"cpus": os.cpu_count(), "rounds": args.rounds, "scenarios_per_call": args.scenarios_per_call, "think_s": args.think,
                           "scenario_mix": list(MIX), "region": args.region, **settings,
                           "packages": info.get("packages")},
            "levels": rows}


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    levels = [int(x) for x in args.levels.split(",")]
    if args.scenarios_per_call < 1:
        raise SystemExit("--scenarios-per-call must be at least 1")
    plan(levels, args.rounds, allow_large=args.allow_large)
    result: dict[str, Any] = uvloop.run(_run(args, levels))
    if not args.no_write:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        path = out / f"agent_load-{args.label or 'run'}-{stamp}.json"
        path.write_text(json.dumps(result, indent=1))
        print(f"wrote {path}")
    return result


if __name__ == "__main__":
    main()
