"""Properties of the healthy-peer gate on the planned-stop hand-over, over generated pass sequences.

Each example gives the outcome of the check at every pass: a target list (this task and others,
each with a health state, so a pass may find a peer or not) or a failure, or a pass with nothing
pending. For any such sequence:

* a pass hands over if and only if the check failed, or another target is ``healthy`` and, when
  the start wait was given a ``STOPPED`` read less than ``own_wait_s`` ago, this task's own target
  is ``draining`` or not listed (no start wait, or one longer ago: the own target is not looked
  at); a deferred pass returns a count above 0, so the watch repeats it, and calls ``on_defer``;
* a pass with nothing pending returns 0 and hands nothing over; while the bridge's at-once
  hand-over is closed (modelled: a pass that hands over opens it, ``on_defer`` closes it) it makes
  no check and logs nothing; while it is open it checks, calls ``on_defer`` if the check finds no
  peer or the own target not yet draining, and keeps it open on a peer or a failed check;
* the first pass that hands over is passed on with ``repeat=False``, every later one with ``True``;
* ``stop_handover_deferred`` is logged exactly at the passes that turn to "no peer" or to "not
  draining", ``peer_check_unavailable`` exactly at those that turn to "failed", and
  ``stop_handover_resumed`` exactly at a peer right after a deferral: once per change;
* no log line carries an address or a failure's message.

Before the first pass, over generated sequences of this task's own target state (or a failed
check) at each poll of the start wait:

* the first pass starts at the first of: the own target ``draining`` or no longer listed, or the
  longest wait after the ``STOPPED`` read; with a check failing first, the settle time after it;
* ``stop_handover_deferred`` with ``reason="not_draining"`` is logged once if the wait saw the own
  target in any other state, ``peer_check_unavailable`` once if a check failed, and a first pass
  that then hands over logs ``stop_handover_resumed`` exactly when the wait ended on a deferral.

And for the drain's end (``stop_pass_deadline``, as the watch's wiring uses it): every deadline is
within the pass's budget and leaves it at least the send reserve; without the drain length it is
the whole budget. With the drain length known and the drain end taken from the stop record
(``drain_end_of``), for any decision time, drain length, clock offset between ECS and the task
within the margin, gap between the decision and the drain's start, and detection delay: no pass
that starts at least the send reserve before the real drain end (drain start + ``BRIDGE_DRAIN_S``)
less the margin has a later deadline than that, plus the amount the task's clock is behind ECS's
(so never past the real drain end); a non-finite decision time or one older than the
drain gives an unknown drain end.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tac_bridge.bridge import DRAIN_MARGIN_S, RELOCATE_SEND_RESERVE_S, stop_pass_deadline
from tac_bridge.peer_check import OWN_WAIT_S as GATE_OWN_WAIT_S
from tac_bridge.peer_check import DEFERRED_LEFT, OWN_ABSENT, PeerGatedHandOver, PeerState, evaluate
from tests.logutil import lines, text_of

OWN = "10.0.2.106"
MARKER = "failure-marker-5d1e"
STATES = ["healthy", "unhealthy", "draining", "initial", "unused", "unavailable"]

other_ip = st.integers(1, 250).map(lambda n: f"10.0.9.{n}")
target = st.tuples(st.one_of(st.just(OWN), other_ip), st.sampled_from(STATES))
#: One pass: a target list, or None for a failed check.
pass_outcome = st.one_of(st.none(), st.lists(target, max_size=4))


class Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def descriptions(targets: list[tuple[str, str]]) -> list[dict[str, Any]]:
    return [{"Target": {"Id": ip, "Port": 8080}, "TargetHealth": {"State": state}} for ip, state in targets]


#: When the start wait was given its ``STOPPED`` read: never called, just now (within the own
#: wait), or longer ago than the own wait.
STARTS = ["none", "within", "past"]


@settings(max_examples=200, deadline=None)
@given(outcomes=st.lists(st.tuples(st.booleans(), pass_outcome), min_size=1, max_size=10),
       left=st.integers(0, 3), start=st.sampled_from(STARTS))
def test_a_pass_hands_over_iff_the_check_failed_or_a_peer_is_healthy_and_this_task_drains_and_logs_once_per_change(
        outcomes: list[tuple[bool, list[tuple[str, str]] | None]], left: int, start: str) -> None:
    """Each pass: whether a session is pending, and what a check would find. The bridge's at-once
    hand-over is modelled: a run (a pass that hands over) opens it, ``on_defer`` closes it."""
    current: list[list[tuple[str, str]] | None] = [None]
    checks = [0]
    pending = [0]
    is_open = [False]
    deferred: list[int] = []

    async def check() -> PeerState:
        checks[0] += 1
        targets = current[0]
        if targets is None:
            raise RuntimeError(MARKER + OWN)
        return evaluate(descriptions(targets), OWN)

    handed: list[bool] = []

    async def hand_over(*, repeat: bool) -> int:
        handed.append(repeat)
        is_open[0] = True  # the run opens the at-once hand-over
        return left

    def on_defer() -> None:
        deferred.append(len(results))
        is_open[0] = False

    logger = logging.getLogger("tac_bridge.peer_check")
    capture = Capture()
    old_level = logger.level
    logger.addHandler(capture)
    logger.setLevel(logging.DEBUG)
    gate = PeerGatedHandOver(hand_over, check, pending=lambda: pending[0], on_defer=on_defer,
                             is_open=lambda: is_open[0])
    if start != "none":
        # Nothing pending: the wait returns at once, reading nothing, and keeps the time.
        asyncio.run(gate.wait_to_start(time.monotonic() - (0.0 if start == "within" else GATE_OWN_WAIT_S + 1.0)))
    results: list[int] = []
    logged: list[tuple[int, str]] = []
    expected_results: list[int] = []
    expect_handed = 0
    expected_deferred: list[int] = []
    expected_checks = 0
    model_open = False
    last: str | None = None
    try:
        for i, (has_pending, targets) in enumerate(outcomes):
            before = len(capture.records)
            pending[0] = int(has_pending)
            current[0] = targets
            checked = has_pending or model_open
            results.append(asyncio.run(gate(repeat=i > 0)))
            logged += [(i, lines([r], "tac_bridge.peer_check")[0]["event"])
                                for r in capture.records[before:]]
            if not checked:  # nothing pending, hand-over closed: no check, no line, nothing called
                expected_results.append(0)
                assert [e for j, e in logged if j == i] == []
                continue
            expected_checks += 1
            own = next((state for ip, state in targets if ip == OWN), "absent") if targets is not None else None
            if targets is None:
                outcome = "unavailable"
            elif start == "within" and own not in ("draining", "absent"):
                outcome = "not_draining"
            elif any(ip != OWN and state == "healthy" for ip, state in targets):
                outcome = "peer"
            else:
                outcome = "no_peer"
            deferral = outcome in ("no_peer", "not_draining")
            if deferral:
                expected_deferred.append(i)
                model_open = False
            if has_pending:
                expected_results.append(DEFERRED_LEFT if deferral else left)
                if not deferral:
                    expect_handed += 1
                    model_open = True
            else:  # checked with nothing pending: hands nothing over; a failed check keeps it open
                expected_results.append(0)
            want = None
            if outcome != last:
                want = {"no_peer": "stop_handover_deferred", "not_draining": "stop_handover_deferred",
                        "unavailable": "peer_check_unavailable"}.get(outcome)
                if outcome == "peer" and last in ("no_peer", "not_draining"):
                    want = "stop_handover_resumed"
            assert [e for j, e in logged if j == i] == ([want] if want else []), (i, outcome, last)
            last = outcome
            assert is_open[0] == model_open
    finally:
        logger.removeHandler(capture)
        logger.setLevel(old_level)

    assert results == expected_results
    assert deferred == expected_deferred
    assert checks[0] == expected_checks
    assert DEFERRED_LEFT > 0
    assert handed == ([False] + [True] * (expect_handed - 1) if expect_handed else [])
    text = text_of(capture.records)
    assert MARKER not in text and OWN not in text and "10.0.9." not in text


# --------------------------------------------------------------------------- the first pass's start

POLL_S = 0.004
OWN_WAIT_S = 0.06
FALLBACK_S = 0.03
#: Real-clock slack for a return after its due time (a busy test worker).
SLACK_S = 0.05
NOT_READY = ["healthy", "initial", "unhealthy", "unused", "unavailable"]
#: What ends the start wait: the own target draining, no longer listed, a failed check, or nothing
#: (the own target never drains: the longest wait ends it).
ENDINGS = ["draining", "absent", "failure", "never"]


@settings(max_examples=60, deadline=None)
@given(before=st.lists(st.sampled_from(NOT_READY), max_size=5), ending=st.sampled_from(ENDINGS),
       peer_after=st.booleans(), loop=st.sampled_from(["asyncio", "uvloop"]))
def test_the_first_pass_starts_when_the_own_target_drains_or_at_the_longest_wait_or_the_settle_time(
        before: list[str], ending: str, peer_after: bool, loop: str) -> None:
    script: list[str] = [*before, ending] if ending != "never" else list(before or ["healthy"])
    checks: list[float] = []

    async def check() -> PeerState:
        checks.append(time.monotonic())
        own = script.pop(0) if len(script) > 1 else script[0]  # the last state repeats
        if own == "failure":
            raise RuntimeError(MARKER + OWN)
        targets = [(OWN, own)] if own != "absent" else []
        targets.append(("10.0.9.1", "healthy" if peer_after else "draining"))
        state = evaluate(descriptions(targets), OWN)
        assert state.own == (OWN_ABSENT if own == "absent" else own)
        return state

    async def hand_over(*, repeat: bool) -> int:
        return 0

    own_wait_s = OWN_WAIT_S if ending == "never" else 2.0  # the longest wait only where it is the end
    gate = PeerGatedHandOver(hand_over, check, poll_s=POLL_S, own_wait_s=own_wait_s, fallback_s=FALLBACK_S)
    logger = logging.getLogger("tac_bridge.peer_check")
    capture = Capture()
    old_level = logger.level
    logger.addHandler(capture)
    logger.setLevel(logging.DEBUG)

    async def go() -> tuple[float, float, int]:
        seen_at = time.monotonic()
        await gate.wait_to_start(seen_at)
        returned = time.monotonic()
        checks_in_wait = len(checks)
        if ending == "failure":
            script[:] = ["draining"]  # the check works again for the first pass
        await gate(repeat=False)
        return seen_at, returned, checks_in_wait

    try:
        factory = asyncio.new_event_loop
        if loop == "uvloop":
            import uvloop

            factory = uvloop.new_event_loop
        with asyncio.Runner(loop_factory=factory) as runner:
            seen_at, returned, in_wait = runner.run(go())
    finally:
        logger.removeHandler(capture)
        logger.setLevel(old_level)

    if ending in ("draining", "absent"):
        assert in_wait == len(before) + 1  # it ends on the check that saw it, not later
        assert checks[in_wait - 1] <= returned < checks[in_wait - 1] + SLACK_S
    elif ending == "failure":
        assert in_wait == len(before) + 1
        assert seen_at + FALLBACK_S <= returned < max(seen_at + FALLBACK_S, checks[in_wait - 1]) + SLACK_S
    else:
        assert seen_at + OWN_WAIT_S <= returned < seen_at + OWN_WAIT_S + SLACK_S
        assert all(t < seen_at + OWN_WAIT_S for t in checks[:in_wait])
    # Polls are timed from each check's start; the fake records its time a moment into the call.
    assert all(b - a >= POLL_S - 0.001 for a, b in zip(checks[:in_wait], checks[1:in_wait], strict=False))
    events = [lines([r], "tac_bridge.peer_check")[0] for r in capture.records]
    deferred_wait = bool(before) or ending == "never"
    want: list[tuple[str, str | None]] = []
    if deferred_wait:
        want.append(("stop_handover_deferred", "not_draining"))
    if ending == "failure":
        want.append(("peer_check_unavailable", None))
    if not peer_after:
        want.append(("stop_handover_deferred", "no_peer"))
    elif deferred_wait and ending != "failure":
        want.append(("stop_handover_resumed", "peer_healthy"))
    assert [(e["event"], e.get("reason")) for e in events] == want
    text = text_of(capture.records)
    assert MARKER not in text and OWN not in text and "10.0.9." not in text


# --------------------------------------------------------------------------- the drain's end


@settings(max_examples=300, deadline=None)
@given(now=st.floats(0, 10_000), budget=st.floats(0, 120), drain_left=st.one_of(st.none(), st.floats(-60, 600)))
def test_no_pass_deadline_is_later_than_the_drain_end_less_the_margin(
        now: float, budget: float, drain_left: float | None) -> None:
    drain_end = None if drain_left is None else now + drain_left
    deadline = stop_pass_deadline(now, budget, drain_end)
    assert deadline <= now + budget  # never beyond the pass's own budget
    if drain_end is None:
        assert deadline == now + budget
        return
    assert deadline >= now + min(budget, RELOCATE_SEND_RESERVE_S) - 1e-9  # the send is still tried
    if now + RELOCATE_SEND_RESERVE_S <= drain_end - DRAIN_MARGIN_S:
        assert deadline <= drain_end - DRAIN_MARGIN_S


@settings(max_examples=300, deadline=None)
@given(drain_s=st.integers(0, 900), skew=st.floats(-DRAIN_MARGIN_S, DRAIN_MARGIN_S),
       drain_gap=st.floats(0, 60), delay=st.floats(0, 1000))
def test_the_drain_end_from_the_record_is_never_later_than_the_real_one_less_the_margin(
        drain_s: int, skew: float, drain_gap: float, delay: float) -> None:
    """Times on ECS's clock from the decision (0): the drain starts ``drain_gap`` later and ends
    ``drain_s`` after that; the task reads the record ``delay`` after the decision on a clock
    ``skew`` ahead of ECS's (within the margin; both are NTP-synchronised)."""
    pytest.importorskip("tac")
    from tac_bridge.app import drain_end_of

    decision = 1_765_984_550.7  # the record's ``stopping_at``, ECS's clock
    seen_at = 5_000.0  # the task's monotonic clock at the read
    now_epoch = decision + delay + skew  # the task's wall clock at the read
    drain_end, reason = drain_end_of(seen_at, decision, drain_s, now_epoch)
    if now_epoch - decision > drain_s:
        assert (drain_end, reason) == (None, "stale_record")
        return
    assert reason is None and drain_end is not None
    real_end = seen_at + (drain_gap + drain_s - delay)  # the real drain end on the task's monotonic clock
    for started in (seen_at, seen_at + (real_end - seen_at) / 2, real_end - DRAIN_MARGIN_S - RELOCATE_SEND_RESERVE_S):
        for budget in (RELOCATE_SEND_RESERVE_S, 30.0, 90.0):
            deadline = stop_pass_deadline(started, budget, drain_end)
            if started + RELOCATE_SEND_RESERVE_S <= real_end - DRAIN_MARGIN_S:
                # A task clock behind ECS's moves the estimate later by the offset, which the
                # margin absorbs: never past the real drain end.
                assert deadline <= real_end - DRAIN_MARGIN_S + max(0.0, -skew) + 1e-6
                assert deadline <= real_end + 1e-6
            assert deadline <= started + budget


@settings(max_examples=100, deadline=None)
@given(stopping_at=st.one_of(st.sampled_from([math.nan, math.inf, -math.inf]),
                             st.floats(0, 2e9, allow_nan=False)),
       drain_s=st.integers(0, 900), now_epoch=st.floats(0, 2e9))
def test_a_non_finite_or_stale_decision_time_gives_an_unknown_drain_end(
        stopping_at: float, drain_s: int, now_epoch: float) -> None:
    pytest.importorskip("tac")
    from tac_bridge.app import drain_end_of

    drain_end, reason = drain_end_of(100.0, stopping_at, drain_s, now_epoch)
    if not math.isfinite(stopping_at):
        assert (drain_end, reason) == (None, "no_stop_time")
    elif stopping_at + drain_s < now_epoch:
        assert (drain_end, reason) == (None, "stale_record")
    else:
        assert reason is None and drain_end == 100.0 + (stopping_at + drain_s - now_epoch)


@settings(max_examples=60, deadline=None)
@given(drain_s=st.integers(0, 900), age=st.floats(-5, 1000), seen_ago=st.floats(0, 100))
def test_the_watchs_passes_end_before_the_drain_counted_from_the_records_decision(
        drain_s: int, age: float, seen_ago: float) -> None:
    pytest.importorskip("tac")
    from tac_bridge.app import stop_watch_from_env
    from tac_bridge.serve import RELOCATE_BUDGET_S

    deadlines: list[float] = []
    stopping: list[float | None] = []

    class FakeBridge:
        async def relocate_all(self, deadline: float, *, trigger: str = "stop_signal",
                               repeat: bool = False) -> Any:
            deadlines.append(deadline)
            return SimpleNamespace(remaining=0)

        def relocate_remaining(self) -> int:
            return 1

        def mark_stopping(self, drain_end: float | None = None) -> None:
            stopping.append(drain_end)

        def pause_handover(self) -> None:
            pass

        def handover_open(self) -> bool:
            return False

        def stop_signal_running(self) -> bool:
            return False

        def stop_pass_deadline(self, budget: float) -> float:
            return stop_pass_deadline(time.monotonic(), budget, stopping[-1])

    bridge: Any = FakeBridge()
    watch = stop_watch_from_env({"ECS_CONTAINER_METADATA_URI_V4": "http://169.254.170.2/v4/x",
                                 "OWLBANK_TABLE_BRIDGESTOPS": "owlbank-bridgestops",
                                 "BRIDGE_DRAIN_S": str(drain_s)}, "fargate", bridge)
    assert watch is not None and watch._on_stop_seen is not None
    seen_at = time.monotonic() - seen_ago
    # The record was read ``seen_ago`` ago, ``age`` after the decision.
    watch._on_stop_seen(seen_at, time.time() - seen_ago - age)
    started = time.monotonic()
    asyncio.run(watch._on_stop(repeat=False))
    (deadline,) = deadlines
    (drain_end,) = stopping
    assert deadline <= time.monotonic() + RELOCATE_BUDGET_S
    if age + seen_ago > drain_s + 0.01:
        assert drain_end is None
        return
    if age + seen_ago < drain_s - 0.01:
        assert drain_end is not None and abs(drain_end - (seen_at + drain_s - age)) < 0.05
        if started + RELOCATE_SEND_RESERVE_S <= drain_end - DRAIN_MARGIN_S:
            assert deadline <= drain_end - DRAIN_MARGIN_S