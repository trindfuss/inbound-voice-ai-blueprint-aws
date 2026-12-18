"""Properties of the planned-stop hand-over (``Bridge.relocate_all``) over generated call states.

Each example builds a bridge holding random calls on a fake voice channel (TAC's session lookup,
stream state and send semantics: ``last: true``, then the pending hand-off's ``end``) and stops it.
Calls are idle, mid-turn (the turn holds the call's lock while it streams, as ``run_turn`` does),
holding a hand-off of their own, without a socket, or stuck (a turn that ignores cancellation),
and any call's send may raise, find its socket closed, or find it closed the first time only
(TAC sends no ``end``; the next send works). Times are scaled to milliseconds on the real loop
clock, asyncio or uvloop (whose timers can fire early).

* every call with a live socket, no pending hand-off and a working send gets exactly one
  ``relocate`` end; no other call gets one.
* a call with a pending hand-off keeps it: no ``relocate`` end, at most one ``end`` (its own),
  and the hand-off object is the one it had until its own turn sends it.
* (with a bound longer than every turn) no ``relocate`` end goes out before the turn's last.
* failing sends and stuck calls never stop the other eligible calls from being relocated.
* ``relocate_all`` returns before its deadline, whatever the states, for any budget of at
  least the return margin it keeps for its closing bookkeeping; with a deadline already past it
  returns at once and relocates nothing.
* run twice (the stop watch, then the stop signal, after the first run or while it is
  still going, with a later deadline), with more calls opening between the two: no call gets more
  than one ``relocate`` end, and every eligible call open at either run gets one. A call whose
  first hand-over sent no ``end`` is given back and relocated by the second run when the first
  had finished before it started. A call opening between the runs is handed over at once with the
  late budget, past both runs' deadlines, so neither run cuts it: a stuck one is handed over once
  its turn lets go.
* runs with any deadlines, started at any times, with sessions opening at any time (each handed
  over at once with a generated late budget) and hand-overs of generated lengths: no hand-over is
  cancelled by a run before its own deadline less the return margin, and each is counted by at
  most one run, one whose deadline is no earlier than its own; a session opening while runs go
  gets a deadline no earlier than any of theirs.
* a hand-over that ends without relocating and with no ``end`` out (the send raising, or TAC
  finding the socket closed, the first time) leaves the session served: not claimed, its own
  pending hand-off (none, or the one it had) in place, counted as still to hand over, and the next
  run hands it over exactly once.
* once the process is marked stopping, with the watcher's passes running every few milliseconds
  through the real peer gate (a pass with nothing pending checks only while new sessions go at
  once; generated checks find a peer or none, fail, and see this task's own target in any state,
  which counts when the start wait was given the stop's time), sessions opening at any time, some
  of whose first hand-over fails, and optionally the stop signal's run at a generated time (held
  open by a call in a turn): every session gets exactly one ``relocate`` end, every session that
  opens while the stop signal's run goes is handed over at once, and no hand-over starts outside
  that run while the last check, judged from its outcome alone, did not pass, or before any check.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

pytest.importorskip("tac")

from owlbank.catalog import PromptCatalog  # noqa: E402
from owlbank.pii import FakePiiRedactor, PiiGuard  # noqa: E402
from owlbank.policy import Policy  # noqa: E402
from owlbank.segments import SegmentLog  # noqa: E402
from tac_bridge import bridge as bridge_mod  # noqa: E402
from tac_bridge.bridge import RELOCATE, Bridge, BridgeConfig  # noqa: E402
from tests.component.masking_fixtures import unmasked_policy_doc  # noqa: E402
from tests.component.test_bridge_fakes import (  # noqa: E402
    NOW,
    SEALER,
    FakeAgent,
    FakeBackend,
    _inline_io,
    load_json,
    seeded_store,
)

CATALOG = PromptCatalog.from_dict(load_json("prompt_catalog.json"))
STATES = ("idle", "turn", "pending", "pending_hold", "no_socket", "stuck")
FAILURES = (None, None, "raise", "closed", "closed_once")
LOOPS: dict[str, Callable[[], asyncio.AbstractEventLoop]] = {"asyncio": asyncio.new_event_loop}
try:
    import uvloop

    LOOPS["uvloop"] = uvloop.new_event_loop
except ImportError:  # pragma: no cover - uvloop is a dev dependency
    pass


@dataclass
class Call:
    sid: str
    conv: str
    state: str
    failure: str | None
    turn_s: float
    session: Any = None
    pending: Any = None
    frames: list[tuple[str, Any]] = field(default_factory=list)
    sends: int = 0


class FakeVoice:
    """TAC's ``VoiceChannel`` as the bridge reads it: ``_conversations``, ``get_websocket``,
    ``_provider.session_manager`` and ``send_response`` with TAC's ``last``/``end`` order."""

    def __init__(self, calls: dict[str, Call], bridge: Bridge) -> None:
        self.calls = calls
        self.bridge = bridge
        self._conversations: dict[str, Any] = {}
        self.states: dict[str, Any] = {}
        self._provider = SimpleNamespace(session_manager=SimpleNamespace(
            has_session=lambda conv: conv in self.states,
            get_or_create_session=lambda conv: self.states[conv]))

    def get_websocket(self, conv: str) -> object | None:
        return None if self.calls[conv].state == "no_socket" else object()

    def get_conversation_session_by_call_sid(self, call_sid: str) -> Any:
        return next((s for s in self._conversations.values() if s.call_sid == call_sid), None)

    async def send_response(self, conv: str, response: Any, role: str | None = None) -> None:
        call = self.calls[conv]
        call.sends += 1
        if call.failure == "raise" or (call.failure == "raise_once" and call.sends == 1):
            raise ValueError("send failed")
        if call.failure == "closed" or (call.failure == "closed_once" and call.sends == 1):
            return  # TAC logs the closed socket and returns; the end never goes out
        assert isinstance(response, str)
        self.last(call)

    def last(self, call: Call) -> None:
        """``last: true``, then the pending hand-off's ``end`` (TAC clears it once sent)."""
        call.frames.append(("last", None))
        if call.session.pending_handoff_data is not None:
            self.bridge.on_relay_end(call.sid)
            call.frames.append(("end", json.loads(call.session.pending_handoff_data.handoff_data)))
            call.session.pending_handoff_data = None


calls_st = st.lists(
    st.tuples(st.sampled_from(STATES), st.sampled_from(FAILURES), st.integers(0, 120)),
    min_size=0, max_size=6)


def make_bridge() -> Bridge:
    pol = Policy.from_dict(unmasked_policy_doc())
    store = seeded_store()
    return Bridge(store=store, agent=FakeAgent([]), backend=FakeBackend(), memory=None, catalog=CATALOG,
                  policy=pol, pii=PiiGuard.for_policy(FakePiiRedactor(), pol),
                  journal=SegmentLog(store, now=lambda: NOW), sealer=SEALER, now=lambda: NOW,
                  io=_inline_io, config=BridgeConfig(session_wait_s=0.0, session_poll_s=0.005))


async def turn(bridge: Bridge, voice: FakeVoice, call: Call, release: asyncio.Event) -> None:
    """A streaming turn: holds the call's lock while it streams, then TAC sends ``last`` (and the
    pending ``end``) after the generator ends. A stuck turn ignores cancellation until released."""
    lock = bridge._locks[call.sid]
    async with lock:
        if call.state == "stuck":
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    continue
            return
        try:
            await asyncio.sleep(call.turn_s)
        except asyncio.CancelledError:
            call.frames.append(("cut", None))
            raise
        call.frames.append(("text", None))
    voice.last(call)


def open_calls(bridge: Bridge, voice: FakeVoice, spec: list[tuple[str, str | None, int]], first: int,
               release: asyncio.Event, turns: list[asyncio.Task[None]]) -> list[Call]:
    """Open a session for each generated call (numbered from ``first``), in its state."""
    opened: list[Call] = []
    for i, (state_name, failure, turn_ms) in enumerate(spec, start=first):
        call = Call(f"CA{i:032d}", f"conv_{i}", state_name, failure, turn_ms / 1000)
        voice.calls[call.conv] = call
        call.session = SimpleNamespace(call_sid=call.sid, conversation_id=call.conv, metadata={},
                                       profile_id=None, profile=None, pending_handoff_data=None)
        voice._conversations[call.conv] = call.session
        state = SimpleNamespace(stream_task=None)
        voice.states[call.conv] = state
        if call.state in ("pending", "pending_hold"):
            call.pending = call.session.pending_handoff_data = bridge._handoff_factory(json.dumps(
                {"reason": "escalate", "tool": "escalate", "escalationReason": "caller_requested_human"}))
        bridge.session_start(call.sid)
        if call.state in ("turn", "pending_hold", "stuck"):
            state.stream_task = asyncio.create_task(turn(bridge, voice, call, release))
            turns.append(state.stream_task)
        opened.append(call)
    return opened


async def stop_with(spec: list[tuple[str, str | None, int]], budget_s: float, *, bound_s: float,
                    loop_check: Callable[[Bridge, dict[str, Call], float, float], None]) -> None:
    bridge = make_bridge()
    calls: dict[str, Call] = {}
    voice = FakeVoice(calls, bridge)
    bridge.voice = voice
    release = asyncio.Event()
    turns: list[asyncio.Task[None]] = []
    open_calls(bridge, voice, spec, 0, release, turns)
    await asyncio.sleep(0)  # the turns take their locks
    start = time.monotonic()
    deadline = start + budget_s
    old = bridge_mod.RELOCATE_TURN_WAIT_S
    bridge_mod.RELOCATE_TURN_WAIT_S = bound_s
    try:
        await bridge.relocate_all(deadline)
        returned = time.monotonic()
    finally:
        bridge_mod.RELOCATE_TURN_WAIT_S = old
    loop_check(bridge, calls, returned, deadline)
    release.set()
    await asyncio.gather(*turns, return_exceptions=True)
    await asyncio.gather(*bridge._handover_tasks, return_exceptions=True)
    await bridge.wait_idle()


def run(loop: str, coro: Any) -> None:
    with asyncio.Runner(loop_factory=LOOPS[loop]) as runner:
        runner.run(coro)


def relocate_ends(call: Call) -> list[Any]:
    return [data for kind, data in call.frames if kind == "end" and data["reason"] == RELOCATE]


def eligible(call: Call) -> bool:
    return call.state in ("idle", "turn") and call.failure is None


PROPS = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@PROPS
@given(spec=calls_st, bound_ms=st.integers(20, 150), loop=st.sampled_from(sorted(LOOPS)))
def test_p1_p2_p4_eligible_calls_get_one_relocate_end_and_no_other_call_does(
        spec: list[tuple[str, str | None, int]], bound_ms: int, loop: str) -> None:
    """With a budget that leaves room after the turn wait, every eligible call is relocated exactly
    once (after a cut if its turn outlasts the bound), and a failing, stuck, socketless or
    hand-off-holding call neither gets a relocate end nor stops the others."""
    bound_s = bound_ms / 1000
    budget_s = bound_s * 1.5 + 0.35

    def check(bridge: Bridge, calls: dict[str, Call], returned: float, deadline: float) -> None:
        assert returned <= deadline
        for call in calls.values():
            ends = [data for kind, data in call.frames if kind == "end"]
            if eligible(call):
                assert len(relocate_ends(call)) == 1 and len(ends) == 1, call
                assert call.frames[-1][0] == "end"
            else:
                assert relocate_ends(call) == [], call  # no other call
            if call.state in ("pending", "pending_hold"):
                assert len(ends) <= 1 and all(e["reason"] == "escalate" for e in ends)
                if not ends:
                    assert call.session.pending_handoff_data is call.pending

    run(loop, stop_with(spec, budget_s, bound_s=bound_s, loop_check=check))


@PROPS
@given(spec=calls_st, loop=st.sampled_from(sorted(LOOPS)))
def test_p3_with_a_bound_longer_than_every_turn_no_relocate_end_cuts_a_turn(
        spec: list[tuple[str, str | None, int]], loop: str) -> None:
    def check(bridge: Bridge, calls: dict[str, Call], returned: float, deadline: float) -> None:
        for call in calls.values():
            if call.state == "turn":
                assert ("cut", None) not in call.frames
                if relocate_ends(call):
                    kinds = [kind for kind, _ in call.frames]
                    assert kinds.index("text") < kinds.index("last") < kinds.index("end")

    no_stuck = [(s if s != "stuck" else "idle", f, t) for s, f, t in spec]
    run(loop, stop_with(no_stuck, 1.0, bound_s=0.5, loop_check=check))


@PROPS
@given(spec=calls_st, budget_ms=st.integers(int(bridge_mod.RELOCATE_RETURN_MARGIN_S * 1000), 250),
       bound_ms=st.integers(0, 200), loop=st.sampled_from(sorted(LOOPS)))
def test_p5_relocate_all_returns_before_its_deadline(
        spec: list[tuple[str, str | None, int]], budget_ms: int, bound_ms: int, loop: str) -> None:
    """Any budget of at least the return margin (the time kept for the closing bookkeeping)."""
    def check(bridge: Bridge, calls: dict[str, Call], returned: float, deadline: float) -> None:
        assert returned <= deadline
        for call in calls.values():
            assert len(relocate_ends(call)) <= 1

    run(loop, stop_with(spec, budget_ms / 1000, bound_s=bound_ms / 1000, loop_check=check))


@PROPS
@given(spec=calls_st, late_ms=st.integers(0, 1000), loop=st.sampled_from(sorted(LOOPS)))
def test_p5_a_deadline_already_past_returns_at_once(
        spec: list[tuple[str, str | None, int]], late_ms: int, loop: str) -> None:
    """No time left: nothing is waited for; the running relocations are cancelled."""
    def check(bridge: Bridge, calls: dict[str, Call], returned: float, deadline: float) -> None:
        called = deadline + late_ms / 1000
        assert returned - called < bridge_mod.RELOCATE_RETURN_MARGIN_S
        assert all(relocate_ends(call) == [] for call in calls.values())

    run(loop, stop_with(spec, -late_ms / 1000, bound_s=0.1, loop_check=check))


async def stop_twice(spec: list[tuple[str, str | None, int]], between: list[tuple[str, str | None, int]],
                     *, bound_s: float, overlap_ms: int | None) -> tuple[dict[str, Call], float]:
    """The stop-record run, more calls opening, then the stop-signal run with a later deadline:
    after the first run returns (``overlap_ms`` ``None``) or that long into it. The calls, and
    when the second run returned less its deadline. Fails if a hand-over starts for a session
    while another runs for it or after one relocated it (the guards after that point would
    otherwise hide a second attempt)."""
    bridge = make_bridge()
    outcomes: dict[int, list[str]] = {}
    held: list[Any] = []  # the session records, so their ids stay theirs
    doubles: list[str] = []
    real = bridge._relocate

    async def recording(call_sid: str, speech: Any, deadline: float) -> Any:
        seen = outcomes.setdefault(id(speech), [])
        held.append(speech)
        if seen and seen[-1] in ("running", "relocated"):
            doubles.append(f"{call_sid} after {seen[-1]}")
        seen.append("running")
        try:
            outcome = await real(call_sid, speech, deadline)
        except BaseException:
            seen[-1] = "cancelled"
            raise
        seen[-1] = outcome
        return outcome

    bridge._relocate = recording  # type: ignore[method-assign]
    calls: dict[str, Call] = {}
    voice = FakeVoice(calls, bridge)
    bridge.voice = voice
    release = asyncio.Event()
    turns: list[asyncio.Task[None]] = []
    open_calls(bridge, voice, spec, 0, release, turns)
    await asyncio.sleep(0)  # the turns take their locks
    budget_s = bound_s * 1.5 + 0.35
    old = bridge_mod.RELOCATE_TURN_WAIT_S
    bridge_mod.RELOCATE_TURN_WAIT_S = bound_s
    try:
        first = asyncio.create_task(bridge.relocate_all(time.monotonic() + budget_s, trigger="stop_record"))
        if overlap_ms is None:
            await first
        else:
            await asyncio.sleep(overlap_ms / 1000)
        open_calls(bridge, voice, between, len(spec), release, turns)
        await asyncio.sleep(0)
        deadline = time.monotonic() + budget_s
        await bridge.relocate_all(deadline)
        late = time.monotonic() - deadline
        await first
    finally:
        bridge_mod.RELOCATE_TURN_WAIT_S = old
    release.set()
    await asyncio.gather(*turns, return_exceptions=True)
    await asyncio.gather(*bridge._handover_tasks, return_exceptions=True)
    await bridge.wait_idle()
    assert doubles == []
    return calls, late


@PROPS
@given(spec=calls_st, between=calls_st, bound_ms=st.integers(20, 150),
       overlap_ms=st.none() | st.integers(0, 150), loop=st.sampled_from(sorted(LOOPS)))
def test_p12_two_runs_send_at_most_one_relocate_end_per_call_and_miss_no_eligible_call(
        spec: list[tuple[str, str | None, int]], between: list[tuple[str, str | None, int]], bound_ms: int,
        overlap_ms: int | None, loop: str) -> None:
    """The stop-signal run after (or during) the stop-record run: no second ``end`` for a call the
    first run handed over, and every eligible call, open at the first run or opening before the
    second, is relocated exactly once. A call open at the first run whose first hand-over sent no
    ``end`` (closed the first time only) is given back by it and, when the first run had finished
    before the second started, relocated by the second."""
    out: list[tuple[dict[str, Call], float]] = []

    async def go() -> None:
        out.append(await stop_twice(spec, between, bound_s=bound_ms / 1000, overlap_ms=overlap_ms))

    run(loop, go())
    ((calls, late),) = out
    assert late <= 0
    first_run = {f"CA{i:032d}" for i in range(len(spec))}
    for call in calls.values():
        ends = [data for kind, data in call.frames if kind == "end"]
        assert len(ends) <= 1, call
        if eligible(call):
            assert len(relocate_ends(call)) == 1, call
        elif retried(call) and overlap_ms is None and call.sid in first_run:
            assert len(relocate_ends(call)) == 1 and call.sends == 2, call
        elif call.state == "stuck" and call.failure is None and call.sid not in first_run:
            pass  # its own late deadline outlasts the test's release of the turn: one end at most
        elif call.failure != "closed_once":
            assert relocate_ends(call) == [], call


def retried(call: Call) -> bool:
    """A call a later run hands over once its first hand-over sent nothing."""
    return call.state in ("idle", "turn") and call.failure == "closed_once"


# --------------------------------------------------------------------------- give-back and stopping

#: Calls whose first hand-over may fail without an ``end`` going out, and the states they may be in.
RETRY_FAILURES = (None, "closed_once", "raise_once")
retry_calls_st = st.lists(
    st.tuples(st.sampled_from(("idle", "turn", "pending")), st.sampled_from(RETRY_FAILURES), st.integers(0, 60)),
    min_size=1, max_size=5)


async def give_back_then_retry(spec: list[tuple[str, str | None, int]]) -> tuple[dict[str, Call], list[str]]:
    """One run, the check of every session it failed to hand over, then a second run."""
    bridge = make_bridge()
    calls: dict[str, Call] = {}
    voice = FakeVoice(calls, bridge)
    bridge.voice = voice
    release = asyncio.Event()
    turns: list[asyncio.Task[None]] = []
    open_calls(bridge, voice, spec, 0, release, turns)
    await asyncio.sleep(0)
    problems: list[str] = []
    await bridge.relocate_all(time.monotonic() + 1.0, trigger="stop_record")
    await asyncio.gather(*bridge._handover_tasks, return_exceptions=True)
    left = 0  # sessions still to hand over: given back, or holding their own hand-off
    for call in calls.values():
        speech = bridge._speech[call.sid]
        if call.state == "pending":
            # Its own hand-off's end has not gone out yet either, so it still counts as left.
            left += 1
            if call.session.pending_handoff_data is not call.pending:
                problems.append(f"{call.sid}: own hand-off replaced")
            continue
        if call.failure is None:
            continue
        left += 1
        if relocate_ends(call) or speech.relocated or call.session.pending_handoff_data is not None:
            problems.append(f"{call.sid}: not given back")
    if bridge.relocate_remaining() != left:
        problems.append(f"remaining {bridge.relocate_remaining()} != {left}")
    await bridge.relocate_all(time.monotonic() + 1.0, trigger="stop_record", repeat=True)
    release.set()
    await asyncio.gather(*turns, return_exceptions=True)
    await asyncio.gather(*bridge._handover_tasks, return_exceptions=True)
    await bridge.wait_idle()
    return calls, problems


@PROPS
@given(spec=retry_calls_st, loop=st.sampled_from(sorted(LOOPS)))
def test_p14_a_hand_over_that_sends_no_end_gives_the_session_back_and_the_next_run_hands_it_over_once(
        spec: list[tuple[str, str | None, int]], loop: str) -> None:
    out: list[tuple[dict[str, Call], list[str]]] = []

    async def go() -> None:
        out.append(await give_back_then_retry(spec))

    run(loop, go())
    ((calls, problems),) = out
    assert problems == []
    for call in calls.values():
        if call.state == "pending":
            assert relocate_ends(call) == [], call
        else:
            assert len(relocate_ends(call)) == 1, call
            assert len([kind for kind, _ in call.frames if kind == "end"]) == 1, call


PASS_MS = 15


#: One generated check outcome: ``("failed", "")``, or whether another target is healthy and this
#: task's own target state.
CheckOutcome = tuple[str, str]
OWN_STATES = ["healthy", "draining", "initial", "absent"]
check_outcome_st = st.one_of(
    st.just(("failed", "")),
    st.tuples(st.sampled_from(["peer", "no_peer"]), st.sampled_from(OWN_STATES)))


def gate_passes(outcome: CheckOutcome, own_counts: bool) -> bool:
    """The gate's rule, stated from the check outcome alone: a failed check lets the hand-over go;
    otherwise it needs a healthy peer and, while the own target counts, the own target draining or
    gone."""
    kind, own = outcome
    if kind == "failed":
        return True
    return kind == "peer" and (not own_counts or own in {"draining", "absent"})


async def stopping_with_passes(
        opens: list[tuple[int, str | None]], outcomes: list[CheckOutcome],
        signal: tuple[int, int] | None = None,
        own_counts: bool = False) -> tuple[dict[str, Call], list[str], list[str]]:
    """Mark the bridge stopping, run the watcher's passes every ``PASS_MS`` through the peer gate
    (check ``i`` gives ``outcomes[i]``, then a peer with the own target draining) and open a
    session at each generated time; with ``signal`` ``(at_ms, turn_ms)``, open a call in a turn of
    ``turn_ms`` then and start the stop signal's run, which waits for it; with ``own_counts`` the
    gate's start wait has been given the stop's time, so the own target counts at every pass. Stop
    once every session is handed over. The calls, each hand-over that started outside the stop
    signal's run while the last check (judged by :func:`gate_passes`, not by the gate's callbacks)
    did not pass, or before any check, and each session that opened during that run and was not
    handed over at once."""
    from tac_bridge.peer_check import OWN_ABSENT, PeerGatedHandOver, PeerState  # noqa: PLC0415

    bridge = make_bridge()
    calls: dict[str, Call] = {}
    voice = FakeVoice(calls, bridge)
    bridge.voice = voice
    release = asyncio.Event()
    turns: list[asyncio.Task[None]] = []
    bridge.mark_stopping(time.monotonic() + 60.0)
    stop = asyncio.Event()
    gate_open = [False]  # the model: whether the last check passed, by the rule above
    signal_running = [False]
    ungated: list[str] = []
    held: list[str] = []
    real_spawn = bridge._spawn_relocate
    checks = [0]

    def spawn(call_sid: str, speech: Any, deadline: float) -> None:
        # Judged when the hand-over starts, not when its task first runs.
        if not gate_open[0] and not signal_running[0]:
            ungated.append(call_sid)
        real_spawn(call_sid, speech, deadline)

    bridge._spawn_relocate = spawn  # type: ignore[method-assign]

    async def check() -> PeerState:
        n, checks[0] = checks[0], checks[0] + 1
        outcome = outcomes[n] if n < len(outcomes) else ("peer", "draining")
        gate_open[0] = gate_passes(outcome, own_counts)
        kind, own = outcome
        if kind == "failed":
            raise RuntimeError("check failed")
        peer = kind == "peer"
        return PeerState(peer, 2, 1 if peer else 0, OWN_ABSENT if own == "absent" else own)

    async def hand_over(*, repeat: bool) -> int:
        result = await bridge.relocate_all(bridge.stop_pass_deadline(1.0), trigger="stop_record", repeat=repeat)
        return result.remaining

    gate = PeerGatedHandOver(hand_over, check, pending=bridge.relocate_remaining,
                             on_defer=bridge.pause_handover, is_open=bridge.handover_open, own_wait_s=60.0)
    if own_counts:
        # No session yet, so the start wait returns at once; it keeps the stop's time, from which
        # the own target counts for ``own_wait_s``.
        await gate.wait_to_start(time.monotonic())

    async def passes() -> None:
        repeat = False
        while not stop.is_set():
            await gate(repeat=repeat)
            repeat = repeat or gate._handed_over
            await asyncio.sleep(PASS_MS / 1000)

    async def stop_signal_run() -> None:
        signal_running[0] = True
        try:
            await bridge.relocate_all(time.monotonic() + 25.0)
        finally:
            signal_running[0] = False

    def open_one(i: int, spec: tuple[str, str | None, int]) -> None:
        (call,) = open_calls(bridge, voice, [spec], i, release, turns)
        speech = bridge._speech[call.sid]
        if signal_running[0] and speech.relocation is None and not speech.relocated:
            held.append(call.sid)

    watcher = asyncio.create_task(passes())
    started = time.monotonic()
    events: list[tuple[int, str, Any]] = [(at_ms, "open", failure) for at_ms, failure in opens]
    if signal is not None:
        events.append((signal[0], "signal", signal[1]))
    signal_task: asyncio.Task[None] | None = None
    for i, (at_ms, kind, value) in enumerate(sorted(events, key=lambda e: (e[0], e[1] != "signal"))):
        await asyncio.sleep(max(0.0, started + at_ms / 1000 - time.monotonic()))
        if kind == "signal":
            open_one(i, ("turn", None, value))  # the call the stop signal's run waits for
            signal_task = asyncio.create_task(stop_signal_run())
            await asyncio.sleep(0)  # the run has started
        else:
            open_one(i, ("idle", value, 0))
    give_up = time.monotonic() + 3.0
    while any(len(relocate_ends(c)) == 0 for c in calls.values()) and time.monotonic() < give_up:
        await asyncio.sleep(0.005)
    await asyncio.sleep(3 * PASS_MS / 1000)  # room for a second end to show
    stop.set()
    await watcher
    if signal_task is not None:
        await signal_task
    release.set()
    await asyncio.gather(*turns, return_exceptions=True)
    await asyncio.gather(*bridge._handover_tasks, return_exceptions=True)
    await bridge.wait_idle()
    return calls, ungated, held


@PROPS
@given(opens=st.lists(st.tuples(st.integers(0, 80), st.sampled_from(RETRY_FAILURES)), min_size=1, max_size=5),
       outcomes=st.lists(check_outcome_st, max_size=8),
       signal=st.one_of(st.none(), st.tuples(st.integers(0, 80), st.integers(20, 120))),
       own_counts=st.booleans(), loop=st.sampled_from(sorted(LOOPS)))
def test_p15_once_stopping_every_session_opened_later_gets_exactly_one_relocate_end_after_a_gated_pass(
        opens: list[tuple[int, str | None]], outcomes: list[CheckOutcome], signal: tuple[int, int] | None,
        own_counts: bool, loop: str) -> None:
    out: list[tuple[dict[str, Call], list[str], list[str]]] = []

    async def go() -> None:
        out.append(await stopping_with_passes(opens, outcomes, signal, own_counts))

    run(loop, go())
    ((calls, ungated, held),) = out
    assert ungated == []  # outside the stop signal's run, nothing before a pass the gates let through
    assert held == []  # during the stop signal's run, every new session goes at once
    assert len(calls) == len(opens) + (signal is not None)
    for call in calls.values():
        assert len(relocate_ends(call)) == 1, call
        assert len([kind for kind, _ in call.frames if kind == "end"]) == 1, call


# --------------------------------------------------------------------------- runs with any deadlines


class RunLog(list[Any]):
    """The bridge's list of running runs, keeping every run ever added (``seen``)."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[Any] = []

    def append(self, run: Any) -> None:
        self.seen.append(run)
        super().append(run)


class CountingBridge(Bridge):
    """Keeps every ``relocate_all`` run's record: its ``tasks`` at the end are the hand-overs it
    counted (later runs take theirs out of it while it runs, never after)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._runs = self.run_log = RunLog()


@dataclass
class HandOver:
    deadline: float
    task: Any = None
    cancelled_at: float | None = None


#: One event: at ``at_ms``, a run with a deadline ``budget_ms`` later, or a session opening whose
#: hand-over takes ``length_ms`` (bounded by its deadline, as ``_relocate_call``'s waits are).
event_st = st.one_of(
    st.tuples(st.just("run"), st.integers(0, 120), st.integers(1, 200)),
    st.tuples(st.just("open"), st.integers(0, 120), st.integers(0, 250)))


async def runs_and_opens(events: list[tuple[str, int, int]], late_ms: int) -> tuple[
        CountingBridge, list[HandOver], list[tuple[float, Any]]]:
    pol = Policy.from_dict(unmasked_policy_doc())
    store = seeded_store()
    bridge = CountingBridge(
        store=store, agent=FakeAgent([]), backend=FakeBackend(), memory=None, catalog=CATALOG, policy=pol,
        pii=PiiGuard.for_policy(FakePiiRedactor(), pol), journal=SegmentLog(store, now=lambda: NOW),
        sealer=SEALER, now=lambda: NOW, io=_inline_io, config=BridgeConfig(session_wait_s=0.0))
    lengths: dict[str, float] = {}
    handovers: list[HandOver] = []

    async def relocate(call_sid: str, speech: Any, deadline: float) -> Any:
        await asyncio.sleep(max(0.0, min(lengths[call_sid], deadline - time.monotonic())))
        speech.relocated = True
        return "relocated"

    real_spawn = bridge._spawn_relocate

    def spawn(call_sid: str, speech: Any, deadline: float) -> None:
        real_spawn(call_sid, speech, deadline)
        record = HandOver(deadline, speech.relocation)
        handovers.append(record)

        def done(task: Any) -> None:
            # Runs just after the cancel (a run may cancel a hand-over that has not started yet).
            if task.cancelled():
                record.cancelled_at = time.monotonic()

        speech.relocation.add_done_callback(done)

    bridge._relocate = relocate  # type: ignore[method-assign]
    bridge._spawn_relocate = spawn  # type: ignore[method-assign]
    old = bridge_mod.RELOCATE_LATE_BUDGET_S
    bridge_mod.RELOCATE_LATE_BUDGET_S = late_ms / 1000
    runs: list[tuple[float, asyncio.Task[Any]]] = []
    try:
        started = time.monotonic()
        for i, (kind, at_ms, value_ms) in enumerate(sorted(events, key=lambda e: e[1])):
            await asyncio.sleep(max(0.0, started + at_ms / 1000 - time.monotonic()))
            if kind == "run":
                deadline = time.monotonic() + value_ms / 1000
                runs.append((deadline, asyncio.create_task(bridge.relocate_all(deadline, trigger="stop_record"))))
            else:
                sid = f"CA{i:032d}"
                lengths[sid] = value_ms / 1000
                longest = max((run.deadline for run in bridge._runs), default=None)
                spawned = len(handovers)
                bridge.session_start(sid)
                if longest is not None and len(handovers) > spawned:
                    # A late session never gets a deadline before a running run's.
                    assert handovers[-1].deadline >= longest, (handovers[-1].deadline, longest)
        await asyncio.gather(*(task for _, task in runs))
        await asyncio.gather(*bridge._handover_tasks, return_exceptions=True)
    finally:
        bridge_mod.RELOCATE_LATE_BUDGET_S = old
    return bridge, handovers, [(deadline, task.result()) for deadline, task in runs]


@PROPS
@given(events=st.lists(event_st, min_size=1, max_size=8), late_ms=st.integers(1, 300),
       loop=st.sampled_from(sorted(LOOPS)))
def test_p12_no_run_cuts_a_hand_over_before_its_own_deadline_and_each_is_counted_at_most_once(
        events: list[tuple[str, int, int]], late_ms: int, loop: str) -> None:
    out: list[tuple[CountingBridge, list[HandOver], list[tuple[float, Any]]]] = []

    async def go() -> None:
        out.append(await runs_and_opens(events, late_ms))

    run(loop, go())
    ((bridge, handovers, results),) = out
    margin = bridge_mod.RELOCATE_RETURN_MARGIN_S
    for record in handovers:
        if record.cancelled_at is not None:  # only a run's end cancels a hand-over here
            assert record.cancelled_at >= record.deadline - margin - 1e-6, record
    deadline_of = {record.task: record.deadline for record in handovers}
    assert len(bridge.run_log.seen) == len(results) and bridge._runs == []
    seen: set[Any] = set()
    for record, (run_deadline, result) in zip(bridge.run_log.seen, results, strict=True):
        counted = record.tasks
        assert record.deadline == run_deadline
        assert not counted & seen  # each hand-over counted by one run at most
        seen |= counted
        assert all(deadline_of[task] <= run_deadline for task in counted)
        assert result.calls == len(counted) == result.relocated + result.skipped + result.failed
