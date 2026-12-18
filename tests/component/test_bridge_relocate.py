"""The planned-stop hand-over on the bridge (``Bridge.relocate_all``), on the simulator rig.

Calls in each state when the stop comes:

* idle: exactly one ``end`` with ``reason: relocate``, after a ``last: true``;
* mid-turn: the ``end`` comes after the turn's own ``last: true``, every chunk spoken;
* a turn longer than the wait bound: cut at the bound, then relocated;
* a pending escalation or step-up: left alone, no second ``end``;
* already closed: skipped, nothing sent;
* a send that raises, or a socket that closes under the send: the other calls are still relocated;
* a session that opens after a run: relocated at once; if that hand-over sends no ``end`` the
  session is given back and the next run hands it over exactly once;
* a session that opens on a task marked stopping before any run, after a watcher pass deferred,
  or after a watcher pass with nothing to hand over whose fresh check found no healthy peer, is not
  handed over at once (after one whose check found a peer it is): it is served until the next run
  hands it over, and after that run a new session is handed over at once again; while the stop
  signal's run is going a deferral does not stop that;
* the late hand-over's budget covers the wait for TAC's session, and with the drain's end known no
  hand-over deadline lies past it less the margin;
* run twice (the stop watch, then the stop signal): one ``end`` per session, and a call
  that reconnects onto the stopping process between the runs is relocated once more, at once;
* a run with an earlier deadline than a hand-over already running (a watcher pass during the stop
  signal's run) neither counts nor cancels it, and a session that opens during a run with a later
  late deadline than the run's is left to that deadline: neither is cut at the run's end; a
  session that opens while the stop signal's run and a shorter watcher run both go gets the stop
  signal's deadline;
* a hand-over that ends with no ``end`` sent (the send raises, TAC sends no ``end``, the lock
  stays taken) gives the session back: the caller's next prompt gets a model reply, the silence
  wait resumes, and a later run relocates it;
* a run cancelled while it waits still logs its end line, and the next run works;
* a repeat run with nothing to do logs nothing at INFO.

The new log lines carry counts, outcomes, causes and error classes only, and ``handoffData`` only
the reason, tool, journal ref and ids. Each test runs on asyncio and on uvloop (production's loop,
whose timers can fire early).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable, Coroutine
from typing import Any

import pytest

from tac_bridge import bridge as bridge_mod
from tac_bridge.bridge import RELOCATE, BridgeConfig
from tests.component.masking_fixtures import unmasked_policy_doc
from tests.component.test_bridge_fakes import (
    CALL_SID,
    CALL_TOKEN,
    CRSimulator,
    Rig,
    end_frame,
    make_rig,
    rearm_nonce,
    say,
    tool,
    wait_for,
    write_call_state,
)
from tests.logutil import lines, text_of

BRIDGE_LOG = "tac_bridge.bridge"
OTHER_SID = "CA" + "2" * 32
THIRD_SID = "CA" + "3" * 32
PARTS = ("Part one.", " Part two.", " Part three.")
#: The tests that time a turn's chunks: the plain scripted agent streams each after ``delay_s``.
TIMED = pytest.mark.protocol_fake("times the turn's chunks against the stop")
#: The fields each new log line may carry (besides ``event``, ``call_sid`` and ``component``).
LINE_FIELDS = {
    "stop_handover": {"phase", "trigger", "calls", "relocated", "skipped", "failed", "remaining", "duration_ms"},
    "relocate": {"outcome", "cause", "turn_wait_timed_out", "turn_cut", "duration_ms"},
    "relocate_failed": {"error_class", "decision"},
}
HANDOFF_KEYS = {"reason", "tool", "journal", "conversationId", "profileId"}


@pytest.fixture(params=["asyncio", "uvloop"])
def loop_factory(request: pytest.FixtureRequest) -> Callable[[], asyncio.AbstractEventLoop]:
    if request.param == "uvloop":
        factory: Callable[[], asyncio.AbstractEventLoop] = pytest.importorskip("uvloop").new_event_loop
        return factory
    return asyncio.new_event_loop


@pytest.fixture(autouse=True)
def _info_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)


def run_on(loop_factory: Callable[[], asyncio.AbstractEventLoop], coro: Coroutine[Any, Any, Any]) -> Any:
    with asyncio.Runner(loop_factory=loop_factory) as runner:
        return runner.run(coro)


def rig_with(script: list[Any] | None = None, *, delay_s: float = 0.0, session_wait_s: float = 0.3,
             call_sids: tuple[str, ...] = (CALL_SID,), silence_ms: int = 0) -> Rig:
    doc = unmasked_policy_doc()  # no masking phrases: the frames are the turn's own
    doc["masking"] = {**doc["masking"], "silence_timeout_ms": silence_ms, "greeting_silence_timeout_ms": 0}
    rig = make_rig(script=script or [], policy_doc=doc,
                   config=BridgeConfig(session_wait_s=session_wait_s, session_poll_s=0.01))
    rig.agent.delay_s = delay_s
    for sid in call_sids:
        write_call_state(rig.store, sid)
    return rig


def ends(sim: CRSimulator) -> list[dict[str, Any]]:
    return [f for f in sim.socket.sent if f.get("type") == "end"]


def relocate_end(sim: CRSimulator) -> dict[str, Any] | None:
    end = end_frame(sim.socket.sent)
    return end["data"] if end is not None else None


def events(caplog: pytest.LogCaptureFixture, name: str) -> list[dict[str, Any]]:
    return [ln for ln in lines(caplog.records, BRIDGE_LOG) if ln["event"] == name]


def summary(caplog: pytest.LogCaptureFixture) -> dict[str, Any]:
    (line,) = [ln for ln in events(caplog, "stop_handover") if ln["phase"] == "end"]
    return line


def summaries(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    return [ln for ln in events(caplog, "stop_handover") if ln["phase"] == "end"]


async def stop(rig: Rig, budget_s: float = 3.0, **kwargs: Any) -> float:
    """``relocate_all`` with ``budget_s``; how long it took."""
    start = time.monotonic()
    await rig.bridge.relocate_all(start + budget_s, **kwargs)
    return time.monotonic() - start


async def settle(sim: CRSimulator) -> None:
    await asyncio.sleep(0.05)
    await sim.idle()


def assert_relocate_end(sim: CRSimulator) -> None:
    (end,) = ends(sim)
    data = json.loads(end["handoffData"])
    assert data["reason"] == RELOCATE and data["tool"] == RELOCATE
    assert set(data) <= HANDOFF_KEYS and data["conversationId"] == sim.session.conversation_id
    before = sim.socket.sent[sim.socket.sent.index(end) - 1]
    assert before == {"type": "text", "token": "", "last": True}  # TAC's last: true, then the end


# --------------------------------------------------------------------------- idle and mid-turn


def test_an_idle_call_gets_exactly_one_relocate_end(loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    rig = rig_with([say("Hello.")])

    async def go() -> CRSimulator:
        sim = rig.sim()
        await sim.connect()
        await sim.prompt("hi")
        await stop(rig)
        await settle(sim)
        await sim.hangup()
        return sim

    sim = run_on(loop_factory, go())
    assert_relocate_end(sim)
    assert summary(caplog) | {"duration_ms": 0} == {
        "event": "stop_handover", "phase": "end", "trigger": "stop_signal", "calls": 1, "relocated": 1,
        "skipped": 0, "failed": 0, "remaining": 0, "duration_ms": 0}
    (start,) = [ln for ln in events(caplog, "stop_handover") if ln["phase"] == "start"]
    assert start["calls"] == 1 and start["trigger"] == "stop_signal"
    (line,) = events(caplog, "relocate")
    assert line["outcome"] == "relocated" and line["turn_wait_timed_out"] is False
    assert [e for e in rig.events() if e["type"] == "handoff" and e.get("reason") == RELOCATE]
    assert len(rig.agent.calls) == 1  # the hand-over calls no model


@TIMED
def test_a_call_mid_turn_is_relocated_after_the_turns_last(loop_factory: Any) -> None:
    rig = rig_with([say(*PARTS)], delay_s=0.06)

    async def go() -> CRSimulator:
        sim = rig.sim()
        await sim.connect()
        await sim.prompt_nowait("tell me")
        await wait_for(lambda: any(f.get("token") == PARTS[0] for f in sim.socket.sent), 3)
        await stop(rig)
        await settle(sim)
        await sim.hangup()
        return sim

    sim = run_on(loop_factory, go())
    tokens = [f["token"] for f in sim.socket.sent if f.get("type") == "text" and f.get("token")]
    assert tokens == list(PARTS)  # the AI was not cut off
    (end,) = ends(sim)
    at = sim.socket.sent.index(end)
    last_true = [i for i, f in enumerate(sim.socket.sent) if f.get("type") == "text" and f.get("last")]
    first_last = last_true[0]
    assert sim.socket.sent[first_last - 1]["token"] == PARTS[-1]  # the turn's own last: true
    assert first_last < at
    assert_relocate_end(sim)


@TIMED
def test_a_turn_longer_than_the_bound_is_cut_at_the_bound_and_relocated(
        loop_factory: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bridge_mod, "RELOCATE_TURN_WAIT_S", 0.15)
    monkeypatch.setattr(bridge_mod, "RELOCATE_SEND_RESERVE_S", 0.2)
    rig = rig_with([say(*PARTS, " Part four.", " Part five.")], delay_s=0.3)

    async def go() -> tuple[CRSimulator, float]:
        sim = rig.sim()
        await sim.connect()
        await sim.prompt_nowait("tell me")
        await wait_for(lambda: any(f.get("token") == PARTS[0] for f in sim.socket.sent), 3)
        took = await stop(rig)
        await settle(sim)
        await sim.hangup()
        return sim, took

    sim, took = run_on(loop_factory, go())
    assert 0.14 <= took < 1.0  # the bound, not the turn's remaining 1.2 s
    tokens = [f["token"] for f in sim.socket.sent if f.get("type") == "text" and f.get("token")]
    assert " Part five." not in tokens
    assert_relocate_end(sim)
    (line,) = events(caplog, "relocate")
    assert line["turn_wait_timed_out"] is True and line["turn_cut"] is True
    assert summary(caplog)["relocated"] == 1


@TIMED
def test_a_turn_the_caller_starts_as_the_wait_ends_is_cut_and_the_call_relocated(
        loop_factory: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """The caller speaks just as the running turn ends, and the new turn takes the call's lock before
    the hand-over does: it gets the rest of the turn wait, is cut, and the call is still relocated
    (not left to uvicorn's close)."""
    monkeypatch.setattr(bridge_mod, "RELOCATE_TURN_WAIT_S", 0.4)
    monkeypatch.setattr(bridge_mod, "RELOCATE_SEND_RESERVE_S", 0.2)
    rig = rig_with([say("Short."), say(*PARTS, " Part four.", " Part five.")], delay_s=0.15)

    async def go() -> CRSimulator:
        sim = rig.sim()
        await sim.connect()
        settled = rig.bridge._turn_settled  # noqa: SLF001 - the window between the wait and the lock

        async def then_speak(context: Any, speech: Any) -> None:
            await settled(context, speech)
            await sim.prompt_nowait("one more thing")
            await wait_for(lambda: rig.bridge._locks[CALL_SID].locked(), 2)  # noqa: SLF001

        monkeypatch.setattr(rig.bridge, "_turn_settled", then_speak)
        await sim.prompt_nowait("tell me")
        await wait_for(lambda: any(f.get("token") == "Short." for f in sim.socket.sent), 3)
        await stop(rig)
        await settle(sim)
        await sim.hangup()
        return sim

    sim = run_on(loop_factory, go())
    tokens = [f["token"] for f in sim.socket.sent if f.get("type") == "text" and f.get("token")]
    assert " Part five." not in tokens
    assert_relocate_end(sim)
    (line,) = events(caplog, "relocate")
    assert line["outcome"] == "relocated" and line["turn_cut"] is True
    assert summary(caplog)["failed"] == 0


# --------------------------------------------------------------------------- pending hand-offs


PENDING = {
    "escalate": {"reason": "escalate", "tool": "escalate", "escalationReason": "caller_requested_human"},
    "step-up": {"reason": "step-up", "tool": "make_payment", "args": {"tool": "make_payment"}},
}


@pytest.mark.parametrize("kind", sorted(PENDING))
def test_a_pending_hand_off_is_left_alone(loop_factory: Any, caplog: pytest.LogCaptureFixture, kind: str) -> None:
    rig = rig_with()

    async def go() -> tuple[CRSimulator, Any, Any]:
        sim = rig.sim()
        await sim.connect()
        pending = rig.bridge._handoff_factory(json.dumps(PENDING[kind]))
        sim.session.pending_handoff_data = pending
        await stop(rig)
        await settle(sim)
        after = sim.session.pending_handoff_data
        await sim.hangup()
        return sim, pending, after

    sim, pending, after = run_on(loop_factory, go())
    assert after is pending  # its own hand-off, unchanged
    assert ends(sim) == []  # no relocate end, nothing in its place
    (line,) = events(caplog, "relocate")
    assert line == line | {"outcome": "skipped", "cause": "pending_handoff"}
    assert summary(caplog)["skipped"] == 1


@TIMED
def test_a_turn_that_escalates_during_the_stop_keeps_its_one_end(loop_factory: Any) -> None:
    escalate = tool("escalate", "tu_esc", reason="caller_requested_human", summary="Caller asked for a person.")
    rig = rig_with([escalate], delay_s=0.08)

    async def go() -> CRSimulator:
        sim = rig.sim()
        await sim.connect()
        await sim.prompt_nowait("a person please")
        await wait_for(lambda: len(rig.agent.calls) == 1, 3)
        await stop(rig)
        await settle(sim)
        await sim.hangup()
        return sim

    sim = run_on(loop_factory, go())
    (end,) = ends(sim)
    assert json.loads(end["handoffData"])["reason"] == "escalate"


# --------------------------------------------------------------------------- closed, failing, late


def test_an_already_closed_call_is_skipped(loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    rig = rig_with(session_wait_s=0.05)

    async def go() -> CRSimulator:
        sim = rig.sim()
        await sim.connect()
        await asyncio.sleep(0.08)  # past the session's set-up window
        rig.bridge.voice.get_websocket = lambda conversation_id: None  # type: ignore[union-attr]
        mark = len(sim.socket.sent)
        await stop(rig)
        await settle(sim)
        assert sim.socket.sent[mark:] == []
        await sim.hangup()
        return sim

    sim = run_on(loop_factory, go())
    assert ends(sim) == []
    (line,) = events(caplog, "relocate")
    assert line["outcome"] == "skipped" and line["cause"] == "no_socket"
    assert summary(caplog)["skipped"] == 1


@pytest.mark.parametrize("how", ["send_raises", "socket_closed"])
def test_one_failing_send_does_not_stop_the_other_calls(
        loop_factory: Any, caplog: pytest.LogCaptureFixture, how: str) -> None:
    rig = rig_with(call_sids=(CALL_SID, OTHER_SID))

    async def go() -> tuple[CRSimulator, CRSimulator]:
        good, bad = rig.sim(), rig.sim()
        await good.connect(CALL_SID)
        await bad.connect(OTHER_SID)
        bad_conv = bad.session.conversation_id
        if how == "send_raises":
            real = rig.voice.send_response

            async def send_response(conversation_id: str, response: Any, role: str | None = None) -> None:
                if conversation_id == bad_conv:
                    raise ValueError("send failed")
                await real(conversation_id, response, role)

            rig.voice.send_response = send_response  # type: ignore[method-assign]
        else:
            async def closed(data: str) -> None:
                raise RuntimeError("socket closed")

            bad.socket.send_text = closed  # type: ignore[method-assign]
        await stop(rig)
        await settle(good)
        await good.hangup()
        bad.socket.send_text = lambda data: asyncio.sleep(0)  # type: ignore[method-assign]
        await bad.hangup()
        return good, bad

    good, bad = run_on(loop_factory, go())
    assert_relocate_end(good)
    assert [f for f in bad.socket.sent if f.get("type") == "end"] == []
    (failed,) = events(caplog, "relocate_failed")
    assert failed["error_class"] == ("ValueError" if how == "send_raises" else "EndNotSent")
    assert {k: summary(caplog)[k] for k in ("relocated", "skipped", "failed")} == {
        "relocated": 1, "skipped": 0, "failed": 1}


def test_a_session_opened_after_the_stop_is_relocated_at_once(loop_factory: Any) -> None:
    rig = rig_with(session_wait_s=2.0)

    async def go() -> CRSimulator:
        await stop(rig)  # nothing held yet
        sim = rig.sim()
        await sim.connect()
        await wait_for(lambda: bool(ends(sim)), 3)
        await settle(sim)
        await sim.hangup()
        return sim

    sim = run_on(loop_factory, go())
    assert_relocate_end(sim)
    assert rig.agent.calls == []


def test_a_session_opening_on_a_task_marked_stopping_before_any_run_is_served_until_the_next_pass(
        loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    """Before a run the gates have not let a hand-over through: on a one-task service nothing
    healthy is behind the load balancer, and until this task's target drains the reconnect could
    land here again. The session waits for the watcher's pass."""
    rig = rig_with([say("Still here.")], session_wait_s=2.0)

    async def go() -> tuple[CRSimulator, bool, list[dict[str, Any]], Any]:
        rig.bridge.mark_stopping(time.monotonic() + 300.0)  # the watcher saw STOPPED; no run yet
        sim = rig.sim()
        await sim.connect()
        await asyncio.sleep(0.1)
        held = rig.bridge._speech[CALL_SID].relocation is None and not ends(sim)  # noqa: SLF001
        frames = await sim.prompt("are you there?")
        result = await rig.bridge.relocate_all(rig.bridge.stop_pass_deadline(3.0), trigger="stop_record")
        await settle(sim)
        await sim.hangup()
        return sim, held, frames, result

    sim, held, frames, result = run_on(loop_factory, go())
    assert held
    assert any(f.get("token") == "Still here." for f in frames), frames
    assert (result.calls, result.relocated, result.remaining) == (1, 1, 0)
    assert_relocate_end(sim)
    assert [ln["outcome"] for ln in events(caplog, "relocate")] == ["relocated"]


def test_after_a_deferred_pass_a_new_session_waits_and_after_a_pass_that_hands_over_it_goes_at_once(
        loop_factory: Any) -> None:
    rig = rig_with(session_wait_s=2.0, call_sids=(CALL_SID, OTHER_SID))

    async def go() -> tuple[CRSimulator, CRSimulator, bool, Any]:
        rig.bridge.mark_stopping(time.monotonic() + 300.0)
        await stop(rig, trigger="stop_record")  # a pass the gates let through, nothing held yet
        rig.bridge.pause_handover()  # the next pass deferred (no healthy peer)
        first = rig.sim()
        await first.connect(CALL_SID)
        await asyncio.sleep(0.1)
        held = rig.bridge._speech[CALL_SID].relocation is None and not ends(first)  # noqa: SLF001
        result = await rig.bridge.relocate_all(rig.bridge.stop_pass_deadline(3.0), trigger="stop_record",
                                               repeat=True)  # a peer turned healthy: it hands over
        await settle(first)
        second = rig.sim()
        await second.connect(OTHER_SID)
        await wait_for(lambda: bool(ends(second)), 3)  # handed over at once, no pass needed
        await settle(second)
        await first.hangup()
        await second.hangup()
        return first, second, held, result

    first, second, held, result = run_on(loop_factory, go())
    assert held
    assert (result.calls, result.relocated) == (1, 1)
    assert_relocate_end(first)
    assert_relocate_end(second)
    assert rig.agent.calls == []


@pytest.mark.parametrize("peer", [True, False], ids=["peer_healthy", "no_peer"])
def test_a_pass_with_nothing_pending_rechecks_and_a_new_session_goes_at_once_only_on_that_check(
        loop_factory: Any, peer: bool) -> None:
    """The pass that hands over checked the peer; the next finds nothing pending but the hand-over
    open, so it checks again. With a healthy peer a session opening after it goes at once (one
    near the drain's end can't wait 15 s); with none it waits for the next pass that hands over."""
    from tac_bridge.peer_check import PeerGatedHandOver, PeerState

    rig = rig_with(session_wait_s=2.0, call_sids=(CALL_SID, OTHER_SID))
    states = [PeerState(True, 2, 1, "draining"), PeerState(peer, 2, 1 if peer else 0, "draining"),
              PeerState(True, 2, 1, "draining")]
    checks: list[float] = []

    async def check() -> PeerState:
        checks.append(time.monotonic())
        return states[min(len(checks), len(states)) - 1]

    async def hand_over(*, repeat: bool) -> int:
        result = await rig.bridge.relocate_all(rig.bridge.stop_pass_deadline(3.0), trigger="stop_record",
                                               repeat=repeat)
        return result.remaining

    gate = PeerGatedHandOver(hand_over, check, pending=rig.bridge.relocate_remaining,
                             on_defer=rig.bridge.pause_handover, is_open=rig.bridge.handover_open)

    async def go() -> tuple[CRSimulator, CRSimulator, bool, list[int]]:
        rig.bridge.mark_stopping(time.monotonic() + 300.0)
        first = rig.sim()
        await first.connect(CALL_SID)
        await asyncio.sleep(0.05)
        left = [await gate(repeat=False)]  # checked, hands the first call over
        await settle(first)
        await first.hangup()
        left.append(await gate(repeat=True))  # nothing pending, hand-over open: checks again
        second = rig.sim()
        await second.connect(OTHER_SID)
        await asyncio.sleep(0.1)
        held = rig.bridge._speech[OTHER_SID].relocation is None and not ends(second)  # noqa: SLF001
        left.append(await gate(repeat=True))  # hands it over if it is still held
        await settle(second)
        await second.hangup()
        return first, second, held, left

    first, second, held, left = run_on(loop_factory, go())
    assert held is not peer
    assert left == [0, 0, 0] and len(checks) == 3  # each pass checks: the hand-over is open or due
    assert_relocate_end(first)
    assert_relocate_end(second)


def slow_relocate(rig: Rig, delays: dict[str, float]) -> None:
    """Delay each listed call's hand-over by its seconds before it starts its work."""
    real = rig.bridge._relocate  # noqa: SLF001

    async def relocate(call_sid: str, speech: Any, deadline: float) -> Any:
        await asyncio.sleep(delays.get(call_sid, 0.0))
        return await real(call_sid, speech, deadline)

    rig.bridge._relocate = relocate  # type: ignore[method-assign]  # noqa: SLF001


def test_a_deferral_during_the_stop_signals_run_does_not_hold_back_a_new_session(loop_factory: Any) -> None:
    """The process is closing: a watcher pass that defers meanwhile must not keep a session that
    opens then on it. Once that run is over a deferral holds new sessions back again."""
    rig = rig_with(session_wait_s=2.0, call_sids=(CALL_SID, OTHER_SID, THIRD_SID))
    slow_relocate(rig, {CALL_SID: 0.4})

    async def go() -> tuple[list[CRSimulator], bool, bool, Any]:
        first = rig.sim()
        await first.connect(CALL_SID)
        run = asyncio.create_task(rig.bridge.relocate_all(time.monotonic() + 2.0))
        await asyncio.sleep(0.02)
        rig.bridge.pause_handover()  # a watcher pass defers while the stop signal's run goes
        second = rig.sim()
        await second.connect(OTHER_SID)
        await asyncio.sleep(0.02)
        at_once = rig.bridge._speech[OTHER_SID].relocation is not None  # noqa: SLF001
        result = await run
        await wait_for(lambda: bool(ends(second)), 3)
        rig.bridge.pause_handover()  # with no stop-signal run going it closes the hand-over
        third = rig.sim()
        await third.connect(THIRD_SID)
        await asyncio.sleep(0.1)
        held = rig.bridge._speech[THIRD_SID].relocation is None and not ends(third)  # noqa: SLF001
        sims = [first, second, third]
        for sim in sims:
            await settle(sim)
            await sim.hangup()
        return sims, at_once, held, result

    (first, second, _), at_once, held, result = run_on(loop_factory, go())
    assert at_once and held
    assert (result.relocated, result.failed) == (1, 0)  # the late session keeps its later deadline
    assert_relocate_end(first)
    assert_relocate_end(second)


def test_a_deferral_during_the_stop_signals_run_holds_back_a_session_opening_after_that_run(
        loop_factory: Any) -> None:
    """A watcher check that fails the gates while the stop signal's run goes is not forgotten:
    once that run is over, a new session waits for the watcher's next pass."""
    rig = rig_with(session_wait_s=2.0, call_sids=(CALL_SID, OTHER_SID))
    slow_relocate(rig, {CALL_SID: 0.1})

    async def go() -> tuple[list[CRSimulator], bool, bool]:
        first = rig.sim()
        await first.connect(CALL_SID)
        run = asyncio.create_task(rig.bridge.relocate_all(time.monotonic() + 2.0))
        await asyncio.sleep(0.02)
        rig.bridge.pause_handover()  # a watcher pass defers while the stop signal's run goes
        open_during = rig.bridge.handover_open()
        await run
        second = rig.sim()
        await second.connect(OTHER_SID)
        await asyncio.sleep(0.1)
        held = rig.bridge._speech[OTHER_SID].relocation is None and not ends(second)  # noqa: SLF001
        sims = [first, second]
        for sim in sims:
            await settle(sim)
            await sim.hangup()
        return sims, open_during, held

    (first, _), open_during, held = run_on(loop_factory, go())
    assert open_during and held
    assert not rig.bridge.handover_open()
    assert_relocate_end(first)


def test_a_watcher_run_after_a_deferral_during_the_stop_signals_run_keeps_the_hand_over_open(
        loop_factory: Any) -> None:
    """The latest gate decision wins: a watcher run (a check that passed) after the deferral keeps
    new sessions going at once when the stop signal's run ends."""
    rig = rig_with(session_wait_s=2.0, call_sids=(CALL_SID, OTHER_SID))
    slow_relocate(rig, {CALL_SID: 0.1})

    async def go() -> tuple[list[CRSimulator], bool]:
        first = rig.sim()
        await first.connect(CALL_SID)
        run = asyncio.create_task(rig.bridge.relocate_all(time.monotonic() + 2.0))
        await asyncio.sleep(0.02)
        rig.bridge.pause_handover()
        await rig.bridge.relocate_all(time.monotonic() + 1.0, trigger="stop_record", repeat=True)
        await run
        second = rig.sim()
        await second.connect(OTHER_SID)
        await asyncio.sleep(0.05)
        at_once = rig.bridge._speech[OTHER_SID].relocation is not None  # noqa: SLF001
        await wait_for(lambda: bool(ends(second)), 3)
        sims = [first, second]
        for sim in sims:
            await settle(sim)
            await sim.hangup()
        return sims, at_once

    (first, second), at_once = run_on(loop_factory, go())
    assert at_once
    assert_relocate_end(first)
    assert_relocate_end(second)


def test_a_session_opening_during_the_stop_signals_run_and_a_shorter_watcher_run_gets_the_longer_deadline(
        loop_factory: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stop signal's run (3 s) waits for one call; a watcher run (0.5 s) waits for another it
    retries. A session opening then (late budget shorter than both) gets the stop signal's
    deadline: the watcher run neither counts nor cancels its slow hand-over."""
    monkeypatch.setattr(bridge_mod, "RELOCATE_LATE_BUDGET_S", 0.2)
    rig = rig_with(session_wait_s=2.0, call_sids=(CALL_SID, OTHER_SID, THIRD_SID))
    real = rig.bridge._relocate  # noqa: SLF001
    tries: dict[str, int] = {}
    delays = {CALL_SID: 1.0, OTHER_SID: 0.2, THIRD_SID: 0.7}

    async def relocate(call_sid: str, speech: Any, deadline: float) -> Any:
        tries[call_sid] = tries.get(call_sid, 0) + 1
        if call_sid == OTHER_SID and tries[call_sid] == 1:
            return "skipped"  # given back untouched: the watcher run retries it
        await asyncio.sleep(delays[call_sid])
        return await real(call_sid, speech, deadline)

    rig.bridge._relocate = relocate  # type: ignore[method-assign]  # noqa: SLF001

    async def go() -> tuple[list[CRSimulator], Any, Any, float, float]:
        held, retried = rig.sim(), rig.sim()
        await held.connect(CALL_SID)
        await retried.connect(OTHER_SID)
        long_deadline = time.monotonic() + 3.0
        long_run = asyncio.create_task(rig.bridge.relocate_all(long_deadline))
        await asyncio.sleep(0.02)
        short_run = asyncio.create_task(rig.bridge.relocate_all(
            time.monotonic() + 0.5, trigger="stop_record", repeat=True))
        await asyncio.sleep(0.02)
        late = rig.sim()
        await late.connect(THIRD_SID)
        await asyncio.sleep(0.02)
        late_deadline = rig.bridge._relocations[rig.bridge._speech[THIRD_SID].relocation]  # noqa: SLF001
        short = await short_run
        long = await long_run
        sims = [held, retried, late]
        for sim in sims:
            await settle(sim)
            await sim.hangup()
        return sims, short, long, late_deadline, long_deadline

    (held, retried, late), short, long, late_deadline, long_deadline = run_on(loop_factory, go())
    assert late_deadline == long_deadline
    assert (short.calls, short.relocated, short.failed) == (1, 1, 0)  # the retried call only
    assert (long.calls, long.relocated, long.skipped, long.failed) == (3, 2, 1, 0)
    for sim in (held, retried, late):
        assert_relocate_end(sim)
    assert events(caplog, "relocate_failed") == []


def test_a_failed_late_hand_over_is_given_back_and_the_next_pass_hands_it_over_once(
        loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    rig = rig_with([say("Still here.")], session_wait_s=2.0)

    async def go() -> tuple[CRSimulator, Any, Any, int, bool]:
        rig.bridge.mark_stopping(time.monotonic() + 300.0)
        await stop(rig, trigger="stop_record")  # a pass the gates let through opens the hand-over
        real = rig.voice.send_response
        failing = [True]

        async def send_response(conversation_id: str, response: Any, role: str | None = None) -> None:
            if response == "" and failing:  # the late hand-over's own send
                failing.clear()
                raise ValueError("send failed")
            await real(conversation_id, response, role)

        rig.voice.send_response = send_response  # type: ignore[method-assign]
        sim = rig.sim()
        await sim.connect()
        speech = rig.bridge._speech[CALL_SID]  # noqa: SLF001
        await wait_for(lambda: speech.relocation is not None and speech.relocation.done(), 3)
        assert ends(sim) == []
        given_back = not speech.relocated and sim.session.pending_handoff_data is None
        left = rig.bridge.relocate_remaining()
        frames = await sim.prompt("are you still there?")
        assert any(f.get("token") == "Still here." for f in frames), frames
        result = await rig.bridge.relocate_all(rig.bridge.stop_pass_deadline(3.0), trigger="stop_record",
                                               repeat=True)
        again = await rig.bridge.relocate_all(rig.bridge.stop_pass_deadline(3.0), trigger="stop_record",
                                              repeat=True)
        await settle(sim)
        await sim.hangup()
        return sim, result, again, left, given_back

    sim, result, again, left, given_back = run_on(loop_factory, go())
    assert given_back and left == 1  # served again and counted as still to hand over
    assert (again.calls, again.relocated) == (0, 0)  # handed over once: the later pass has nothing to do
    assert (result.relocated, result.remaining) == (1, 0)
    assert len(rig.agent.calls) == 1  # the caller was served between the passes
    assert_relocate_end(sim)
    (failed,) = events(caplog, "relocate_failed")
    assert failed["error_class"] == "ValueError"


def test_the_late_budget_covers_the_wait_for_taces_session_and_the_send() -> None:
    assert (
        BridgeConfig().session_wait_s + bridge_mod.RELOCATE_SEND_RESERVE_S) <= bridge_mod.RELOCATE_LATE_BUDGET_S


def test_with_the_drain_end_known_a_late_hand_over_ends_before_it(
        loop_factory: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = rig_with(session_wait_s=0.3)
    deadlines: list[float] = []
    real = rig.bridge._spawn_relocate  # noqa: SLF001

    def spawn(call_sid: str, speech: Any, deadline: float) -> None:
        deadlines.append(deadline)
        real(call_sid, speech, deadline)

    monkeypatch.setattr(rig.bridge, "_spawn_relocate", spawn)

    async def go() -> float:
        drain_end = time.monotonic() + 12.0  # less than the late budget is left of the drain
        rig.bridge.mark_stopping(drain_end)
        assert rig.bridge.stop_pass_deadline(90.0) <= drain_end - bridge_mod.DRAIN_MARGIN_S
        await rig.bridge.relocate_all(time.monotonic() + 0.2, trigger="stop_record")  # opens the hand-over
        sim = rig.sim()
        await sim.connect()
        await wait_for(lambda: bool(ends(sim)), 3)
        await settle(sim)
        await sim.hangup()
        return drain_end

    drain_end = run_on(loop_factory, go())
    (deadline,) = deadlines
    assert deadline <= drain_end - bridge_mod.DRAIN_MARGIN_S


# --------------------------------------------------------------------------- run twice


def test_a_stop_signal_after_the_stop_record_run_sends_no_second_end(
        loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    rig = rig_with([say("Hello.")], call_sids=(CALL_SID, OTHER_SID))

    async def go() -> tuple[CRSimulator, CRSimulator]:
        first, second = rig.sim(), rig.sim()
        await first.connect(CALL_SID)
        await second.connect(OTHER_SID)
        await first.prompt("hi")
        await stop(rig, trigger="stop_record")
        await settle(first)
        await settle(second)
        await stop(rig)  # the stop signal: the sockets are still open
        await settle(first)
        await settle(second)
        await first.hangup()
        await second.hangup()
        return first, second

    first, second = run_on(loop_factory, go())
    assert_relocate_end(first)
    assert_relocate_end(second)
    starts = [ln for ln in events(caplog, "stop_handover") if ln["phase"] == "start"]
    assert [(ln["trigger"], ln["calls"]) for ln in starts] == [("stop_record", 2), ("stop_signal", 2)]
    by_run = [{k: ln[k] for k in ("trigger", "calls", "relocated", "skipped", "failed")}
              for ln in summaries(caplog)]
    assert by_run == [
        {"trigger": "stop_record", "calls": 2, "relocated": 2, "skipped": 0, "failed": 0},
        {"trigger": "stop_signal", "calls": 0, "relocated": 0, "skipped": 0, "failed": 0}]
    assert [ln["outcome"] for ln in events(caplog, "relocate")] == ["relocated", "relocated"]


def test_a_call_that_reconnects_between_the_runs_is_relocated_once_more(
        loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    """The reconnect reached this process before the load balancer stopped sending it sockets:
    its new session is handed over at once, and the stop signal's run sends neither session
    another ``end``."""
    rig = rig_with(session_wait_s=2.0)

    async def go() -> tuple[CRSimulator, CRSimulator]:
        before = rig.sim()
        await before.connect()
        await stop(rig, trigger="stop_record")
        await settle(before)
        await before.hangup()
        rearm_nonce(rig.store)  # the front door's reconnect
        after = rig.sim()
        await after.connect()
        await wait_for(lambda: bool(ends(after)), 3)
        await settle(after)
        await stop(rig)
        await settle(after)
        await after.hangup()
        return before, after

    before, after = run_on(loop_factory, go())
    assert_relocate_end(before)
    assert_relocate_end(after)
    assert [ln["trigger"] for ln in summaries(caplog)] == ["stop_record", "stop_signal"]
    assert summaries(caplog)[1]["calls"] == 0
    assert [ln["outcome"] for ln in events(caplog, "relocate")] == ["relocated", "relocated"]
    assert rig.agent.calls == []


@TIMED
def test_a_stop_signal_during_the_stop_record_run_takes_over_its_running_hand_over(
        loop_factory: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """The second run starts while the first still waits for a turn: it starts nothing new for
    that call, waits for the running hand-over (not cancelling it) and counts it; the call gets
    one ``end``."""
    monkeypatch.setattr(bridge_mod, "RELOCATE_TURN_WAIT_S", 0.5)
    rig = rig_with([say(*PARTS)], delay_s=0.1)

    async def go() -> CRSimulator:
        sim = rig.sim()
        await sim.connect()
        await sim.prompt_nowait("tell me")
        await wait_for(lambda: any(f.get("token") == PARTS[0] for f in sim.socket.sent), 3)
        first = asyncio.create_task(stop(rig, trigger="stop_record"))
        await asyncio.sleep(0.02)
        assert not ends(sim)
        await stop(rig)
        await first
        await settle(sim)
        await sim.hangup()
        return sim

    sim = run_on(loop_factory, go())
    assert_relocate_end(sim)
    tokens = [f["token"] for f in sim.socket.sent if f.get("type") == "text" and f.get("token")]
    assert tokens == list(PARTS)
    by_run = {ln["trigger"]: (ln["calls"], ln["relocated"], ln["failed"]) for ln in summaries(caplog)}
    assert by_run == {"stop_record": (0, 0, 0), "stop_signal": (1, 1, 0)}


@TIMED
def test_a_watcher_pass_during_the_stop_signals_run_neither_counts_nor_cancels_its_hand_over(
        loop_factory: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stop signal's run (a long deadline) waits for a turn; a watcher pass starts with a
    deadline earlier than that hand-over's. It leaves the hand-over running and uncounted; the
    stop signal's run counts it, and the call gets its one ``end`` after the whole turn."""
    monkeypatch.setattr(bridge_mod, "RELOCATE_TURN_WAIT_S", 2.0)
    rig = rig_with([say(*PARTS)], delay_s=0.1)

    async def go() -> tuple[CRSimulator, Any, Any]:
        sim = rig.sim()
        await sim.connect()
        await sim.prompt_nowait("tell me")
        await wait_for(lambda: any(f.get("token") == PARTS[0] for f in sim.socket.sent), 3)
        long_run = asyncio.create_task(rig.bridge.relocate_all(time.monotonic() + 3.0))
        await asyncio.sleep(0.02)
        short = await rig.bridge.relocate_all(time.monotonic() + 0.1, trigger="stop_record", repeat=True)
        assert not ends(sim)  # the short run did not cut the turn or send the end
        long = await long_run
        await settle(sim)
        await sim.hangup()
        return sim, short, long

    sim, short, long = run_on(loop_factory, go())
    assert (short.calls, short.relocated, short.failed) == (0, 0, 0)
    assert (long.calls, long.relocated, long.failed) == (1, 1, 0)
    assert_relocate_end(sim)
    tokens = [f["token"] for f in sim.socket.sent if f.get("type") == "text" and f.get("token")]
    assert tokens == list(PARTS)
    assert events(caplog, "relocate_failed") == []


def test_a_session_opening_during_a_run_is_left_to_its_own_later_deadline(
        loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    """A session opens while a run is going; its late deadline is past the run's, and its
    hand-over (slowed here) is still going at the run's end. The run neither counts nor cancels
    it, and the session is handed over once its hand-over is done."""
    rig = rig_with(session_wait_s=2.0, call_sids=(CALL_SID, OTHER_SID))
    real = rig.bridge._relocate  # noqa: SLF001
    slow = {CALL_SID: 0.1, OTHER_SID: 0.6}

    async def relocate(call_sid: str, speech: Any, deadline: float) -> Any:
        await asyncio.sleep(slow[call_sid])
        return await real(call_sid, speech, deadline)

    rig.bridge._relocate = relocate  # type: ignore[method-assign]  # noqa: SLF001

    async def go() -> tuple[CRSimulator, CRSimulator, Any]:
        first = rig.sim()
        await first.connect(CALL_SID)
        run = asyncio.create_task(rig.bridge.relocate_all(time.monotonic() + 0.4, trigger="stop_record"))
        await asyncio.sleep(0.02)
        second = rig.sim()
        await second.connect(OTHER_SID)  # handed over at once, with the late budget
        result = await run
        await wait_for(lambda: bool(ends(second)), 3)
        await settle(first)
        await settle(second)
        await first.hangup()
        await second.hangup()
        return first, second, result

    first, second, result = run_on(loop_factory, go())
    assert (result.calls, result.relocated, result.failed) == (1, 1, 0)
    assert_relocate_end(first)
    assert_relocate_end(second)
    assert events(caplog, "relocate_failed") == []
    assert [ln["outcome"] for ln in events(caplog, "relocate")] == ["relocated", "relocated"]


# --------------------------------------------------------------------------- a failed hand-over


@pytest.mark.parametrize("how", ["send_raises", "end_not_sent", "lock_timeout"])
def test_a_hand_over_that_sends_no_end_gives_the_session_back_and_a_later_run_relocates_it(
        loop_factory: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    monkeypatch.setattr(bridge_mod, "RELOCATE_TURN_WAIT_S", 0.1)
    rig = rig_with([say("First."), say("Still here.")], silence_ms=60_000)

    async def go() -> tuple[CRSimulator, Any, Any, bool, bool]:
        sim = rig.sim()
        await sim.connect()
        await sim.prompt("hi")
        speech = rig.bridge._speech[CALL_SID]  # noqa: SLF001
        assert speech.watch.armed
        real = rig.voice.send_response
        failing = [True] if how != "lock_timeout" else []  # the lock case never reaches the send

        async def send_response(conversation_id: str, response: Any, role: str | None = None) -> None:
            if response == "" and failing:  # the hand-over's own send
                failing.clear()
                if how == "send_raises":
                    raise ValueError("send failed")
                return  # TAC found no socket: it logs and returns, the end not sent
            await real(conversation_id, response, role)

        rig.voice.send_response = send_response  # type: ignore[method-assign]
        lock = rig.bridge._locks[CALL_SID]  # noqa: SLF001
        if how == "lock_timeout":
            await lock.acquire()  # something holds the call's lock past the budget
        first = await rig.bridge.relocate_all(time.monotonic() + 0.4, trigger="stop_record")
        # A hand-over cut off at the run's deadline gives the session back as it unwinds.
        await wait_for(lambda: speech.relocation is not None and speech.relocation.done(), 2)
        if how == "lock_timeout":
            lock.release()
        assert ends(sim) == []
        given_back = not speech.relocated and sim.session.pending_handoff_data is None
        rearmed = speech.watch.armed and speech.handle is not None
        frames = await sim.prompt("are you still there?")
        assert any(f.get("token") == "Still here." for f in frames), frames
        second = await rig.bridge.relocate_all(time.monotonic() + 3.0, trigger="stop_record", repeat=True)
        await settle(sim)
        await sim.hangup()
        return sim, first, second, given_back, rearmed

    sim, first, second, given_back, rearmed = run_on(loop_factory, go())
    assert given_back and rearmed
    assert (first.failed, first.remaining) == (1, 1)
    assert (second.relocated, second.remaining) == (1, 0)
    assert len(rig.agent.calls) == 2  # the caller was served between the runs
    assert_relocate_end(sim)


@TIMED
def test_a_run_cancelled_while_it_waits_logs_its_end_and_the_next_run_works(
        loop_factory: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bridge_mod, "RELOCATE_TURN_WAIT_S", 0.5)
    rig = rig_with([say(*PARTS)], delay_s=0.08)

    async def go() -> tuple[CRSimulator, Any]:
        sim = rig.sim()
        await sim.connect()
        await sim.prompt_nowait("tell me")
        await wait_for(lambda: any(f.get("token") == PARTS[0] for f in sim.socket.sent), 3)
        run = asyncio.create_task(stop(rig, trigger="stop_record"))
        await asyncio.sleep(0.03)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        assert rig.bridge._runs == []  # noqa: SLF001
        await wait_for(lambda: sum(1 for f in sim.socket.sent if f.get("last")) >= 1, 3)  # the turn ends
        await settle(sim)
        assert ends(sim) == []
        start = time.monotonic()
        result = await rig.bridge.relocate_all(start + 3.0)
        await settle(sim)
        await sim.hangup()
        return sim, result

    sim, result = run_on(loop_factory, go())
    assert_relocate_end(sim)
    assert (result.relocated, result.remaining) == (1, 0)
    by_run = [{k: ln[k] for k in ("trigger", "calls", "relocated", "failed")} for ln in summaries(caplog)]
    assert by_run == [{"trigger": "stop_record", "calls": 1, "relocated": 0, "failed": 1},
                      {"trigger": "stop_signal", "calls": 1, "relocated": 1, "failed": 0}]
    tokens = [f["token"] for f in sim.socket.sent if f.get("type") == "text" and f.get("token")]
    assert tokens == list(PARTS)  # the cancelled hand-over did not cut the turn


def test_a_repeat_run_with_nothing_to_do_logs_nothing_at_info(
        loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    rig = rig_with()

    async def go() -> Any:
        sim = rig.sim()
        await sim.connect()
        await stop(rig, trigger="stop_record")
        await settle(sim)
        result = await rig.bridge.relocate_all(time.monotonic() + 3.0, trigger="stop_record", repeat=True)
        await sim.hangup()
        return result

    result = run_on(loop_factory, go())
    assert result.remaining == 0 and result.calls == 0
    assert [ln["trigger"] for ln in summaries(caplog)] == ["stop_record"]  # the repeat logged at DEBUG only


# --------------------------------------------------------------------------- no text in the new lines


def test_the_new_log_lines_carry_no_text(loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    secret_words = "my card number is in the drawer"
    rig = rig_with([say("Your balance is high.")], call_sids=(CALL_SID, OTHER_SID))

    async def go() -> None:
        good, bad = rig.sim(), rig.sim()
        await good.connect(CALL_SID)
        await bad.connect(OTHER_SID)
        await good.prompt(secret_words)

        async def closed(data: str) -> None:
            raise RuntimeError(f"socket closed while saying {secret_words}")

        bad.socket.send_text = closed  # type: ignore[method-assign]
        await stop(rig)
        await settle(good)
        await good.hangup()
        bad.socket.send_text = lambda data: asyncio.sleep(0)  # type: ignore[method-assign]
        await bad.hangup()

    run_on(loop_factory, go())
    new = [ln for ln in lines(caplog.records, BRIDGE_LOG) if ln["event"] in LINE_FIELDS]
    assert {ln["event"] for ln in new} == set(LINE_FIELDS)
    for ln in new:
        extra = set(ln) - {"event", "call_sid", "component"}
        assert extra <= LINE_FIELDS[ln["event"]], ln
        for key in extra:
            value = ln[key]
            assert isinstance(value, bool | int | float) or (isinstance(value, str) and len(value) <= 40), ln
    records = [r for r in caplog.records if r.name == BRIDGE_LOG and r.getMessage() in LINE_FIELDS]
    text = text_of(records)
    for leak in (secret_words, "Your balance is high.", CALL_TOKEN, "socket closed"):
        assert leak not in text
