"""Planned stop, end to end and offline: a bridge task stops with a verified call open.

The call talks to the AI on bridge A. ``Bridge.relocate_all`` runs there (what the draining server
does at SIGTERM), the session ends with ``handoffData`` reason ``relocate``, the front door's
connect-action answers with a silent Conversation Relay reconnect to the same conversation, and the
new socket lands on bridge B: a second process over the same store, back ends, Orchestrator and
AgentCore Memory, as a load balancer would pick a task that is not stopping. The next caller turn is
answered there, with the call's history reloaded from Memory.

A call whose own hand-off (an escalation) is pending when the stop comes is left alone: its
hand-off completes and nothing is relocated.

Pass criteria are structural (frames, TwiML attributes, call state, journal events, log line
fields, what reached the model), never wording. Each test runs on asyncio and on uvloop
(production's loop). The leak scan runs at teardown (conftest), over both bridges' model inputs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Coroutine
from typing import Any

import pytest
from tac.channels.voice import ConversationRelayProviderConfig, VoiceChannel

from owlbank.catalog import PromptCatalog
from owlbank.pii import PiiGuard
from owlbank.policy import Policy
from owlbank.segments import SegmentLog
from tac_bridge.bridge import Bridge, BridgeConfig, TACMemoryClient
from tac_bridge.bridge import LambdaBackendClient as BridgeBackend
from tests.component.test_bridge_fakes import make_tac
from tests.e2e.harness import (
    BANK_FN,
    THOMAS,
    Call,
    World,
    _inline_io,
    call_sid,
    factor,
    new_scripted_agent,
    say,
    tool,
)

STOP_BUDGET_S = 10.0


@pytest.fixture(params=["asyncio", "uvloop"])
def loop_factory(request: pytest.FixtureRequest) -> Callable[[], asyncio.AbstractEventLoop]:
    if request.param == "uvloop":
        factory: Callable[[], asyncio.AbstractEventLoop] = pytest.importorskip("uvloop").new_event_loop
        return factory
    return asyncio.new_event_loop


def run_on(loop_factory: Callable[[], asyncio.AbstractEventLoop], coro: Coroutine[Any, Any, Any]) -> Any:
    with asyncio.Runner(loop_factory=loop_factory) as runner:
        return runner.run(coro)


class BothAgents:
    """The world's agent as the teardown checks and the leak scan see it: bridge A's and bridge B's
    scripted agents together (every step used, no unscripted turn, every model input scanned)."""

    def __init__(self, *agents: Any) -> None:
        self.agents = agents

    @property
    def unexpected(self) -> int:
        return sum(a.unexpected for a in self.agents)

    @property
    def script(self) -> list[Any]:
        return [s for a in self.agents for s in a.script]

    def inputs_text(self) -> str:
        return "".join(a.inputs_text() for a in self.agents)


class Process:
    """One bridge process: its own TAC, voice channel, agent client and bridge (with its own
    ``instance_id``). Orchestrator, Twilio Memory, the store, the back ends, KMS and AgentCore Memory
    are the stack's shared services."""

    def __init__(self, world: World) -> None:
        self.agent = new_scripted_agent(world.gateway, world.store)
        self.tac = make_tac()
        self.tac.conversation_orchestrator_client = world.tac.conversation_orchestrator_client
        self.tac.conversation_memory_client = world.tac.conversation_memory_client
        self.voice = VoiceChannel(self.tac, config=ConversationRelayProviderConfig(memory_mode="never"))
        policy = Policy.from_store(world.store, ttl_s=60, clock=world.clock)
        cfg = BridgeConfig()
        self.bridge = Bridge(
            store=world.store, agent=self.agent, pii=PiiGuard.for_policy(world.pii, policy),
            backend=BridgeBackend(BANK_FN, client=world.lam),
            memory=TACMemoryClient(self.tac, allow=cfg.memory_trait_groups,
                                   max_age_hours=cfg.web_activity_max_age_hours, now=world.clock),
            catalog=PromptCatalog.from_store(world.store, ttl_s=60, clock=world.clock),
            policy=policy, sealer=world.sealer, journal=SegmentLog(world.store, now=world.clock),
            config=cfg, now=world.clock, io=_inline_io)
        self.tac.on_message_ready(self.bridge.on_message_ready)
        self.tac.on_interrupt(self.bridge.on_interrupt)
        self.bridge.voice = self.voice

    def route_new_sockets_here(self, world: World) -> None:
        """The load balancer: from now on a new ConversationRelay socket reaches this process."""
        world.bridge, world.voice, world.tac = self.bridge, self.voice, self.tac


def two_bridges(make_world: Callable[..., World]) -> tuple[World, Any, Process]:
    """A world whose own bridge is A, plus process B; the conversation is reused on reconnect."""
    world = make_world(config={"reuse_conversation": True})
    agent_a = world.agent
    b = Process(world)
    world.agent = BothAgents(agent_a, b.agent)  # type: ignore[assignment]
    return world, agent_a, b


async def login_thomas(world: World, sid: str) -> Call:
    call = world.dial(THOMAS, sid)
    await call.start()
    await call.press("")  # no input: en-US
    await call.press(factor("C-1001", "zip"))
    assert call.state == "relay"
    return call


def events(records: list[logging.LogRecord], name: str) -> list[logging.LogRecord]:
    return [r for r in records if getattr(r, "event", None) == name]


def relay_of(body: str) -> tuple[ET.Element, ET.Element]:
    root = ET.fromstring(body.encode())
    connect = root.find("Connect")
    assert connect is not None, body
    cr = connect.find("ConversationRelay")
    assert cr is not None, body
    return root, cr


def test_stop_relocates_a_verified_call_to_another_bridge(make_world, caplog, loop_factory) -> None:
    world, agent_a, b = two_bridges(make_world)
    bridge_a = world.bridge
    sid = call_sid(40)
    first, second = "Tell me about my account options.", "And what about opening hours?"
    agent_a.queue(say("I can help with your accounts."))
    b.agent.queue(say("Branches open on weekdays."))

    async def go() -> tuple[Call, dict[str, Any], str]:
        call = await login_thomas(world, sid)
        assert await call.say(first)  # one answered turn on bridge A
        relay_a = call.relay
        assert relay_a is not None
        opens, sent_before = call.relay_opens, len(relay_a.socket.sent)

        await bridge_a.relocate_all(time.monotonic() + STOP_BUDGET_S)

        frames = relay_a.socket.sent[sent_before:]
        ends = [i for i, f in enumerate(frames) if f.get("type") == "end"]
        assert len(ends) == 1, frames
        assert any(f.get("type") == "text" and f.get("last") for f in frames[:ends[0]])  # last:true first
        raw = frames[ends[0]]["handoffData"]
        handoff = json.loads(raw)
        assert handoff["reason"] == "relocate"
        conversation = handoff["conversationId"]  # the Orchestrator conversation bridge A ran
        assert conversation
        relay_a.frames()

        # Conversation Relay closes A's socket after ``end``, then posts the connect-action;
        # the new socket goes to B (A is out of the target group).
        call.handoffs.append(handoff)
        await relay_a.close()
        call.relay = None
        b.route_new_sockets_here(world)
        mark = call.mark()
        body = call._post(call.connect_action or "", {  # noqa: SLF001 - the driver's own webhook
            "CallStatus": "in-progress", "SessionStatus": "ended", "SessionId": "VX" + "c" * 32,
            "SessionDuration": "30", "HandoffData": raw})
        root, cr = relay_of(body)
        assert [el.tag for el in root] == ["Connect"]  # no apology <Say>, nothing before the connect
        assert cr.get("welcomeGreeting") == ""
        assert cr.get("conversationId") == conversation  # the same conversation, not a new one
        assert world.session(sid).conversation_id == conversation
        await call._follow(body)  # noqa: SLF001 - opens the relay on B, as Twilio would
        assert call.state == "relay" and call.relay_opens == opens + 1
        assert call.since(mark) == []  # the caller heard nothing: a short pause only
        assert world.relay_nonces[-1] != world.relay_nonces[-2]  # a fresh one-time nonce

        turns_b = len(b.agent.calls)
        assert await call.say(second)  # the next turn is answered, on B
        assert len(b.agent.calls) == turns_b + 1
        await call.hangup()
        return call, handoff, conversation

    call, handoff, conversation = run_on(loop_factory, go())

    # Bridge A answered the first turn, bridge B the second; A ran no model call after the stop.
    assert [c["user_text"] for c in agent_a.calls] == [first]
    assert [c["user_text"] for c in b.agent.calls] == [second]
    # History continuity, as on any reconnect to another process: B's session is the same call,
    # starts with ``reload``, and the first exchange reached B's model from Memory.
    assert agent_a.sessions == [sid] and agent_a.histories == ["new"]
    assert b.agent.sessions == [sid] and b.agent.histories == ["reload"]
    model = getattr(b.agent, "model", None)
    if model is not None:  # the real Strands client (not the plain protocol fake)
        (sent,) = model.calls
        assert first in json.dumps(sent.messages[:-1])
        assert len(sent.messages) >= 3  # the earlier user and assistant turns, then this one

    # Front door: one relocation counted, the reconnect journaled and logged; no relay failure.
    sess = world.session(sid)
    assert sess.relocations == 1 and sess.relay_failures == 0
    journal = world.journal(sid)
    assert any(e["type"] == "handoff" and e.get("tool") == "relocate" and e.get("outcome") == "requested"
               for e in journal)
    assert any(e["type"] == "handoff" and e.get("outcome") == "relay_relocate" for e in journal)
    assert not any(str(e.get("outcome", "")).startswith("relay_ended") for e in journal)
    (reconnect,) = events(caplog.records, "relay_reconnect")
    assert reconnect.reason == "relocate" and reconnect.relocations == 1
    start, end = events(caplog.records, "stop_handover")
    assert (start.phase, start.calls) == ("start", 1)
    assert (end.phase, end.relocated, end.skipped, end.failed) == ("end", 1, 0, 0)
    assert [r.outcome for r in events(caplog.records, "relocate")] == ["relocated"]
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    # Call end as usual: the conversation closed once, the call marked ended.
    assert sess.ended
    assert world.closer.closed == [(sid, conversation)]
    assert call.handoffs == [handoff]


def test_stop_leaves_a_pending_escalation_to_complete(make_world, caplog, loop_factory) -> None:
    world, agent_a, b = two_bridges(make_world)
    bridge_a = world.bridge
    sid = call_sid(41)
    stops: list[asyncio.Task[None]] = []
    summary = "Caller asked to speak to a person. Verified at level 1."

    def escalate_while_stopping(rec: dict[str, Any]) -> list[Any]:
        # The stop signal arrives while this turn runs: the escalation is in flight.
        stops.append(asyncio.get_running_loop().create_task(
            bridge_a.relocate_all(time.monotonic() + STOP_BUDGET_S)))
        return tool("escalate", "tu_esc", reason="caller_requested_human", summary=summary)

    agent_a.queue(escalate_while_stopping)

    async def go() -> Call:
        call = await login_thomas(world, sid)
        opens = call.relay_opens
        await call.say("I want to speak to a person.")
        (stop,) = stops
        await asyncio.wait_for(stop, STOP_BUDGET_S)
        assert call.state == "queued"  # the escalation's own hand-off completed
        assert call.relay_opens == opens  # no reconnect
        await call.hangup()
        return call

    call = run_on(loop_factory, go())
    ends = [f for s in world.relays for f in s.socket.sent if f.get("type") == "end"]
    assert len(ends) == 1  # one ``end``: the escalation's, never a second one for relocate
    assert all(h.get("reason") != "relocate" for h in call.handoffs)
    assert call.task is not None and call.task["escalation_reason"] == "caller_requested_human"
    assert world.session(sid).relocations == 0
    assert not events(caplog.records, "relay_reconnect")
    skipped = events(caplog.records, "relocate")
    assert [(r.outcome, r.cause) for r in skipped] == [("skipped", "pending_handoff")]
    end = events(caplog.records, "stop_handover")[-1]
    assert (end.relocated, end.skipped, end.failed) == (0, 1, 0)
    assert b.agent.calls == []  # bridge B never saw the call
