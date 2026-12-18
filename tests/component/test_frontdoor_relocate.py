"""The front door's ``relocate`` hand-off: a stopping bridge task hands each call back.

A ``relocate`` under the cap reconnects ConversationRelay at once to the same conversation, with
an empty greeting and no apology, and counts it in ``Session.relocations``. Past the cap of
``MAX_RELOCATIONS`` the call takes today's drop path (apology, one reconnect, then a human), never
a hang-up. Other failures are unchanged, and the signature check still runs first.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest

from lambdas.frontdoor import state as sessions
from lambdas.frontdoor.app import MAX_RELOCATIONS
from tests.component.test_frontdoor_support import (
    Harness,
    all_fixture_factor_values,
    assert_no_leak,
    build,
    make_event,
    relay,
    says,
    sid,
)
from tests.logutil import lines

FD_LOGGER = "lambdas.frontdoor.app"
CONV = "conv_conversation_01m4w5yjaae0nvv2s1ayqbh1fg"
RELOCATE = {"reason": "relocate", "tool": "relocate", "conversationId": CONV, "journal": "jr-1"}


@pytest.fixture
def h(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.DEBUG)
    harness = build(config_kw={"reuse_conversation": True})
    yield harness
    assert_no_leak(harness, caplog.records, all_fixture_factor_values() | harness.sent_factors)


def _events(caplog: pytest.LogCaptureFixture, name: str) -> list[dict[str, Any]]:
    return [x for x in lines(caplog.records, FD_LOGGER) if x["event"] == name]


def _outcomes(h: Harness, call_sid: str) -> list[str]:
    return [str(e.get("outcome")) for e in _journal_events(h, call_sid) if e.get("type") == "handoff"]


def _journal_events(h: Harness, call_sid: str) -> list[dict[str, Any]]:
    out = []
    for item in h.journal(call_sid):
        for key in ("event", "data", "payload"):
            raw = item.get(key)
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except ValueError:
                    continue
            if isinstance(raw, dict):
                out.append(raw)
                break
        else:
            out.append(item)
    return out


def _silent(root: Any) -> None:
    cr = relay(root)
    assert says(root) == [] and root.find("Play") is None
    assert cr.get("welcomeGreeting") == ""
    assert root.find("Hangup") is None and root.find("Enqueue") is None


def test_two_relocates_reconnect_silently_to_the_same_conversation(h, caplog) -> None:
    h.login_thomas(sid(1))
    for n in (1, 2):
        root = h.handoff(sid(1), RELOCATE)
        _silent(root)
        assert relay(root).get("conversationId") == CONV
        sess = h.session(sid(1))
        assert sess.relocations == n and sess.relay_failures == 0
    assert h.state(sid(1)).last_spoken is None  # empty greeting: nothing to repeat
    logged = _events(caplog, "relay_reconnect")
    assert [(x["reason"], x["relocations"]) for x in logged] == [("relocate", 1), ("relocate", 2)]
    assert _outcomes(h, sid(1)).count("relay_relocate") == 2
    assert _events(caplog, "relocate_cap_reached") == []


def test_the_fourth_relocate_takes_the_drop_path_and_never_hangs_up(h, caplog) -> None:
    h.login_thomas(sid(1))
    apology = h.app.d.catalog.text("error.generic", "en-US")
    anything_else = h.app.d.catalog.text("common.anything_else", "en-US")
    for _ in range(MAX_RELOCATIONS):
        _silent(h.handoff(sid(1), RELOCATE))
    root = h.handoff(sid(1), RELOCATE)
    assert says(root) == [apology]
    assert relay(root).get("welcomeGreeting") == anything_else
    assert relay(root).get("conversationId") == CONV
    assert root.find("Hangup") is None
    sess = h.session(sid(1))
    assert sess.relocations == MAX_RELOCATIONS and sess.relay_failures == 1
    [capped] = _events(caplog, "relocate_cap_reached")
    assert capped["relocations"] == MAX_RELOCATIONS and capped["decision"] == "drop_path"
    assert len(_events(caplog, "relay_reconnect")) == MAX_RELOCATIONS
    # The next one escalates to a human, as any repeated drop does: still no hang-up.
    root = h.handoff(sid(1), RELOCATE)
    assert root.find("./Connect") is None and root.find("Enqueue") is not None
    assert root.find("Hangup") is None


def test_a_failed_session_is_unchanged(h, caplog) -> None:
    h.login_thomas(sid(1))
    apology = h.app.d.catalog.text("error.generic", "en-US")
    root = h.xml("connect-action", sid(1), CallStatus="in-progress", SessionStatus="failed",
                 ErrorCode="64102")
    assert says(root) == [apology] and relay(root) is not None
    root = h.xml("connect-action", sid(1), CallStatus="in-progress", SessionStatus="failed",
                 ErrorCode="64102")
    assert root.find("./Connect") is None and root.find("Enqueue") is not None
    sess = h.session(sid(1))
    assert sess.relocations == 0 and sess.relay_failures == 2
    assert _events(caplog, "relay_reconnect") == []


def test_an_unusable_handoff_is_unchanged(h, caplog) -> None:
    h.login_thomas(sid(1))
    root = h.handoff(sid(1), {"reason": "something_else", "conversationId": CONV})
    assert says(root) == [h.app.d.catalog.text("error.generic", "en-US")]
    sess = h.session(sid(1))
    assert sess.relocations == 0 and sess.relay_failures == 1
    assert _events(caplog, "relay_reconnect") == []


def test_relocate_reads_only_the_reason(h) -> None:
    # Other fields, even a tool name or escalation reason, never route a relocate elsewhere.
    h.login_thomas(sid(1))
    _silent(h.handoff(sid(1), {**RELOCATE, "tool": "get_balance", "escalationReason": "no_input",
                               "args": {"account": "checking"}}))
    assert h.session(sid(1)).relocations == 1


def test_past_the_cap_a_pending_tool_does_not_win_over_the_drop_path(h) -> None:
    h.login_thomas(sid(1))
    for _ in range(MAX_RELOCATIONS):
        _silent(h.handoff(sid(1), RELOCATE))
    h.set_pending_tool(sid(1), "get_balance", {"account": "checking"})
    root = h.handoff(sid(1), RELOCATE)
    assert says(root) == [h.app.d.catalog.text("error.generic", "en-US")]
    assert h.session(sid(1)).relay_failures == 1


def test_an_old_session_item_without_the_field_reads_as_zero(h) -> None:
    h.login_thomas(sid(1))
    key = {"call_sid": f"{sid(1)}{sessions.SUFFIX}"}
    item = h.store.get(sessions.TABLE, key)
    assert item is not None
    old = {k: v for k, v in item.items() if k != "relocations"}
    h.store.put(sessions.TABLE, old)
    assert "relocations" not in (h.store.get(sessions.TABLE, key) or {})
    assert h.session(sid(1)).relocations == 0
    _silent(h.handoff(sid(1), RELOCATE))
    assert h.session(sid(1)).relocations == 1


def test_a_bad_signature_is_refused_before_anything_runs(h) -> None:
    h.login_thomas(sid(1))
    params = {"CallSid": sid(1), "AccountSid": "AC" + "b" * 32, "CallStatus": "in-progress",
              "SessionStatus": "ended", "HandoffData": json.dumps(RELOCATE)}
    resp = h.app.handle(make_event("connect-action", params, signature="AAAA" + "=" * 24))
    assert resp == {"statusCode": 403, "headers": {}, "body": ""}
    assert h.session(sid(1)).relocations == 0


def test_new_log_lines_carry_no_text(h, caplog) -> None:
    h.login_thomas(sid(1))
    for _ in range(MAX_RELOCATIONS + 1):
        h.handoff(sid(1), RELOCATE)
    allowed = {"event", "call_sid", "reason", "relocations", "hosting", "decision"}
    for name in ("relay_reconnect", "relocate_cap_reached"):
        for line in _events(caplog, name):
            extra = {k for k in line if k not in allowed and k not in {"component", "level_name"}}
            assert not extra, (name, extra)
            assert CONV not in json.dumps(line, default=str)
