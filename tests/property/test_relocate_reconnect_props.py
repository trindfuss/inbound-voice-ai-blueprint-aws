"""Front-door ``relocate`` properties, the new log lines' included.

Over any sequence of ``connect-action`` callbacks, mixing ``relocate`` hand-offs with other
outcomes (a failed session, an unusable hand-off):

* a ``relocate`` under ``MAX_RELOCATIONS`` always answers with a ConversationRelay reconnect to the
  call's conversation, an empty greeting and no apology, never a hang-up or an escalation, and
  raises ``Session.relocations`` by exactly one while ``relay_failures`` stays as it was;
* past the cap a ``relocate`` takes today's drop path, the same as any other failure: apology and
  reconnect while ``relay_failures`` allows, then a human. No answer is ever a hang-up;
* the new log lines (``relay_reconnect`` with ``reason=relocate``, ``relocate_cap_reached``) carry
  identifiers and counts only.
"""

from __future__ import annotations

import json
import logging
import xml.etree.ElementTree as ET
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from lambdas.frontdoor.app import MAX_RELOCATIONS
from owlbank.segments import clear_sensitive
from tests.component.test_frontdoor_support import build, says
from tests.logutil import fields

SID = "CA" + "e" * 30 + "rl"
CONV = "conv_conversation_01m4w5yjaae0nvv2s1ayqbh1fg"
FD_LOGGER = "lambdas.frontdoor.app"
_PROBE = build()
APOLOGY = _PROBE.app.d.catalog.text("error.generic", "en-US")
ANYTHING_ELSE = _PROBE.app.d.catalog.text("common.anything_else", "en-US")
#: Fields the new log lines may carry: identifiers, counts and fixed words, no text.
ALLOWED = {"event", "call_sid", "reason", "relocations", "hosting", "decision", "component"}

#: Extra HandoffData fields a relocate may carry; only ``reason`` decides.
extras = st.fixed_dictionaries({}, optional={
    "tool": st.sampled_from(["relocate", "get_balance", "escalate"]),
    "journal": st.just("jr-1"),
    "escalationReason": st.sampled_from(["no_input", "caller_requested_human"]),
    "trigger": st.just("keypad"),
})
steps = st.lists(st.one_of(
    st.tuples(st.just("relocate"), extras),
    st.tuples(st.just("failed"), st.sampled_from(["64102", "64105", "64107", ""])),
    st.tuples(st.just("unusable"), st.sampled_from(["", "unknown", "Relocate", "relocated"])),
), min_size=1, max_size=10)


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _send(h: Any, kind: str, arg: Any) -> ET.Element:
    if kind == "relocate":
        return h.handoff(SID, {**arg, "reason": "relocate", "conversationId": CONV})
    if kind == "failed":
        params = {"CallStatus": "in-progress", "SessionStatus": "failed"}
        if arg:
            params["ErrorCode"] = arg
        return h.xml("connect-action", SID, **params)
    return h.handoff(SID, {"reason": arg, "conversationId": CONV})


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seq=steps, max_reconnects=st.integers(min_value=0, max_value=3))
def test_relocate_under_the_cap_is_silent_and_past_it_is_the_drop_path(
        seq: list[tuple[str, Any]], max_reconnects: int) -> None:
    logger = logging.getLogger(FD_LOGGER)
    cap = _Capture()
    logger.addHandler(cap)
    old_level = logger.level
    logger.setLevel(logging.DEBUG)
    try:
        h = build(config_kw={"max_relay_reconnects": max_reconnects, "reuse_conversation": True})
        h.login_thomas(SID)
        relocations = failures = 0
        for kind, arg in seq:
            root = _send(h, kind, arg)
            assert root.find("Hangup") is None  # never a hang-up, on any path
            cr = root.find("./Connect/ConversationRelay")
            sess = h.session(SID)
            if kind == "relocate" and relocations < MAX_RELOCATIONS:
                relocations += 1
                assert cr is not None and cr.get("welcomeGreeting") == ""
                assert cr.get("conversationId") == CONV
                assert says(root) == [] and root.find("Enqueue") is None
                assert sess.relocations == relocations and sess.relay_failures == failures
                continue
            failures += 1
            assert sess.relocations == relocations and sess.relay_failures == failures
            if failures <= max_reconnects:  # today's drop path: apology, reconnect
                assert says(root) == [APOLOGY]
                assert cr is not None and cr.get("welcomeGreeting") == ANYTHING_ELSE
            else:  # then a human; the call has left the AI stage
                assert cr is None and root.find("Enqueue") is not None
                break
        assert relocations <= MAX_RELOCATIONS
        new_lines = [r for r in cap.records
                     if r.getMessage() in ("relay_reconnect", "relocate_cap_reached")]
        assert sum(r.getMessage() == "relay_reconnect" for r in new_lines) == relocations
        for r in new_lines:
            f = fields(r)
            assert set(f) <= ALLOWED, set(f) - ALLOWED
            assert CONV not in json.dumps(f, default=str)
            assert all(isinstance(v, (int, str)) for v in f.values())
    finally:
        logger.removeHandler(cap)
        logger.setLevel(old_level)
        clear_sensitive(SID)
