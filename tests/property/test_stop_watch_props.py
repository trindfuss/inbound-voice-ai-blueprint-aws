"""Properties of the task stop watch over generated stop-record reads.

Each example scripts a fake ``StopRead`` with a sequence of reads: no record, a record (with a
decision time, finite or not, and a stop code, a word or other text carrying a planted marker),
failures (exceptions whose message carries the marker) and reads slower than the read timeout.
After the script every read finds no record. Times are milliseconds on the real clock, asyncio or
uvloop (whose timers can fire early).

* the stop is reported (``on_stop_seen``) exactly once if a record is read, never otherwise, with
  a time no earlier than that read and the record's decision time, and before the first pass;
* the first hand-over pass runs exactly once if a record is read, and never otherwise;
* it runs only after the start gate returned (a generated wait), or after the settle time has
  passed since the record's read when there is no gate or the gate raises;
* further passes follow it, each at least the retry time after the one before, whatever a pass
  reports (a generated count of sessions left per pass, 0 included), until the watch stops, and
  none runs after that;
* no log line from the watch (``stop_watch_started``, ``stop_seen``, the failure lines) carries
  the marker, a caller value, a token or an address: only the fields each line names, a stop-code
  word or ``other``, and numbers.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Callable
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tac_bridge import stop_watch as sw
from tac_bridge.stop_watch import StopRecord, TaskStopWatch
from tests.logutil import lines, text_of

MARKER = "body-marker-91c2"
#: Values that must never reach a log line: a caller's number, a token, an address.
SECRETS = ["+12025550143", "tok_" + MARKER, "10.0.2.106"]
POLL_S = 0.001
SETTLE_S = 0.01
RETRY_S = 0.005
READ_TIMEOUT_S = 0.01

stop_code = st.one_of(st.none(), st.sampled_from(["ServiceSchedulerInitiated", "UserInitiated", "SpotInterruption"]),
                      st.sampled_from([MARKER, *SECRETS, "Stopped by " + MARKER, ""]), st.text(max_size=20))
stopping_at = st.one_of(st.sampled_from([math.nan, math.inf, -math.inf]), st.floats(-1000, 1000))
#: One read: ``("none",)``, ``("record", age_s, code)``, ``("fail", exception class)`` or ``("hang",)``.
read_kind = st.one_of(
    st.just(("none",)),
    st.tuples(st.just("record"), stopping_at, stop_code),
    st.tuples(st.just("fail"), st.sampled_from([RuntimeError, OSError, ValueError, KeyError])),
    st.just(("hang",)),
)
#: Fields each watch line may carry, beyond ``event``.
ALLOWED = {
    "stop_watch_started": {"source", "poll_s"},
    "stop_seen": {"source", "decision_age_ms", "stop_code"},
    "stop_watch_unavailable": {"error_class"},
    "stop_watch_recovered": set(),
    "stop_watch_handover_failed": {"error_class"},
    "stop_watch_mark_failed": {"error_class"},
    "stop_watch_gate_failed": {"error_class"},
}


def loop_factory(name: str) -> Callable[[], asyncio.AbstractEventLoop]:
    if name == "uvloop":
        factory: Callable[[], asyncio.AbstractEventLoop] = pytest.importorskip("uvloop").new_event_loop
        return factory
    return asyncio.new_event_loop


class Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


#: How the first pass is let start: no gate (the settle time), a gate returning after a wait
#: (milliseconds), or a gate that raises (the settle time again).
gate_kind = st.one_of(st.just(("none", 0)), st.integers(0, 15).map(lambda ms: ("wait", ms)),
                      st.just(("raises", 0)))
PASSES = 4


@settings(max_examples=100, deadline=None)
@given(script=st.lists(read_kind, max_size=12), left=st.lists(st.integers(0, 3), max_size=PASSES),
       gate=gate_kind, loop=st.sampled_from(["asyncio", "uvloop"]))
def test_the_first_pass_runs_once_after_a_record_and_the_gate_then_every_retry_until_stop(
        script: list[tuple[Any, ...]], left: list[int], gate: tuple[str, int], loop: str) -> None:
    pending = list(script)
    found: list[tuple[float, float]] = []  # the first record's read time and decision time
    calls: list[tuple[float, bool]] = []
    seen: list[tuple[float, float, float, int]] = []
    gated: list[float] = []  # when the gate returned (or raised)
    reports = list(left)  # sessions left after each pass; 0 once the list runs out
    passes = PASSES
    now_epoch = time.time()

    async def read() -> StopRecord | None:
        kind = pending.pop(0) if pending else ("none",)
        match kind:
            case ("record", age, code):
                stop = StopRecord(now_epoch - age, code)
                if not found:
                    found.append((time.monotonic(), stop.stopping_at_epoch))
                return stop
            case ("fail", exc):
                raise exc(MARKER, *SECRETS)
            case ("hang",):
                await asyncio.sleep(60)
        return None

    expect_stop = any(kind[0] == "record" for kind in script)
    logger = logging.getLogger("tac_bridge.stop_watch")
    capture = Capture()
    old_level = logger.level
    logger.addHandler(capture)
    logger.setLevel(logging.DEBUG)
    stopped_after: list[int] = []

    async def go() -> None:
        finished = asyncio.Event()

        async def on_stop(*, repeat: bool) -> int:
            calls.append((time.monotonic(), repeat))
            if len(calls) == passes:
                finished.set()
            return reports.pop(0) if reports else 0

        def on_stop_seen(seen_at: float, stopping_at_epoch: float) -> None:
            seen.append((seen_at, stopping_at_epoch, time.monotonic(), len(calls)))

        async def start_gate(seen_at: float) -> None:
            try:
                if gate[0] == "raises":
                    raise RuntimeError(MARKER)
                await asyncio.sleep(gate[1] / 1000)
            finally:
                gated.append(time.monotonic())

        watch = TaskStopWatch(on_stop, read_stop=read, poll_s=POLL_S, settle_s=SETTLE_S, retry_s=RETRY_S,
                              on_stop_seen=on_stop_seen, start_gate=None if gate[0] == "none" else start_gate)
        await watch.start()
        if expect_stop:
            await asyncio.wait_for(finished.wait(), 5.0)
        else:
            while pending:  # every scripted read made, then a few more
                await asyncio.sleep(POLL_S)
            await asyncio.sleep(5 * POLL_S)
        await watch.stop()
        stopped_after.append(len(calls))
        await asyncio.sleep(3 * RETRY_S)  # room for a pass after stop to show

    old_timeout = sw.READ_TIMEOUT_S
    sw.READ_TIMEOUT_S = READ_TIMEOUT_S
    try:
        with asyncio.Runner(loop_factory=loop_factory(loop)) as runner:
            runner.run(go())
    finally:
        sw.READ_TIMEOUT_S = old_timeout
        logger.removeHandler(capture)
        logger.setLevel(old_level)

    assert len(calls) == stopped_after[0]  # nothing after stop
    assert len(calls) == (passes if expect_stop else 0)  # whatever each pass reported
    assert len(seen) == (1 if expect_stop else 0)
    if expect_stop:
        ((seen_at, stopping_at_epoch, reported, passes_before),) = seen
        ((read_at, decision),) = found
        assert passes_before == 0 and read_at <= seen_at <= reported <= calls[0][0]
        assert stopping_at_epoch == decision or (math.isnan(stopping_at_epoch) and math.isnan(decision))
        if gate[0] == "wait":
            assert len(gated) == 1 and gated[0] <= calls[0][0]
            assert calls[0][0] - seen_at >= gate[1] / 1000 - 0.002  # the gate's own sleep may wake early
        else:
            assert calls[0][0] - read_at >= SETTLE_S
        assert [repeat for _, repeat in calls] == [False] + [True] * (passes - 1)
        assert all(b[0] - a[0] >= RETRY_S for a, b in zip(calls, calls[1:], strict=False))
    text = text_of(capture.records)
    assert MARKER not in text and not any(secret in text for secret in SECRETS)
    logged = lines(capture.records, "tac_bridge.stop_watch")
    assert logged[0]["event"] == "stop_watch_started"
    for ln in logged:
        assert set(ln) - {"event"} <= ALLOWED[ln["event"]], ln
        code = ln.get("stop_code")
        assert code is None or code == "other" or (code.isalpha() and code.isascii())
        age = ln.get("decision_age_ms")
        assert age is None or isinstance(age, int)


@settings(max_examples=200, deadline=None)
@given(value=st.one_of(st.none(), st.text(max_size=50), st.integers(), st.sampled_from([MARKER, *SECRETS])))
def test_a_stop_code_is_logged_as_itself_only_when_it_is_a_word(value: object) -> None:
    from tac_bridge.stop_watch import stop_code_word

    word = stop_code_word(value)
    if value is None:
        assert word is None
    elif isinstance(value, str) and value.isascii() and value.isalpha() and len(value) <= 40:
        assert word == value
    else:
        assert word == "other"
