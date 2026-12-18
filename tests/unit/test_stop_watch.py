"""The task stop watch: it reads a fake stop record (a scripted ``StopRead``: no record, a record,
failures, slow reads), on asyncio and uvloop. Only when a record appears it reports the stop once
(before any pass) with the record's decision time, waits for its start gate (or the settle time
without one, or when the gate fails), runs the hand-over, then repeats it every ``retry_s`` whatever
it returns, until the watch stops. A failing stop report, start gate and hand-over each log their
own event. ``DynamoStopRead`` against moto and a fake metadata endpoint (httpx ``MockTransport``):
the task ID read once and kept, a failed metadata read raising and retried, no item, a record, a
malformed time; and the hand-over starting while the metadata endpoint still says ``RUNNING``.
Also its wiring: created only on Fargate with the metadata variable and the table set, giving the
bridge the drain's end counted from the record's decision time (unknown for a missing or stale
time, or a missing or invalid ``BRIDGE_DRAIN_S``), gated on this task's target draining, pausing
the bridge's at-once hand-over when a pass defers, and calling ``relocate_all`` with a fresh budget
for each pass that ends before the drain does."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from tac_bridge import stop_watch as sw
from tac_bridge.stop_watch import DynamoStopRead, StopRecord, TaskStopWatch
from tests.logutil import lines, text_of

URL = "http://169.254.170.2/v4/0123abcd"
TASK_ID = "0f1e2d3c4b5a69788796a5b4c3d2e1f0"
TASK_ARN = f"arn:aws:ecs:us-east-1:111111111111:task/owlbank-bridge/{TASK_ID}"
TABLE = "owlbank-bridgestops"
LOGGER = "tac_bridge.stop_watch"
#: Planted in every failure and record: no log line may ever carry it.
MARKER = "body-marker-7f3a"
POLL_S = 0.005
SETTLE_S = 0.05


@pytest.fixture(params=["asyncio", "uvloop"])
def loop_factory(request: pytest.FixtureRequest) -> Callable[[], asyncio.AbstractEventLoop]:
    if request.param == "uvloop":
        factory: Callable[[], asyncio.AbstractEventLoop] = pytest.importorskip("uvloop").new_event_loop
        return factory
    return asyncio.new_event_loop


@pytest.fixture(autouse=True)
def _info_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)


def run_on(loop_factory: Callable[[], asyncio.AbstractEventLoop], coro: Coroutine[Any, Any, Any]) -> Any:
    with asyncio.Runner(loop_factory=loop_factory) as runner:
        return runner.run(coro)


def record(age_s: float = 3.0, code: str | None = "ServiceSchedulerInitiated") -> StopRecord:
    return StopRecord(stopping_at_epoch=time.time() - age_s, stop_code=code)


#: A scripted read: no record, a record, an exception raised, or ``"hang"`` (slower than the timeout).
Item = StopRecord | Exception | str | None


class Records:
    """The fake ``StopRead``: serves ``script`` in order, then ``tail`` forever; records read times."""

    def __init__(self, script: list[Item], tail: Item = None) -> None:
        self.script = list(script)
        self.tail = tail
        self.reads: list[float] = []
        self.found_at: float | None = None

    async def __call__(self) -> StopRecord | None:
        self.reads.append(time.monotonic())
        item = self.script.pop(0) if self.script else self.tail
        if isinstance(item, Exception):
            raise item
        if item == "hang":
            await asyncio.sleep(60)
            return None
        if isinstance(item, StopRecord) and self.found_at is None:
            self.found_at = time.monotonic()
        return item if isinstance(item, StopRecord) else None


class Recorder:
    """The hand-over: records each pass, raises ``error`` if given, and reports ``left[i]`` sessions
    still to hand over after pass ``i`` (0 once the list runs out)."""

    def __init__(self, error: Exception | None = None, left: list[int] | None = None) -> None:
        self.calls: list[float] = []
        self.repeats: list[bool] = []
        self.done = asyncio.Event()
        self.error = error
        self.left = list(left or [])

    async def __call__(self, *, repeat: bool) -> int:
        self.calls.append(time.monotonic())
        self.repeats.append(repeat)
        self.done.set()
        if self.error is not None:
            raise self.error
        return self.left.pop(0) if self.left else 0


async def watch_until_done(reads: Records, rec: Recorder, *, timeout_s: float = 2.0,
                           linger_s: float = 0.03, **kwargs: Any) -> None:
    watch = TaskStopWatch(rec, read_stop=reads, poll_s=POLL_S, settle_s=SETTLE_S, **kwargs)
    await watch.start()
    await asyncio.wait_for(rec.done.wait(), timeout_s)
    await asyncio.sleep(linger_s)  # long enough for a second call or another read to show
    await watch.stop()


def events(caplog: pytest.LogCaptureFixture, name: str) -> list[dict[str, Any]]:
    return [ln for ln in lines(caplog.records, LOGGER) if ln["event"] == name]


def test_no_record_then_a_record_runs_the_hand_over_once_after_the_settle_time(
        loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    reads = Records([None, None, record(age_s=4.2, code="UserInitiated")])
    rec = Recorder()
    run_on(loop_factory, watch_until_done(reads, rec))
    assert len(rec.calls) == 1
    assert reads.found_at is not None and rec.calls[0] - reads.found_at >= SETTLE_S
    assert len(reads.reads) == 3  # reading ends at the record
    (started,) = events(caplog, "stop_watch_started")
    assert set(started) - {"event"} == {"source", "poll_s"}
    assert (started["source"], started["poll_s"]) == ("stop_record", POLL_S)
    (seen,) = events(caplog, "stop_seen")
    assert set(seen) - {"event"} == {"source", "decision_age_ms", "stop_code"}
    assert (seen["source"], seen["stop_code"]) == ("stop_record", "UserInitiated")
    assert 4200 <= seen["decision_age_ms"] < 5200
    assert {r.levelno for r in caplog.records if r.name == LOGGER} == {logging.INFO}


def test_the_watch_reads_every_ten_seconds_by_default() -> None:
    watch = TaskStopWatch(Recorder(), read_stop=Records([]))
    assert (watch._poll_s, watch._settle_s, watch._retry_s) == (10.0, 10.0, 15.0)


def test_the_hand_over_never_runs_without_a_record(loop_factory: Any) -> None:
    reads = Records([None, RuntimeError(MARKER), None])
    rec = Recorder()
    seen: list[float] = []

    async def go() -> None:
        watch = TaskStopWatch(rec, read_stop=reads, poll_s=POLL_S, settle_s=0.0,
                              on_stop_seen=lambda seen_at, at: seen.append(seen_at))
        await watch.start()
        await asyncio.sleep(0.15)
        await watch.stop()

    run_on(loop_factory, go())
    assert rec.calls == [] and seen == [] and len(reads.reads) > 4  # it kept reading


@pytest.mark.parametrize(("code", "logged"), [
    (None, None), ("SpotInterruption", "SpotInterruption"), (MARKER, "other"), ("", "other"),
    ("Task stopped " + MARKER, "other"), ("A" * 41, "other")])
def test_the_stop_code_is_logged_only_as_a_word(
        loop_factory: Any, caplog: pytest.LogCaptureFixture, code: str | None, logged: str | None) -> None:
    run_on(loop_factory, watch_until_done(Records([record(code=code)]), Recorder()))
    (seen,) = events(caplog, "stop_seen")
    assert seen["stop_code"] == logged
    assert MARKER not in text_of(caplog.records)


def test_a_record_with_no_time_is_seen_with_no_age(loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    got: list[float] = []
    run_on(loop_factory, watch_until_done(Records([StopRecord(math.nan, None)]), Recorder(),
                                          on_stop_seen=lambda seen_at, at: got.append(at)))
    (seen,) = events(caplog, "stop_seen")
    assert seen["decision_age_ms"] is None and seen["stop_code"] is None
    assert len(got) == 1 and math.isnan(got[0])


def test_each_outage_is_logged_once_and_its_end_once(loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    reads = Records([RuntimeError(MARKER), OSError(MARKER), None, ValueError(MARKER), None, record()])
    rec = Recorder()
    run_on(loop_factory, watch_until_done(reads, rec))
    assert [ln["error_class"] for ln in events(caplog, "stop_watch_unavailable")] == ["RuntimeError", "ValueError"]
    assert all(set(ln) - {"event"} == {"error_class"} for ln in events(caplog, "stop_watch_unavailable"))
    assert len(events(caplog, "stop_watch_recovered")) == 2
    assert all(r.levelno == logging.WARNING for r in caplog.records if r.getMessage() == "stop_watch_unavailable")
    assert len(rec.calls) == 1
    assert MARKER not in text_of(caplog.records)


def test_a_read_slower_than_its_timeout_counts_as_failed(
        loop_factory: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sw, "READ_TIMEOUT_S", 0.02)
    reads = Records(["hang", record()])
    rec = Recorder()

    async def go() -> None:
        watch = TaskStopWatch(rec, read_stop=reads, poll_s=POLL_S, settle_s=0.0)
        started = time.monotonic()
        await watch.start()
        await asyncio.wait_for(rec.done.wait(), 0.5)
        assert time.monotonic() - started < 0.5
        await watch.stop()

    run_on(loop_factory, go())
    (ln,) = events(caplog, "stop_watch_unavailable")
    assert ln["error_class"] == "TimeoutError"


def test_the_poll_and_settle_waits_sleep_again_when_the_loop_wakes_early(
        loop_factory: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    real_sleep = asyncio.sleep
    wakes: list[float] = []

    async def early(delay: float, result: Any = None) -> Any:
        wakes.append(delay)
        return await real_sleep(delay * 0.4, result)  # a timer that fires well before its due time

    reads = Records([None, record()])
    rec = Recorder()

    async def go() -> None:
        monkeypatch.setattr(sw.asyncio, "sleep", early)
        try:
            await watch_until_done(reads, rec, linger_s=0.0)
        finally:
            monkeypatch.setattr(sw.asyncio, "sleep", real_sleep)

    run_on(loop_factory, go())
    assert reads.reads[1] - reads.reads[0] >= POLL_S
    assert reads.found_at is not None and rec.calls[0] - reads.found_at >= SETTLE_S
    assert len(wakes) > 2  # the waits were rescheduled


def test_an_error_from_the_hand_over_is_logged_by_class_and_never_raised(
        loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    reads = Records([record()])
    rec = Recorder(error=RuntimeError(MARKER))
    run_on(loop_factory, watch_until_done(reads, rec))  # the default retry_s: no second pass yet
    (ln,) = events(caplog, "stop_watch_handover_failed")
    assert set(ln) == {"event", "error_class"} and ln["error_class"] == "RuntimeError"
    assert len(rec.calls) == 1 and len(reads.reads) == 1
    assert MARKER not in text_of(caplog.records)


RETRY_S = 0.04


async def watch_for(reads: Records, rec: Recorder, seconds: float, **kwargs: Any) -> None:
    watch = TaskStopWatch(rec, read_stop=reads, poll_s=POLL_S, settle_s=SETTLE_S, retry_s=RETRY_S, **kwargs)
    await watch.start()
    await asyncio.sleep(seconds)
    await watch.stop()


def test_the_hand_over_repeats_every_retry_until_the_watch_stops_whatever_it_returns(loop_factory: Any) -> None:
    reads = Records([None, record()])
    rec = Recorder(left=[2, 0, 1, 0])  # then 0 every pass
    run_on(loop_factory, watch_for(reads, rec, SETTLE_S + 8 * RETRY_S))
    assert len(rec.calls) >= 5  # passes go on after one reports nothing left
    assert rec.repeats[0] is False and all(rec.repeats[1:])
    assert reads.found_at is not None and rec.calls[0] - reads.found_at >= SETTLE_S
    gaps = [b - a for a, b in zip(rec.calls, rec.calls[1:], strict=False)]
    assert all(gap >= RETRY_S for gap in gaps), gaps
    assert len(reads.reads) == 2  # reading ended at the record; the repeats read nothing


def test_the_repeats_end_when_the_watch_stops(loop_factory: Any) -> None:
    reads = Records([record()])
    rec = Recorder(left=[1] * 1000)

    async def go() -> None:
        watch = TaskStopWatch(rec, read_stop=reads, poll_s=POLL_S, settle_s=0.0, retry_s=RETRY_S)
        await watch.start()
        await asyncio.sleep(2.5 * RETRY_S)
        await watch.stop()
        passes = len(rec.calls)
        await asyncio.sleep(3 * RETRY_S)
        assert len(rec.calls) == passes  # nothing runs after stop

    run_on(loop_factory, go())
    assert 2 <= len(rec.calls) <= 4 and rec.repeats[0] is False and all(rec.repeats[1:])


def test_a_failed_pass_is_retried_after_the_retry_time(loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    reads = Records([record()])
    rec = Recorder(error=RuntimeError(MARKER))
    run_on(loop_factory, watch_for(reads, rec, SETTLE_S + 2.5 * RETRY_S))
    assert len(rec.calls) >= 2 and all(rec.repeats[1:])
    assert len(events(caplog, "stop_watch_handover_failed")) == len(rec.calls)
    assert MARKER not in text_of(caplog.records)


def test_the_retry_wait_sleeps_again_when_the_loop_wakes_early(
        loop_factory: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    real_sleep = asyncio.sleep

    async def early(delay: float, result: Any = None) -> Any:
        return await real_sleep(delay * 0.4, result)

    reads = Records([record()])
    rec = Recorder()

    async def go() -> None:
        watch = TaskStopWatch(rec, read_stop=reads, poll_s=POLL_S, settle_s=SETTLE_S, retry_s=RETRY_S)
        monkeypatch.setattr(sw.asyncio, "sleep", early)  # the module object: every sleep wakes early
        try:
            await watch.start()
            started = time.monotonic()
            while len(rec.calls) < 3 and time.monotonic() - started < 2.0:
                await real_sleep(0.002)
        finally:
            monkeypatch.setattr(sw.asyncio, "sleep", real_sleep)
        await real_sleep(2 * RETRY_S)
        await watch.stop()

    run_on(loop_factory, go())
    assert len(rec.calls) >= 3
    assert all(b - a >= RETRY_S for a, b in zip(rec.calls, rec.calls[1:], strict=False))


def test_stop_cancels_reading_and_a_running_hand_over(loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    reads = Records([None, record()])
    entered = asyncio.Event()
    cancelled: list[bool] = []

    async def hangs(*, repeat: bool) -> int:
        entered.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        return 0

    async def go() -> None:
        watch = TaskStopWatch(hangs, read_stop=reads, poll_s=POLL_S, settle_s=0.0)
        await watch.start()
        await watch.start()  # a second start does nothing
        await asyncio.wait_for(entered.wait(), 1.0)
        await watch.stop()
        await watch.stop()  # a second stop does nothing
        idle = TaskStopWatch(hangs, read_stop=reads, poll_s=POLL_S)
        await idle.stop()  # never started

    run_on(loop_factory, go())
    assert cancelled == [True]
    assert len(events(caplog, "stop_watch_started")) == 1


def test_stop_while_reading_ends_the_loop(loop_factory: Any) -> None:
    reads = Records([])
    rec = Recorder()

    async def go() -> None:
        watch = TaskStopWatch(rec, read_stop=reads, poll_s=POLL_S, settle_s=0.0)
        await watch.start()
        await asyncio.sleep(0.03)
        await watch.stop()
        count = len(reads.reads)
        await asyncio.sleep(0.03)
        assert len(reads.reads) == count  # nothing reads after stop

    run_on(loop_factory, go())
    assert rec.calls == []


def test_invalid_intervals_are_refused() -> None:
    with pytest.raises(ValueError, match="poll_s"):
        TaskStopWatch(Recorder(), read_stop=Records([]), poll_s=0)
    with pytest.raises(ValueError, match="settle_s"):
        TaskStopWatch(Recorder(), read_stop=Records([]), settle_s=-1)
    with pytest.raises(ValueError, match="retry_s"):
        TaskStopWatch(Recorder(), read_stop=Records([]), retry_s=0)


# --------------------------------------------------------------------------- stopping and the start


class Gate:
    """A start gate: records the time it was given and when it was awaited; returns after
    ``wait_s``, or raises ``error``."""

    def __init__(self, wait_s: float = 0.0, error: Exception | None = None) -> None:
        self.wait_s = wait_s
        self.error = error
        self.calls: list[tuple[float, float]] = []

    async def __call__(self, seen_at: float) -> None:
        self.calls.append((seen_at, time.monotonic()))
        if self.error is not None:
            raise self.error
        await asyncio.sleep(self.wait_s)


def test_the_stop_is_reported_once_with_its_time_and_decision_before_the_first_pass(loop_factory: Any) -> None:
    rec_ = record(age_s=7.5)
    reads = Records([None, rec_])
    seen: list[tuple[float, float, float, int]] = []
    rec = Recorder(left=[0, 0, 0])

    def on_stop_seen(seen_at: float, stopping_at_epoch: float) -> None:
        seen.append((seen_at, stopping_at_epoch, time.monotonic(), len(rec.calls)))

    run_on(loop_factory, watch_for(reads, rec, SETTLE_S + 4 * RETRY_S, on_stop_seen=on_stop_seen))
    ((seen_at, stopping_at, called, passes_before),) = seen
    assert passes_before == 0 and len(rec.calls) >= 3
    assert stopping_at == rec_.stopping_at_epoch
    assert reads.found_at is not None and reads.found_at <= seen_at <= called <= rec.calls[0]


def test_the_stop_is_reported_even_while_the_passes_hand_nothing_over(loop_factory: Any) -> None:
    reads = Records([record()])
    seen: list[float] = []
    rec = Recorder(left=[1] * 100)  # every pass defers
    run_on(loop_factory, watch_for(reads, rec, SETTLE_S + 3 * RETRY_S,
                                   on_stop_seen=lambda seen_at, at: seen.append(seen_at)))
    assert len(seen) == 1 and len(rec.calls) >= 2


def test_a_failing_stop_report_is_logged_and_the_passes_still_run(
        loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    reads = Records([record()])
    rec = Recorder()

    def raises(seen_at: float, stopping_at_epoch: float) -> None:
        raise RuntimeError(MARKER)

    run_on(loop_factory, watch_for(reads, rec, SETTLE_S + RETRY_S, on_stop_seen=raises))
    assert rec.calls
    (ln,) = [ln for ln in lines(caplog.records, LOGGER)
             if ln["event"].startswith("stop_watch_") and ln["event"] != "stop_watch_started"]
    assert ln["event"] == "stop_watch_mark_failed"
    assert set(ln) == {"event", "error_class"} and ln["error_class"] == "RuntimeError"
    assert MARKER not in text_of(caplog.records)


def test_the_start_gate_replaces_the_settle_time(loop_factory: Any) -> None:
    reads = Records([record()])
    rec = Recorder()
    gate = Gate(wait_s=0.0)

    async def go() -> None:
        watch = TaskStopWatch(rec, read_stop=reads, poll_s=POLL_S, settle_s=10.0, retry_s=10.0, start_gate=gate)
        await watch.start()
        await asyncio.wait_for(rec.done.wait(), 1.0)  # long before the 10 s settle time
        await watch.stop()

    run_on(loop_factory, go())
    ((seen_at, awaited),) = gate.calls
    assert reads.found_at is not None and reads.found_at <= seen_at <= awaited <= rec.calls[0]


def test_the_first_pass_waits_for_the_start_gate(loop_factory: Any) -> None:
    reads = Records([record()])
    rec = Recorder()
    gate = Gate(wait_s=0.1)
    run_on(loop_factory, watch_for(reads, rec, 0.1 + RETRY_S, start_gate=gate))
    ((seen_at, _),) = gate.calls
    assert rec.calls and rec.calls[0] - seen_at >= 0.1 - 0.002  # the gate's own sleep may wake early


def test_a_failing_start_gate_falls_back_to_the_settle_time(
        loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    reads = Records([record()])
    rec = Recorder()
    gate = Gate(error=RuntimeError(MARKER))
    run_on(loop_factory, watch_for(reads, rec, SETTLE_S + RETRY_S, start_gate=gate))
    assert reads.found_at is not None and rec.calls and rec.calls[0] - reads.found_at >= SETTLE_S
    (ln,) = events(caplog, "stop_watch_gate_failed")
    assert set(ln) == {"event", "error_class"} and ln["error_class"] == "RuntimeError"
    assert MARKER not in text_of(caplog.records)


# --------------------------------------------------------------------------- reading the record


@pytest.fixture
def table(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A moto DynamoDB client with the stop-record table."""
    boto3 = pytest.importorskip("boto3")
    from moto import mock_aws

    for var, val in {"AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing",
                     "AWS_SESSION_TOKEN": "testing", "AWS_DEFAULT_REGION": "us-east-1"}.items():
        monkeypatch.setenv(var, val)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    with mock_aws():
        client = boto3.client("dynamodb", region_name="us-east-1")
        client.create_table(TableName=TABLE, KeySchema=[{"AttributeName": "task_id", "KeyType": "HASH"}],
                            AttributeDefinitions=[{"AttributeName": "task_id", "AttributeType": "S"}],
                            BillingMode="PAY_PER_REQUEST")
        yield client


def put(client: Any, task_id: str, stopping_at: str | None, code: str | None = None) -> None:
    item: dict[str, Any] = {"task_id": {"S": task_id}, "expires_at": {"N": str(int(time.time()) + 7200)}}
    if stopping_at is not None:
        item["stopping_at"] = {"S": stopping_at}
    if code is not None:
        item["stop_code"] = {"S": code}
    client.put_item(TableName=TABLE, Item=item)


class FakeMetadata:
    """The container metadata endpoint's ``/task``: serves ``script`` in order, then a ``RUNNING``
    body with the task ARN forever; counts reads."""

    def __init__(self, script: list[httpx.Response | Exception] | None = None) -> None:
        self.script = list(script or [])
        self.reads = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.method == "GET" and str(request.url) == URL + "/task"
        self.reads += 1
        item = self.script.pop(0) if self.script else running()
        if isinstance(item, Exception):
            raise item
        return item

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))


def running(arn: object = TASK_ARN) -> httpx.Response:
    return httpx.Response(200, json={"TaskARN": arn, "DesiredStatus": "RUNNING", "KnownStatus": "RUNNING",
                                     "Note": MARKER})


def test_no_item_reads_as_no_record_and_the_task_id_is_read_once(table: Any) -> None:
    meta = FakeMetadata()

    async def go() -> list[StopRecord | None]:
        async with meta.client() as http:
            read = DynamoStopRead(TABLE, URL + "/", dynamodb=table, http=http)
            first = await read()
            put(table, "another-task", "2026-12-17T15:15:50.700Z")
            return [first, await read()]

    assert asyncio.run(go()) == [None, None]
    assert meta.reads == 1  # the task ID is kept


@pytest.mark.parametrize(("stored", "expected"), [
    ("2026-12-17T15:15:50.700Z", datetime(2026, 12, 17, 15, 15, 50, 700000, tzinfo=UTC).timestamp()),
    ("2026-12-17T15:15:50.7+00:00", datetime(2026, 12, 17, 15, 15, 50, 700000, tzinfo=UTC).timestamp()),
    ("2026-12-17T15:15:50", datetime(2026, 12, 17, 15, 15, 50, tzinfo=UTC).timestamp()),
])
def test_a_record_gives_its_decision_time_and_stop_code(table: Any, stored: str, expected: float) -> None:
    put(table, TASK_ID, stored, "ServiceSchedulerInitiated")

    async def go() -> StopRecord | None:
        async with FakeMetadata().client() as http:
            return await DynamoStopRead(TABLE, URL, dynamodb=table, http=http)()

    got = asyncio.run(go())
    assert got == StopRecord(expected, "ServiceSchedulerInitiated")


@pytest.mark.parametrize("stored", [None, "yesterday", "", "2026-13-40T99:00:00Z"])
def test_a_missing_or_malformed_time_gives_a_record_with_no_time(table: Any, stored: str | None) -> None:
    put(table, TASK_ID, stored)

    async def go() -> StopRecord | None:
        async with FakeMetadata().client() as http:
            return await DynamoStopRead(TABLE, URL, dynamodb=table, http=http)()

    got = asyncio.run(go())
    assert got is not None and math.isnan(got.stopping_at_epoch) and got.stop_code is None


@pytest.mark.parametrize("failure", [
    httpx.ConnectError(MARKER), httpx.Response(500, text=MARKER), httpx.Response(200, text="<" + MARKER),
    running(arn=None), running(arn=7), running(arn="arn:aws:ecs:us-east-1:111111111111:task/"),
    running(arn="task/has spaces " + MARKER)])
def test_without_a_task_id_a_read_raises_and_the_next_one_tries_again(table: Any, failure: Any) -> None:
    meta = FakeMetadata([failure])
    put(table, TASK_ID, "2026-12-17T15:15:50Z")

    async def go() -> StopRecord | None:
        async with meta.client() as http:
            read = DynamoStopRead(TABLE, URL, dynamodb=table, http=http)
            with pytest.raises(Exception):  # noqa: B017 - any failure is an outage to the watch
                await read()
            return await read()

    got = asyncio.run(go())
    assert got is not None and meta.reads == 2


def test_a_failing_table_read_raises(table: Any) -> None:
    async def go() -> None:
        async with FakeMetadata().client() as http:
            await DynamoStopRead("no-such-table", URL, dynamodb=table, http=http)()

    with pytest.raises(Exception, match="ResourceNotFound"):
        asyncio.run(go())


def test_the_read_makes_a_bounded_client_and_ignores_proxy_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    made_http: list[dict[str, Any]] = []
    made_boto: list[dict[str, Any]] = []
    gets: list[dict[str, Any]] = []

    class Http:
        def __init__(self, **kwargs: Any) -> None:
            made_http.append(kwargs)

        async def __aenter__(self) -> Http:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            pass

        async def get(self, url: str, **_kw: Any) -> httpx.Response:
            return httpx.Response(200, json={"TaskARN": TASK_ARN}, request=httpx.Request("GET", url))

    class Dynamo:
        def get_item(self, **kwargs: Any) -> dict[str, Any]:
            gets.append(kwargs)
            return {}

    def client(service: str, **kwargs: Any) -> Dynamo:
        made_boto.append({"service": service, **kwargs})
        return Dynamo()

    monkeypatch.setattr(sw, "httpx", SimpleNamespace(AsyncClient=Http))
    monkeypatch.setattr("boto3.client", client)
    assert asyncio.run(DynamoStopRead(TABLE, URL, region_name="us-east-1")()) is None
    ((http_kwargs,), (boto,), (get,)) = made_http, made_boto, gets
    assert http_kwargs["trust_env"] is False
    assert boto["service"] == "dynamodb" and boto["region_name"] == "us-east-1"
    config = boto["config"]
    assert (config.connect_timeout, config.read_timeout) == (2.0, 2.0)
    assert config.retries["total_max_attempts"] == 2
    assert get == {"TableName": TABLE, "Key": {"task_id": {"S": TASK_ID}}, "ConsistentRead": False}


def test_the_hand_over_starts_from_the_record_while_the_metadata_still_says_running(
        loop_factory: Any, table: Any, caplog: pytest.LogCaptureFixture) -> None:
    """ECS shows ``STOPPED`` at the metadata endpoint only at SIGTERM: detection must not wait for it."""
    meta = FakeMetadata()  # RUNNING on every read
    rec = Recorder()

    async def go() -> None:
        async with meta.client() as http:
            read = DynamoStopRead(TABLE, URL, dynamodb=table, http=http)
            watch = TaskStopWatch(rec, read_stop=read, poll_s=POLL_S, settle_s=0.0)
            await watch.start()
            await asyncio.sleep(10 * POLL_S)
            assert rec.calls == []
            put(table, TASK_ID, datetime.now(UTC).isoformat(), "ServiceSchedulerInitiated")
            await asyncio.wait_for(rec.done.wait(), 2.0)
            await watch.stop()

    run_on(loop_factory, go())
    assert len(rec.calls) == 1 and meta.reads == 1
    (seen,) = events(caplog, "stop_seen")
    assert seen["source"] == "stop_record" and 0 <= seen["decision_age_ms"] < 2000
    assert MARKER not in text_of(caplog.records) and TASK_ID not in text_of(caplog.records)


# --------------------------------------------------------------------------- wiring

APP_LOGGER = "tac_bridge.app"


class FakeBridge:
    """What the watch's wiring calls on the bridge; deadlines from the bridge's own rule."""

    def __init__(self) -> None:
        self.relocations: list[tuple[float, str, bool]] = []
        self.stopping: list[float | None] = []
        self.paused = 0

    async def relocate_all(self, deadline: float, *, trigger: str = "stop_signal",
                           repeat: bool = False) -> Any:
        self.relocations.append((deadline, trigger, repeat))
        return SimpleNamespace(remaining=len(self.relocations) % 2)

    def relocate_remaining(self) -> int:
        return 1

    def mark_stopping(self, drain_end: float | None = None) -> None:
        self.stopping.append(drain_end)

    def pause_handover(self) -> None:
        self.paused += 1

    open_ = False
    stop_signal = False

    def handover_open(self) -> bool:
        return self.open_

    def stop_signal_running(self) -> bool:
        return self.stop_signal

    def stop_pass_deadline(self, budget: float) -> float:
        from tac_bridge.bridge import stop_pass_deadline

        drain_end = next((d for d in reversed(self.stopping) if d is not None), None)
        return stop_pass_deadline(time.monotonic(), budget, drain_end)


WATCH_ENV = {"ECS_CONTAINER_METADATA_URI_V4": URL, "OWLBANK_TABLE_BRIDGESTOPS": TABLE, "AWS_REGION": "us-east-1"}


def test_the_watch_is_made_only_on_fargate_with_the_metadata_endpoint_and_the_table(
        caplog: pytest.LogCaptureFixture) -> None:
    pytest.importorskip("tac")
    from tac_bridge.app import stop_watch_from_env
    from tac_bridge.peer_check import PeerGatedHandOver

    caplog.set_level(logging.INFO, logger=APP_LOGGER)
    bridge: Any = FakeBridge()
    env = {**WATCH_ENV, "BRIDGE_DRAIN_S": "300"}
    assert stop_watch_from_env({}, "fargate", bridge) is None
    assert stop_watch_from_env({**env, "ECS_CONTAINER_METADATA_URI_V4": ""}, "fargate", bridge) is None
    assert stop_watch_from_env(env, "agentcore", bridge) is None
    assert [ln for ln in lines(caplog.records, APP_LOGGER) if ln["event"] == "stop_watch_not_configured"] == []
    watch = stop_watch_from_env(env, "fargate", bridge)
    assert isinstance(watch, TaskStopWatch)
    read = watch._read_stop
    assert isinstance(read, DynamoStopRead)
    assert (read._table, read._task_url, read._region) == (TABLE, URL + "/task", "us-east-1")
    assert (watch._poll_s, watch._settle_s, watch._retry_s) == (10.0, 10.0, 15.0)
    gate = watch._on_stop
    assert isinstance(gate, PeerGatedHandOver)
    assert watch._start_gate == gate.wait_to_start  # the peer gate decides when the first pass starts
    assert gate._on_defer == bridge.pause_handover  # a deferred pass pauses the at-once hand-over
    # A pass with nothing pending checks only while the hand-over is open and no stop-signal run goes.
    assert gate._is_open is not None
    for open_, stop_signal in [(False, False), (True, False), (True, True), (False, True)]:
        bridge.open_, bridge.stop_signal = open_, stop_signal
        assert gate._is_open() is (open_ and not stop_signal)


@pytest.mark.parametrize("table_value", [None, ""])
def test_without_the_table_there_is_no_watch_and_one_warning(
        caplog: pytest.LogCaptureFixture, table_value: str | None) -> None:
    pytest.importorskip("tac")
    from tac_bridge.app import stop_watch_from_env

    caplog.set_level(logging.INFO, logger=APP_LOGGER)
    env = {k: v for k, v in WATCH_ENV.items() if k != "OWLBANK_TABLE_BRIDGESTOPS"}
    if table_value is not None:
        env["OWLBANK_TABLE_BRIDGESTOPS"] = table_value
    bridge: Any = FakeBridge()
    assert stop_watch_from_env({**env, "BRIDGE_DRAIN_S": "300"}, "fargate", bridge) is None
    (ln,) = [ln for ln in lines(caplog.records, APP_LOGGER) if ln["event"] == "stop_watch_not_configured"]
    assert set(ln) - {"event", "component"} == {"reason"} and ln["reason"] == "missing_table"
    assert [r.levelno for r in caplog.records if r.getMessage() == "stop_watch_not_configured"] == [logging.WARNING]


def test_during_the_stop_signals_run_a_watcher_pass_with_nothing_pending_makes_no_check() -> None:
    pytest.importorskip("tac")
    from tac_bridge.app import stop_watch_from_env
    from tac_bridge.peer_check import PeerGatedHandOver

    fake = FakeBridge()
    fake.open_ = fake.stop_signal = True
    fake.relocate_remaining = lambda: 0  # type: ignore[method-assign]
    bridge: Any = fake
    watch = stop_watch_from_env({**WATCH_ENV, "BRIDGE_DRAIN_S": "300"}, "fargate", bridge)
    assert watch is not None
    gate = watch._on_stop
    assert isinstance(gate, PeerGatedHandOver)
    checks: list[int] = []

    async def check() -> Any:
        checks.append(1)
        raise AssertionError("no check expected")

    gate._check = check
    assert asyncio.run(gate(repeat=True)) == 0
    assert checks == [] and fake.paused == 0 and fake.relocations == []
    fake.stop_signal = False  # once that run is over the empty pass checks again
    asyncio.run(gate(repeat=True))
    assert checks == [1]


def test_the_watchs_hand_over_relocates_with_the_stop_budget(caplog: pytest.LogCaptureFixture) -> None:
    """Without ``BRIDGE_DRAIN_S`` each pass gets the stop signal's whole budget, fresh, and the
    missing value is warned once, when the watch is made."""
    pytest.importorskip("tac")
    from tac_bridge.app import stop_watch_from_env
    from tac_bridge.serve import RELOCATE_BUDGET_S

    caplog.set_level(logging.INFO, logger=APP_LOGGER)
    fake = FakeBridge()
    bridge: Any = fake
    watch = stop_watch_from_env(WATCH_ENV, "fargate", bridge)
    assert watch is not None and watch._on_stop_seen is not None
    warned = [ln for ln in lines(caplog.records, APP_LOGGER) if ln["event"] == "stop_watch_drain_unknown"]
    assert [ln["reason"] for ln in warned] == ["missing"]
    watch._on_stop_seen(time.monotonic(), time.time())
    assert fake.stopping == [None]
    before = time.monotonic()
    assert asyncio.run(watch._on_stop(repeat=False)) == 1  # the run's ``remaining``
    middle = time.monotonic()
    assert asyncio.run(watch._on_stop(repeat=True)) == 0
    (first, second) = fake.relocations
    assert [(trigger, repeat) for _, trigger, repeat in fake.relocations] == [
        ("stop_record", False), ("stop_record", True)]
    assert before + RELOCATE_BUDGET_S <= first[0] <= middle + RELOCATE_BUDGET_S
    assert middle + RELOCATE_BUDGET_S <= second[0] <= time.monotonic() + RELOCATE_BUDGET_S  # a fresh budget
    assert len([ln for ln in lines(caplog.records, APP_LOGGER)
                if ln["event"] == "stop_watch_drain_unknown"]) == 1  # once, not per pass


def test_with_the_drain_known_the_stop_marks_its_end_from_the_decision_and_each_pass_ends_before_it(
        caplog: pytest.LogCaptureFixture) -> None:
    pytest.importorskip("tac")
    from tac_bridge.app import stop_watch_from_env
    from tac_bridge.bridge import DRAIN_MARGIN_S

    caplog.set_level(logging.INFO, logger=APP_LOGGER)
    fake = FakeBridge()
    bridge: Any = fake
    watch = stop_watch_from_env({**WATCH_ENV, "BRIDGE_DRAIN_S": "60"}, "fargate", bridge)
    assert watch is not None and watch._on_stop_seen is not None
    seen_at = time.monotonic()
    watch._on_stop_seen(seen_at, time.time() - 12.0)  # the record found 12 s after the decision
    (drain_end,) = fake.stopping
    assert drain_end is not None and abs(drain_end - (seen_at + 48.0)) < 0.5
    asyncio.run(watch._on_stop(repeat=False))
    ((deadline, _, _),) = fake.relocations
    assert deadline == drain_end - DRAIN_MARGIN_S  # earlier than the 90 s budget
    assert [ln for ln in lines(caplog.records, APP_LOGGER) if ln["event"] == "stop_watch_drain_unknown"] == []


@pytest.mark.parametrize(("stopping_at", "reason"), [
    (math.nan, "no_stop_time"), (math.inf, "no_stop_time"), (-math.inf, "no_stop_time"),
    ("stale", "stale_record")])
def test_a_record_with_no_time_or_older_than_the_drain_leaves_the_drain_end_unknown_and_warns(
        caplog: pytest.LogCaptureFixture, stopping_at: Any, reason: str) -> None:
    pytest.importorskip("tac")
    from tac_bridge.app import stop_watch_from_env
    from tac_bridge.serve import RELOCATE_BUDGET_S

    caplog.set_level(logging.INFO, logger=APP_LOGGER)
    fake = FakeBridge()
    bridge: Any = fake
    watch = stop_watch_from_env({**WATCH_ENV, "BRIDGE_DRAIN_S": "60"}, "fargate", bridge)
    assert watch is not None and watch._on_stop_seen is not None
    watch._on_stop_seen(time.monotonic(), time.time() - 61.0 if stopping_at == "stale" else stopping_at)
    assert fake.stopping == [None]
    (ln,) = [ln for ln in lines(caplog.records, APP_LOGGER) if ln["event"] == "stop_watch_drain_unknown"]
    assert set(ln) - {"event", "component"} == {"reason"} and ln["reason"] == reason
    assert [r.levelno for r in caplog.records if r.getMessage() == "stop_watch_drain_unknown"] == [logging.WARNING]
    before = time.monotonic()
    asyncio.run(watch._on_stop(repeat=False))
    ((deadline, _, _),) = fake.relocations
    assert deadline >= before + RELOCATE_BUDGET_S  # the plain budget, as with the drain unknown


@pytest.mark.parametrize(("value", "reason"), [
    ("", "missing"), (" ", "missing"), ("abc", "invalid"), ("-5", "invalid"), ("1.5", "invalid"),
    ("300 s", "invalid")])
def test_a_missing_or_invalid_drain_is_warned_once_without_its_value(
        caplog: pytest.LogCaptureFixture, value: str, reason: str) -> None:
    pytest.importorskip("tac")
    from tac_bridge.app import stop_watch_from_env

    caplog.set_level(logging.INFO, logger=APP_LOGGER)
    fake = FakeBridge()
    bridge: Any = fake
    watch = stop_watch_from_env({**WATCH_ENV, "BRIDGE_DRAIN_S": value}, "fargate", bridge)
    assert watch is not None and watch._on_stop_seen is not None
    (ln,) = [ln for ln in lines(caplog.records, APP_LOGGER) if ln["event"] == "stop_watch_drain_unknown"]
    assert set(ln) - {"event", "component"} == {"reason"} and ln["reason"] == reason
    assert [r.levelno for r in caplog.records if r.getMessage() == "stop_watch_drain_unknown"] == [logging.WARNING]
    watch._on_stop_seen(time.monotonic(), time.time())
    assert fake.stopping == [None]


@pytest.mark.parametrize("value", ["0", "300", " 1200 "])
def test_a_valid_drain_is_read_without_a_warning(caplog: pytest.LogCaptureFixture, value: str) -> None:
    pytest.importorskip("tac")
    from tac_bridge.app import drain_s_from_env

    caplog.set_level(logging.INFO, logger=APP_LOGGER)
    assert drain_s_from_env({"BRIDGE_DRAIN_S": value}) == int(value)
    assert lines(caplog.records, APP_LOGGER) == []
