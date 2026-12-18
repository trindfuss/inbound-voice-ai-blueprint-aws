"""Start the planned-stop hand-over when ECS decides to stop this task, not when SIGTERM arrives.

Behind the load balancer, a stopping task's target drains first; a WebSocket still open when the
deregistration delay ends is closed by the load balancer, and ECS sends SIGTERM only after that, so
a hand-over on SIGTERM finds no call left. The task metadata endpoint shows the stop only at
SIGTERM too, so the decision comes another way: ECS's task state-change event is written by a
small Lambda as a stop record for the task in DynamoDB, and :class:`TaskStopWatch` reads this
task's record every ``poll_s`` (:class:`DynamoStopRead`) and runs ``on_stop`` from there. The
SIGTERM hand-over stays as the backstop, but behind the load balancer it sees no call, so the watch
itself retries what one pass could not hand over.

Contract:

* On start the watch logs ``stop_watch_started`` (``source="stop_record"``, ``poll_s``). Each read
  is a :class:`StopRead`: a :class:`StopRecord` when the record exists, None when it doesn't, an
  exception when it can't tell. A read slower than :data:`READ_TIMEOUT_S` counts as failed.
* On the first read that returns a record the watch logs ``stop_seen`` (``source="stop_record"``,
  ``decision_age_ms``, ``stop_code``), stops reading and, before any pass, calls ``on_stop_seen``
  exactly once with the ``time.monotonic()`` time of that read (``seen_at``) and the record's
  ``stopping_at_epoch`` (wall-clock seconds; NaN when the record's time was unreadable).
* ``on_stop`` is first awaited (``repeat=False``) only after that, once ``start_gate`` (awaited
  with ``seen_at``) has returned; without a start gate, or if it raises, once ``settle_s`` has
  passed since ``seen_at``. It is never awaited without a record.
* From then on the watch awaits it again (``repeat=True``) ``retry_s`` after the previous pass
  ended, whatever the pass returned, until :meth:`TaskStopWatch.stop`: a session can open on a
  stopping task at any time during the drain, and one a pass could not hand over must be retried.
  A pass with nothing to do is expected to be cheap: at most one target-health read. Every wait
  reschedules if the loop wakes early, as uvloop's timers can.
* An exception is logged (WARNING, ``error_class`` only) and never raised; the passes go on:
  ``stop_watch_handover_failed`` from ``on_stop``, ``stop_watch_mark_failed`` from
  ``on_stop_seen``, ``stop_watch_gate_failed`` from ``start_gate`` (the settle time then applies).
* No record keeps reading every ``poll_s``. A failed read is logged once per outage
  (``stop_watch_unavailable``, WARNING, ``error_class``) and reading goes on; the first good read
  after it logs ``stop_watch_recovered``.
* Log lines carry error classes, counts, durations and a stop-code word only (anything else is
  logged as ``other``), never a response body or an address. Nothing here touches a call: the
  hand-over itself is ``on_stop``'s.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from collections.abc import Awaitable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

import httpx

from owlbank.obs import emit

log = logging.getLogger("tac_bridge.stop_watch")

#: A stop-record read slower than this counts as failed.
READ_TIMEOUT_S = 5.0
#: Per-request timeouts of the DynamoDB call (connect and read), and its attempts (one retry).
API_TIMEOUT_S = 2.0
API_ATTEMPTS = 2
#: The metadata endpoint is local to the task.
METADATA_TIMEOUT_S = 1.0
SOURCE = "stop_record"
STARTED_EVENT = "stop_watch_started"
STOP_SEEN_EVENT = "stop_seen"
UNAVAILABLE_EVENT = "stop_watch_unavailable"
RECOVERED_EVENT = "stop_watch_recovered"
ON_STOP_FAILED_EVENT = "stop_watch_handover_failed"
MARK_FAILED_EVENT = "stop_watch_mark_failed"
GATE_FAILED_EVENT = "stop_watch_gate_failed"
#: ECS stop codes are short CamelCase words; anything else is logged as ``other``, so no unexpected
#: record content reaches a log line.
_STOP_CODE_WORD = re.compile(r"[A-Za-z]{1,40}")
#: The last segment of a task ARN: the task ID, the record's key.
_TASK_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


async def sleep_until(deadline: float) -> None:
    """Sleep until ``time.monotonic()`` reaches ``deadline``; a timer that fires early sleeps again."""
    while (left := deadline - time.monotonic()) > 0:
        await asyncio.sleep(left)


@dataclass(frozen=True, slots=True)
class StopRecord:
    """This task's stop record: when ECS decided the stop (wall-clock epoch seconds, NaN when the
    stored time was unreadable) and ECS's stop code, if it gave one."""

    stopping_at_epoch: float
    stop_code: str | None = None


class StopRead(Protocol):
    """One read of this task's stop record: the record, None when there is none, or an exception
    when it can't tell."""

    def __call__(self) -> Awaitable[StopRecord | None]: ...


class HandOver(Protocol):
    """One hand-over pass (``repeat``: not the first): how many sessions are still not handed over."""

    def __call__(self, *, repeat: bool) -> Awaitable[int]: ...


class StopSeen(Protocol):
    """Told, before any pass, the ``time.monotonic()`` time of the read that found the record and
    the record's ``stopping_at_epoch`` (NaN when unknown)."""

    def __call__(self, seen_at: float, stopping_at_epoch: float) -> None: ...


class StartGate(Protocol):
    """Returns when the first pass may start, given the time of the read that found the record."""

    def __call__(self, seen_at: float) -> Awaitable[None]: ...


def stop_code_word(value: object) -> str | None:
    """``value`` if it is a stop-code word, None if absent, else ``other``."""
    if value is None:
        return None
    return value if isinstance(value, str) and _STOP_CODE_WORD.fullmatch(value) else "other"


def decision_age_ms(stopping_at_epoch: float, now_epoch: float) -> int | None:
    """Milliseconds since the stop decision, or None when its time is unknown."""
    if not math.isfinite(stopping_at_epoch):
        return None
    return round((now_epoch - stopping_at_epoch) * 1000)


class TaskStopWatch:
    """Reads this task's stop record every ``poll_s`` with ``read_stop``; on the first record it
    calls ``on_stop_seen`` (with that read's time and the record's ``stopping_at_epoch``), awaits
    ``start_gate`` (or ``settle_s`` without one), then awaits ``on_stop(repeat=False)`` and
    ``on_stop(repeat=True)`` every ``retry_s`` until :meth:`stop`."""

    def __init__(self, on_stop: HandOver, *, read_stop: StopRead, poll_s: float = 10.0,
                 retry_s: float = 15.0, settle_s: float = 10.0, on_stop_seen: StopSeen | None = None,
                 start_gate: StartGate | None = None) -> None:
        if poll_s <= 0 or settle_s < 0 or retry_s <= 0:
            raise ValueError("poll_s and retry_s must be positive and settle_s not negative")
        self._on_stop = on_stop
        self._read_stop = read_stop
        self._poll_s = poll_s
        self._settle_s = settle_s
        self._retry_s = retry_s
        self._on_stop_seen = on_stop_seen
        self._start_gate = start_gate
        self._task: asyncio.Task[None] | None = None
        self._unavailable = False

    async def start(self) -> None:
        """Start reading in the background on the running loop (a second call does nothing)."""
        if self._task is not None:
            return
        emit(log, logging.INFO, STARTED_EVENT, source=SOURCE, poll_s=self._poll_s)
        self._task = asyncio.create_task(self._run(), name="task-stop-watch")

    async def stop(self) -> None:
        """Cancel the loop (and a running ``on_stop``)."""
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.wait([task])  # never raises the task's outcome; our own cancel still does

    async def _run(self) -> None:
        while True:
            record = await self._read()
            if record is not None:
                break
            await sleep_until(time.monotonic() + self._poll_s)
        seen_at = time.monotonic()
        emit(log, logging.INFO, STOP_SEEN_EVENT, source=SOURCE,
             decision_age_ms=decision_age_ms(record.stopping_at_epoch, time.time()),
             stop_code=stop_code_word(record.stop_code))
        if self._on_stop_seen is not None:
            try:
                self._on_stop_seen(seen_at, record.stopping_at_epoch)
            except Exception as exc:  # noqa: BLE001 - the passes still run; never raise from here
                emit(log, logging.WARNING, MARK_FAILED_EVENT, error_class=type(exc).__name__)
        await self._wait_to_start(seen_at)
        repeat = False
        while True:
            try:
                await self._on_stop(repeat=repeat)
            except Exception as exc:  # noqa: BLE001 - the next pass retries; never raise from here
                emit(log, logging.WARNING, ON_STOP_FAILED_EVENT, error_class=type(exc).__name__)
            # The load balancer closes at the drain's end any socket still open, and SIGTERM comes
            # after that: a session that opened since, or one a pass skipped or failed, is handed
            # over here while it can be.
            repeat = True
            await sleep_until(time.monotonic() + self._retry_s)

    async def _wait_to_start(self, seen_at: float) -> None:
        """Until the first pass may start: the start gate's say, else ``settle_s`` after ``seen_at``."""
        if self._start_gate is not None:
            try:
                await self._start_gate(seen_at)
            except Exception as exc:  # noqa: BLE001 - fall back to the settle time
                emit(log, logging.WARNING, GATE_FAILED_EVENT, error_class=type(exc).__name__)
            else:
                return
        # The settle time lets the load balancer's deregistration spread, so a call handed over now
        # reconnects to another task rather than back to this one.
        await sleep_until(seen_at + self._settle_s)

    async def _read(self) -> StopRecord | None:
        """One read: the record or None; None too after logging a failure."""
        try:
            async with asyncio.timeout(READ_TIMEOUT_S):
                record = await self._read_stop()
        except Exception as exc:  # noqa: BLE001 - any failure is an outage; keep reading
            if not self._unavailable:
                self._unavailable = True
                emit(log, logging.WARNING, UNAVAILABLE_EVENT, error_class=type(exc).__name__)
            return None
        if self._unavailable:
            self._unavailable = False
            emit(log, logging.INFO, RECOVERED_EVENT)
        return record


class TaskIdUnknown(Exception):
    """The container metadata gave no task ARN with a task ID."""


def task_id_of(body: object) -> str | None:
    """The task ID (the task ARN's last segment) from a ``{metadata}/task`` body, or None."""
    arn = body.get("TaskARN") if isinstance(body, dict) else None
    if not isinstance(arn, str):
        return None
    task_id = arn.rsplit("/", 1)[-1]
    return task_id if _TASK_ID.fullmatch(task_id) else None


def epoch_of(value: object) -> float:
    """An ISO 8601 time as epoch seconds (a time without an offset is UTC); NaN if it isn't one."""
    if not isinstance(value, str):
        return math.nan
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return math.nan
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def record_of(item: object) -> StopRecord | None:
    """A DynamoDB item (low-level attribute values) as a :class:`StopRecord`; None for no item."""
    if item is None:
        return None
    attrs: dict[str, Any] = item if isinstance(item, dict) else {}
    stopping_at = attrs.get("stopping_at")
    stop_code = attrs.get("stop_code")
    code = stop_code.get("S") if isinstance(stop_code, dict) else None
    return StopRecord(stopping_at_epoch=epoch_of(stopping_at.get("S") if isinstance(stopping_at, dict) else None),
                      stop_code=code if isinstance(code, str) else None)


class DynamoStopRead:
    """:class:`StopRead` of this task's item in the stop-record table ``table_name``. The task ID
    comes from the container metadata endpoint's ``{metadata_url}/task`` (``TaskARN``), read at the
    first call and kept; until a read gives it, each call raises (an outage, retried next poll).
    Then one eventually consistent ``GetItem``, the whole read bounded by :data:`READ_TIMEOUT_S`.
    ``dynamodb``: a boto3 DynamoDB client to use (tests); without one it is made at the first read
    in ``region_name`` (None: boto3's default, ``AWS_REGION`` on Fargate). ``http``: an
    ``httpx.AsyncClient`` for the metadata read (tests); without one each read makes its own,
    ignoring proxy settings."""

    def __init__(self, table_name: str, metadata_url: str, *, region_name: str | None = None,
                 dynamodb: Any | None = None, http: httpx.AsyncClient | None = None) -> None:
        self._table = table_name
        self._task_url = metadata_url.rstrip("/") + "/task"
        self._region = region_name
        self._dynamodb = dynamodb
        self._http = http
        self._task_id: str | None = None

    async def __call__(self) -> StopRecord | None:
        async with asyncio.timeout(READ_TIMEOUT_S):
            task_id = await self._own_task_id()
            item = await asyncio.to_thread(self._get, task_id)
        return record_of(item)

    async def _own_task_id(self) -> str:
        if self._task_id is not None:
            return self._task_id
        if self._http is not None:
            response = await self._http.get(self._task_url, timeout=METADATA_TIMEOUT_S)
        else:
            # A proxy variable must never route the link-local metadata endpoint.
            async with httpx.AsyncClient(timeout=METADATA_TIMEOUT_S, trust_env=False) as client:
                response = await client.get(self._task_url)
        response.raise_for_status()
        task_id = task_id_of(response.json())
        if task_id is None:
            raise TaskIdUnknown
        self._task_id = task_id
        return task_id

    def _get(self, task_id: str) -> object:
        if self._dynamodb is None:
            import boto3  # noqa: PLC0415
            from botocore.config import Config  # noqa: PLC0415

            self._dynamodb = boto3.client(
                "dynamodb", region_name=self._region,
                config=Config(connect_timeout=API_TIMEOUT_S, read_timeout=API_TIMEOUT_S,
                              retries={"total_max_attempts": API_ATTEMPTS, "mode": "standard"}))
        response = self._dynamodb.get_item(TableName=self._table, Key={"task_id": {"S": task_id}},
                                           ConsistentRead=False)
        return response.get("Item") if isinstance(response, dict) else None
