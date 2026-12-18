"""Lambda entry point for ``bridge_stop_marker``.

Invoked by an EventBridge rule on ECS Task State Change events of the bridge service whose
``desiredStatus`` is ``STOPPED`` (no API, URL or other trigger). ECS emits that event within about a
second of deciding to stop a task, long before the task itself learns of it: the task metadata
endpoint shows the stop only at SIGTERM, after the load balancer's drain. The handler writes one
stop record per task to the ``bridgestops`` table, and each bridge task reads its own record to start
handing its calls over while the drain still has time left.

Contract:

* **Which events.** An event is ignored (one DEBUG line, ``stop_mark_ignored`` with a ``reason``)
  unless its ``detail-type`` is ``ECS Task State Change``, its ``detail.desiredStatus`` is
  ``STOPPED``, its ``detail.lastStatus`` is not ``STOPPED`` (the task is already gone, nothing to
  hand over), and its ``detail.taskArn`` is an ECS task ARN.
* **The record.** ``{task_id, stopping_at, stop_code?, expires_at}``: ``task_id`` the ARN's last
  segment; ``stopping_at`` ISO 8601 UTC from ``detail.stoppingAt``, else from the event's ``time``
  (left out if neither parses, which the reader treats as an unknown stop time); ``stop_code``
  ``detail.stopCode`` when it is a plain ECS code; ``expires_at`` epoch seconds two hours from the
  write, for the table's TTL.
* **Written once.** ECS sends several events for one stop, all with the same ``stoppingAt``, and
  EventBridge may deliver any of them more than once or out of order. ``PutItem`` carries
  ``attribute_not_exists(task_id)``, so the first write stands; ``ConditionalCheckFailedException`` is
  success (``stop_mark_exists``). Task IDs are unique, so an existing record is always this stop's.
* **Failures raise.** Any other error propagates. EventBridge invokes the function asynchronously, so
  Lambda retries the event (two retries, ten minutes at most) and then sends it to the dead-letter
  queue; events EventBridge cannot deliver at all land in the same queue. Its alarm sees either.
* **Logs.** One INFO line per write, ``stop_marked`` with ``task_id``, ``stop_code`` and
  ``decision_age_ms`` only. The logged ``task_id`` reads ``task/<id>``: the log scrubber masks a
  bare 32-hex run as a possible auth token and keeps the prefixed form (the record keeps the bare
  ID). The event holds no caller data, but the handler never logs it, nor any
  field of it other than these: the record carries task IDs, times and a stop code.

Environment: ``OWLBANK_TABLE_BRIDGESTOPS`` (required, the table's name), ``OWLBANK_LOG_LEVEL``,
``AWS_REGION``.

Cold start: importing this module outside Lambda makes no AWS call; the DynamoDB client is created
lazily, inside Lambda during INIT (``coldstart.build_at_init``).
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from owlbank import coldstart, obs

log = logging.getLogger(__name__)

TABLE_ENV = "OWLBANK_TABLE_BRIDGESTOPS"
DETAIL_TYPE = "ECS Task State Change"
STOPPED = "STOPPED"
#: How long a record lives: well past the longest drain, short enough that the table stays small.
RECORD_TTL_S = 7200
CONDITION_FAILED = "ConditionalCheckFailedException"
#: A short connect and read timeout with standard retries: the whole invocation stays far inside the
#: function's 10 s timeout, and Lambda retries the event if it fails anyway.
CONNECT_TIMEOUT_S = 2
READ_TIMEOUT_S = 2
MAX_ATTEMPTS = 3

#: An ECS task ARN, long (``task/<cluster>/<id>``) or old (``task/<id>``) form. The ID is what the
#: bridge task finds in its own metadata, so it is the record's key.
_TASK_ARN_RE = re.compile(r"^arn:aws[a-z-]*:ecs:[a-z0-9-]+:\d{12}:task/(?:[A-Za-z0-9_-]{1,255}/)?([A-Za-z0-9-]{1,64})$")
#: ECS stop codes are single CamelCase words (``ServiceSchedulerInitiated``, ``SpotInterruption``).
#: Anything else is dropped rather than stored or logged.
_STOP_CODE_RE = re.compile(r"^[A-Za-z]{1,64}$")


@dataclass(frozen=True, slots=True)
class MarkerDeps:
    client: Any
    table: str | None
    clock: Callable[[], float] = time.time


def _parse_time(raw: Any) -> datetime | None:
    """An ISO 8601 time as an aware UTC datetime; ``None`` if it isn't one. A time without a zone is
    read as UTC, which is what ECS and EventBridge send."""
    if not isinstance(raw, str) or not raw or len(raw) > 64:
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def iso_utc(moment: datetime) -> str:
    """``moment`` as ``YYYY-MM-DDTHH:MM:SS.mmmZ``."""
    return moment.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def logged_task(task_id: str) -> str:
    """``task_id`` as it is logged: ``task/<id>``, the form the log scrubber keeps."""
    return f"task/{task_id}"


def _ignore(reason: str) -> dict[str, Any]:
    obs.emit(log, logging.DEBUG, "stop_mark_ignored", reason=reason)
    return {"result": "ignored"}


def handle_event(deps: MarkerDeps, event: Any) -> dict[str, Any]:
    """Write the stop record for a qualifying event; ``{"result": "marked"|"exists"|"ignored"}``.

    Raises on a missing table name and on any write error other than an existing record.
    """
    if not isinstance(event, Mapping) or event.get("detail-type") != DETAIL_TYPE:
        return _ignore("not_task_state_change")
    detail = event.get("detail")
    if not isinstance(detail, Mapping):
        return _ignore("no_detail")
    if detail.get("desiredStatus") != STOPPED:
        return _ignore("not_stopping")
    if detail.get("lastStatus") == STOPPED:
        return _ignore("already_stopped")
    arn = detail.get("taskArn")
    match = _TASK_ARN_RE.fullmatch(arn) if isinstance(arn, str) else None
    if match is None:
        return _ignore("no_task_arn")
    if not deps.table:
        raise RuntimeError(f"{TABLE_ENV} is not set")

    task_id = match.group(1)
    raw_code = detail.get("stopCode")
    stop_code = raw_code if isinstance(raw_code, str) and _STOP_CODE_RE.fullmatch(raw_code) else None
    # stoppingAt is the decision itself; the event's time is when ECS emitted it, at most about a
    # second later, so it stands in when stoppingAt is absent.
    stopping_at = _parse_time(detail.get("stoppingAt")) or _parse_time(event.get("time"))
    now = deps.clock()

    item: dict[str, Any] = {
        "task_id": {"S": task_id},
        "expires_at": {"N": str(int(now) + RECORD_TTL_S)},
    }
    if stopping_at is not None:
        item["stopping_at"] = {"S": iso_utc(stopping_at)}
    if stop_code is not None:
        item["stop_code"] = {"S": stop_code}

    try:
        deps.client.put_item(TableName=deps.table, Item=item,
                             ConditionExpression="attribute_not_exists(task_id)")
    except Exception as exc:
        if obs.error_code_of(exc) != CONDITION_FAILED:
            raise
        # An earlier event of the same stop wrote the record; its stopping_at is the same.
        obs.emit(log, logging.INFO, "stop_mark_exists", task_id=logged_task(task_id))
        return {"result": "exists"}

    decision_age_ms = round((now - stopping_at.timestamp()) * 1000) if stopping_at is not None else None
    obs.emit(log, logging.INFO, "stop_marked", task_id=logged_task(task_id), stop_code=stop_code,
             decision_age_ms=decision_age_ms)
    return {"result": "marked"}


def _make_client() -> Any:
    import boto3
    from botocore.config import Config

    config = Config(connect_timeout=CONNECT_TIMEOUT_S, read_timeout=READ_TIMEOUT_S,
                    retries={"mode": "standard", "total_max_attempts": MAX_ATTEMPTS})
    return boto3.client("dynamodb", config=config)


def build_deps(env: Mapping[str, str] | None = None) -> MarkerDeps:
    """Production dependencies: a lazily created DynamoDB client and the table name from the
    environment (checked per event, so a missing name fails each event and is retried)."""
    env = os.environ if env is None else env
    return MarkerDeps(client=coldstart.LazyClient(_make_client), table=env.get(TABLE_ENV) or None)


_deps: MarkerDeps | None = None


@obs.instrumented("bridge_stop_marker", op="mark_stop")
def handler(event: Any, context: Any = None) -> dict[str, Any]:
    global _deps
    if _deps is None:
        _deps = build_deps()
    return handle_event(_deps, event)


# Inside Lambda only (a no-op in tests and scripts): wire up now, in the INIT phase.
_deps = coldstart.build_at_init(build_deps)
