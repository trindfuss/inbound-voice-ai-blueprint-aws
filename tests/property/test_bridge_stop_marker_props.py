"""``bridge_stop_marker`` properties.

* For any set and order of ECS events for one or several tasks (duplicates, out of order, other
  statuses, other detail-types), each task with a qualifying event has exactly one record, holding
  that stop's ``stoppingAt``, and a task with none has no record.
* No log line of the handler carries anything but its allowed fields, and a value placed in any
  other event field never reaches a log line.

DynamoDB is moto, one fresh table per example.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import boto3
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from moto import mock_aws

from lambdas.bridge_stop_marker.handler import MarkerDeps, handle_event, handler, iso_utc

from tests.logutil import lines, text_of

TABLE = "owlbank-bridgestops"
LOGGER = "lambdas.bridge_stop_marker.handler"
SENTINEL = "sentinel-caller-+12025550123"
BASE = datetime(2026, 12, 17, 15, 0, tzinfo=UTC)
ALLOWED_FIELDS = {
    "stop_marked": {"task_id", "stop_code", "decision_age_ms"},
    "stop_mark_exists": {"task_id"},
    "stop_mark_ignored": {"reason"},
}
STOP_CODES = ("ServiceSchedulerInitiated", "UserInitiated", "SpotInterruption", "TaskFailedToStart")
NOT_STOPPING = ("RUNNING", "PENDING", None, SENTINEL)
IN_FLIGHT = ("RUNNING", "DEACTIVATING", "STOPPING", "DEPROVISIONING")

task_ids = st.from_regex(r"[0-9a-f]{32}", fullmatch=True)


def arn(task_id: str) -> str:
    return f"arn:aws:ecs:us-east-1:111111111111:task/owlbank-bridge/{task_id}"


@st.composite
def task_plans(draw: st.DrawFn) -> dict[str, Any]:
    """One task: its stop (if any) and the events ECS and EventBridge may send for it."""
    task_id = draw(task_ids)
    stops = draw(st.booleans())
    stopping_at = BASE + timedelta(milliseconds=draw(st.integers(0, 3_600_000)))
    events: list[dict[str, Any]] = []
    detail_base = {"taskArn": arn(task_id), "group": "service:owlbank-bridge",
                   "containers": [{"name": SENTINEL, "reason": SENTINEL}], "overrides": {"note": SENTINEL}}
    if stops:
        code = draw(st.sampled_from((*STOP_CODES, SENTINEL)))
        for last in draw(st.lists(st.sampled_from(IN_FLIGHT), min_size=1, max_size=4)):
            lag = draw(st.integers(0, 5000))
            events.append({"detail-type": "ECS Task State Change", "time": iso_utc(stopping_at + timedelta(milliseconds=lag)),
                           "detail": {**detail_base, "desiredStatus": "STOPPED", "lastStatus": last,
                                      "stoppingAt": iso_utc(stopping_at), "stopCode": code}})
    # Events that never qualify: a running task, a stop already finished, another detail-type.
    for kind in draw(st.lists(st.sampled_from(("running", "finished", "other_type")), max_size=3)):
        detail: dict[str, Any] = {**detail_base, "stoppingAt": iso_utc(stopping_at), "stopCode": SENTINEL}
        if kind == "running":
            detail.update(desiredStatus=draw(st.sampled_from(NOT_STOPPING)), lastStatus="RUNNING")
        elif kind == "finished":
            detail.update(desiredStatus="STOPPED", lastStatus="STOPPED")
        else:
            detail.update(desiredStatus="STOPPED", lastStatus="DEACTIVATING")
        events.append({"detail-type": "ECS Container Instance State Change" if kind == "other_type"
                       else "ECS Task State Change", "time": iso_utc(stopping_at), "detail": detail})
    return {"task_id": task_id, "stops": stops, "stopping_at": iso_utc(stopping_at), "events": events,
            "stop_code": code if stops else None}


@st.composite
def scenarios(draw: st.DrawFn) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    plans = draw(st.lists(task_plans(), min_size=1, max_size=4, unique_by=lambda p: p["task_id"]))
    pool = [ev for plan in plans for ev in plan["events"]]
    # Duplicates: EventBridge delivers at least once.
    pool += draw(st.lists(st.sampled_from(pool), max_size=4)) if pool else []
    order = draw(st.permutations(pool))
    for ev in order:
        ev.setdefault("source", "aws.ecs")
        ev.setdefault("resources", [SENTINEL])
        ev.setdefault("account", SENTINEL)
    return plans, list(order)


def _make_table() -> Any:
    client = boto3.client("dynamodb", region_name="us-east-1")
    client.create_table(TableName=TABLE, BillingMode="PAY_PER_REQUEST",
                        KeySchema=[{"AttributeName": "task_id", "KeyType": "HASH"}],
                        AttributeDefinitions=[{"AttributeName": "task_id", "AttributeType": "S"}])
    return client


class CountingClient:
    """moto's client, counting the writes that took effect per task."""

    def __init__(self, client: Any) -> None:
        self.client = client
        self.written: dict[str, int] = {}

    def put_item(self, **kwargs: Any) -> Any:
        out = self.client.put_item(**kwargs)
        key = kwargs["Item"]["task_id"]["S"]
        self.written[key] = self.written.get(key, 0) + 1
        return out


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(scenario=scenarios())
def test_each_stopping_task_has_one_record_of_its_stop_and_logs_hold_only_allowed_fields(
        scenario: tuple[list[dict[str, Any]], list[dict[str, Any]]], caplog: pytest.LogCaptureFixture) -> None:
    plans, events = scenario
    caplog.clear()
    caplog.set_level(logging.DEBUG)
    with mock_aws():
        client = CountingClient(_make_table())
        deps = MarkerDeps(client=client, table=TABLE, clock=lambda: (BASE + timedelta(hours=2)).timestamp())
        for ev in events:
            handle_event(deps, ev)
        items = {i["task_id"]["S"]: i for i in client.client.scan(TableName=TABLE)["Items"]}

    stopping = {p["task_id"]: p for p in plans if p["stops"]}
    assert set(items) == set(stopping)
    for task_id, plan in stopping.items():
        assert client.written[task_id] == 1
        assert items[task_id]["stopping_at"] == {"S": plan["stopping_at"]}
        if plan["stop_code"] in STOP_CODES:
            assert items[task_id]["stop_code"] == {"S": plan["stop_code"]}
        else:
            assert "stop_code" not in items[task_id]

    records = [r for r in caplog.records if r.name == LOGGER]
    for line in lines(records, LOGGER):
        event = line.pop("event")
        assert set(line) <= ALLOWED_FIELDS[event]
    assert SENTINEL not in text_of(caplog.records)


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(scenario=scenarios())
def test_the_lambda_entry_point_logs_no_event_field(
        scenario: tuple[list[dict[str, Any]], list[dict[str, Any]]], caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The invocation lines the entry point adds carry sizes and outcomes, never an event value."""
    _, events = scenario
    caplog.clear()
    caplog.set_level(logging.DEBUG)
    import lambdas.bridge_stop_marker.handler as marker

    with mock_aws():
        monkeypatch.setattr(marker, "_deps", MarkerDeps(client=_make_table(), table=TABLE))
        for ev in events:
            handler(ev)
    assert SENTINEL not in text_of(caplog.records)
