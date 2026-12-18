"""``bridge_stop_marker``: which ECS events write a stop record, what it holds, and what is logged.

DynamoDB is moto: no network, no AWS account.
"""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator
from typing import Any

import boto3
import pytest
from botocore.exceptions import ClientError
from moto import mock_aws

from owlbank import obs

from lambdas.bridge_stop_marker import handler as marker
from lambdas.bridge_stop_marker.handler import RECORD_TTL_S, MarkerDeps, handle_event

from tests.logutil import lines

TABLE = "owlbank-bridgestops"
LOGGER = "lambdas.bridge_stop_marker.handler"
TASK_ID = "0123456789abcdef0123456789abcdef"
TASK_ARN = f"arn:aws:ecs:us-east-1:111111111111:task/owlbank-bridge/{TASK_ID}"
STOPPING_AT = "2026-12-17T15:15:50.700Z"
EVENT_TIME = "2026-12-17T15:15:51Z"
NOW = 1_797_520_552.0  # 2026-12-17T15:15:52Z


def event(**detail: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"taskArn": TASK_ARN, "desiredStatus": "STOPPED", "lastStatus": "DEACTIVATING",
                            "stoppingAt": STOPPING_AT, "stopCode": "ServiceSchedulerInitiated",
                            "clusterArn": "arn:aws:ecs:us-east-1:111111111111:cluster/owlbank-bridge"}
    for key, value in detail.items():
        if value is None:
            body.pop(key, None)
        else:
            body[key] = value
    return {"version": "0", "source": "aws.ecs", "detail-type": "ECS Task State Change",
            "time": EVENT_TIME, "region": "us-east-1", "detail": body}


@pytest.fixture
def ddb() -> Iterator[Any]:
    with mock_aws():
        client = boto3.client("dynamodb", region_name="us-east-1")
        client.create_table(TableName=TABLE, BillingMode="PAY_PER_REQUEST",
                            KeySchema=[{"AttributeName": "task_id", "KeyType": "HASH"}],
                            AttributeDefinitions=[{"AttributeName": "task_id", "AttributeType": "S"}])
        yield client


def deps(client: Any, *, now: float = NOW) -> MarkerDeps:
    return MarkerDeps(client=client, table=TABLE, clock=lambda: now)


def stored(client: Any, task_id: str = TASK_ID) -> dict[str, Any] | None:
    return client.get_item(TableName=TABLE, Key={"task_id": {"S": task_id}}, ConsistentRead=True).get("Item")


def record(client: Any, task_id: str = TASK_ID) -> dict[str, Any]:
    item = stored(client, task_id)
    assert item is not None
    return item


def test_a_stopping_task_gets_one_record_with_the_decision_time(ddb: Any, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    assert handle_event(deps(ddb), event()) == {"result": "marked"}
    assert stored(ddb) == {"task_id": {"S": TASK_ID}, "stopping_at": {"S": STOPPING_AT},
                           "stop_code": {"S": "ServiceSchedulerInitiated"},
                           "expires_at": {"N": str(int(NOW) + RECORD_TTL_S)}}
    assert lines(caplog.records, LOGGER) == [{"event": "stop_marked", "task_id": f"task/{TASK_ID}",
                                              "stop_code": "ServiceSchedulerInitiated",
                                              "decision_age_ms": 1300}]


def test_a_second_event_of_the_same_stop_succeeds_without_overwriting(
        ddb: Any, caplog: pytest.LogCaptureFixture) -> None:
    handle_event(deps(ddb), event(lastStatus="DEACTIVATING"))
    first = stored(ddb)
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    later = event(lastStatus="DEPROVISIONING", stopCode="UserInitiated")
    assert handle_event(deps(ddb, now=NOW + 60), later) == {"result": "exists"}
    assert stored(ddb) == first
    assert lines(caplog.records, LOGGER) == [{"event": "stop_mark_exists", "task_id": f"task/{TASK_ID}"}]


def test_the_logged_task_id_survives_the_real_scrubber_and_formatter(ddb: Any) -> None:
    stream = io.StringIO()
    out = logging.StreamHandler(stream)
    out.setFormatter(obs.JsonFormatter())
    out.addFilter(obs.ScrubFilter())
    logger = logging.getLogger(LOGGER)
    old_level = logger.level
    logger.addHandler(out)
    logger.setLevel(logging.INFO)
    try:
        handle_event(deps(ddb), event())
        handle_event(deps(ddb, now=NOW + 60), event(lastStatus="DEPROVISIONING"))
    finally:
        logger.removeHandler(out)
        logger.setLevel(old_level)
    written = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [(w["event"], w["task_id"]) for w in written] == [("stop_marked", f"task/{TASK_ID}"),
                                                             ("stop_mark_exists", f"task/{TASK_ID}")]
    assert "[token]" not in stream.getvalue()


def test_without_stopping_at_the_event_time_is_the_stop_time(ddb: Any) -> None:
    handle_event(deps(ddb), event(stoppingAt=None))
    assert record(ddb)["stopping_at"] == {"S": "2026-12-17T15:15:51.000Z"}


def test_an_unparseable_stopping_at_falls_back_to_the_event_time(ddb: Any) -> None:
    handle_event(deps(ddb), event(stoppingAt="yesterday"))
    assert record(ddb)["stopping_at"] == {"S": "2026-12-17T15:15:51.000Z"}


def test_with_no_usable_time_the_record_has_no_stop_time(ddb: Any, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    ev = event(stoppingAt=None)
    ev.pop("time")
    handle_event(deps(ddb), ev)
    item = stored(ddb)
    assert item is not None and "stopping_at" not in item
    assert lines(caplog.records, LOGGER)[-1]["decision_age_ms"] is None


def test_stopping_at_with_an_offset_is_stored_in_utc(ddb: Any) -> None:
    handle_event(deps(ddb), event(stoppingAt="2026-12-17T10:15:50.7-05:00"))
    assert record(ddb)["stopping_at"] == {"S": STOPPING_AT}


def test_a_missing_or_unusual_stop_code_is_left_out(ddb: Any, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    handle_event(deps(ddb), event(stopCode=None))
    assert "stop_code" not in record(ddb)
    other = TASK_ARN.replace(TASK_ID, "f" * 32)
    handle_event(deps(ddb), event(taskArn=other, stopCode="not a code: +12025550100"))
    assert "stop_code" not in record(ddb, "f" * 32)
    assert [line["stop_code"] for line in lines(caplog.records, LOGGER)] == [None, None]


def test_an_old_form_task_arn_is_keyed_by_its_id(ddb: Any) -> None:
    handle_event(deps(ddb), event(taskArn="arn:aws:ecs:us-east-1:111111111111:task/1c3e5a7b-0000-4000-8000-123456789abc"))
    assert stored(ddb, "1c3e5a7b-0000-4000-8000-123456789abc") is not None


@pytest.mark.parametrize(("change", "reason"), [
    ({"detail-type": "ECS Container Instance State Change"}, "not_task_state_change"),
    ({"detail-type": None}, "not_task_state_change"),
    ({"detail": None}, "no_detail"),
    ({"detail": {"desiredStatus": "RUNNING"}}, "not_stopping"),
    ({"detail": {"desiredStatus": None}}, "not_stopping"),
    ({"detail": {"lastStatus": "STOPPED"}}, "already_stopped"),
    ({"detail": {"taskArn": None}}, "no_task_arn"),
    ({"detail": {"taskArn": ""}}, "no_task_arn"),
    ({"detail": {"taskArn": "arn:aws:ecs:us-east-1:111111111111:task/owlbank-bridge/"}}, "no_task_arn"),
    ({"detail": {"taskArn": "arn:aws:ecs:us-east-1:111111111111:service/owlbank-bridge/bridge"}}, "no_task_arn"),
])
def test_events_that_are_not_a_pending_stop_are_ignored(ddb: Any, caplog: pytest.LogCaptureFixture,
                                                        change: dict[str, Any], reason: str) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    ev = event(**(change.get("detail") or {}))
    for key, value in change.items():
        if key == "detail" and value is not None:
            continue
        if value is None:
            ev.pop(key)
        else:
            ev[key] = value
    assert handle_event(deps(ddb), ev) == {"result": "ignored"}
    assert ddb.scan(TableName=TABLE)["Count"] == 0
    logged = lines(caplog.records, LOGGER)
    assert logged == [{"event": "stop_mark_ignored", "reason": reason}]
    assert all(r.levelno == logging.DEBUG for r in caplog.records if r.name == LOGGER)


def test_a_non_mapping_event_is_ignored(ddb: Any) -> None:
    assert handle_event(deps(ddb), ["not", "an", "event"]) == {"result": "ignored"}


class FailingClient:
    def __init__(self, code: str) -> None:
        self.code = code

    def put_item(self, **_: Any) -> None:
        raise ClientError({"Error": {"Code": self.code, "Message": "message never logged"}}, "PutItem")


@pytest.mark.parametrize("code", ["ProvisionedThroughputExceededException", "AccessDeniedException",
                                  "ResourceNotFoundException"])
def test_any_other_write_error_raises_so_eventbridge_retries(code: str) -> None:
    with pytest.raises(ClientError) as raised:
        handle_event(MarkerDeps(client=FailingClient(code), table=TABLE), event())
    assert raised.value.response["Error"]["Code"] == code


def test_a_missing_table_against_moto_raises(ddb: Any) -> None:
    with pytest.raises(ClientError):
        handle_event(MarkerDeps(client=ddb, table="no-such-table", clock=lambda: NOW), event())


def test_no_table_name_raises_for_a_qualifying_event_only() -> None:
    no_table = MarkerDeps(client=FailingClient("unused"), table=None)
    assert handle_event(no_table, event(desiredStatus="RUNNING")) == {"result": "ignored"}
    with pytest.raises(RuntimeError):
        handle_event(no_table, event())


def test_build_deps_reads_the_table_name_from_the_environment() -> None:
    assert marker.build_deps({"OWLBANK_TABLE_BRIDGESTOPS": TABLE}).table == TABLE
    assert marker.build_deps({}).table is None


def test_the_handler_entry_point_writes_through_the_environment(
        ddb: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OWLBANK_TABLE_BRIDGESTOPS", TABLE)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setattr(marker, "_deps", None)
    assert marker.handler(event()) == {"result": "marked"}
    assert stored(ddb) is not None
