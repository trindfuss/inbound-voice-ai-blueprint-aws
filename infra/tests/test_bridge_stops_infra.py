"""The bridge's stop records in infra: table, ECS task-event rule, marker Lambda, dead-letter queue,
alarms and grants.

``OwlBankData`` always has the ``bridgestops`` table. With ``bridgeHosting=fargate`` the Bridge stack
has the rule (exact pattern), the Lambda target with its retry policy and dead-letter queue, the
queue (data key, SSL-only, only EventBridge for this rule may send), both alarms, the table name in
the container and one ``GetItem`` statement on the task role; the Lambda's role writes that one table
only. The AgentCore variant has none of the Bridge-stack parts.

No property test: this is configuration wiring, and every IAM statement of the two roles is
enumerated.
"""

from __future__ import annotations

import importlib
import json
import sys
from typing import Any

import pytest
from conftest import REPO
from owlbank_infra import bridge_stops as bs
from owlbank_infra.contract import BRIDGE_STOP_TABLES, TABLES, TTL_ATTRIBUTE
from test_model_list import _as_list, _fargate_env, _flat, _runtime_env

DATA, BRIDGE = "OwlBankData", "OwlBankBridge"
TABLE_ARN = "arn:aws:dynamodb:us-east-1:111111111111:table/owlbank-dev-bridgestops"
RULE_ARN = "arn:aws:events:us-east-1:111111111111:rule/owlbank-dev-bridge-stops"
HANDLER = "lambdas.bridge_stop_marker.handler.handler"
FARGATE = ["synth_default", "synth_domain", "synth_bpa_account", "synth_prod", "synth_autoscale"]
AGENTCORE = ["synth_agentcore_vpc_dev", "synth_agentcore_public_dev", "synth_agentcore_vpc_prod",
             "synth_agentcore_public_prod"]


def _resources(synth, stack: str, rtype: str) -> dict[str, dict]:
    return {lid: r for lid, r in synth.templates[stack]["Resources"].items() if r["Type"] == rtype}


def _one(synth, stack: str, rtype: str, prefix: str) -> tuple[str, dict]:
    (item,) = [(lid, r) for lid, r in _resources(synth, stack, rtype).items() if lid.startswith(prefix)]
    return item


def _marker(synth) -> tuple[str, dict]:
    (item,) = [(lid, r) for lid, r in _resources(synth, BRIDGE, "AWS::Lambda::Function").items()
               if r["Properties"]["Handler"] == HANDLER]
    return item


def _role_statements(synth, stack: str, role_id: str) -> list[dict]:
    out: list[dict] = []
    for res in _resources(synth, stack, "AWS::IAM::Policy").values():
        if role_id in [r["Ref"] for r in res["Properties"].get("Roles", [])]:
            out += res["Properties"]["PolicyDocument"]["Statement"]
    return _flat(out)


def _task_role_id(synth) -> str:
    (lid,) = [lid for lid, r in _resources(synth, BRIDGE, "AWS::IAM::Role").items()
              if r["Properties"].get("RoleName") == synth.cfg.bridge_task_role_name]
    return lid


def _data_key_id(synth) -> str:
    (lid,) = [lid for lid in _resources(synth, DATA, "AWS::KMS::Key") if lid.startswith("DataKey")]
    return lid


def _is_data_key(value: Any) -> bool:
    """A Bridge-stack reference to the data key (its exported ARN)."""
    return "DataKey" in json.dumps(value) and "TokenKey" not in json.dumps(value)


# ---- contract


def test_contract_matches_what_the_marker_writes():
    """The table's key and TTL attribute are the ones the Lambda writes; the env name is the one it
    and the bridge read; the table is not a Store table."""
    src = str(REPO / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    handler = importlib.import_module("lambdas.bridge_stop_marker.handler")
    td = BRIDGE_STOP_TABLES[bs.TABLE]
    assert (td.pk, td.sk, td.indexes, td.ttl) == ("task_id", None, (), True)
    assert bs.TABLE not in TABLES

    class Client:
        item: dict | None = None

        def put_item(self, **kw):
            Client.item = kw["Item"]

    event = {"detail-type": bs.EVENT_DETAIL_TYPE, "time": "2026-01-01T00:00:00Z",
             "detail": {"desiredStatus": bs.DESIRED_STATUS, "lastStatus": "RUNNING",
                        "taskArn": "arn:aws:ecs:us-east-1:111111111111:task/c/0123456789abcdef"}}
    deps = handler.MarkerDeps(client=Client(), table="t", clock=lambda: 1_767_225_600.0)
    assert handler.handle_event(deps, event) == {"result": "marked"}
    assert Client.item is not None
    assert Client.item[td.pk] == {"S": "0123456789abcdef"}
    assert "N" in Client.item[TTL_ATTRIBUTE]
    assert handler.TABLE_ENV == bs.TABLE_ENV
    assert handler.DETAIL_TYPE == bs.EVENT_DETAIL_TYPE


# ---- OwlBankData


@pytest.mark.parametrize("fixture", [*FARGATE, *AGENTCORE])
def test_data_has_the_table_with_key_ttl_and_data_key(fixture, request):
    synth = request.getfixturevalue(fixture)
    _, table = _one(synth, DATA, "AWS::DynamoDB::Table", "BridgestopsTable")
    p = table["Properties"]
    assert p["TableName"] == synth.cfg.bridge_stops_table_name
    assert p["KeySchema"] == [{"AttributeName": "task_id", "KeyType": "HASH"}]
    assert p["AttributeDefinitions"] == [{"AttributeName": "task_id", "AttributeType": "S"}]
    assert p["BillingMode"] == "PAY_PER_REQUEST"
    assert p["TimeToLiveSpecification"] == {"AttributeName": TTL_ATTRIBUTE, "Enabled": True}
    assert p["SSESpecification"]["SSEType"] == "KMS"
    assert p["SSESpecification"]["KMSMasterKeyId"] == {"Fn::GetAtt": [_data_key_id(synth), "Arn"]}
    assert p["DeletionProtectionEnabled"] is synth.cfg.is_prod
    assert "GlobalSecondaryIndexes" not in p and "StreamSpecification" not in p
    assert table["DeletionPolicy"] == "Retain"


def _dlq_key_statements(synth) -> list[dict]:
    key = synth.templates[DATA]["Resources"][_data_key_id(synth)]
    return [s for s in _flat(key["Properties"]["KeyPolicy"]["Statement"]) if s.get("Sid") == bs.DLQ_KEY_SID]


@pytest.mark.parametrize("fixture", FARGATE)
def test_data_key_lets_eventbridge_encrypt_for_the_one_rule(fixture, request):
    synth = request.getfixturevalue(fixture)
    rule_arn = RULE_ARN.replace("owlbank-dev", synth.cfg.name_prefix)
    assert _dlq_key_statements(synth) == [{
        "Sid": bs.DLQ_KEY_SID, "Effect": "Allow", "Principal": {"Service": "events.amazonaws.com"},
        "Action": ["kms:Decrypt", "kms:GenerateDataKey"], "Resource": "*",
        "Condition": {"ArnEquals": {"aws:SourceArn": rule_arn},
                      "StringEquals": {"aws:SourceAccount": "111111111111"}}}]


@pytest.mark.parametrize("fixture", AGENTCORE)
def test_agentcore_data_key_has_no_dead_letter_statement(fixture, request):
    assert _dlq_key_statements(request.getfixturevalue(fixture)) == []


# ---- OwlBankBridge, Fargate


@pytest.mark.parametrize("fixture", FARGATE)
def test_rule_matches_only_this_services_stopping_tasks(fixture, request):
    synth = request.getfixturevalue(fixture)
    _, rule = _one(synth, BRIDGE, "AWS::Events::Rule", "BridgeStopRule")
    p = rule["Properties"]
    assert p["Name"] == synth.cfg.bridge_stop_rule_name
    assert p["State"] == "ENABLED"
    (cluster_id,) = _resources(synth, BRIDGE, "AWS::ECS::Cluster")
    (service_id,) = _resources(synth, BRIDGE, "AWS::ECS::Service")
    assert p["EventPattern"] == {
        "source": ["aws.ecs"], "detail-type": ["ECS Task State Change"],
        "detail": {"clusterArn": [{"Fn::GetAtt": [cluster_id, "Arn"]}],
                   "group": [{"Fn::Join": ["", ["service:", {"Fn::GetAtt": [service_id, "Name"]}]]}],
                   "desiredStatus": ["STOPPED"]}}
    fn_id, _ = _marker(synth)
    dlq_id, _ = _one(synth, BRIDGE, "AWS::SQS::Queue", "BridgeStopMarkerDlq")
    assert p["Targets"] == [{
        "Arn": {"Fn::GetAtt": [fn_id, "Arn"]}, "Id": "Target0",
        "DeadLetterConfig": {"Arn": {"Fn::GetAtt": [dlq_id, "Arn"]}},
        "RetryPolicy": {"MaximumEventAgeInSeconds": 600, "MaximumRetryAttempts": 185}}]
    (perm,) = [r["Properties"] for r in _resources(synth, BRIDGE, "AWS::Lambda::Permission").values()
               if r["Properties"].get("SourceArn") == {"Fn::GetAtt": [_one(synth, BRIDGE, "AWS::Events::Rule",
                                                                               "BridgeStopRule")[0], "Arn"]}]
    assert perm["Principal"] == "events.amazonaws.com"
    assert perm["Action"] == "lambda:InvokeFunction"


@pytest.mark.parametrize("fixture", FARGATE)
def test_marker_lambda_config_and_async_failure_path(fixture, request):
    synth = request.getfixturevalue(fixture)
    fn_id, fn = _marker(synth)
    p = fn["Properties"]
    dlq_id, _ = _one(synth, BRIDGE, "AWS::SQS::Queue", "BridgeStopMarkerDlq")
    assert p["Timeout"] == 10 and p["MemorySize"] == 128
    assert p["Runtime"] == "python3.12" and p["Architectures"] == ["arm64"]
    assert p["TracingConfig"] == {"Mode": "Active"}
    assert "ReservedConcurrentExecutions" not in p and "VpcConfig" not in p
    assert p["Environment"]["Variables"] == {bs.TABLE_ENV: synth.cfg.bridge_stops_table_name,
                                             "OWLBANK_LOG_LEVEL": synth.cfg.python_log_level}
    assert p["DeadLetterConfig"] == {"TargetArn": {"Fn::GetAtt": [dlq_id, "Arn"]}}
    (cfg,) = [r["Properties"] for r in _resources(synth, BRIDGE, "AWS::Lambda::EventInvokeConfig").values()
              if r["Properties"]["FunctionName"] == {"Ref": fn_id}]
    assert cfg["MaximumEventAgeInSeconds"] == 600 and cfg["MaximumRetryAttempts"] == 2
    (group,) = [r["Properties"] for r in _resources(synth, BRIDGE, "AWS::Logs::LogGroup").values()
                if r["Properties"].get("LogGroupName") == "/owlbank/lambda/bridge_stop_marker"]
    assert "KmsKeyId" in group


@pytest.mark.parametrize("fixture", FARGATE)
def test_dead_letter_queue_encrypted_ssl_only_and_eventbridge_only(fixture, request):
    synth = request.getfixturevalue(fixture)
    dlq_id, dlq = _one(synth, BRIDGE, "AWS::SQS::Queue", "BridgeStopMarkerDlq")
    assert _is_data_key(dlq["Properties"]["KmsMasterKeyId"])
    assert dlq["Properties"]["MessageRetentionPeriod"] == 14 * 24 * 3600
    (policy,) = [r["Properties"] for r in _resources(synth, BRIDGE, "AWS::SQS::QueuePolicy").values()
                 if r["Properties"]["Queues"] == [{"Ref": dlq_id}]]
    statements = policy["PolicyDocument"]["Statement"]
    rule_id, _ = _one(synth, BRIDGE, "AWS::Events::Rule", "BridgeStopRule")
    allows = [s for s in statements if s["Effect"] == "Allow"]
    denies = [s for s in statements if s["Effect"] == "Deny"]
    assert len(allows) == 1 and len(denies) == 1
    (allow,) = allows
    assert allow["Principal"] == {"Service": "events.amazonaws.com"}
    assert allow["Action"] == "sqs:SendMessage"
    assert allow["Condition"] == {"ArnEquals": {"aws:SourceArn": {"Fn::GetAtt": [rule_id, "Arn"]}}}
    (deny,) = denies
    assert deny["Action"] == "sqs:*" and deny["Condition"] == {"Bool": {"aws:SecureTransport": "false"}}


@pytest.mark.parametrize("fixture", FARGATE)
def test_marker_role_writes_only_the_table_and_uses_the_data_key(fixture, request):
    synth = request.getfixturevalue(fixture)
    _, fn = _marker(synth)
    role_id = fn["Properties"]["Role"]["Fn::GetAtt"][0]
    dlq_id, _ = _one(synth, BRIDGE, "AWS::SQS::Queue", "BridgeStopMarkerDlq")
    table_arn = TABLE_ARN.replace("owlbank-dev", synth.cfg.name_prefix)
    statements = _role_statements(synth, BRIDGE, role_id)
    for st in statements:
        assert all("*" not in a for a in _as_list(st["Action"])), st
    by_action = {a: st for st in statements for a in _as_list(st["Action"])}
    assert {a for a in by_action if a.startswith("dynamodb:")} == {"dynamodb:PutItem"}
    assert _as_list(by_action["dynamodb:PutItem"]["Resource"]) == [table_arn]
    assert {a for a in by_action if a.startswith("sqs:")} == {"sqs:SendMessage"}
    assert by_action["sqs:SendMessage"]["Resource"] == {"Fn::GetAtt": [dlq_id, "Arn"]}
    kms = {st["Sid"]: st for st in statements if any(a.startswith("kms:") for a in _as_list(st["Action"]))}
    assert set(kms) == {bs.MARKER_TABLE_KMS_SID, bs.MARKER_QUEUE_KMS_SID}
    region = "us-east-1"
    assert kms[bs.MARKER_TABLE_KMS_SID]["Condition"] == {
        "StringEquals": {"kms:ViaService": f"dynamodb.{region}.amazonaws.com"}}
    assert kms[bs.MARKER_QUEUE_KMS_SID]["Condition"] == {
        "StringEquals": {"kms:ViaService": f"sqs.{region}.amazonaws.com"}}
    assert sorted(kms[bs.MARKER_QUEUE_KMS_SID]["Action"]) == ["kms:Decrypt", "kms:GenerateDataKey"]
    for st in kms.values():
        assert _is_data_key(st["Resource"]), st
    star = [st for st in statements if st["Resource"] == "*"]
    assert [sorted(_as_list(st["Action"])) for st in star] == [["xray:PutTelemetryRecords",
                                                               "xray:PutTraceSegments"]]
    services = {a.split(":")[0] for a in by_action}
    assert services == {"logs", "sqs", "xray", "dynamodb", "kms"}


@pytest.mark.parametrize("fixture", FARGATE)
def test_alarms_into_the_alarm_topic(fixture, request):
    synth = request.getfixturevalue(fixture)
    fn_id, _ = _marker(synth)
    dlq_id, _ = _one(synth, BRIDGE, "AWS::SQS::Queue", "BridgeStopMarkerDlq")
    _, failed = _one(synth, BRIDGE, "AWS::CloudWatch::Alarm", "BridgeStopMarkerFailedAlarm")
    _, errors = _one(synth, BRIDGE, "AWS::CloudWatch::Alarm", "BridgeStopMarkerErrorsAlarm")
    # The alarm topic every other Bridge alarm notifies (the Data stack's, imported).
    (topic_ref,) = {json.dumps(r["Properties"]["AlarmActions"])
                    for lid, r in _resources(synth, BRIDGE, "AWS::CloudWatch::Alarm").items()
                    if lid.startswith(("AlbTarget5xxAlarm", "UnhealthyHostsAlarm"))}
    assert "AlarmTopic" in topic_ref
    for alarm, namespace, metric, dims in (
            (failed, "AWS/SQS", "ApproximateNumberOfMessagesVisible",
             [{"Name": "QueueName", "Value": {"Fn::GetAtt": [dlq_id, "QueueName"]}}]),
            (errors, "AWS/Lambda", "Errors", [{"Name": "FunctionName", "Value": {"Ref": fn_id}}])):
        p = alarm["Properties"]
        assert (p["Namespace"], p["MetricName"], p["Dimensions"]) == (namespace, metric, dims)
        assert p["Threshold"] == 0 and p["ComparisonOperator"] == "GreaterThanThreshold"
        assert p["Period"] == 300 and p["EvaluationPeriods"] == 1
        assert json.dumps(p["AlarmActions"]) == topic_ref and len(p["AlarmActions"]) == 1


@pytest.mark.parametrize("fixture", FARGATE)
def test_container_env_and_task_role_get_item_on_the_table_only(fixture, request):
    synth = request.getfixturevalue(fixture)
    assert _fargate_env(synth)[bs.TABLE_ENV] == synth.cfg.bridge_stops_table_name
    table_arn = TABLE_ARN.replace("owlbank-dev", synth.cfg.name_prefix)
    statements = _role_statements(synth, BRIDGE, _task_role_id(synth))
    on_table = [st for st in statements if any("bridgestops" in str(r) for r in _as_list(st["Resource"]))]
    assert on_table == [{"Sid": bs.TASK_READ_SID, "Effect": "Allow", "Action": "dynamodb:GetItem",
                         "Resource": table_arn}]
    # Decrypt through DynamoDB on the data key: the role's existing statement.
    (kms,) = [st for st in statements if st.get("Sid") == "TablesKmsViaDynamoDB"]
    assert "kms:Decrypt" in kms["Action"] and _is_data_key(kms["Resource"])


# ---- OwlBankBridge, AgentCore


@pytest.mark.parametrize("fixture", AGENTCORE)
def test_agentcore_bridge_has_none_of_it(fixture, request):
    synth = request.getfixturevalue(fixture)
    resources = dict(synth.templates[BRIDGE]["Resources"])
    # At prod the Lambda's retained, fixed-name log group stays, dormant, under the Fargate logical ID.
    dormant = {lid: r for lid, r in resources.items() if lid.startswith(f"{bs.MARKER_ID}Logs")}
    if synth.cfg.is_prod:
        ((lid, group),) = dormant.items()
        assert group["Type"] == "AWS::Logs::LogGroup" and group["DeletionPolicy"] == "Retain"
        assert group["Properties"]["LogGroupName"] == bs.MARKER_LOG_GROUP
        fargate = request.getfixturevalue("synth_prod")
        assert fargate.templates[BRIDGE]["Resources"][lid] == group
    else:
        assert not dormant
    text = json.dumps({lid: r for lid, r in resources.items() if lid not in dormant})
    for needle in ("bridgestops", "bridge_stop_marker", "BridgeStop", "aws.ecs", bs.TABLE_ENV,
                   bs.TASK_READ_SID):
        assert needle not in text, needle
    assert not _resources(synth, BRIDGE, "AWS::SQS::Queue")
    assert not _resources(synth, BRIDGE, "AWS::Events::Rule")
    assert bs.TABLE_ENV not in _runtime_env(synth)


def test_a_stale_staging_directory_is_never_packaged(tmp_path):
    """A ``build/lambda-src`` left by an earlier synth is restaged before any stack packages it, so the
    stop marker and the front door ship the current source even though the Bridge stack is built before
    the Compute stack."""
    import shutil

    from owlbank_infra.app_builder import build_app
    from owlbank_infra.compute_stack import LAMBDA_SRC_DIR, stage_lambda_source

    stage_lambda_source.cache_clear()
    if LAMBDA_SRC_DIR.exists():
        shutil.rmtree(LAMBDA_SRC_DIR)
    (LAMBDA_SRC_DIR / "lambdas").mkdir(parents=True)
    (LAMBDA_SRC_DIR / "lambdas" / "stale.txt").write_text("left by an earlier synth")

    app, _ = build_app({"adminConsole": "false", "manageApiGatewayAccountRole": "true"},
                       outdir=str(tmp_path))
    assembly = app.synth()
    checked = set()
    for stack in assembly.stacks:
        for lid, res in stack.template.get("Resources", {}).items():
            if res["Type"] != "AWS::Lambda::Function" or not lid.startswith(("BridgeStopMarker", "Frontdoor")):
                continue
            asset = tmp_path / f"asset.{res['Properties']['Code']['S3Key'].removesuffix('.zip')}"
            assert (asset / "lambdas" / "bridge_stop_marker" / "handler.py").is_file(), lid
            assert not (asset / "lambdas" / "stale.txt").exists(), lid
            checked.add(lid.removesuffix("Fn")[:9])
    assert checked == {"BridgeSto", "Frontdoor"}
