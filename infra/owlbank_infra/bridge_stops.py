"""The bridge's stop records in infra: how a Fargate bridge task learns that ECS has decided to stop it.

ECS emits a Task State Change event (``desiredStatus`` ``STOPPED``) within about a second of deciding
to stop a task; the task's own metadata endpoint shows the stop only at SIGTERM, after the load
balancer's drain. So an EventBridge rule hands the event to the ``bridge_stop_marker`` Lambda, which
writes one record per task, and each task reads its own record every 10 s.

* ``OwlBankData`` (either hosting): the ``bridgestops`` table (:func:`build_table`): on demand, the
  data key, TTL ``expires_at``, no index, no stream, no point-in-time recovery, retained and
  deletion-protected at prod like the other tables. With ``bridgeHosting=fargate`` the data key's
  policy also lets EventBridge encrypt into the dead-letter queue, for the one rule only
  (:func:`allow_dead_letter_key`).
* ``OwlBankBridge``, ``bridgeHosting=fargate`` only (:func:`build_fargate`): the Lambda, the rule, the
  dead-letter queue, the two alarms, the table name in the container and the task role's
  ``GetItem``. The AgentCore Runtime has no ECS task and gets none of it.

The table and the rule have fixed names (:attr:`InfraConfig.bridge_stops_table_name`,
:attr:`InfraConfig.bridge_stop_rule_name`), named by ARN as strings across stacks: no CloudFormation
export, so switching hosting never removes an export another stack still imports.

Failure path: EventBridge invokes the Lambda asynchronously, so the rule's retry policy and
dead-letter queue cover delivery to Lambda only (throttling, a missing permission). A failed write
is retried by Lambda's own async retries, and when those are spent the event goes to the same queue
through the function's dead-letter configuration. Either way it raises the queue alarm; the
``Errors`` alarm also sees a write that failed and then succeeded on retry.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from aws_cdk import Duration, RemovalPolicy, Stack
from aws_cdk import aws_cloudwatch as cw
from aws_cdk import aws_dynamodb as ddb
from aws_cdk import aws_ecs as ecs
from aws_cdk import aws_events as events
from aws_cdk import aws_events_targets as targets
from aws_cdk import aws_iam as iam
from aws_cdk import aws_kms as kms
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_sqs as sqs

from .contract import BRIDGE_STOP_TABLES, TTL_ATTRIBUTE
from .nag import ack
from .observability import log_group

if TYPE_CHECKING:
    from .config import InfraConfig
    from .observability import Alarms

#: The table's logical name (``contract.BRIDGE_STOP_TABLES``).
TABLE = "bridgestops"
#: The table-name variable on the Lambda and the bridge container
#: (``lambdas.bridge_stop_marker.handler.TABLE_ENV``, ``tac_bridge.app.STOP_TABLE_ENV``).
TABLE_ENV = f"OWLBANK_TABLE_{TABLE.upper()}"
#: The Lambda's logical name; its handler is ``lambdas.bridge_stop_marker.handler.handler``.
MARKER = "bridge_stop_marker"
#: The Lambda's construct ID (``compute_stack.lambda_function`` makes ``<id>Logs``, ``<id>Role``,
#: ``<id>Fn``) and its log group, retained under a fixed name at prod.
MARKER_ID = "BridgeStopMarker"
MARKER_LOG_GROUP = f"/owlbank/lambda/{MARKER}"
MARKER_TIMEOUT_S = 10
MARKER_MEMORY_MB = 128
#: How long an event may wait for delivery, on the rule and in Lambda's async queue: a stop record
#: older than this is past most drains and of no use to the task.
MAX_EVENT_AGE = Duration.minutes(10)
#: EventBridge retries delivery until the event age runs out (185 is its maximum), so the age is the
#: binding limit.
RULE_RETRY_ATTEMPTS = 185
#: Lambda's own retries of a failed write (its default, kept explicit).
LAMBDA_RETRY_ATTEMPTS = 2
DLQ_RETENTION = Duration.days(14)
ALARM_PERIOD = Duration.minutes(5)
#: The rule's event pattern, apart from the cluster and the service group.
EVENT_SOURCE = "aws.ecs"
EVENT_DETAIL_TYPE = "ECS Task State Change"
DESIRED_STATUS = "STOPPED"

#: What each role does with the table: the Lambda writes, the bridge task reads its own record.
MARKER_TABLE_ACTIONS = ("dynamodb:PutItem",)
TASK_TABLE_ACTIONS = ("dynamodb:GetItem",)
#: The task role's statement, Fargate only (``bridge_stack.FARGATE_ONLY_SIDS``).
TASK_READ_SID = "BridgeStopsReadOwnRecord"
MARKER_WRITE_SID = "BridgeStopsWrite"
#: The Lambda role's use of the data key through DynamoDB (the write) and through SQS (its
#: dead-letter configuration sending a failed event to the encrypted queue).
MARKER_TABLE_KMS_SID = "BridgeStopsKmsViaDynamoDB"
MARKER_TABLE_KMS_ACTIONS = ("kms:Decrypt", "kms:DescribeKey", "kms:Encrypt", "kms:GenerateDataKey")
MARKER_QUEUE_KMS_SID = "DeadLetterKmsViaSqs"
QUEUE_KMS_ACTIONS = ("kms:Decrypt", "kms:GenerateDataKey")
#: The data key's statement for EventBridge's sends to the dead-letter queue.
DLQ_KEY_SID = "AllowBridgeStopRuleDeadLetter"

NO_PITR_REASON = (
    "bridgestops holds only task IDs, stop times and ECS stop codes, no caller data, and every item "
    "expires by TTL two hours after it is written: there is nothing to restore, and a lost record "
    "only means a task hands its calls over at SIGTERM instead of during the drain.")
DLQ_REASON = (
    "This queue is itself the dead-letter queue of the bridge_stop_marker rule target and function; "
    "a dead-letter queue for it would only move the same question one queue further.")


def table_arn(stack: Stack, cfg: InfraConfig) -> str:
    """The table's ARN, built from its fixed name (no reference to the Data stack)."""
    return (f"arn:{stack.partition}:dynamodb:{stack.region}:{stack.account}:table/"
            f"{cfg.bridge_stops_table_name}")


def rule_arn(stack: Stack, cfg: InfraConfig) -> str:
    """The rule's ARN, built from its fixed name (no reference to the Bridge stack)."""
    return f"arn:{stack.partition}:events:{stack.region}:{stack.account}:rule/{cfg.bridge_stop_rule_name}"


# --------------------------------------------------------------------------- OwlBankData

def build_table(stack: Stack, cfg: InfraConfig, key: kms.IKey) -> ddb.Table:
    """``bridgestops``, in either hosting (retained, so a hosting switch leaves it in place)."""
    td = BRIDGE_STOP_TABLES[TABLE]
    table = ddb.Table(
        stack, "BridgestopsTable",
        table_name=cfg.bridge_stops_table_name,
        partition_key=ddb.Attribute(name=td.pk, type=ddb.AttributeType.STRING),
        billing_mode=ddb.BillingMode.PAY_PER_REQUEST,
        table_class=ddb.TableClass.STANDARD,
        encryption=ddb.TableEncryption.CUSTOMER_MANAGED,
        encryption_key=key,
        time_to_live_attribute=TTL_ATTRIBUTE,
        deletion_protection=cfg.is_prod,  # Like the other tables
        removal_policy=RemovalPolicy.RETAIN,
    )
    ack(table, "AwsSolutions-DDB3", NO_PITR_REASON)
    return table


def allow_dead_letter_key(stack: Stack, cfg: InfraConfig, key: kms.Key) -> None:
    """With ``bridgeHosting=fargate``: EventBridge may use the data key to send to the rule's
    dead-letter queue (SSE with this key), for that one rule only. The function's own sends to the
    queue use its role (:func:`build_fargate`), which the key's account statement allows."""
    if cfg.is_agentcore:
        return
    # [unverified at deploy] the request context EventBridge's KMS calls carry for an SSE queue.
    key.add_to_resource_policy(iam.PolicyStatement(
        sid=DLQ_KEY_SID,
        principals=[iam.ServicePrincipal("events.amazonaws.com")],
        actions=list(QUEUE_KMS_ACTIONS),
        resources=["*"],  # in a key policy, "*" means this key
        conditions={"ArnEquals": {"aws:SourceArn": rule_arn(stack, cfg)},
                    "StringEquals": {"aws:SourceAccount": stack.account}},
    ))


# --------------------------------------------------------------------------- OwlBankBridge

def build_fargate(stack: Stack, cfg: InfraConfig, *, key: kms.IKey, cluster: ecs.ICluster,
                  service: ecs.FargateService, task_role: iam.IRole, container: ecs.ContainerDefinition,
                  alarms: Alarms) -> lambda_.Function:
    """The Fargate bridge's stop path: queue, Lambda, rule, alarms, the container's table name and
    the task role's read. Returns the Lambda."""
    # Imported here: compute_stack imports data_stack, which imports this module for the table.
    from .compute_stack import lambda_function, stage_lambda_source

    queue = sqs.Queue(
        stack, "BridgeStopMarkerDlq",
        encryption=sqs.QueueEncryption.KMS, encryption_master_key=key,
        retention_period=DLQ_RETENTION, enforce_ssl=True,
    )
    ack(queue, "AwsSolutions-SQS3", DLQ_REASON)

    fn, _ = lambda_function(
        stack, MARKER_ID, cfg=cfg, handler=f"lambdas.{MARKER}.handler.handler",
        code=lambda_.Code.from_asset(str(stage_lambda_source())), layers=[], key=key,
        env={TABLE_ENV: cfg.bridge_stops_table_name, "OWLBANK_LOG_LEVEL": cfg.python_log_level},
        log_group_name=MARKER_LOG_GROUP,
        description=f"OwlBank {MARKER} Lambda (least privilege)",
        timeout_s=MARKER_TIMEOUT_S, memory_mb=MARKER_MEMORY_MB,
        retry_attempts=LAMBDA_RETRY_ATTEMPTS, max_event_age=MAX_EVENT_AGE, dead_letter_queue=queue)
    region = stack.region
    fn.add_to_role_policy(iam.PolicyStatement(
        sid=MARKER_WRITE_SID, actions=list(MARKER_TABLE_ACTIONS), resources=[table_arn(stack, cfg)]))
    fn.add_to_role_policy(iam.PolicyStatement(
        sid=MARKER_TABLE_KMS_SID, actions=list(MARKER_TABLE_KMS_ACTIONS), resources=[key.key_arn],
        conditions={"StringEquals": {"kms:ViaService": f"dynamodb.{region}.amazonaws.com"}}))
    fn.add_to_role_policy(iam.PolicyStatement(
        sid=MARKER_QUEUE_KMS_SID, actions=list(QUEUE_KMS_ACTIONS), resources=[key.key_arn],
        conditions={"StringEquals": {"kms:ViaService": f"sqs.{region}.amazonaws.com"}}))

    rule = events.Rule(
        stack, "BridgeStopRule", rule_name=cfg.bridge_stop_rule_name,
        description="ECS decided to stop a bridge task: write its stop record (bridge_stop_marker)",
        event_pattern=events.EventPattern(
            source=[EVENT_SOURCE], detail_type=[EVENT_DETAIL_TYPE],
            detail={"clusterArn": [cluster.cluster_arn],
                    "group": [f"service:{service.service_name}"],
                    "desiredStatus": [DESIRED_STATUS]}))
    # The target's dead-letter queue policy lets only events.amazonaws.com send, for this rule.
    rule.add_target(targets.LambdaFunction(fn, dead_letter_queue=queue, max_event_age=MAX_EVENT_AGE,
                                           retry_attempts=RULE_RETRY_ATTEMPTS))

    alarms.alarm(
        "BridgeStopMarkerFailedAlarm",
        queue.metric_approximate_number_of_messages_visible(period=ALARM_PERIOD, statistic="Maximum"),
        threshold=0, comparison=cw.ComparisonOperator.GREATER_THAN_THRESHOLD,
        description=("A bridge stop event reached the dead-letter queue: a task's stop record was not "
                     "written, so its calls are handed over only at SIGTERM. Check the "
                     f"{MARKER} logs, then read and delete the queue's messages"))
    alarms.alarm(
        "BridgeStopMarkerErrorsAlarm",
        fn.metric_errors(period=ALARM_PERIOD, statistic="Sum"),
        threshold=0, comparison=cw.ComparisonOperator.GREATER_THAN_THRESHOLD,
        description=(f"{MARKER} failed to write a stop record (Lambda retries it; a write that keeps "
                     "failing ends in the dead-letter queue). Check its logs"))

    container.add_environment(TABLE_ENV, cfg.bridge_stops_table_name)
    # Decrypt through DynamoDB is the task role's existing TablesKmsViaDynamoDB statement (same key).
    task_role.add_to_principal_policy(iam.PolicyStatement(
        sid=TASK_READ_SID, actions=list(TASK_TABLE_ACTIONS), resources=[table_arn(stack, cfg)]))
    return fn


def dormant_log_group(stack: Stack, cfg: InfraConfig, key: kms.IKey) -> None:
    """``bridgeHosting=agentcore`` at prod: the Lambda's retained, fixed-name log group, kept under the
    same construct ID so a switch back to Fargate updates it instead of failing on "already exists"."""
    if cfg.is_prod:
        log_group(stack, f"{MARKER_ID}Logs", cfg=cfg, key=key, name=MARKER_LOG_GROUP)
