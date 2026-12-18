"""Bridge autoscaling in the Bridge template.

* **Autoscaling off:** the container's 120 s stop timeout is the only change to today's
  template. The Fargate snapshots (``test_fargate_snapshot.py``) hold the rest; here the off
  templates are checked for the stop timeout, a stated ``DesiredCount`` and no scaling resource.
* **Autoscaling on** (``bridgeMaxTasks`` set): the scaling target's range, the CPU
  target-tracking policy and its cooldowns (scale-in no shorter than the drain), the 5-minute drain unless overridden, no
  ``DesiredCount``, and the ceiling alarm on Container Insights ``DesiredTaskCount``.
* Turning autoscaling on changes exactly the expected parts of the Bridge template and nothing in
  any other stack, so it adds no IAM.
* **Task size** (``bridgeCpu``): the task definition's CPU and memory, for each allowed size.
* **Healthy-peer check** (every Fargate variant): the container gets its target group's ARN and the
  task role one ``elasticloadbalancing:DescribeTargetHealth`` statement on ``*``, named in its one
  ``Resource::*`` acknowledgement; AgentCore has neither.

No property test: the template is fixed per configuration, and ``test_config_autoscaling.py``
covers the input space.
"""

from __future__ import annotations

from typing import Any

import pytest
import snapshot_util as su
from conftest import AUTOSCALE_CONTEXT, _synth

BRIDGE = "OwlBankBridge"


@pytest.fixture(scope="module")
def synth_fixed_two(tmp_path_factory):
    """The autoscaling variant's context without ``bridgeMaxTasks``: two fixed tasks."""
    ctx = {k: v for k, v in AUTOSCALE_CONTEXT.items() if k != "bridgeMaxTasks"}
    return _synth(tmp_path_factory, "fixed-two", ctx)


@pytest.fixture(scope="module")
def synth_autoscale_tuned(tmp_path_factory):
    """Autoscaling on with an explicit drain and CPU target."""
    return _synth(tmp_path_factory, "autoscale-tuned", {
        **AUTOSCALE_CONTEXT, "bridgeMaxTasks": 6, "deregistrationDelaySeconds": 90,
        "bridgeScaleCpuTarget": 70})


# --------------------------------------------------------------------------- helpers

def _bridge(synth, rtype: str) -> dict[str, dict]:
    return {lid: r for lid, r in synth.templates[BRIDGE]["Resources"].items() if r["Type"] == rtype}


def _one(synth, rtype: str) -> dict[str, Any]:
    (res,) = _bridge(synth, rtype).values()
    return res["Properties"]


def _alarm(synth, construct_id: str) -> dict[str, Any] | None:
    found = [r["Properties"] for lid, r in _bridge(synth, "AWS::CloudWatch::Alarm").items()
             if lid.startswith(construct_id)]
    assert len(found) <= 1, found
    return found[0] if found else None


def _drain(synth) -> str:
    attrs = _one(synth, "AWS::ElasticLoadBalancingV2::TargetGroup")["TargetGroupAttributes"]
    return {a["Key"]: a["Value"] for a in attrs}["deregistration_delay.timeout_seconds"]


def _service_id(synth) -> str:
    (lid,) = _bridge(synth, "AWS::ECS::Service")
    return lid


def _cluster_id(synth) -> str:
    (lid,) = _bridge(synth, "AWS::ECS::Cluster")
    return lid


# --------------------------------------------------------------------------- off

def test_stop_timeout_is_the_fargate_maximum_in_every_mode(synth_any, synth_autoscale):
    for synth in (synth_any, synth_autoscale):
        (container,) = _one(synth, "AWS::ECS::TaskDefinition")["ContainerDefinitions"]
        assert container["StopTimeout"] == 120


def test_autoscaling_off_states_the_count_and_adds_no_scaling(synth_any):
    tpl = synth_any.templates[BRIDGE]
    assert _one(synth_any, "AWS::ECS::Service")["DesiredCount"] == synth_any.cfg.bridge_desired_count
    assert not _bridge(synth_any, "AWS::ApplicationAutoScaling::ScalableTarget")
    assert not _bridge(synth_any, "AWS::ApplicationAutoScaling::ScalingPolicy")
    assert _alarm(synth_any, "BridgeAtCeilingAlarm") is None
    assert "BridgeAutoscaling" not in tpl.get("Outputs", {})
    assert _drain(synth_any) == "300"
    running = _alarm(synth_any, "RunningTasksAlarm")
    assert running is not None and "scaling" not in running["AlarmDescription"]


def test_autoscaling_on_changes_only_the_expected_parts(synth_fixed_two, synth_autoscale):
    """Against the same context without ``bridgeMaxTasks``: no other stack changes, and the
    Bridge template differs only by the scaling target and policy, the ceiling alarm, the output,
    the running-tasks description and the missing ``DesiredCount``. No IAM resource
    or statement is added (Application Auto Scaling uses its service-linked role)."""
    off = {n: su.normalize(t) for n, t in synth_fixed_two.templates.items()}
    on = {n: su.normalize(t) for n, t in synth_autoscale.templates.items()}
    assert sorted(off) == sorted(on)
    for name in sorted(off):
        if name != BRIDGE:
            assert su.diff(off[name], on[name]) == [], name

    before, after = off[BRIDGE]["Resources"], on[BRIDGE]["Resources"]
    added = {after[lid]["Type"] for lid in after.keys() - before.keys()}
    assert added == {"AWS::ApplicationAutoScaling::ScalableTarget",
                     "AWS::ApplicationAutoScaling::ScalingPolicy", "AWS::CloudWatch::Alarm"}
    assert not before.keys() - after.keys()
    changed = {lid for lid in before.keys() & after.keys() if before[lid] != after[lid]}
    assert {before[lid]["Type"] for lid in changed} == {
        "AWS::ECS::Service", "AWS::CloudWatch::Alarm"}
    service = _service_id(synth_autoscale)
    assert su.diff(before[service], after[service]) == [
        f"$.Properties.DesiredCount: removed (was {AUTOSCALE_CONTEXT['bridgeDesiredCount']})"]
    assert set(on[BRIDGE]["Outputs"]) - set(off[BRIDGE]["Outputs"]) == {"BridgeAutoscaling"}


# --------------------------------------------------------------------------- on

def test_service_leaves_out_desired_count(synth_autoscale):
    assert "DesiredCount" not in _one(synth_autoscale, "AWS::ECS::Service")


def test_scaling_target_spans_desired_to_max(synth_autoscale):
    target = _one(synth_autoscale, "AWS::ApplicationAutoScaling::ScalableTarget")
    assert target["MinCapacity"] == AUTOSCALE_CONTEXT["bridgeDesiredCount"]
    assert target["MaxCapacity"] == AUTOSCALE_CONTEXT["bridgeMaxTasks"]
    assert target["ServiceNamespace"] == "ecs"
    assert target["ScalableDimension"] == "ecs:service:DesiredCount"
    assert target["ResourceId"] == {"Fn::Join": ["", [
        "service/", {"Ref": _cluster_id(synth_autoscale)}, "/",
        {"Fn::GetAtt": [_service_id(synth_autoscale), "Name"]}]]}
    # The service-linked role, by ARN: no role is created for scaling.
    assert "AWSServiceRoleForApplicationAutoScaling_ECSService" in str(target["RoleARN"])


def test_cpu_policy_target_and_cooldowns(synth_autoscale):
    policy = _one(synth_autoscale, "AWS::ApplicationAutoScaling::ScalingPolicy")
    (target_id,) = _bridge(synth_autoscale, "AWS::ApplicationAutoScaling::ScalableTarget")
    assert policy["PolicyType"] == "TargetTrackingScaling"
    assert policy["ScalingTargetId"] == {"Ref": target_id}
    tt = policy["TargetTrackingScalingPolicyConfiguration"]
    assert tt == {
        "PredefinedMetricSpecification": {"PredefinedMetricType": "ECSServiceAverageCPUUtilization"},
        "TargetValue": 30, "ScaleOutCooldown": 60, "ScaleInCooldown": 600,  # the 600 s floor; the drain is shorter
    }


def test_drain_is_five_minutes_by_default(synth_autoscale):
    assert _drain(synth_autoscale) == "300"


@pytest.mark.filterwarnings("ignore:deregistrationDelaySeconds")
def test_explicit_drain_and_cpu_target_are_honoured(synth_autoscale_tuned):
    assert _drain(synth_autoscale_tuned) == "90"
    target = _one(synth_autoscale_tuned, "AWS::ApplicationAutoScaling::ScalableTarget")
    assert (target["MinCapacity"], target["MaxCapacity"]) == (2, 6)
    policy = _one(synth_autoscale_tuned, "AWS::ApplicationAutoScaling::ScalingPolicy")
    assert policy["TargetTrackingScalingPolicyConfiguration"]["TargetValue"] == 70
    assert policy["TargetTrackingScalingPolicyConfiguration"]["ScaleInCooldown"] == 600  # drain is shorter
    out = synth_autoscale_tuned.templates[BRIDGE]["Outputs"]["BridgeAutoscaling"]["Value"]
    assert out == "min=2 max=6 cpuTarget=70 taskCpu=1024 drainSeconds=90"


def test_ceiling_alarm_on_desired_task_count(synth_autoscale):
    alarm = _alarm(synth_autoscale, "BridgeAtCeilingAlarm")
    assert alarm is not None
    assert alarm["Namespace"] == "ECS/ContainerInsights"
    assert alarm["MetricName"] == "DesiredTaskCount"
    assert alarm["Statistic"] == "Minimum"  # at the ceiling for whole periods
    assert alarm["Period"] == 300
    assert alarm["EvaluationPeriods"] == 3
    assert alarm.get("DatapointsToAlarm", 3) == 3
    assert alarm["ComparisonOperator"] == "GreaterThanOrEqualToThreshold"
    assert alarm["Threshold"] == AUTOSCALE_CONTEXT["bridgeMaxTasks"]
    assert alarm["Dimensions"] == [
        {"Name": "ClusterName", "Value": {"Ref": _cluster_id(synth_autoscale)}},
        {"Name": "ServiceName", "Value": {"Fn::GetAtt": [_service_id(synth_autoscale), "Name"]}},
    ]
    assert alarm["AlarmActions"], "the ceiling alarm notifies the alarm topic"


def test_running_tasks_alarm_names_the_scaling_minimum(synth_autoscale):
    running = _alarm(synth_autoscale, "RunningTasksAlarm")
    assert running is not None
    assert running["Threshold"] == AUTOSCALE_CONTEXT["bridgeDesiredCount"]
    assert "scaling minimum" in running["AlarmDescription"]


def test_autoscaling_output(synth_autoscale):
    out = synth_autoscale.templates[BRIDGE]["Outputs"]["BridgeAutoscaling"]["Value"]
    assert out == "min=2 max=4 cpuTarget=30 taskCpu=1024 drainSeconds=300"


# --------------------------------------------------------------------------- task size

@pytest.fixture(scope="module")
def synth_small_task(tmp_path_factory):
    return _synth(tmp_path_factory, "cpu-512", {"bridgeCpu": 512})


@pytest.fixture(scope="module")
def synth_large_task(tmp_path_factory):
    return _synth(tmp_path_factory, "cpu-2048", {**AUTOSCALE_CONTEXT, "bridgeCpu": "2048"})


@pytest.mark.parametrize("name, cpu, memory", [
    ("synth_default", "1024", "2048"), ("synth_small_task", "512", "1024"), ("synth_large_task", "2048", "4096"),
])
def test_task_definition_has_the_configured_size(name, cpu, memory, request):
    task_def = _one(request.getfixturevalue(name), "AWS::ECS::TaskDefinition")
    assert (task_def["Cpu"], task_def["Memory"]) == (cpu, memory)


def test_autoscaling_output_names_the_task_size(synth_large_task):
    out = synth_large_task.templates[BRIDGE]["Outputs"]["BridgeAutoscaling"]["Value"]
    assert out == "min=2 max=4 cpuTarget=30 taskCpu=2048 drainSeconds=300"


# --------------------------------------------------------------------------- healthy-peer check

FARGATE_SYNTHS = ["synth_default", "synth_domain", "synth_prod", "synth_autoscale"]
AGENTCORE_SYNTHS = ["synth_agentcore_vpc_dev", "synth_agentcore_public_prod"]


def _statements(synth) -> list[dict[str, Any]]:
    return [st for _, _, res in synth.resources("AWS::IAM::Policy")
            for st in res["Properties"]["PolicyDocument"]["Statement"]]


@pytest.mark.parametrize("name", FARGATE_SYNTHS)
def test_fargate_container_gets_its_target_group_arn(name, request):
    from owlbank_infra.bridge_stack import TARGET_GROUP_ENV

    synth = request.getfixturevalue(name)
    (tg,) = _bridge(synth, "AWS::ElasticLoadBalancingV2::TargetGroup")
    (container,) = _one(synth, "AWS::ECS::TaskDefinition")["ContainerDefinitions"]
    env = {e["Name"]: e["Value"] for e in container["Environment"]}
    assert env[TARGET_GROUP_ENV] == {"Ref": tg}
    assert TARGET_GROUP_ENV not in {s["Name"] for s in container.get("Secrets", [])}


@pytest.mark.parametrize("name", FARGATE_SYNTHS)
def test_task_role_may_read_target_health_and_nothing_more_on_star(name, request):
    from owlbank_infra.bridge_stack import TARGET_HEALTH_ACTION, TARGET_HEALTH_REASON, TARGET_HEALTH_SID

    synth = request.getfixturevalue(name)
    granting = [st for st in _statements(synth) if TARGET_HEALTH_ACTION in str(st["Action"])]
    assert granting == [{"Sid": TARGET_HEALTH_SID, "Effect": "Allow", "Action": TARGET_HEALTH_ACTION,
                         "Resource": "*"}]
    task_role_policies = [res for s, lid, res in synth.resources("AWS::IAM::Policy")
                          if s == BRIDGE and lid.startswith("TaskRoleDefaultPolicy")]
    assert len(task_role_policies) == 1
    assert granting[0] in task_role_policies[0]["Properties"]["PolicyDocument"]["Statement"]
    reasons = [r for path, rule, r in synth.acks
               if path.endswith("/TaskRole") and rule == "AwsSolutions-IAM5[Resource::*]"]
    assert len(reasons) == 1 and TARGET_HEALTH_REASON in reasons[0]


@pytest.mark.parametrize("name", AGENTCORE_SYNTHS)
def test_agentcore_has_no_target_group_check(name, request):
    from owlbank_infra.bridge_stack import TARGET_GROUP_ENV, TARGET_HEALTH_ACTION, TARGET_HEALTH_REASON

    synth = request.getfixturevalue(name)
    assert TARGET_HEALTH_ACTION not in str(synth.templates)
    assert TARGET_GROUP_ENV not in str(synth.templates)
    assert not [r for _, _, r in synth.acks if TARGET_HEALTH_REASON in r]


def _container_env(synth) -> dict[str, Any]:
    (container,) = _one(synth, "AWS::ECS::TaskDefinition")["ContainerDefinitions"]
    return {e["Name"]: e["Value"] for e in container["Environment"]}


@pytest.mark.parametrize("name", FARGATE_SYNTHS)
def test_fargate_container_gets_the_default_drain(name, request):
    from owlbank_infra.bridge_stack import DRAIN_ENV

    assert _container_env(request.getfixturevalue(name))[DRAIN_ENV] == "300"


@pytest.mark.filterwarnings("ignore:deregistrationDelaySeconds")
def test_container_drain_follows_the_deregistration_delay(synth_autoscale_tuned):
    from owlbank_infra.bridge_stack import DRAIN_ENV

    assert _container_env(synth_autoscale_tuned)[DRAIN_ENV] == _drain(synth_autoscale_tuned) == "90"


@pytest.mark.parametrize("name", AGENTCORE_SYNTHS)
def test_agentcore_has_no_drain_variable(name, request):
    from owlbank_infra.bridge_stack import DRAIN_ENV

    assert DRAIN_ENV not in str(request.getfixturevalue(name).templates)


@pytest.mark.parametrize("name", FARGATE_SYNTHS)
def test_replacement_task_is_healthy_after_two_checks(name, request):
    props = _one(request.getfixturevalue(name), "AWS::ElasticLoadBalancingV2::TargetGroup")
    assert props["HealthyThresholdCount"] == 2
    assert props["HealthCheckIntervalSeconds"] == 15
