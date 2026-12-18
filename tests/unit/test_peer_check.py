"""The healthy-peer check before a planned-stop hand-over pass.

The real check reads this task's address from a fake container metadata endpoint (httpx
``MockTransport``) and the target group's health from a stubbed ``elbv2`` client (botocore
``Stubber``); the gate is driven with fake checks. A pass hands over only when another target is
healthy or the check fails; deferral, resumption and an unavailable check are each logged once per
change, with counts and error classes only.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import boto3
import httpx
import pytest
from botocore.stub import Stubber

from tac_bridge import peer_check as pc
from tac_bridge.peer_check import (
    OwnAddressUnknown,
    PeerCheckNotConfigured,
    PeerGatedHandOver,
    PeerState,
    TargetGroupPeerCheck,
    evaluate,
    own_ipv4,
    region_of,
)
from tests.logutil import lines, text_of

LOGGER = "tac_bridge.peer_check"
META = "http://169.254.170.2/v4/0123abcd-bridge"
ARN = "arn:aws:elasticloadbalancing:us-east-1:111111111111:targetgroup/owlbank-bridge/0123456789abcdef"
OWN = "10.0.2.106"
PEER = "10.0.3.41"


@pytest.fixture(autouse=True)
def _info_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)


def container(*addresses: object) -> dict[str, Any]:
    """A Fargate container metadata body (trimmed) with the given addresses on its one network."""
    return {"DockerId": "abc", "Name": "bridge", "Networks": [
        {"NetworkMode": "awsvpc", "IPv4Addresses": list(addresses),
         "PrivateDNSName": "ip-10-0-2-106.ec2.internal"}]}


def target(ip: str, state: str) -> dict[str, Any]:
    return {"Target": {"Id": ip, "Port": 8080}, "HealthCheckPort": "8080", "TargetHealth": {"State": state}}


# --------------------------------------------------------------------------- pure parts


def test_own_address_comes_from_the_containers_networks() -> None:
    assert own_ipv4(container(OWN)) == OWN
    assert own_ipv4({"Networks": [{"NetworkMode": "awsvpc"}, {"IPv4Addresses": ["bad", OWN]}]}) == OWN


@pytest.mark.parametrize("body", [None, [], "x", {}, {"Networks": "x"}, {"Networks": [None]},
                                  container(), container(3), container("not-an-ip"),
                                  {"Networks": [{"IPv4Addresses": "10.0.2.106"}]}])
def test_no_usable_address_gives_none(body: object) -> None:
    assert own_ipv4(body) is None


def test_a_healthy_other_target_is_a_peer() -> None:
    assert evaluate([target(OWN, "draining"), target(PEER, "healthy")], OWN) == PeerState(True, 2, 1, "draining")


@pytest.mark.parametrize("state", ["unhealthy", "draining", "initial", "unused", "unavailable"])
def test_another_target_that_is_not_healthy_is_no_peer(state: str) -> None:
    assert evaluate([target(OWN, "healthy"), target(PEER, state)], OWN) == PeerState(False, 2, 1, "healthy")


def test_only_this_task_healthy_is_no_peer() -> None:
    assert evaluate([target(OWN, "healthy")], OWN) == PeerState(False, 1, 1, "healthy")
    assert evaluate([], OWN) == PeerState(False, 0, 0, pc.OWN_ABSENT)


@pytest.mark.parametrize(("targets", "own"), [
    ([target(PEER, "healthy"), target(OWN, "draining")], "draining"),
    ([target(OWN, "healthy"), target(PEER, "healthy")], "healthy"),
    ([target(OWN, "initial")], "initial"),
    ([target(PEER, "healthy")], pc.OWN_ABSENT),
    ([target(PEER, "draining"), {"Target": {"Id": OWN}}], "other"),
    ([{"Target": {"Id": OWN}, "TargetHealth": {"State": "Draining " + PEER}}], "other"),
])
def test_own_is_the_state_of_this_tasks_target_or_absent(targets: list[Any], own: str) -> None:
    assert evaluate(targets, OWN).own == own


def test_malformed_entries_count_as_targets_that_are_not_healthy() -> None:
    entries = [None, {"Target": "x"}, {"TargetHealth": {"State": "healthy"}}, target(PEER, "draining")]
    assert evaluate(entries, OWN) == PeerState(False, 4, 1)  # a healthy entry with no Id is no peer
    with pytest.raises(TypeError):
        evaluate(None, OWN)


def test_region_comes_from_the_arn() -> None:
    assert region_of(ARN) == "us-east-1"
    assert region_of("not-an-arn") is None


# --------------------------------------------------------------------------- the real check


def stubbed_elbv2() -> tuple[Any, Stubber]:
    client = boto3.client("elbv2", region_name="us-east-1", aws_access_key_id="testing",
                          aws_secret_access_key="testing")  # noqa: S106 - a stub; nothing is sent
    return client, Stubber(client)


def metadata(body: object = None, *, status: int = 200,
             seen: list[str] | None = None) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(str(request.url))
        return httpx.Response(status, json=container(OWN) if body is None else body)
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_the_check_reads_the_address_once_and_asks_the_target_group() -> None:
    client, stub = stubbed_elbv2()
    seen: list[str] = []
    for targets in ([target(OWN, "draining"), target(PEER, "healthy")], [target(OWN, "draining")]):
        stub.add_response("describe_target_health", {"TargetHealthDescriptions": targets},
                          {"TargetGroupArn": ARN})

    async def go() -> list[PeerState]:
        async with metadata(seen=seen) as http:
            check = TargetGroupPeerCheck(ARN, META + "/", elbv2=client, http=http)
            return [await check(), await check()]

    with stub:
        assert asyncio.run(go()) == [PeerState(True, 2, 1, "draining"), PeerState(False, 1, 0, "draining")]
        stub.assert_no_pending_responses()
    assert seen == [META]  # the container endpoint, once


def test_no_target_group_fails_without_a_call() -> None:
    async def go() -> None:
        await TargetGroupPeerCheck(None, META)()

    with pytest.raises(PeerCheckNotConfigured):
        asyncio.run(go())
    with pytest.raises(PeerCheckNotConfigured):
        asyncio.run(TargetGroupPeerCheck("", META)())


@pytest.mark.parametrize(("body", "status", "error"), [
    (container(), 200, OwnAddressUnknown),
    ({"Networks": []}, 200, OwnAddressUnknown),
    ({}, 500, httpx.HTTPStatusError),
])
def test_an_unknown_own_address_fails_the_check(body: object, status: int, error: type[Exception]) -> None:
    client, stub = stubbed_elbv2()

    async def go() -> None:
        async with metadata(body, status=status) as http:
            await TargetGroupPeerCheck(ARN, META, elbv2=client, http=http)()

    with stub, pytest.raises(error):
        asyncio.run(go())


def test_an_api_error_fails_the_check() -> None:
    client, stub = stubbed_elbv2()
    stub.add_client_error("describe_target_health", service_error_code="AccessDenied", http_status_code=403)

    async def go() -> None:
        async with metadata() as http:
            await TargetGroupPeerCheck(ARN, META, elbv2=client, http=http)()

    with stub, pytest.raises(Exception, match="AccessDenied"):
        asyncio.run(go())


def test_a_slow_api_call_fails_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    release = threading.Event()

    class Slow:
        def describe_target_health(self, **_: Any) -> dict[str, Any]:
            release.wait(2.0)
            return {"TargetHealthDescriptions": []}

    monkeypatch.setattr(pc, "CHECK_TIMEOUT_S", 0.05)

    async def go() -> None:
        async with metadata() as http:
            await TargetGroupPeerCheck(ARN, META, elbv2=Slow(), http=http)()

    try:
        with pytest.raises(TimeoutError):
            asyncio.run(go())
    finally:
        release.set()


def test_the_own_client_has_short_timeouts_one_retry_and_the_arns_region(monkeypatch: pytest.MonkeyPatch) -> None:
    made: dict[str, Any] = {}

    class Client:
        def describe_target_health(self, **kwargs: Any) -> dict[str, Any]:
            made["call"] = kwargs
            return {"TargetHealthDescriptions": [target(PEER, "healthy")]}

    def fake_client(service: str, **kwargs: Any) -> Client:
        made["service"], made["kwargs"] = service, kwargs
        return Client()

    monkeypatch.setattr(boto3, "client", fake_client)

    async def go() -> PeerState:
        async with metadata() as http:
            return await TargetGroupPeerCheck(ARN.replace("us-east-1", "eu-west-2"), META, http=http)()

    assert asyncio.run(go()).peer
    config = made["kwargs"]["config"]
    assert made["service"] == "elbv2" and made["kwargs"]["region_name"] == "eu-west-2"
    assert (config.connect_timeout, config.read_timeout) == (pc.API_TIMEOUT_S, pc.API_TIMEOUT_S)
    assert config.retries == {"total_max_attempts": 2, "mode": "standard"}
    assert made["call"] == {"TargetGroupArn": ARN.replace("us-east-1", "eu-west-2")}


def test_the_own_metadata_client_ignores_proxy_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[dict[str, Any]] = []
    real = httpx.AsyncClient

    def spy(**kwargs: Any) -> httpx.AsyncClient:
        made.append(kwargs)
        return real(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=container(OWN))),
                    **kwargs)

    monkeypatch.setattr(pc.httpx, "AsyncClient", spy)

    class Client:
        def describe_target_health(self, **_: Any) -> dict[str, Any]:
            return {"TargetHealthDescriptions": []}

    assert asyncio.run(TargetGroupPeerCheck(ARN, META, elbv2=Client())()) == PeerState(False, 0, 0)
    assert made and made[0]["trust_env"] is False


# --------------------------------------------------------------------------- the gate


class Script:
    """A fake check: each call takes the next item, a :class:`PeerState` or an exception."""

    def __init__(self, items: list[PeerState | Exception]) -> None:
        self.items = list(items)

    async def __call__(self) -> PeerState:
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class HandOverRecorder:
    def __init__(self, left: int = 0) -> None:
        self.calls: list[bool] = []
        self.left = left

    async def __call__(self, *, repeat: bool) -> int:
        self.calls.append(repeat)
        return self.left


PEER_UP = PeerState(True, 2, 1)
NO_PEER = PeerState(False, 1, 0)


def passes(gate: PeerGatedHandOver, n: int) -> list[int]:
    async def go() -> list[int]:
        return [await gate(repeat=i > 0) for i in range(n)]
    return asyncio.run(go())


def events(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    return lines(caplog.records, LOGGER)


def test_with_a_healthy_peer_the_pass_hands_over_and_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    rec = HandOverRecorder(left=2)
    assert passes(PeerGatedHandOver(rec, Script([PEER_UP, PEER_UP])), 2) == [2, 2]
    assert rec.calls == [False, True]
    assert events(caplog) == []


def test_no_peer_defers_logs_once_and_a_later_peer_hands_over(caplog: pytest.LogCaptureFixture) -> None:
    rec = HandOverRecorder()
    gate = PeerGatedHandOver(rec, Script([NO_PEER, NO_PEER, PeerState(False, 2, 1), PEER_UP]))
    assert passes(gate, 4) == [pc.DEFERRED_LEFT] * 3 + [0]
    assert rec.calls == [False]  # the first pass that hands over is the run's first
    assert [(e["event"], e.get("reason"), e.get("targets"), e.get("healthy")) for e in events(caplog)] == [
        ("stop_handover_deferred", "no_peer", 1, 0), ("stop_handover_resumed", "peer_healthy", 2, 1)]
    assert caplog.records[0].levelno == logging.INFO


def test_deferral_is_logged_again_after_it_flips(caplog: pytest.LogCaptureFixture) -> None:
    rec = HandOverRecorder(left=1)
    gate = PeerGatedHandOver(rec, Script([NO_PEER, PEER_UP, NO_PEER, NO_PEER, PEER_UP]))
    assert passes(gate, 5) == [pc.DEFERRED_LEFT, 1, pc.DEFERRED_LEFT, pc.DEFERRED_LEFT, 1]
    assert rec.calls == [False, True]
    assert [e["event"] for e in events(caplog)] == [
        "stop_handover_deferred", "stop_handover_resumed", "stop_handover_deferred", "stop_handover_resumed"]


def test_a_failed_check_hands_over_and_warns_once_per_outage(caplog: pytest.LogCaptureFixture) -> None:
    rec = HandOverRecorder(left=3)
    secret = "AccessDenied for " + ARN
    gate = PeerGatedHandOver(rec, Script([RuntimeError(secret), TimeoutError(), PEER_UP,
                                          PeerCheckNotConfigured()]))
    assert passes(gate, 4) == [3, 3, 3, 3]
    assert rec.calls == [False, True, True, True]
    got = events(caplog)
    assert [(e["event"], e.get("error_class")) for e in got] == [
        ("peer_check_unavailable", "RuntimeError"), ("peer_check_unavailable", "PeerCheckNotConfigured")]
    assert all(r.levelno == logging.WARNING for r in caplog.records)
    assert ARN not in text_of(caplog.records)  # the error's message is never logged


def test_a_failed_check_while_deferring_hands_over_and_a_later_no_peer_logs_again(
        caplog: pytest.LogCaptureFixture) -> None:
    rec = HandOverRecorder(left=1)
    gate = PeerGatedHandOver(rec, Script([NO_PEER, OSError(), NO_PEER]))
    assert passes(gate, 3) == [pc.DEFERRED_LEFT, 1, pc.DEFERRED_LEFT]
    assert rec.calls == [False]
    assert [e["event"] for e in events(caplog)] == [
        "stop_handover_deferred", "peer_check_unavailable", "stop_handover_deferred"]


def test_no_log_line_carries_an_address(caplog: pytest.LogCaptureFixture) -> None:
    client, stub = stubbed_elbv2()
    stub.add_response("describe_target_health",
                      {"TargetHealthDescriptions": [target(OWN, "healthy"), target(PEER, "unhealthy")]},
                      {"TargetGroupArn": ARN})

    async def go() -> int:
        async with metadata() as http:
            gate = PeerGatedHandOver(HandOverRecorder(), TargetGroupPeerCheck(ARN, META, elbv2=client, http=http))
            return await gate(repeat=False)

    with stub:
        assert asyncio.run(go()) == pc.DEFERRED_LEFT
    text = text_of(caplog.records)
    assert OWN not in text and PEER not in text and ARN not in text
    assert [e["event"] for e in events(caplog)] == ["stop_handover_deferred"]


# --------------------------------------------------------------------------- wiring


def test_with_no_session_left_the_pass_neither_checks_nor_defers(caplog: pytest.LogCaptureFixture) -> None:
    rec = HandOverRecorder()
    left = [0]
    gate = PeerGatedHandOver(rec, Script([NO_PEER]), pending=lambda: left[0])
    assert passes(gate, 1) == [0]
    assert rec.calls == [] and events(caplog) == []
    left[0] = 1
    assert passes(gate, 1) == [pc.DEFERRED_LEFT]  # the check runs once a session is open


def test_the_target_group_variable_matches_the_stack() -> None:
    stack = (Path(__file__).resolve().parents[2] / "infra" / "owlbank_infra" / "bridge_stack.py").read_text()
    found = re.search(r'^TARGET_GROUP_ENV = "([A-Z_]+)"$', stack, re.MULTILINE)
    assert found is not None and found.group(1) == pc.TARGET_GROUP_ENV


def test_the_gate_from_env_reads_the_target_group_variable() -> None:
    async def hand_over(*, repeat: bool) -> int:
        return 0

    gate = pc.peer_gate_from_env({pc.TARGET_GROUP_ENV: ARN}, META, hand_over)
    check: Any = gate._check
    assert isinstance(check, TargetGroupPeerCheck) and check._arn == ARN and check._metadata_url == META
    unset: Any = pc.peer_gate_from_env({}, META, hand_over)._check
    assert unset._arn is None


def test_the_stop_watchs_hand_over_is_gated(caplog: pytest.LogCaptureFixture) -> None:
    pytest.importorskip("tac")
    from types import SimpleNamespace

    from tac_bridge.app import stop_watch_from_env

    relocations: list[tuple[str, bool]] = []
    paused: list[int] = []

    class FakeBridge:
        async def relocate_all(self, deadline: float, *, trigger: str = "stop_signal",
                               repeat: bool = False) -> Any:
            relocations.append((trigger, repeat))
            return SimpleNamespace(remaining=0)

        def relocate_remaining(self) -> int:
            return 1

        def mark_stopping(self, drain_end: float | None = None) -> None:
            pass

        def pause_handover(self) -> None:
            paused.append(len(relocations))

        def handover_open(self) -> bool:
            return True

        def stop_signal_running(self) -> bool:
            return False

        def stop_pass_deadline(self, budget: float) -> float:
            return budget

    bridge: Any = FakeBridge()
    watch = stop_watch_from_env({"ECS_CONTAINER_METADATA_URI_V4": META, pc.TARGET_GROUP_ENV: ARN,
                                 "OWLBANK_TABLE_BRIDGESTOPS": "owlbank-bridgestops"}, "fargate", bridge)
    assert watch is not None
    gate = watch._on_stop
    assert isinstance(gate, PeerGatedHandOver)
    gate._check = Script([NO_PEER, PEER_UP])
    run: Callable[..., Any] = asyncio.run
    assert run(gate(repeat=False)) == pc.DEFERRED_LEFT and relocations == []
    assert paused == [0]  # the deferred pass paused the bridge's at-once hand-over
    assert run(gate(repeat=True)) == 0 and relocations == [("stop_record", False)]
    assert paused == [0]


@pytest.mark.parametrize("loop", ["asyncio", "uvloop"])
def test_the_watch_repeats_deferred_passes_until_a_peer_is_healthy(
        loop: str, caplog: pytest.LogCaptureFixture) -> None:
    from tac_bridge.stop_watch import StopRecord, TaskStopWatch

    factory: Callable[[], asyncio.AbstractEventLoop] = (
        pytest.importorskip("uvloop").new_event_loop if loop == "uvloop" else asyncio.new_event_loop)
    rec = HandOverRecorder()
    left = [1]

    async def hand_over(*, repeat: bool) -> int:
        rec.calls.append(repeat)
        left[0] = 0  # handed over: the later passes find nothing to do
        return 0

    gate = PeerGatedHandOver(hand_over, Script([NO_PEER, NO_PEER, NO_PEER, PEER_UP]), pending=lambda: left[0])
    async def stopping() -> StopRecord:
        return StopRecord(time.time())

    async def go() -> None:
        watch = TaskStopWatch(gate, read_stop=stopping, poll_s=0.005, settle_s=0.0, retry_s=0.01)
        await watch.start()
        for _ in range(500):
            if rec.calls:
                break
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.05)  # room for a pass too many to show
        await watch.stop()

    with asyncio.Runner(loop_factory=factory) as runner:
        runner.run(go())
    assert rec.calls == [False]  # three deferred passes, then one hand-over; later passes are no-ops
    assert [e["event"] for e in events(caplog)] == ["stop_handover_deferred", "stop_handover_resumed"]


# --------------------------------------------------------------------------- the first pass's start

OWN_HEALTHY = PeerState(True, 2, 2, "healthy")
OWN_DRAINING = PeerState(True, 2, 1, "draining")
OWN_GONE = PeerState(True, 1, 1, pc.OWN_ABSENT)
POLL_S = 0.01


class TimedScript(Script):
    """A :class:`Script` that records when each check ran; past its items it repeats the last."""

    def __init__(self, items: list[PeerState | Exception]) -> None:
        super().__init__(items)
        self.times: list[float] = []

    async def __call__(self) -> PeerState:
        self.times.append(time.monotonic())
        if len(self.items) > 1:
            return await super().__call__()
        item = self.items[0]
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture(params=["asyncio", "uvloop"])
def loop_factory(request: pytest.FixtureRequest) -> Callable[[], asyncio.AbstractEventLoop]:
    if request.param == "uvloop":
        factory: Callable[[], asyncio.AbstractEventLoop] = pytest.importorskip("uvloop").new_event_loop
        return factory
    return asyncio.new_event_loop


def wait_start(loop_factory: Callable[[], asyncio.AbstractEventLoop], gate: PeerGatedHandOver,
               seen_ago_s: float = 0.0) -> tuple[float, float]:
    """Run ``wait_to_start`` with the ``STOPPED`` read ``seen_ago_s`` ago: (seen_at, returned)."""
    async def go() -> tuple[float, float]:
        seen_at = time.monotonic() - seen_ago_s
        await gate.wait_to_start(seen_at)
        return seen_at, time.monotonic()

    with asyncio.Runner(loop_factory=loop_factory) as runner:
        return runner.run(go())


def gate_for(check: Any, *, own_wait_s: float = 1.0, fallback_s: float = 0.05,
             pending: Callable[[], int] | None = None) -> PeerGatedHandOver:
    return PeerGatedHandOver(HandOverRecorder(), check, pending=pending, poll_s=POLL_S,
                             own_wait_s=own_wait_s, fallback_s=fallback_s)


@pytest.mark.parametrize("ready", [OWN_DRAINING, OWN_GONE])
def test_the_first_pass_waits_until_this_tasks_target_is_draining_or_gone(
        loop_factory: Any, caplog: pytest.LogCaptureFixture, ready: PeerState) -> None:
    check = TimedScript([OWN_HEALTHY, OWN_HEALTHY, PeerState(False, 2, 1, "healthy"), ready])
    seen_at, returned = wait_start(loop_factory, gate_for(check))
    assert len(check.times) == 4 and returned >= check.times[-1]
    assert check.times[0] - seen_at < 0.5  # the first check comes at once
    # Polls are timed from each check's start; the fake records its time a moment into the call.
    assert all(b - a >= POLL_S - 0.001 for a, b in zip(check.times, check.times[1:], strict=False))
    deferred = [e for e in events(caplog) if e["event"] == "stop_handover_deferred"]
    assert [(e["reason"], e["targets"], e["healthy"]) for e in deferred] == [("not_draining", 2, 2)]
    assert caplog.records[0].levelno == logging.INFO


def test_the_first_pass_starts_at_the_longest_wait_if_the_target_never_drains(
        loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    check = TimedScript([OWN_HEALTHY])
    seen_at, returned = wait_start(loop_factory, gate_for(check, own_wait_s=0.1))
    assert 0.1 <= returned - seen_at < 0.1 + 0.15
    assert len(check.times) >= 3 and all(t - seen_at < 0.1 for t in check.times)
    assert [e["event"] for e in events(caplog)] == ["stop_handover_deferred"]


def test_a_failed_check_starts_the_first_pass_at_the_settle_time(
        loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    check = TimedScript([OWN_HEALTHY, RuntimeError("AccessDenied for " + ARN)])
    seen_at, returned = wait_start(loop_factory, gate_for(check, fallback_s=0.08))
    assert len(check.times) == 2
    assert 0.08 <= returned - seen_at < 0.08 + 0.15
    assert [(e["event"], e.get("reason"), e.get("error_class")) for e in events(caplog)] == [
        ("stop_handover_deferred", "not_draining", None), ("peer_check_unavailable", None, "RuntimeError")]
    assert ARN not in text_of(caplog.records)


def test_a_check_failing_after_the_settle_time_starts_the_first_pass_at_once(loop_factory: Any) -> None:
    check = TimedScript([PeerCheckNotConfigured()])
    seen_at, returned = wait_start(loop_factory, gate_for(check, fallback_s=0.05), seen_ago_s=0.2)
    assert returned - check.times[0] < 0.05


def test_a_check_that_hangs_ends_the_wait_at_its_bound_without_an_unavailable_line(
        loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    async def hangs() -> PeerState:
        await asyncio.sleep(60)
        raise AssertionError

    seen_at, returned = wait_start(loop_factory, gate_for(hangs, own_wait_s=0.1))
    assert 0.1 <= returned - seen_at < 0.1 + 0.15
    assert events(caplog) == []


def test_with_no_session_left_the_wait_neither_checks_nor_waits(
        loop_factory: Any, caplog: pytest.LogCaptureFixture) -> None:
    check = TimedScript([OWN_HEALTHY])
    seen_at, returned = wait_start(loop_factory, gate_for(check, pending=lambda: 0))
    assert check.times == [] and returned - seen_at < 0.05
    assert events(caplog) == []


def test_a_peer_after_the_not_draining_wait_logs_the_resumption(caplog: pytest.LogCaptureFixture) -> None:
    rec = HandOverRecorder()
    gate = PeerGatedHandOver(rec, Script([OWN_HEALTHY, OWN_DRAINING, OWN_DRAINING]), poll_s=POLL_S)

    async def go() -> int:
        await gate.wait_to_start(time.monotonic())
        return await gate(repeat=False)

    assert asyncio.run(go()) == 0 and rec.calls == [False]
    assert [(e["event"], e["reason"]) for e in events(caplog)] == [
        ("stop_handover_deferred", "not_draining"), ("stop_handover_resumed", "peer_healthy")]


def test_the_start_wait_timings_match_the_stop_decision_rules() -> None:
    assert (pc.OWN_POLL_S, pc.OWN_WAIT_S, pc.FALLBACK_S) == (2.0, 60.0, 10.0)
    assert {"draining", pc.OWN_ABSENT} == pc.OWN_READY


# --------------------------------------------------------------------------- passes after the first


def test_each_deferred_pass_calls_on_defer_and_a_pass_that_hands_over_does_not() -> None:
    rec = HandOverRecorder()
    deferred: list[int] = []
    left = [1]
    script = Script([NO_PEER, PEER_UP, OSError(), NO_PEER, PeerState(True, 2, 2, "healthy")])
    gate = PeerGatedHandOver(rec, script, pending=lambda: left[0],
                             on_defer=lambda: deferred.append(len(rec.calls)))
    assert passes(gate, 4) == [pc.DEFERRED_LEFT, 0, 0, pc.DEFERRED_LEFT]
    assert deferred == [0, 2]  # at each deferral, the hand-overs so far
    left[0] = 0
    asyncio.run(gate.wait_to_start(time.monotonic()))  # nothing pending: it only keeps the time
    left[0] = 1
    assert passes(gate, 1) == [pc.DEFERRED_LEFT] and deferred == [0, 2, 2]  # not draining defers too


def test_without_is_open_a_pass_with_nothing_pending_calls_on_defer_without_a_check_or_a_log_line(
        caplog: pytest.LogCaptureFixture) -> None:
    """Not knowing whether new sessions go at once, it closes that: its last check may be old."""
    caplog.set_level(logging.DEBUG, logger="tac_bridge.peer_check")
    rec = HandOverRecorder()
    deferred: list[int] = []
    left = [1]
    script = Script([PEER_UP])
    gate = PeerGatedHandOver(rec, script, pending=lambda: left[0], on_defer=lambda: deferred.append(1))
    assert passes(gate, 1) == [0] and deferred == [] and len(rec.calls) == 1
    caplog.clear()
    left[0] = 0
    assert passes(gate, 2) == [0, 0]
    assert deferred == [1, 1] and len(rec.calls) == 1 and script.items == []
    assert caplog.records == []


def empty_pass(state: PeerState | Exception, *, open_: bool, seen_ago_s: float | None = None,
               last: PeerState | None = None) -> tuple[int, HandOverRecorder, list[int], Script]:
    """One pass with nothing pending, the hand-over ``open_`` or not, the check giving ``state``
    (after a pass with ``last`` if given, a session then pending); ``seen_ago_s``: a start wait's
    ``STOPPED`` read that long ago (own wait 1 s)."""
    rec = HandOverRecorder()
    left = [0]
    deferred: list[int] = []
    script = Script(([last] if last is not None else []) + [state])
    gate = PeerGatedHandOver(rec, script, pending=lambda: left[0], own_wait_s=1.0,
                             on_defer=lambda: deferred.append(1), is_open=lambda: open_)

    async def go() -> int:
        if seen_ago_s is not None:
            await gate.wait_to_start(time.monotonic() - seen_ago_s)
        if last is not None:
            left[0] = 1
            await gate(repeat=False)
            left[0] = 0
        return await gate(repeat=True)

    return asyncio.run(go()), rec, deferred, script


def test_an_open_hand_over_with_nothing_pending_is_checked_and_stays_open_on_a_healthy_peer(
        caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="tac_bridge.peer_check")
    left, rec, deferred, script = empty_pass(PEER_UP, open_=True)
    assert (left, rec.calls, deferred, script.items) == (0, [], [], [])  # checked, nothing handed over
    assert caplog.records == []


@pytest.mark.parametrize("state", [NO_PEER, PeerState(True, 2, 2, "healthy")],
                         ids=["no_peer", "not_draining"])
def test_an_open_hand_over_with_nothing_pending_closes_when_the_check_fails_the_gates(
        caplog: pytest.LogCaptureFixture, state: PeerState) -> None:
    caplog.set_level(logging.DEBUG, logger="tac_bridge.peer_check")
    left, rec, deferred, script = empty_pass(state, open_=True, seen_ago_s=0.0)
    assert (left, rec.calls, deferred, script.items) == (0, [], [1], [])
    (ln,) = lines(caplog.records, "tac_bridge.peer_check")
    assert ln["event"] == "stop_handover_deferred"
    assert ln["reason"] == ("no_peer" if state is NO_PEER else "not_draining")


def test_an_open_hand_over_with_nothing_pending_stays_open_when_the_check_fails(
        caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="tac_bridge.peer_check")
    left, rec, deferred, script = empty_pass(OSError("down"), open_=True)
    assert (left, rec.calls, deferred, script.items) == (0, [], [], [])
    events = [ln["event"] for ln in lines(caplog.records, "tac_bridge.peer_check")]
    assert events == ["peer_check_unavailable"]


def test_after_a_deferral_a_checked_pass_with_nothing_pending_that_finds_a_peer_logs_the_resume(
        caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="tac_bridge.peer_check")
    left, rec, deferred, _ = empty_pass(PEER_UP, open_=True, last=NO_PEER)
    assert (left, rec.calls, deferred) == (0, [], [1])  # only the deferring pass closed it
    assert [ln["event"] for ln in lines(caplog.records, "tac_bridge.peer_check")] == [
        "stop_handover_deferred", "stop_handover_resumed"]


@pytest.mark.parametrize("state", [PEER_UP, NO_PEER, OSError("down")], ids=["peer", "no_peer", "failed"])
def test_a_session_opening_during_the_check_of_a_pass_with_nothing_pending_is_handed_over_iff_it_passed(
        state: PeerState | Exception) -> None:
    rec = HandOverRecorder()
    left = [0]
    deferred: list[int] = []
    opened: list[int] = []

    async def check() -> PeerState:
        left[0] = int(not opened)  # a session opens while the first check is in flight
        opened.append(1)
        if isinstance(state, Exception):
            raise state
        return state

    gate = PeerGatedHandOver(rec, check, pending=lambda: left[0], on_defer=lambda: deferred.append(1),
                             is_open=lambda: True)
    result = asyncio.run(gate(repeat=True))
    if state is PEER_UP:
        assert (result, rec.calls, deferred) == (0, [False], [])  # the first hand-over: repeat=False
        left[0] = 0
        assert asyncio.run(gate(repeat=True)) == 0 and rec.calls == [False]  # nothing opened: no hand-over
    else:
        assert (result, rec.calls) == (0, [])
        assert deferred == ([1] if state is NO_PEER else [])


def test_a_closed_hand_over_with_nothing_pending_makes_no_check_and_logs_nothing(
        caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="tac_bridge.peer_check")
    left, rec, deferred, script = empty_pass(NO_PEER, open_=False)
    assert (left, rec.calls, deferred, script.items) == (0, [], [], [NO_PEER])
    assert caplog.records == []


def own_pass(own: str, *, seen_ago_s: float, own_wait_s: float = 1.0,
             caplog: pytest.LogCaptureFixture | None = None) -> tuple[int, HandOverRecorder, list[int]]:
    """``wait_to_start`` with no session pending (it returns at once, keeping ``seen_at``), then a
    session opens and one pass runs with a healthy peer and this task's target in state ``own``."""
    rec = HandOverRecorder()
    left = [0]
    deferred: list[int] = []
    check = TimedScript([PeerState(True, 2, 2, own)])
    gate = PeerGatedHandOver(rec, check, pending=lambda: left[0], poll_s=POLL_S, own_wait_s=own_wait_s,
                             on_defer=lambda: deferred.append(1))

    async def go() -> int:
        await gate.wait_to_start(time.monotonic() - seen_ago_s)
        assert check.times == []  # nothing pending: the wait read nothing
        left[0] = 1  # a session opens after the first pass's wait
        return await gate(repeat=False)

    return asyncio.run(go()), rec, deferred


def test_a_pass_within_the_own_wait_defers_while_this_tasks_target_is_still_healthy(
        caplog: pytest.LogCaptureFixture) -> None:
    result, rec, deferred = own_pass("healthy", seen_ago_s=0.0)
    assert result == pc.DEFERRED_LEFT and rec.calls == [] and deferred == [1]
    assert [(e["event"], e["reason"], e["targets"], e["healthy"]) for e in events(caplog)] == [
        ("stop_handover_deferred", "not_draining", 2, 2)]


def test_a_pass_after_the_own_wait_hands_over_whatever_this_tasks_target_shows(
        caplog: pytest.LogCaptureFixture) -> None:
    result, rec, deferred = own_pass("healthy", seen_ago_s=1.5)
    assert result == 0 and rec.calls == [False] and deferred == []
    assert events(caplog) == []


@pytest.mark.parametrize("own", ["draining", pc.OWN_ABSENT])
def test_a_pass_within_the_own_wait_hands_over_once_this_tasks_target_is_draining_or_gone(
        own: str, caplog: pytest.LogCaptureFixture) -> None:
    result, rec, deferred = own_pass(own, seen_ago_s=0.0)
    assert result == 0 and rec.calls == [False] and deferred == []


def test_without_a_start_wait_a_pass_does_not_look_at_this_tasks_target() -> None:
    rec = HandOverRecorder()
    gate = PeerGatedHandOver(rec, Script([PeerState(True, 2, 2, "healthy")]))
    assert passes(gate, 1) == [0] and rec.calls == [False]


def test_a_pass_with_this_tasks_target_still_healthy_and_no_peer_defers_as_not_draining(
        caplog: pytest.LogCaptureFixture) -> None:
    rec = HandOverRecorder()
    left = [0]
    gate = PeerGatedHandOver(rec, Script([PeerState(False, 1, 1, "healthy"), PeerState(False, 1, 0, "draining")]),
                             pending=lambda: left[0])

    async def go() -> list[int]:
        await gate.wait_to_start(time.monotonic())
        left[0] = 1
        return [await gate(repeat=False), await gate(repeat=True)]

    assert asyncio.run(go()) == [pc.DEFERRED_LEFT, pc.DEFERRED_LEFT] and rec.calls == []
    assert [e["reason"] for e in events(caplog)] == ["not_draining", "no_peer"]
