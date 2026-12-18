"""Hand the calls over at a planned stop only when another bridge task can take them.

The stop watch (:mod:`tac_bridge.stop_watch`) hands every open call back to the front door, which
reconnects it through the load balancer to another task. If no other target in the bridge's target
group is healthy (a one-task service whose task is stopped by a failed health check, ``StopTask``
or task retirement), a handed-over call reaches a load balancer with nothing to route to and the
caller hears the apology, where the call could have finished on this task during the drain.

:class:`PeerGatedHandOver` wraps the watch's hand-over and asks a :class:`PeerCheck` before each
pass; it is also the watch's start gate (:meth:`PeerGatedHandOver.wait_to_start`), so it alone
decides when the first pass starts. Contract:

* The first pass starts once this task's own target is ``draining`` or no longer listed (the load
  balancer then sends it no new connection, so a handed-over call reconnects elsewhere), checked
  every ``poll_s`` (2 s) from the ``STOPPED`` read, and at the latest ``own_wait_s`` (60 s) after
  it. If a check fails meanwhile, it starts ``fallback_s`` (10 s) after the ``STOPPED`` read, the
  watch's settle time. While the own target is neither, ``stop_handover_deferred`` (INFO,
  ``reason="not_draining"``, ``targets``, ``healthy``) is logged once per change.
* A wait before the first pass with no session left to hand over (``pending`` returns 0) returns
  at once: no check, no log line.
* A pass with no session left to hand over returns 0 and hands nothing over. While the bridge's
  at-once hand-over of new sessions is closed (``is_open`` returns False) it makes no check and
  logs nothing, so a task with no calls and the hand-over closed never polls the target group.
  While it is open, the pass still checks, so that the hand-over stays open only on a current
  check: a check finding no peer, or this task's target not yet draining under the own-target rule
  below, defers as a pass would (logged and ``on_defer`` called, closing it); a healthy peer, or a
  failed check, keeps it open. If a session is pending once a check that passed the gates
  returns, the pass hands over as below. Without ``is_open`` such a pass makes no check and calls
  ``on_defer``, so no session goes at once on an older check. A session that opens while a check
  is in flight goes on the previous decision: that window is at most one check
  (:data:`CHECK_TIMEOUT_S`). The bridge's ``is_open`` is False during the stop signal's run, so
  those passes make no check.
* Otherwise a pass is handed over if and only if the check fails (any error: no target group
  configured, this task's own address unknown, the API call failing or slow), or it finds another
  target ``healthy`` and, until ``own_wait_s`` after the ``STOPPED`` read given to
  :meth:`~PeerGatedHandOver.wait_to_start`, this task's own target ``draining`` or not listed: any
  pass within ``own_wait_s`` (the first, or a later one) defers as ``not_draining`` while the own
  target is neither. A session that opens after the first pass's wait is thus not handed back to a
  load balancer that still routes to this task. Without a ``wait_to_start`` call the own target
  is not looked at. A failed check never holds calls back: it hands over as without the check.
* A pass with sessions pending that hands nothing over for either reason returns
  :data:`DEFERRED_LEFT` (above 0), so the watch repeats it ``retry_s`` later, and calls
  ``on_defer`` (the bridge then stops handing new sessions over at once until a run opens it
  again); the first pass that hands over does so with ``repeat=False`` if nothing was handed over
  before.
* ``stop_handover_deferred`` (INFO, ``reason`` ``no_peer`` or ``not_draining``, ``targets``,
  ``healthy``) is logged when the passes turn to deferring for that reason,
  ``stop_handover_resumed`` (INFO, ``reason="peer_healthy"``) when a pass finds a healthy peer
  (and hands over, if anything is pending) after a deferral of either reason, and
  ``peer_check_unavailable`` (WARNING, ``error_class``) when the check turns to failing: each once
  per change, never every pass.
* Log lines carry counts and error classes only: no address, ARN or response content.

:class:`TargetGroupPeerCheck` is the real check: ``elasticloadbalancing:DescribeTargetHealth`` on
the target group (``BRIDGE_TARGET_GROUP_ARN``), run in a thread under a short timeout, against this
task's private IPv4 address, read once from the ECS container metadata endpoint (v4). Fargate
tasks register by IP, so a target whose ``Id`` is that address is this task.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import httpx

from owlbank.obs import emit
from tac_bridge.stop_watch import sleep_until

log = logging.getLogger("tac_bridge.peer_check")

#: The bridge's own target group, set by the Bridge stack on Fargate.
TARGET_GROUP_ENV = "BRIDGE_TARGET_GROUP_ARN"
DEFERRED_EVENT = "stop_handover_deferred"
RESUMED_EVENT = "stop_handover_resumed"
UNAVAILABLE_EVENT = "peer_check_unavailable"
#: What a deferred pass reports as still not handed over: above 0, so the watch repeats the pass.
DEFERRED_LEFT = 1
#: The whole check (address read plus API call) gives up after this; the hand-over then proceeds.
CHECK_TIMEOUT_S = 5.0
#: Per-request timeouts of the API call (connect and read), and its attempts (one retry).
API_TIMEOUT_S = 2.0
API_ATTEMPTS = 2
#: The metadata endpoint is local to the task.
METADATA_TIMEOUT_S = 1.0
#: Before the first pass: how often this task's own target is checked, the longest wait for it to
#: show ``draining``, and the wait after the ``STOPPED`` read when the check fails (the settle time).
OWN_POLL_S = 2.0
OWN_WAIT_S = 60.0
FALLBACK_S = 10.0
#: :attr:`PeerState.own` when the target group no longer lists this task.
OWN_ABSENT = "absent"
#: Own target states from which the load balancer sends this task no new connection.
OWN_READY = frozenset({"draining", OWN_ABSENT})
_HEALTHY = "healthy"
_STATE_WORD = re.compile(r"[a-z_]{1,32}")
_ARN_REGION = re.compile(r"^arn:[a-z-]+:elasticloadbalancing:([a-z0-9-]+):")
_IPV4 = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")


@dataclass(frozen=True, slots=True)
class PeerState:
    """One check: whether another target is healthy, and the counts behind it (this task included);
    ``own``: the health state of this task's own target (``other`` for a malformed one), or
    :data:`OWN_ABSENT` when it is not listed."""

    peer: bool
    targets: int
    healthy: int
    own: str = OWN_ABSENT


class PeerCheck(Protocol):
    """Whether another target in the bridge's target group is healthy; raises when it can't tell."""

    def __call__(self) -> Awaitable[PeerState]: ...


class HandOver(Protocol):
    """The stop watch's hand-over pass (:class:`tac_bridge.stop_watch.HandOver`)."""

    def __call__(self, *, repeat: bool) -> Awaitable[int]: ...


class PeerCheckNotConfigured(Exception):
    """No target group ARN in the environment."""


class OwnAddressUnknown(Exception):
    """The container metadata gave no IPv4 address for this task."""


def own_ipv4(container: object) -> str | None:
    """This task's private IPv4 address from a container metadata (v4) body: the first address of
    ``Networks[].IPv4Addresses`` (one ENI per Fargate task, shared by its containers), or None."""
    if not isinstance(container, dict):
        return None
    networks = container.get("Networks")
    if not isinstance(networks, list):
        return None
    for network in networks:
        addresses = network.get("IPv4Addresses") if isinstance(network, dict) else None
        if isinstance(addresses, list):
            for address in addresses:
                if isinstance(address, str) and _IPV4.fullmatch(address):
                    return address
    return None


def evaluate(descriptions: object, own_ip: str) -> PeerState:
    """A :class:`PeerState` from ``TargetHealthDescriptions``: a peer is a target whose ``Id`` is
    not ``own_ip`` with state ``healthy``; ``own`` is the state of the first target whose ``Id`` is
    ``own_ip``. Malformed entries count as targets that are not healthy."""
    if not isinstance(descriptions, list):
        raise TypeError("TargetHealthDescriptions is not a list")
    targets = healthy = 0
    peer = False
    own: str | None = None
    for entry in descriptions:
        targets += 1
        target = entry.get("Target") if isinstance(entry, dict) else None
        health = entry.get("TargetHealth") if isinstance(entry, dict) else None
        target_id = target.get("Id") if isinstance(target, dict) else None
        state = health.get("State") if isinstance(health, dict) else None
        if target_id == own_ip and own is None:
            own = state if isinstance(state, str) and _STATE_WORD.fullmatch(state) else "other"
        if state == _HEALTHY:
            healthy += 1
            if isinstance(target_id, str) and target_id != own_ip:
                peer = True
    return PeerState(peer=peer, targets=targets, healthy=healthy, own=own if own is not None else OWN_ABSENT)


def region_of(target_group_arn: str) -> str | None:
    """The region named in a target group ARN, or None."""
    match = _ARN_REGION.match(target_group_arn)
    return match.group(1) if match else None


class TargetGroupPeerCheck:
    """:class:`PeerCheck` against the target group ``target_group_arn``. ``metadata_url`` is the
    container metadata endpoint (``ECS_CONTAINER_METADATA_URI_V4``); the address read from it is
    kept after the first success. ``elbv2``: a boto3 ``elbv2`` client to use (tests); without one
    it is made at the first check. ``http``: an ``httpx.AsyncClient`` for the metadata read
    (tests); without one each read makes its own, ignoring proxy settings."""

    def __init__(self, target_group_arn: str | None, metadata_url: str, *, elbv2: Any | None = None,
                 http: httpx.AsyncClient | None = None) -> None:
        self._arn = target_group_arn or None
        self._metadata_url = metadata_url.rstrip("/")
        self._elbv2 = elbv2
        self._http = http
        self._own_ip: str | None = None

    async def __call__(self) -> PeerState:
        if self._arn is None:
            raise PeerCheckNotConfigured
        arn = self._arn
        async with asyncio.timeout(CHECK_TIMEOUT_S):
            own_ip = await self._address()
            descriptions = await asyncio.to_thread(self._describe, arn)
        return evaluate(descriptions, own_ip)

    async def _address(self) -> str:
        if self._own_ip is not None:
            return self._own_ip
        if self._http is not None:
            response = await self._http.get(self._metadata_url, timeout=METADATA_TIMEOUT_S)
        else:
            # A proxy variable must never route the link-local metadata endpoint.
            async with httpx.AsyncClient(timeout=METADATA_TIMEOUT_S, trust_env=False) as client:
                response = await client.get(self._metadata_url)
        response.raise_for_status()
        address = own_ipv4(response.json())
        if address is None:
            raise OwnAddressUnknown
        self._own_ip = address
        return address

    def _describe(self, arn: str) -> object:
        if self._elbv2 is None:
            import boto3  # noqa: PLC0415
            from botocore.config import Config  # noqa: PLC0415

            self._elbv2 = boto3.client(
                "elbv2", region_name=region_of(arn),
                config=Config(connect_timeout=API_TIMEOUT_S, read_timeout=API_TIMEOUT_S,
                              retries={"total_max_attempts": API_ATTEMPTS, "mode": "standard"}))
        response = self._elbv2.describe_target_health(TargetGroupArn=arn)
        return response.get("TargetHealthDescriptions") if isinstance(response, dict) else None


Outcome = Literal["peer", "no_peer", "not_draining", "unavailable"]
_DEFERRALS: frozenset[Outcome] = frozenset({"no_peer", "not_draining"})


class PeerGatedHandOver:
    """A hand-over pass that runs ``hand_over`` only when ``check`` fails, or finds a healthy peer
    and (within ``own_wait_s`` of the ``STOPPED`` read) this task's own target draining or gone;
    otherwise it hands nothing over, calls ``on_defer`` and returns :data:`DEFERRED_LEFT`. With
    nothing pending it is checked while ``is_open()`` (a failing gate calls ``on_defer``; a passing
    one hands over a session that opened meanwhile, else returns 0), unchecked and silent while
    not.
    :meth:`wait_to_start` is the stop watch's start gate (see the module contract)."""

    def __init__(self, hand_over: HandOver, check: PeerCheck, *,
                 pending: Callable[[], int] | None = None, poll_s: float = OWN_POLL_S,
                 own_wait_s: float = OWN_WAIT_S, fallback_s: float = FALLBACK_S,
                 on_defer: Callable[[], None] | None = None,
                 is_open: Callable[[], bool] | None = None) -> None:
        self._hand_over = hand_over
        self._check = check
        self._pending = pending
        self._poll_s = poll_s
        self._own_wait_s = own_wait_s
        self._fallback_s = fallback_s
        self._on_defer = on_defer
        self._is_open = is_open
        self._last: Outcome | None = None
        self._handed_over = False
        self._seen_at: float | None = None

    async def wait_to_start(self, seen_at: float) -> None:
        """Return when the first pass may start (``seen_at``: the ``time.monotonic()`` time of the
        ``STOPPED`` read): this task's own target ``draining`` or not listed, checked every
        ``poll_s``; at the latest ``own_wait_s`` after ``seen_at``; ``fallback_s`` after it once a
        check fails; at once while no session is left to hand over. ``seen_at`` is kept: until
        ``own_wait_s`` after it, every pass also waits for the own target. Never raises for the
        check."""
        self._seen_at = seen_at
        until = seen_at + self._own_wait_s
        while (left := until - time.monotonic()) > 0:
            if self._pending is not None and self._pending() == 0:
                return
            started = time.monotonic()
            try:
                # The wait never outlasts its bound, whatever the check takes.
                async with asyncio.timeout(left) as bound:
                    state = await self._check()
            except Exception as exc:  # noqa: BLE001 - a failed check falls back to the settle time
                if bound.expired():
                    return
                self._note("unavailable", error_class=type(exc).__name__)
                await sleep_until(min(seen_at + self._fallback_s, until))
                return
            if state.own in OWN_READY:
                return
            self._note("not_draining", reason="not_draining", targets=state.targets, healthy=state.healthy)
            await sleep_until(min(started + self._poll_s, until))

    async def __call__(self, *, repeat: bool) -> int:
        if self._pending is not None and self._pending() == 0:
            # A session may open while the check is in flight: with the gates passed, it is
            # handed over now rather than at the next pass.
            if not await self._recheck() or self._pending() == 0:
                return 0
            return await self._go(repeat)
        try:
            state = await self._check()
        except Exception as exc:  # noqa: BLE001 - a failed check hands over as without it
            self._note("unavailable", error_class=type(exc).__name__)
        else:
            if self._own_pending(state):
                return self._defer("not_draining", state)
            if not state.peer:
                return self._defer("no_peer", state)
            self._note("peer", reason="peer_healthy", targets=state.targets, healthy=state.healthy)
        return await self._go(repeat)

    async def _go(self, repeat: bool) -> int:
        # The first pass that hands anything over is the run's first, whatever the watch counts.
        first = not self._handed_over
        self._handed_over = True
        return await self._hand_over(repeat=repeat and not first)

    async def _recheck(self) -> bool:
        """A pass with nothing to hand over: while new sessions go at once, check again so they go
        only on a current check (a late session near the drain's end can't wait for the next
        pass); while they don't, nothing to check. True when a check passed the gates."""
        if self._is_open is None:
            # Without the bridge's state the last check may be stale: close it.
            if self._on_defer is not None:
                self._on_defer()
            return False
        if not self._is_open():
            return False
        try:
            state = await self._check()
        except Exception as exc:  # noqa: BLE001 - a failed check keeps it open, as a pass hands over
            self._note("unavailable", error_class=type(exc).__name__)
            return False
        if self._own_pending(state):
            self._defer("not_draining", state)
            return False
        if not state.peer:
            self._defer("no_peer", state)
            return False
        self._note("peer", reason="peer_healthy", targets=state.targets, healthy=state.healthy)
        return True

    def _own_pending(self, state: PeerState) -> bool:
        """Whether the load balancer may still route to this task: its target neither draining nor
        gone, within ``own_wait_s`` of the ``STOPPED`` read (after that, as the start wait does,
        the own state is ignored)."""
        if self._seen_at is None or state.own in OWN_READY:
            return False
        return time.monotonic() < self._seen_at + self._own_wait_s

    def _defer(self, outcome: Literal["no_peer", "not_draining"], state: PeerState) -> int:
        self._note(outcome, reason=outcome, targets=state.targets, healthy=state.healthy)
        if self._on_defer is not None:
            self._on_defer()
        return DEFERRED_LEFT

    def _note(self, outcome: Outcome, **fields: Any) -> None:
        last, self._last = self._last, outcome
        if outcome == last:
            return
        if outcome in _DEFERRALS:
            emit(log, logging.INFO, DEFERRED_EVENT, **fields)
        elif outcome == "unavailable":
            emit(log, logging.WARNING, UNAVAILABLE_EVENT, **fields)
        elif last in _DEFERRALS:
            emit(log, logging.INFO, RESUMED_EVENT, **fields)


def peer_gate_from_env(env: Mapping[str, str], metadata_url: str, hand_over: HandOver, *,
                       pending: Callable[[], int] | None = None,
                       on_defer: Callable[[], None] | None = None,
                       is_open: Callable[[], bool] | None = None) -> PeerGatedHandOver:
    """``hand_over`` gated by a :class:`TargetGroupPeerCheck` on ``BRIDGE_TARGET_GROUP_ARN`` (absent:
    every check fails, so every pass hands over and ``peer_check_unavailable`` is logged once);
    ``on_defer`` is called at each pass that defers; ``is_open`` tells whether new sessions are
    handed over at once (see the module contract)."""
    check = TargetGroupPeerCheck(env.get(TARGET_GROUP_ENV), metadata_url)
    return PeerGatedHandOver(hand_over, check, pending=pending, on_defer=on_defer, is_open=is_open)
