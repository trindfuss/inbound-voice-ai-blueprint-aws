"""A planned stop runs the before-close hooks while the relay sockets are still open.

uvicorn's ``Server.shutdown`` closes every WebSocket with 1012 before the app's lifespan shutdown,
so the bridge's hand-over runs in :class:`tac_bridge.serve.DrainingServer`'s override, ahead of it.
Checked here: the order (hooks first, then uvicorn's shutdown), that a raising or overrunning hook
still lets the shutdown run, that only Fargate registers the hand-over, and, with a real uvicorn on
an ephemeral port and a real WebSocket client, that the client gets the hook's frame before the
1012 close. Loop tests run on asyncio and on uvloop (the production loop).
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastapi import FastAPI, WebSocket
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from tac_bridge import app as app_module
from tac_bridge import serve
from tac_bridge.app import (
    BEFORE_CLOSE_EVENT,
    before_close_hooks,
    register_before_close,
    register_stop_handover,
    run_before_close,
)
from tests.logutil import lines
from tests.unit.test_agent_wiring import _BRIDGE_ENV, STRANDS_ENV, offline_start  # noqa: F401 (fixture)

APP = "tests.unit.test_serve_draining:build_test_app"
#: The plain-HTTP hosting, so the real-server test needs no TLS client.
PLAIN_ENV = {"OWLBANK_HOSTING": "agentcore"}


@pytest.fixture(autouse=True)
def clean_registry() -> Iterator[None]:
    app_module.reset_before_close()
    yield
    app_module.reset_before_close()


@pytest.fixture(params=["asyncio", "uvloop"])
def loop_name(request: pytest.FixtureRequest) -> str:
    if request.param == "uvloop":
        pytest.importorskip("uvloop")
    return str(request.param)


def run_on(loop_name: str, coro: Any) -> Any:
    if loop_name == "uvloop":
        import uvloop

        return asyncio.run(coro, loop_factory=uvloop.new_event_loop)
    return asyncio.run(coro)


def events(caplog: pytest.LogCaptureFixture, name: str) -> list[dict[str, Any]]:
    return [f for f in lines(caplog.records, "tac_bridge.app") if f.get("event") == name]


class RecordingServer(serve.DrainingServer):
    """``DrainingServer`` whose parent shutdown only records that it ran (and what the hook saw)."""

    def __init__(self, order: list[str]) -> None:
        super().__init__(uvicorn.Config(FastAPI()))
        self.order = order


@pytest.fixture
def parent_shutdown(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    order: list[str] = []

    async def shutdown(self: uvicorn.Server, sockets: Any = None) -> None:
        order.append("uvicorn_shutdown")

    monkeypatch.setattr(uvicorn.Server, "shutdown", shutdown)
    return order


# --------------------------------------------------------------------------- order and failures


def test_the_hook_runs_before_uvicorns_shutdown(parent_shutdown: list[str], loop_name: str) -> None:
    seen: list[float] = []

    async def hook(deadline: float) -> None:
        seen.append(deadline - time.monotonic())
        parent_shutdown.append("hook")

    register_before_close(hook)
    run_on(loop_name, RecordingServer(parent_shutdown).shutdown())
    assert parent_shutdown == ["hook", "uvicorn_shutdown"]
    (left,) = seen
    assert serve.RELOCATE_BUDGET_S - 1 < left <= serve.RELOCATE_BUDGET_S


def test_a_raising_hook_still_lets_shutdown_run(parent_shutdown: list[str], loop_name: str,
                                                caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tac_bridge.app")
    ran: list[str] = []

    async def bad(_deadline: float) -> None:
        raise RuntimeError("caller said 4111 1111 1111 1111")

    async def good(_deadline: float) -> None:
        ran.append("good")

    register_before_close(bad)
    register_before_close(good)
    run_on(loop_name, RecordingServer(parent_shutdown).shutdown())
    assert parent_shutdown == ["uvicorn_shutdown"] and ran == ["good"]
    (line,) = events(caplog, BEFORE_CLOSE_EVENT)
    assert (line["hooks"], line["failed"], line["outcome"]) == (2, 1, "error")
    assert "4111" not in caplog.text  # the error's message is never logged


def test_an_overrunning_hook_is_cut_at_the_budget(monkeypatch: pytest.MonkeyPatch, parent_shutdown: list[str],
                                                  loop_name: str, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tac_bridge.app")
    monkeypatch.setattr(serve, "RELOCATE_BUDGET_S", 0.2)
    cancelled: list[bool] = []

    async def slow(_deadline: float) -> None:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    register_before_close(slow)
    started = time.monotonic()
    run_on(loop_name, RecordingServer(parent_shutdown).shutdown())
    assert time.monotonic() - started < 5
    assert parent_shutdown == ["uvicorn_shutdown"] and cancelled == [True]
    (line,) = events(caplog, BEFORE_CLOSE_EVENT)
    assert line["outcome"] == "timeout"


def test_a_failing_registry_still_lets_shutdown_run(monkeypatch: pytest.MonkeyPatch,
                                                    parent_shutdown: list[str]) -> None:
    async def broken(budget_s: float) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(app_module, "run_before_close", broken)
    run_on("asyncio", RecordingServer(parent_shutdown).shutdown())
    assert parent_shutdown == ["uvicorn_shutdown"]


def test_no_hooks_logs_none_and_returns(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tac_bridge.app")
    run_on("asyncio", run_before_close(5.0))
    (line,) = events(caplog, BEFORE_CLOSE_EVENT)
    assert (line["hooks"], line["outcome"]) == (0, "none")


def test_make_server_returns_a_draining_server() -> None:
    server = serve.make_server(PLAIN_ENV, app=APP, host="127.0.0.1", port=0)
    assert isinstance(server, serve.DrainingServer)


def test_the_budget_leaves_room_in_the_stop_timeout() -> None:
    # The CDK app is its own uv project, so its constant is read from the source.
    stack = Path(__file__).resolve().parents[2] / "infra" / "owlbank_infra" / "bridge_stack.py"
    (value,) = re.findall(r"^STOP_TIMEOUT_S = (\d+)$", stack.read_text(), flags=re.MULTILINE)
    assert int(value) - serve.RELOCATE_BUDGET_S >= 20  # uvicorn's close and the lifespan's


# --------------------------------------------------------------------------- registration by hosting


class FakeBridge:
    async def relocate_all(self, deadline: float) -> None:
        return None


def test_fargate_registers_the_hand_over_and_agentcore_nothing() -> None:
    bridge: Any = FakeBridge()
    assert register_stop_handover(bridge, "agentcore") is False
    assert before_close_hooks() == ()
    assert register_stop_handover(bridge, "fargate") is True
    assert before_close_hooks() == (bridge.relocate_all,)


def test_the_fargate_app_registers_its_bridges_relocate_all(offline_start: dict[str, Any]) -> None:  # noqa: F811
    built = app_module.build_app_from_env({**_BRIDGE_ENV, **STRANDS_ENV})
    assert before_close_hooks() == (built.state.bridge.relocate_all,)


def test_the_agentcore_app_registers_nothing(offline_start: dict[str, Any],  # noqa: F811
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "load_twilio_secrets", lambda *_a, **_k: {})
    built = app_module.build_app_from_env({**_BRIDGE_ENV, **STRANDS_ENV, "OWLBANK_HOSTING": "agentcore"})
    assert built.state.hosting == "agentcore"
    assert before_close_hooks() == ()


# --------------------------------------------------------------------------- a real server and client


_open_sockets: list[WebSocket] = []


def build_test_app() -> FastAPI:
    test_app = FastAPI()

    @test_app.websocket("/ws")
    async def ws(sock: WebSocket) -> None:
        await sock.accept()
        _open_sockets.append(sock)
        await sock.send_text("ready")
        while True:
            await sock.receive_text()

    return test_app


def start(loop_name: str) -> tuple[serve.DrainingServer, threading.Thread, int]:
    server = serve.make_server(PLAIN_ENV, app=APP, host="127.0.0.1", port=0)
    server.config.loop = loop_name
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not (server.started and server.servers):
        assert time.monotonic() < deadline, "server didn't start"
        time.sleep(0.02)
    return server, thread, server.servers[0].sockets[0].getsockname()[1]


def test_a_real_client_gets_the_hooks_frame_before_the_1012_close(loop_name: str) -> None:
    _open_sockets.clear()
    loops: list[str] = []

    async def hand_over(_deadline: float) -> None:
        loops.append(type(asyncio.get_running_loop()).__module__)
        for sock in _open_sockets:
            await sock.send_text("relocate")

    register_before_close(hand_over)
    server, thread, port = start(loop_name)
    received: list[str] = []

    def stop() -> None:
        server.should_exit = True  # what uvicorn's SIGTERM handler sets

    try:
        with connect(f"ws://127.0.0.1:{port}/ws", open_timeout=5) as client:
            assert client.recv(timeout=5) == "ready"
            stop()
            with pytest.raises(ConnectionClosed) as closed:
                while True:
                    received.append(str(client.recv(timeout=10)))
    finally:
        stop()
        thread.join(timeout=10)
    assert received == ["relocate"]
    assert closed.value.rcvd is not None and closed.value.rcvd.code == 1012
    assert not thread.is_alive()
    assert loops and loops[0].startswith("uvloop" if loop_name == "uvloop" else "asyncio")


def test_uvicorn_waits_a_bounded_time_after_the_hand_over() -> None:
    import tac_bridge.serve as serve

    assert serve.RELOCATE_BUDGET_S + serve.GRACEFUL_SHUTDOWN_S < 120  # the container's stop timeout
