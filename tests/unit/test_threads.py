"""The bridge's default thread pool: its size from the environment, and that it really lets many
blocking calls run at once, on asyncio and uvloop."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable

import pytest

from tac_bridge import threads
from tac_bridge.threads import (
    DEFAULT_IO_THREADS,
    IO_THREADS_ENV,
    MAX_IO_THREADS,
    MIN_IO_THREADS,
    install_io_executor,
    io_threads_from_env,
)
from tests.logutil import lines

LOGGER = "tac_bridge.threads"


@pytest.fixture(params=["asyncio", "uvloop"])
def loop_factory(request: pytest.FixtureRequest) -> Callable[[], asyncio.AbstractEventLoop]:
    if request.param == "uvloop":
        factory: Callable[[], asyncio.AbstractEventLoop] = pytest.importorskip("uvloop").new_event_loop
        return factory
    return asyncio.new_event_loop


def test_a_missing_setting_gives_the_default_without_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    assert io_threads_from_env({}) == DEFAULT_IO_THREADS
    assert not lines(caplog.records, LOGGER)


@pytest.mark.parametrize("raw", ["", " ", "\t\n"])
def test_a_blank_setting_means_unset_and_gives_the_default_without_a_warning(
        raw: str, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    assert io_threads_from_env({IO_THREADS_ENV: raw}) == DEFAULT_IO_THREADS
    assert not lines(caplog.records, LOGGER)


@pytest.mark.parametrize("raw", [str(MIN_IO_THREADS), "64", f" {MAX_IO_THREADS} "])
def test_a_whole_number_in_range_is_used(raw: str) -> None:
    assert io_threads_from_env({IO_THREADS_ENV: raw}) == int(raw)


@pytest.mark.parametrize("raw", ["abc", "-8", "7", str(MAX_IO_THREADS + 1), "12.5", "1e3", "٣٢"])
def test_anything_else_gives_the_default_and_a_warning_without_the_value(
        raw: str, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    assert io_threads_from_env({IO_THREADS_ENV: raw}) == DEFAULT_IO_THREADS
    [line] = lines(caplog.records, LOGGER)
    assert line["event"] == threads.IO_THREADS_INVALID_EVENT
    assert [r.levelno for r in caplog.records if r.name == LOGGER] == [logging.WARNING]
    assert raw.strip() not in {str(v) for v in line.values()}


def test_the_installed_pool_runs_that_many_blocking_calls_at_once(
        loop_factory: Callable[[], asyncio.AbstractEventLoop], caplog: pytest.LogCaptureFixture) -> None:
    """Each call waits until all have started, as model streams hold their threads: a pool smaller
    than the number of calls never lets them all start and the barrier times out."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    workers = 40
    barrier = threading.Barrier(workers, timeout=5)

    async def main() -> list[int]:
        install_io_executor(asyncio.get_running_loop(), workers)
        return await asyncio.gather(*[asyncio.to_thread(barrier.wait) for _ in range(workers)])

    with asyncio.Runner(loop_factory=loop_factory) as runner:
        assert sorted(runner.run(main())) == list(range(workers))
    [line] = lines(caplog.records, LOGGER)
    assert line["event"] == threads.IO_EXECUTOR_INSTALLED_EVENT and line["workers"] == workers
    assert "cpu_count" in line



def test_io_threads_is_the_installed_pool_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(threads, "_installed", None)
    monkeypatch.setenv(IO_THREADS_ENV, "24")
    assert threads.io_threads() == 24
    with asyncio.Runner() as runner:
        runner.run(_install(16))
    assert threads.io_threads() == 16


async def _install(workers: int) -> None:
    install_io_executor(asyncio.get_running_loop(), workers)


def test_an_invalid_setting_is_reported_once_however_often_it_is_read(
        monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    monkeypatch.setattr(threads, "_configured", None)
    monkeypatch.setenv(IO_THREADS_ENV, "abc")
    assert [threads.configured_io_threads() for _ in range(3)] == [DEFAULT_IO_THREADS] * 3
    assert len(lines(caplog.records, LOGGER)) == 1
    monkeypatch.setenv(IO_THREADS_ENV, "12")
    assert threads.configured_io_threads() == 12
