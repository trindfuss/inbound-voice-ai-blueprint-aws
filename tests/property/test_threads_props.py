"""Property: whatever the environment holds, the bridge's pool size is in range, a valid setting is
used as given, and a blank one is the default without a warning."""

from __future__ import annotations

import logging

from hypothesis import given
from hypothesis import strategies as st

from tac_bridge import threads
from tac_bridge.threads import (
    DEFAULT_IO_THREADS,
    IO_THREADS_ENV,
    MAX_IO_THREADS,
    MIN_IO_THREADS,
    io_threads_from_env,
)


@given(st.text(max_size=12))
def test_any_setting_gives_a_size_in_range(raw: str) -> None:
    assert MIN_IO_THREADS <= io_threads_from_env({IO_THREADS_ENV: raw}) <= MAX_IO_THREADS


@given(st.integers(MIN_IO_THREADS, MAX_IO_THREADS), st.sampled_from(["", " ", "\t"]))
def test_a_valid_setting_is_used_as_given(n: int, pad: str) -> None:
    assert io_threads_from_env({IO_THREADS_ENV: f"{pad}{n}{pad}"}) == n


class _Count(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.n = 0

    def emit(self, record: logging.LogRecord) -> None:
        self.n += 1


@given(st.text(alphabet=st.characters(categories=["Zs", "Cc"]).filter(str.isspace), max_size=8))
def test_a_blank_setting_is_the_default_without_a_warning(raw: str) -> None:
    logger = logging.getLogger(threads.__name__)
    count = _Count()
    logger.addHandler(count)
    try:
        assert io_threads_from_env({IO_THREADS_ENV: raw}) == DEFAULT_IO_THREADS
    finally:
        logger.removeHandler(count)
    assert count.n == 0
