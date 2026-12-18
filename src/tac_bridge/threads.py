"""Size the event loop's default thread pool for the bridge's blocking I/O.

Strands streams each Bedrock reply from a thread taken from the loop's default executor
(``asyncio.to_thread``), and tool calls and Memory writes use the same pool. A thread is held for
the whole reply, which is mostly waiting on the network. Python's own default size is the host's
CPU count plus four, five or six threads on a small Fargate task, which caps a task at about six
model replies in flight however much CPU is left: further turns queue, the caller waits, and CPU
stays low enough that CPU-based autoscaling never adds a task.

Contract:

* :func:`io_threads_from_env` reads ``OWLBANK_BRIDGE_IO_THREADS``: a whole number from
  :data:`MIN_IO_THREADS` to :data:`MAX_IO_THREADS`. Missing, empty or whitespace only gives
  :data:`DEFAULT_IO_THREADS` silently (a blank value means unset, as for the infra settings);
  anything else gives the default and logs ``io_threads_invalid`` (WARNING) without the value.
* :func:`install_io_executor` sets a pool of that many threads (named ``bridge-io``) as the running
  loop's default executor, returns it and logs ``io_executor_installed`` with ``workers`` and
  ``cpu_count``. The loop shuts its default executor down when it closes.
* :func:`configured_io_threads` is the setting, read once per value (one warning). The lifespan
  sizes its pool from it.
* :func:`io_threads` is the size of the pool installed last, or (before any) the configured size;
  the bridge builds its Bedrock and Memory clients before its lifespan installs the pool.
  The boto3 clients the threads use (Bedrock, the tool Lambda, Memory, KMS, DynamoDB, Comprehend)
  keep that many pooled connections: botocore's default of 10 would make threads past the tenth
  open a connection that is thrown away after the call.
* Threads cost memory, not CPU, while they wait; CPU stays the limit the autoscaling target tracks.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

from owlbank import obs

log = logging.getLogger(__name__)

IO_THREADS_ENV = "OWLBANK_BRIDGE_IO_THREADS"
DEFAULT_IO_THREADS = 64
MIN_IO_THREADS = 8
MAX_IO_THREADS = 512

IO_EXECUTOR_INSTALLED_EVENT = "io_executor_installed"
IO_THREADS_INVALID_EVENT = "io_threads_invalid"

_installed: int | None = None
_configured: tuple[str | None, int] | None = None


def io_threads_from_env(environ: Mapping[str, str] | None = None) -> int:
    """The pool size from ``OWLBANK_BRIDGE_IO_THREADS``, or the default (see the module docs)."""
    env = os.environ if environ is None else environ
    raw = env.get(IO_THREADS_ENV)
    if raw is None:
        return DEFAULT_IO_THREADS
    text = raw.strip()
    if not text:
        return DEFAULT_IO_THREADS
    if text.isascii() and text.isdigit() and MIN_IO_THREADS <= int(text) <= MAX_IO_THREADS:
        return int(text)
    obs.emit(log, logging.WARNING, IO_THREADS_INVALID_EVENT, default=DEFAULT_IO_THREADS,
             minimum=MIN_IO_THREADS, maximum=MAX_IO_THREADS)
    return DEFAULT_IO_THREADS


def install_io_executor(loop: asyncio.AbstractEventLoop, workers: int) -> ThreadPoolExecutor:
    """Make a pool of ``workers`` threads the default executor of ``loop``."""
    global _installed  # one pool size per process, read by the client builders
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="bridge-io")
    loop.set_default_executor(executor)
    _installed = workers
    obs.emit(log, logging.INFO, IO_EXECUTOR_INSTALLED_EVENT, workers=workers, cpu_count=os.cpu_count())
    return executor


def configured_io_threads() -> int:
    """:func:`io_threads_from_env` on the process environment, read once per value, so an invalid
    setting is reported once however many clients and pools ask for it."""
    global _configured  # the setting's last reading
    raw = os.environ.get(IO_THREADS_ENV)
    if _configured is None or _configured[0] != raw:
        _configured = (raw, io_threads_from_env())
    return _configured[1]


def io_threads() -> int:
    """The installed pool's size, or the configured one before any pool is installed."""
    return _installed if _installed is not None else configured_io_threads()
