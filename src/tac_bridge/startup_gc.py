"""Freeze the objects that survive start-up, so later full collections skip them.

A full (generation 2) collection stops the whole process while it walks every tracked object.
After start-up the bridge holds about 250,000 long-lived objects (parsed service models, clients,
the agent's modules), which makes each full collection cost tens of milliseconds even when it finds
no garbage; a caller hears that as a pause in the agent's speech. They live as long as the process,
so collecting them again is wasted work.

Contract:

* :func:`freeze_startup_objects` runs one full collection (so start-up's own garbage is freed, not
  frozen), then ``gc.freeze()``, and logs ``gc_frozen`` (INFO) with the frozen object count and the
  time taken. Counts only, no object contents. Returns the frozen count.
* Call it once, when start-up is complete and before the process serves work: the bridge's
  lifespan does, after its start-up hooks, and the agent bench does the same so its stalls match.
"""

from __future__ import annotations

import gc
import logging
import time

from owlbank import obs

log = logging.getLogger(__name__)

GC_FROZEN_EVENT = "gc_frozen"


def freeze_startup_objects() -> int:
    """Collect once, then freeze what survives (see the module docs)."""
    started = time.monotonic()
    gc.collect()
    gc.freeze()
    frozen = gc.get_freeze_count()
    obs.emit(log, logging.INFO, GC_FROZEN_EVENT, frozen=frozen,
             duration_ms=round((time.monotonic() - started) * 1000, 1))
    return frozen
