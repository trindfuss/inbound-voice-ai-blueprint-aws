"""The synth drain warning's floor covers the bridge's worst-case planned-stop hand-over.

The floor lives in the CDK app (``infra/owlbank_infra/config.py``, a separate project), the timings in
the bridge. A first pass can start only after the stop record is read and the own target drains, then
waits for a running turn and ends a margin before the drain ends; a drain at the floor must hold all
of that, so a change to any of these constants that outgrows the floor fails here.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

from tac_bridge.bridge import DRAIN_MARGIN_S, RELOCATE_TURN_WAIT_S
from tac_bridge.peer_check import OWN_WAIT_S
from tac_bridge.stop_watch import TaskStopWatch

CONFIG = Path(__file__).resolve().parents[2] / "infra" / "owlbank_infra" / "config.py"


def handover_floor_s() -> int:
    match = re.search(r"^DEREGISTRATION_DELAY_HANDOVER_FLOOR_S = (\d+)$", CONFIG.read_text(), re.MULTILINE)
    assert match, "the floor constant is missing from the CDK config"
    return int(match.group(1))


def test_the_drain_warning_floor_holds_the_worst_case_first_pass() -> None:
    record_poll_s = inspect.signature(TaskStopWatch).parameters["poll_s"].default
    worst_case_s = record_poll_s + OWN_WAIT_S + RELOCATE_TURN_WAIT_S + DRAIN_MARGIN_S
    assert handover_floor_s() >= worst_case_s
