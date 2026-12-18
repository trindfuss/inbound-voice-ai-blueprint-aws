"""Bridge autoscaling context keys: ``bridgeMaxTasks``, ``bridgeScaleCpuTarget``, the task size
(``bridgeCpu``) and the connection-drain default (``deregistrationDelaySeconds``)."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from owlbank_infra.config import (
    BRIDGE_MAX_TASKS_CEILING,
    DEREGISTRATION_DELAY_HANDOVER_FLOOR_S,
    ConfigError,
    InfraConfig,
    from_context,
)

BASE = Path(__file__).resolve().parent.parent


def _cfg(**ctx: object) -> InfraConfig:
    return from_context(dict(ctx), base_dir=BASE)


def test_autoscaling_is_off_by_default() -> None:
    cfg = _cfg()
    assert cfg.bridge_max_tasks is None
    assert cfg.autoscaling_on is False
    assert cfg.bridge_scale_cpu_target == 30
    assert cfg.deregistration_delay_s == 300


def test_max_tasks_turns_autoscaling_on_with_the_same_drain() -> None:
    cfg = _cfg(bridgeMaxTasks="6")
    assert cfg.bridge_max_tasks == 6
    assert cfg.autoscaling_on is True
    assert cfg.deregistration_delay_s == 300


def test_a_blank_max_tasks_is_absent() -> None:
    assert _cfg(bridgeMaxTasks="").autoscaling_on is False


@pytest.mark.parametrize("explicit, expected", [(0, 0), (60, 60), (3600, 3600)])
@pytest.mark.filterwarnings("ignore:deregistrationDelaySeconds")
def test_explicit_drain_wins_in_both_modes(explicit: int, expected: int) -> None:
    assert _cfg(deregistrationDelaySeconds=explicit).deregistration_delay_s == expected
    assert _cfg(bridgeMaxTasks=4, deregistrationDelaySeconds=explicit).deregistration_delay_s == expected


def test_cpu_target_is_read() -> None:
    assert _cfg(bridgeMaxTasks="4", bridgeScaleCpuTarget="65").bridge_scale_cpu_target == 65


@pytest.mark.parametrize("value", [10, "10", 90])
def test_cpu_target_range_ends_are_accepted(value: object) -> None:
    assert _cfg(bridgeMaxTasks="4", bridgeScaleCpuTarget=value).bridge_scale_cpu_target == int(str(value))


def test_cpu_target_without_max_tasks_is_refused() -> None:
    with pytest.raises(ConfigError, match=r"bridgeScaleCpuTarget needs bridgeMaxTasks"):
        _cfg(bridgeScaleCpuTarget="65")


@pytest.mark.parametrize("key, value", [
    ("bridgeMaxTasks", "0"), ("bridgeMaxTasks", "51"), ("bridgeMaxTasks", "many"),
    ("bridgeScaleCpuTarget", "9"), ("bridgeScaleCpuTarget", "91"), ("bridgeScaleCpuTarget", "half"),
    ("deregistrationDelaySeconds", "3601"),
])
def test_out_of_range_values_name_the_key(key: str, value: str) -> None:
    with pytest.raises(ConfigError, match=key):
        _cfg(**{key: value})


def test_max_below_desired_is_refused() -> None:
    with pytest.raises(ConfigError, match=r"bridgeMaxTasks.*bridgeDesiredCount"):
        _cfg(bridgeDesiredCount=5, bridgeMaxTasks=3)


def test_max_equal_to_desired_is_refused() -> None:
    with pytest.raises(ConfigError, match=r"bridgeMaxTasks \(3\) must be more than bridgeDesiredCount \(3\)"):
        _cfg(bridgeDesiredCount=3, bridgeMaxTasks=3)


def test_max_with_zero_desired_is_refused_and_says_what_to_do() -> None:
    with pytest.raises(ConfigError, match=r"bridgeMaxTasks.*bridgeDesiredCount.*without bridgeMaxTasks"):
        _cfg(bridgeDesiredCount=0, bridgeMaxTasks=4)


def test_zero_desired_without_max_is_still_allowed() -> None:
    assert _cfg(bridgeDesiredCount=0).bridge_desired_count == 0


def test_max_with_agentcore_hosting_is_refused() -> None:
    with pytest.raises(ConfigError, match=r"bridgeMaxTasks.*bridgeHosting=fargate.*per\s+session"):
        _cfg(bridgeHosting="agentcore", bridgeMaxTasks=4)


# Task size: ``bridgeCpu``.

def test_task_size_defaults_to_one_vcpu_and_two_gb() -> None:
    cfg = _cfg()
    assert (cfg.bridge_cpu, cfg.bridge_memory_mib) == (1024, 2048)


@pytest.mark.parametrize("value, cpu, memory", [
    (512, 512, 1024), ("512", 512, 1024), (1024, 1024, 2048), ("2048", 2048, 4096), (" 2048 ", 2048, 4096),
])
def test_each_allowed_task_size_has_twice_its_cpu_in_memory(value: object, cpu: int, memory: int) -> None:
    cfg = _cfg(bridgeCpu=value)
    assert (cfg.bridge_cpu, cfg.bridge_memory_mib) == (cpu, memory)


@pytest.mark.parametrize("value", ["", "  "])
def test_a_blank_task_size_is_the_default(value: str) -> None:
    assert (_cfg(bridgeCpu=value).bridge_cpu, _cfg(bridgeCpu=value).bridge_memory_mib) == (1024, 2048)


@pytest.mark.parametrize("value", [256, 4096, "4096", "abc", 1024.5, True, "1 vCPU"])
def test_other_task_sizes_are_refused_with_the_allowed_values(value: object) -> None:
    with pytest.raises(ConfigError, match=r"bridgeCpu must be one of 512, 1024, 2048"):
        _cfg(bridgeCpu=value)


def test_task_size_with_agentcore_hosting_is_refused() -> None:
    with pytest.raises(ConfigError, match=r"bridgeCpu needs bridgeHosting=fargate"):
        _cfg(bridgeHosting="agentcore", bridgeImageDigest="sha256:" + "a" * 64, bridgeCpu=1024)


def test_agentcore_without_task_size_is_allowed() -> None:
    cfg = _cfg(bridgeHosting="agentcore", bridgeImageDigest="sha256:" + "a" * 64)
    assert cfg.bridge_cpu == 1024  # unused: the Runtime sizes itself


@given(raw=st.one_of(st.integers(-10_000, 10_000), st.text(max_size=6)))
def test_task_size_is_accepted_exactly_for_the_three_sizes(raw: object) -> None:
    try:
        expected: int | None = int(raw.strip() if isinstance(raw, str) else raw)
    except ValueError:
        expected = 1024 if isinstance(raw, str) and not raw.strip() else None
    if expected in (512, 1024, 2048):
        cfg = _cfg(bridgeCpu=raw)
        assert cfg.bridge_cpu == expected
        assert cfg.bridge_memory_mib == 2 * expected
    else:
        with pytest.raises(ConfigError, match="bridgeCpu"):
            _cfg(bridgeCpu=raw)


# Property: validity is exactly the rules; every error names the offending key.

_RAW_INT = st.one_of(st.none(), st.integers(-5, 70))


def _failing_keys(desired: int, maximum: int | None, cpu: int | None, drain: int | None,
                  hosting: str) -> set[str]:
    """Every key whose rule is broken; the config must name one of them (it reports the first)."""
    keys: set[str] = set()
    if cpu is not None and not 10 <= cpu <= 90:
        keys.add("bridgeScaleCpuTarget")
    if drain is not None and not 0 <= drain <= 3600:
        keys.add("deregistrationDelaySeconds")
    if maximum is not None and (not 1 <= maximum <= BRIDGE_MAX_TASKS_CEILING or hosting != "fargate"
                                or desired < 1 or maximum <= desired):
        keys.add("bridgeMaxTasks")
    if cpu is not None and maximum is None:
        keys.add("bridgeScaleCpuTarget")
    return keys


@given(desired=st.integers(0, 20), maximum=_RAW_INT, cpu=_RAW_INT,
       drain=st.one_of(st.none(), st.integers(-5, 3700)),
       hosting=st.sampled_from(["fargate", "agentcore"]))
def test_config_is_valid_exactly_when_the_rules_hold(desired: int, maximum: int | None, cpu: int | None,
                                                      drain: int | None, hosting: str) -> None:
    ctx: dict[str, Any] = {"bridgeDesiredCount": desired, "bridgeHosting": hosting}
    for key, value in (("bridgeMaxTasks", maximum), ("bridgeScaleCpuTarget", cpu),
                       ("deregistrationDelaySeconds", drain)):
        if value is not None:
            ctx[key] = value
    if hosting == "agentcore":
        ctx["bridgeImageDigest"] = "sha256:" + "a" * 64
    keys = _failing_keys(desired, maximum, cpu, drain, hosting)
    if not keys:
        cfg = _cfg(**ctx)
        assert cfg.bridge_max_tasks == maximum
        assert cfg.autoscaling_on is (maximum is not None)
        assert cfg.bridge_scale_cpu_target == (30 if cpu is None else cpu)
    else:
        with pytest.raises(ConfigError) as err:
            _cfg(**ctx)
        assert any(key in str(err.value) for key in keys)


@pytest.mark.filterwarnings("ignore:deregistrationDelaySeconds")
@given(maximum=st.one_of(st.none(), st.integers(2, BRIDGE_MAX_TASKS_CEILING)),
       drain=st.one_of(st.none(), st.integers(0, 3600)))
def test_drain_default_is_the_same_in_both_modes_and_an_explicit_value_wins(maximum: int | None,
                                                                            drain: int | None) -> None:
    ctx: dict[str, Any] = {}
    if maximum is not None:
        ctx["bridgeMaxTasks"] = maximum
    if drain is not None:
        ctx["deregistrationDelaySeconds"] = drain
    assert _cfg(**ctx).deregistration_delay_s == (300 if drain is None else drain)


@given(drain=st.integers(0, DEREGISTRATION_DELAY_HANDOVER_FLOOR_S - 1))
def test_a_drain_below_the_handover_time_warns_on_fargate(drain: int) -> None:
    with pytest.warns(UserWarning, match=r"apology path"):
        _cfg(deregistrationDelaySeconds=drain)


@given(drain=st.integers(DEREGISTRATION_DELAY_HANDOVER_FLOOR_S, 3600))
def test_a_drain_of_the_handover_time_or_more_does_not_warn(drain: int) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _cfg(deregistrationDelaySeconds=drain)


def test_the_default_drain_does_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _cfg()
        _cfg(bridgeMaxTasks=4)


def test_a_short_drain_does_not_warn_with_agentcore_hosting() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _cfg(bridgeHosting="agentcore", bridgeImageDigest="sha256:" + "a" * 64,
             deregistrationDelaySeconds=60)
