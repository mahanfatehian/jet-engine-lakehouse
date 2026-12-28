"""Physical sensor bounds contain the simulator's cruise baselines and reject impossible readings."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from sensor_bounds import BOUNDS_BY_CHANNEL, SENSOR_BOUNDS, SUPPORTING_CHANNELS, SensorBound, bound_for

REPO = Path(__file__).resolve().parents[2]
CHANNELS = (
    "rpm",
    "core_temp_c",
    "egt_c",
    "vibration_mm_s",
    "fuel_flow_kg_h",
    "oil_pressure_psi",
)


def _engine_type_nominals() -> list[tuple[float, ...]]:
    """Nominal cruise tuples from simulator/engine_generator.py (no numpy import)."""
    tree = ast.parse((REPO / "simulator" / "engine_generator.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "ENGINE_TYPES"
        ):
            value = ast.literal_eval(node.value)
            return [tuple(nominal) for _model, nominal in value.values()]
    raise AssertionError("ENGINE_TYPES not found")


def test_bounds_follow_the_pulse_channel_order() -> None:
    assert tuple(bound.channel for bound in SENSOR_BOUNDS) == CHANNELS
    assert set(SUPPORTING_CHANNELS) <= set(CHANNELS)


def test_every_bound_is_a_non_empty_interval() -> None:
    for bound in SENSOR_BOUNDS:
        assert bound.low < bound.high
        assert bound.unit
        assert bound.story
        assert bound.contains(bound.low) and bound.contains(bound.high)
        assert not bound.contains(bound.low - 0.01)
        assert not bound.contains(bound.high + 0.01)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_readings_are_outside_every_bound(bad: float) -> None:
    assert not any(bound.contains(bad) for bound in SENSOR_BOUNDS)


def test_simulator_cruise_baselines_sit_inside_the_bounds() -> None:
    nominals = _engine_type_nominals()
    assert len(nominals) == 3
    for nominal in nominals:
        assert len(nominal) == len(CHANNELS)
        for channel, value in zip(CHANNELS, nominal, strict=True):
            assert BOUNDS_BY_CHANNEL[channel].contains(value), (channel, value)


def test_unknown_channel_names_the_known_ones() -> None:
    with pytest.raises(KeyError, match="oil_pressure_psi"):
        bound_for("n1_rpm")


def test_a_bound_refuses_an_inverted_interval() -> None:
    with pytest.raises(ValueError, match="egt_c"):
        SensorBound("egt_c", 10.0, 10.0, "degC", "flat")
