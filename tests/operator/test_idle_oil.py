"""A leak holds before the chip light, and the chip light before the number."""

from __future__ import annotations

import pytest
from idle_oil import IDLE_OIL_HIGH_PSI, IDLE_OIL_LOW_PSI, IdleOilStatus, judge_idle_oil
from sensor_bounds import bound_for


def _status(**overrides: object) -> IdleOilStatus:
    fields: dict[str, object] = {
        "ground_run_accepted": True,
        "oil_pressure_psi": 45.0,
        "leak": False,
        "chip": False,
    }
    fields.update(overrides)
    return judge_idle_oil(**fields)  # type: ignore[arg-type]


def test_the_idle_band_sits_inside_the_physical_bound_and_the_edges_are_clean() -> None:
    bound = bound_for("oil_pressure_psi")
    assert bound.low < IDLE_OIL_LOW_PSI < IDLE_OIL_HIGH_PSI < bound.high
    assert _status(oil_pressure_psi=IDLE_OIL_LOW_PSI) is IdleOilStatus.CLEAN
    assert _status(oil_pressure_psi=IDLE_OIL_HIGH_PSI) is IdleOilStatus.CLEAN
    # Physically possible, not an idle the aircraft may leave on.
    assert _status(oil_pressure_psi=bound.low) is IdleOilStatus.PRESSURE
    assert _status(oil_pressure_psi=IDLE_OIL_HIGH_PSI + 1) is IdleOilStatus.PRESSURE


def test_a_leak_wins_over_a_chip_and_a_chip_wins_over_the_pressure() -> None:
    both = _status(leak=True, chip=True, oil_pressure_psi=10.0)
    assert both is IdleOilStatus.LEAK
    chip = _status(chip=True, oil_pressure_psi=None)
    assert chip is IdleOilStatus.CHIP
    assert _status(leak=None, chip=False, oil_pressure_psi=45.0) is IdleOilStatus.NO_READING
    assert _status(oil_pressure_psi=None) is IdleOilStatus.NO_READING


def test_a_ground_run_that_was_not_accepted_does_not_read_the_gauges() -> None:
    assert _status(ground_run_accepted=False, leak=True) is IdleOilStatus.NOT_ACCEPTED
    below = bound_for("oil_pressure_psi").low - 1
    with pytest.raises(ValueError, match="physical bound"):
        _status(oil_pressure_psi=below)
    with pytest.raises(ValueError, match="leak"):
        _status(leak=1)
    with pytest.raises(ValueError, match="ground_run_accepted"):
        _status(ground_run_accepted="yes")
