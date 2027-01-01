"""Idle oil after an accepted ground run.

The flight bound still says what a sensor can physically report. Idle
acceptance is tighter, and it sits strictly inside that bound: a reading
the sensor could have made can still be the wrong pressure to leave on.

A leak is read before a chip light, and a chip light before the number.
A missing flag is not a clean sump. The gauges are not read when the
ground run was not accepted.
"""

from __future__ import annotations

import math
from enum import StrEnum

from sensor_bounds import bound_for

# Inclusive idle band, psi. Cruise is higher; the physical bound is wider.
IDLE_OIL_LOW_PSI = 20.0
IDLE_OIL_HIGH_PSI = 75.0


class IdleOilStatus(StrEnum):
    """Whether the idle oil state may leave with the aircraft."""

    CLEAN = "CLEAN"
    NO_READING = "NO_READING"
    LEAK = "LEAK"
    CHIP = "CHIP"
    PRESSURE = "PRESSURE"
    NOT_ACCEPTED = "NOT_ACCEPTED"


def judge_idle_oil(
    *,
    ground_run_accepted: bool,
    oil_pressure_psi: float | None,
    leak: bool | None,
    chip: bool | None,
) -> IdleOilStatus:
    """Judge idle oil for an engine whose ground run already passed.

    ``leak`` true is the reason even when the chip is also on and the
    pressure is in band. Either flag missing, or the pressure missing,
    is ``NO_READING`` once a positive leak or chip has been ruled out.

    Raises:
        ValueError: a flag is not a bool, or the pressure is non-finite
        or outside the physical oil-pressure bound.
    """
    if not isinstance(ground_run_accepted, bool):
        raise ValueError(f"ground_run_accepted must be a bool, got {ground_run_accepted!r}")
    if not ground_run_accepted:
        return IdleOilStatus.NOT_ACCEPTED
    leak_flag = _flag(leak, "leak")
    chip_flag = _flag(chip, "chip")
    if leak_flag is True:
        return IdleOilStatus.LEAK
    if chip_flag is True:
        return IdleOilStatus.CHIP
    if leak_flag is None or chip_flag is None or oil_pressure_psi is None:
        return IdleOilStatus.NO_READING
    pressure = _pressure(oil_pressure_psi)
    if pressure < IDLE_OIL_LOW_PSI or pressure > IDLE_OIL_HIGH_PSI:
        return IdleOilStatus.PRESSURE
    return IdleOilStatus.CLEAN


def _flag(value: bool | None, name: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _pressure(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"oil_pressure_psi must be a pressure, got {value!r}")
    pressure = float(value)
    if not math.isfinite(pressure):
        raise ValueError(f"oil_pressure_psi must be finite, got {value!r}")
    bound = bound_for("oil_pressure_psi")
    if not bound.contains(pressure):
        raise ValueError(
            f"oil_pressure_psi {pressure} is outside the physical bound {bound.low:.0f}..{bound.high:.0f}"
        )
    return pressure
