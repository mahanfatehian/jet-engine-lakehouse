"""Idle EGT after the hang, judged against the workscope that was opened.

A fan visit does not buy exhaust margin, and neither does an oil-system
visit: those two share a ceiling. A hot-section visit was supposed to
restore margin, so its ceiling is lower. A full engine is lower again.
That full-engine ceiling is not the hot-section number and it is not the
minimum of the modules.

The band sits inside the physical EGT bound. A reading outside the
physical bound is not a failed acceptance: it is not a reading. A run
recorded against another serial is not a hot idle of this one.
"""

from __future__ import annotations

import math
from enum import StrEnum

from sensor_bounds import bound_for
from workscope import Workscope

# Inclusive ground-idle acceptance, degrees C. Not a cruise figure.
IDLE_EGT_LOW = 250.0
IDLE_EGT_HIGH: dict[Workscope, float] = {
    Workscope.FAN: 640.0,
    Workscope.OIL_SYSTEM: 640.0,
    Workscope.HOT_SECTION: 560.0,
    Workscope.FULL: 520.0,
}


class GroundRunStatus(StrEnum):
    """Whether the idle run accepts the workscope that was hung."""

    ACCEPTED = "ACCEPTED"
    NO_RUN = "NO_RUN"
    OUT_OF_BAND = "OUT_OF_BAND"
    WRONG_SERIAL = "WRONG_SERIAL"
    UNSPECIFIED = "UNSPECIFIED"
    NOT_HUNG = "NOT_HUNG"


def judge_ground_run(
    *,
    hung: bool,
    workscope: Workscope,
    hung_serial: str,
    run_serial: str | None,
    idle_egt_c: float | None,
) -> GroundRunStatus:
    """Judge the idle EGT of the serial that was hung.

    No run at all is ``NO_RUN``. A temperature with no serial, or with a
    different serial, is ``WRONG_SERIAL``: the cell ran something, and it
    was not this engine. The workscope is not read until the engine is
    hung, so an unspecified job that was never hung is ``NOT_HUNG``.

    Raises:
        ValueError: the hang flag, the workscope, or the serial is unusable,
        or ``idle_egt_c`` is outside the physical EGT bound.
    """
    if not isinstance(hung, bool):
        raise ValueError(f"hung must be a bool, got {hung!r}")
    if not isinstance(workscope, Workscope):
        raise ValueError(f"workscope must be a Workscope, got {workscope!r}")
    serial = _serial(hung_serial)
    if not hung:
        return GroundRunStatus.NOT_HUNG
    if workscope is Workscope.UNSPECIFIED:
        return GroundRunStatus.UNSPECIFIED
    if run_serial is None and idle_egt_c is None:
        return GroundRunStatus.NO_RUN
    if _optional_serial(run_serial) != serial:
        return GroundRunStatus.WRONG_SERIAL
    if idle_egt_c is None:
        return GroundRunStatus.NO_RUN
    egt = _egt(idle_egt_c)
    low = IDLE_EGT_LOW
    high = IDLE_EGT_HIGH[workscope]
    if egt < low or egt > high:
        return GroundRunStatus.OUT_OF_BAND
    return GroundRunStatus.ACCEPTED


def _serial(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"hung_serial must be a string, got {value!r}")
    serial = value.strip()
    if not serial:
        raise ValueError("hung_serial must not be blank")
    return serial


def _optional_serial(value: str | None) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"run_serial must be a string, got {value!r}")
    return value.strip()


def _egt(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"idle_egt_c must be a temperature, got {value!r}")
    egt = float(value)
    if not math.isfinite(egt):
        raise ValueError(f"idle_egt_c must be finite, got {value!r}")
    bound = bound_for("egt_c")
    if not bound.contains(egt):
        raise ValueError(
            f"idle_egt_c {egt} is outside the physical bound {bound.low:.0f}..{bound.high:.0f}"
        )
    return egt
