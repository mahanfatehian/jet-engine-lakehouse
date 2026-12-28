"""Which maintenance slot an aged RUL in hours falls into.

The removal plan already carries ``predicted_rul_hours_adjusted``. A planner
reading a queue of cycles still asks whether the engine is due on this shift.
Twelve hours is one shop shift, twenty-four hours is the next day, seven days
is the planning week. A missing hour count is UNKNOWN, not LATER: an absent
prediction must not look like a comfortable margin.
"""

from __future__ import annotations

import math
from enum import StrEnum

SHIFT_HOURS = 12.0
DAY_HOURS = 24.0
WEEK_HOURS = 24.0 * 7


class PlanningSlot(StrEnum):
    """When the shop should look at the engine, from hours of aged RUL."""

    THIS_SHIFT = "THIS_SHIFT"
    NEXT_DAY = "NEXT_DAY"
    THIS_WEEK = "THIS_WEEK"
    LATER = "LATER"
    UNKNOWN = "UNKNOWN"


def planning_slot(predicted_rul_hours_adjusted: float | None) -> PlanningSlot:
    """Slot for an aged RUL in hours.

    The boundaries are inclusive: 12 hours is still this shift, 24 is still the
    next day, 168 is still this week.

    Raises:
        ValueError: the hour count is negative or not finite.
    """
    if predicted_rul_hours_adjusted is None:
        return PlanningSlot.UNKNOWN
    hours = float(predicted_rul_hours_adjusted)
    if not math.isfinite(hours) or hours < 0:
        raise ValueError(f"predicted_rul_hours_adjusted must be >= 0, got {predicted_rul_hours_adjusted!r}")
    if hours <= SHIFT_HOURS:
        return PlanningSlot.THIS_SHIFT
    if hours <= DAY_HOURS:
        return PlanningSlot.NEXT_DAY
    if hours <= WEEK_HOURS:
        return PlanningSlot.THIS_WEEK
    return PlanningSlot.LATER
