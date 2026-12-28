"""Shop slots from aged RUL hours: this shift, next day, this week, later, or unknown."""

from __future__ import annotations

import math

import pytest
from planning_slot import DAY_HOURS, SHIFT_HOURS, WEEK_HOURS, PlanningSlot, planning_slot


def test_boundaries_are_inclusive() -> None:
    assert planning_slot(0.0) is PlanningSlot.THIS_SHIFT
    assert planning_slot(SHIFT_HOURS) is PlanningSlot.THIS_SHIFT
    assert planning_slot(SHIFT_HOURS + 0.1) is PlanningSlot.NEXT_DAY
    assert planning_slot(DAY_HOURS) is PlanningSlot.NEXT_DAY
    assert planning_slot(DAY_HOURS + 0.1) is PlanningSlot.THIS_WEEK
    assert planning_slot(WEEK_HOURS) is PlanningSlot.THIS_WEEK
    assert planning_slot(WEEK_HOURS + 0.1) is PlanningSlot.LATER


def test_a_missing_hour_count_is_not_a_comfortable_margin() -> None:
    assert planning_slot(None) is PlanningSlot.UNKNOWN


@pytest.mark.parametrize("hours", [-0.1, math.nan, math.inf])
def test_a_negative_or_non_finite_hour_count_is_rejected(hours: float) -> None:
    with pytest.raises(ValueError, match="predicted_rul_hours_adjusted"):
        planning_slot(hours)
