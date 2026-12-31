"""Transit fits the slot or it does not. A missing station is not a long drive."""

from __future__ import annotations

import pytest
from planning_slot import DAY_HOURS, SHIFT_HOURS, WEEK_HOURS, PlanningSlot
from transit import TransitStatus, transit_status


def test_the_budget_is_inclusive_and_zero_hours_is_already_at_the_shop() -> None:
    assert transit_status(0, PlanningSlot.THIS_SHIFT) is TransitStatus.FITS
    assert transit_status(SHIFT_HOURS, PlanningSlot.THIS_SHIFT) is TransitStatus.FITS
    assert transit_status(SHIFT_HOURS + 0.1, PlanningSlot.THIS_SHIFT) is TransitStatus.MISSES
    assert transit_status(DAY_HOURS, PlanningSlot.NEXT_DAY) is TransitStatus.FITS
    assert transit_status(DAY_HOURS + 1, PlanningSlot.NEXT_DAY) is TransitStatus.MISSES
    assert transit_status(WEEK_HOURS, PlanningSlot.THIS_WEEK) is TransitStatus.FITS
    assert transit_status(WEEK_HOURS + 1, PlanningSlot.THIS_WEEK) is TransitStatus.MISSES
    assert transit_status(SHIFT_HOURS + 1, PlanningSlot.NEXT_DAY) is TransitStatus.FITS


def test_a_missing_route_is_not_a_miss_and_later_is_not_this_week() -> None:
    assert transit_status(None, PlanningSlot.THIS_SHIFT) is TransitStatus.NO_ROUTE
    assert transit_status(None, PlanningSlot.NEXT_DAY) is TransitStatus.NO_ROUTE
    assert transit_status(1, PlanningSlot.LATER) is TransitStatus.NOT_THIS_WEEK
    assert transit_status(None, PlanningSlot.LATER) is TransitStatus.NOT_THIS_WEEK
    assert transit_status(1, PlanningSlot.UNKNOWN) is TransitStatus.NO_SLOT
    assert transit_status(None, PlanningSlot.UNKNOWN) is TransitStatus.NO_SLOT


def test_a_bad_hour_count_or_slot_is_rejected() -> None:
    with pytest.raises(ValueError, match="transit_hours"):
        transit_status(-1, PlanningSlot.THIS_SHIFT)
    with pytest.raises(ValueError, match="transit_hours"):
        transit_status(float("nan"), PlanningSlot.THIS_SHIFT)
    with pytest.raises(ValueError, match="slot"):
        transit_status(1, "THIS_SHIFT")  # type: ignore[arg-type]
