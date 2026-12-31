"""Whether the engine can reach the shop inside the planning slot.

A station with no row is not a long drive. It is a missing route, and the
shop will not dispatch a truck it cannot name. The hour budgets are the
same inclusive ones as the parts lead: 12 this shift, 24 the next day, 168
this week. A later removal is not inducted this week. An unknown slot is
not a route that happens to fit.
"""

from __future__ import annotations

import math
from enum import StrEnum

from parts_lead import SLOT_BUDGET_HOURS
from planning_slot import PlanningSlot


class TransitStatus(StrEnum):
    """Whether the engine arrives inside the slot it was planned for."""

    FITS = "FITS"
    MISSES = "MISSES"
    NO_ROUTE = "NO_ROUTE"
    NO_SLOT = "NO_SLOT"
    NOT_THIS_WEEK = "NOT_THIS_WEEK"


def transit_status(transit_hours: float | None, slot: PlanningSlot) -> TransitStatus:
    """Status of a station-to-shop drive against ``slot``.

    ``transit_hours`` None means the station is not on the route table.
    Zero hours fits: the engine is already at the shop. The budget is
    inclusive, so a drive of exactly 12 hours is still this shift.

    Raises:
        ValueError: ``slot`` is not a planning slot, or a present hour count
        is negative or not finite.
    """
    if not isinstance(slot, PlanningSlot):
        raise ValueError(f"slot must be a PlanningSlot, got {slot!r}")
    if slot is PlanningSlot.UNKNOWN:
        return TransitStatus.NO_SLOT
    if slot is PlanningSlot.LATER:
        return TransitStatus.NOT_THIS_WEEK
    if transit_hours is None:
        return TransitStatus.NO_ROUTE
    hours = _hours(transit_hours)
    budget = SLOT_BUDGET_HOURS[slot]
    if budget is None:
        raise ValueError(f"slot {slot.value} has no transit budget")
    if hours > budget:
        return TransitStatus.MISSES
    return TransitStatus.FITS


def _hours(transit_hours: float) -> float:
    hours = float(transit_hours)
    if not math.isfinite(hours) or hours < 0:
        raise ValueError(f"transit_hours must be >= 0, got {transit_hours!r}")
    return hours
