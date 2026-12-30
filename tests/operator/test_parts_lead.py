"""Parts lead: a short line is late only when it misses the planning slot."""

from __future__ import annotations

import math

import pytest
from parts_lead import SLOT_BUDGET_HOURS, PartNeed, PartsStatus, longest_short_lead, parts_status
from planning_slot import DAY_HOURS, SHIFT_HOURS, WEEK_HOURS, PlanningSlot


def _need(code: str = "HPT-BLADE", lead: float = 8.0, on_hand: int = 1, quantity: int = 1) -> PartNeed:
    return PartNeed(part_code=code, lead_hours=lead, on_hand=on_hand, quantity=quantity)


def test_slot_budgets_match_the_planning_slot_boundaries() -> None:
    assert SLOT_BUDGET_HOURS[PlanningSlot.THIS_SHIFT] == SHIFT_HOURS == 12.0
    assert SLOT_BUDGET_HOURS[PlanningSlot.NEXT_DAY] == DAY_HOURS == 24.0
    assert SLOT_BUDGET_HOURS[PlanningSlot.THIS_WEEK] == WEEK_HOURS == 168.0
    assert SLOT_BUDGET_HOURS[PlanningSlot.LATER] is None
    assert SLOT_BUDGET_HOURS[PlanningSlot.UNKNOWN] is None


def test_on_hand_stock_is_ready_even_when_the_replenishment_lead_is_long() -> None:
    needs = (_need(lead=400.0, on_hand=2, quantity=2), _need("OIL-PUMP", lead=1.0, on_hand=1))
    assert parts_status(needs, PlanningSlot.THIS_SHIFT) is PartsStatus.READY
    assert longest_short_lead(needs) is None


def test_a_short_line_at_the_slot_boundary_is_waiting_and_one_hour_over_is_late() -> None:
    on_time = (_need(lead=SHIFT_HOURS, on_hand=0),)
    late = (_need(lead=SHIFT_HOURS + 1, on_hand=0),)
    assert parts_status(on_time, PlanningSlot.THIS_SHIFT) is PartsStatus.WAITING
    assert parts_status(late, PlanningSlot.THIS_SHIFT) is PartsStatus.LATE
    assert longest_short_lead(late) == SHIFT_HOURS + 1


def test_the_slowest_short_line_decides_and_a_covered_line_does_not() -> None:
    needs = (
        _need("HPT-BLADE", lead=4.0, on_hand=0),
        _need("OIL-PUMP", lead=30.0, on_hand=0),
        _need("SEAL", lead=100.0, on_hand=3, quantity=1),
    )
    assert parts_status(needs, PlanningSlot.NEXT_DAY) is PartsStatus.LATE
    assert parts_status(needs, PlanningSlot.THIS_WEEK) is PartsStatus.WAITING
    assert longest_short_lead(needs) == 30.0


def test_later_never_calls_a_short_line_late_and_an_unknown_slot_is_not_a_promise() -> None:
    short = (_need(lead=1000.0, on_hand=0),)
    assert parts_status(short, PlanningSlot.LATER) is PartsStatus.WAITING
    assert parts_status(short, PlanningSlot.UNKNOWN) is PartsStatus.NO_SLOT
    assert parts_status((_need(),), PlanningSlot.UNKNOWN) is PartsStatus.NO_SLOT


def test_an_empty_bill_is_not_ready() -> None:
    assert parts_status((), PlanningSlot.THIS_SHIFT) is PartsStatus.NO_BOM
    assert parts_status((), PlanningSlot.LATER) is PartsStatus.NO_BOM
    assert longest_short_lead(()) is None


def test_malformed_lines_are_rejected() -> None:
    with pytest.raises(ValueError, match="part_code"):
        parts_status((_need("  "),), PlanningSlot.THIS_SHIFT)
    with pytest.raises(ValueError, match="duplicate"):
        parts_status((_need("HPT-BLADE"), _need(" HPT-BLADE ")), PlanningSlot.THIS_SHIFT)
    with pytest.raises(ValueError, match="lead_hours"):
        parts_status((_need(lead=math.inf),), PlanningSlot.NEXT_DAY)
    with pytest.raises(ValueError, match="quantity"):
        parts_status((_need(quantity=0),), PlanningSlot.THIS_WEEK)
    with pytest.raises(ValueError, match="on_hand"):
        parts_status((_need(on_hand=-1),), PlanningSlot.THIS_SHIFT)
    with pytest.raises(ValueError, match="PlanningSlot"):
        parts_status((), "THIS_SHIFT")  # type: ignore[arg-type]
