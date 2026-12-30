"""Whether the parts for an engine model can arrive inside the planning slot.

A line that is already on hand does not care how long a replenishment would
take. A short line is waiting when its lead fits the slot (the boundary is
inclusive, matching :func:`planning_slot.planning_slot`) and late when it does
not. An empty bill of materials is not "ready": the shop has not said what the
removal needs. An unknown slot cannot be promised, even with a full shelf.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from planning_slot import DAY_HOURS, SHIFT_HOURS, WEEK_HOURS, PlanningSlot


class PartsStatus(StrEnum):
    """Can the bill of materials be in the crib for this slot?"""

    READY = "READY"
    WAITING = "WAITING"
    LATE = "LATE"
    NO_BOM = "NO_BOM"
    NO_SLOT = "NO_SLOT"


# Inclusive hour budgets. LATER has no finite budget: a short line is waiting, not late.
SLOT_BUDGET_HOURS: dict[PlanningSlot, float | None] = {
    PlanningSlot.THIS_SHIFT: SHIFT_HOURS,
    PlanningSlot.NEXT_DAY: DAY_HOURS,
    PlanningSlot.THIS_WEEK: WEEK_HOURS,
    PlanningSlot.LATER: None,
    PlanningSlot.UNKNOWN: None,
}


@dataclass(frozen=True, slots=True)
class PartNeed:
    """One line of a model's bill of materials."""

    part_code: str
    lead_hours: float
    on_hand: int
    quantity: int


def parts_status(needs: Sequence[PartNeed], slot: PlanningSlot) -> PartsStatus:
    """Status of ``needs`` against ``slot``.

    Raises:
        ValueError: ``slot`` is not a planning slot, or a line is malformed
        (blank code, duplicate code, non-finite or negative lead, quantity below 1,
        negative on-hand).
    """
    if not isinstance(slot, PlanningSlot):
        raise ValueError(f"slot must be a PlanningSlot, got {slot!r}")
    if slot is PlanningSlot.UNKNOWN:
        _check_needs(needs)
        return PartsStatus.NO_SLOT
    if not needs:
        return PartsStatus.NO_BOM
    _check_needs(needs)
    short_leads = [need.lead_hours for need in needs if need.on_hand < need.quantity]
    if not short_leads:
        return PartsStatus.READY
    budget = SLOT_BUDGET_HOURS[slot]
    if budget is None:
        return PartsStatus.WAITING
    if any(lead > budget for lead in short_leads):
        return PartsStatus.LATE
    return PartsStatus.WAITING


def longest_short_lead(needs: Sequence[PartNeed]) -> float | None:
    """Hours of the slowest short line, or None when every line is on hand.

    Raises:
        ValueError: a line is malformed. An empty bill returns None (there is no short line).
    """
    if not needs:
        return None
    _check_needs(needs)
    short = [need.lead_hours for need in needs if need.on_hand < need.quantity]
    if not short:
        return None
    return max(short)


def _check_needs(needs: Sequence[PartNeed]) -> None:
    seen: set[str] = set()
    for need in needs:
        code = need.part_code.strip()
        if not code:
            raise ValueError("part_code must not be blank")
        if code in seen:
            raise ValueError(f"duplicate part_code {code}")
        seen.add(code)
        lead = float(need.lead_hours)
        if not math.isfinite(lead) or lead < 0:
            raise ValueError(f"lead_hours must be >= 0, got {need.lead_hours!r}")
        if need.quantity < 1:
            raise ValueError(f"quantity must be >= 1, got {need.quantity}")
        if need.on_hand < 0:
            raise ValueError(f"on_hand must be >= 0, got {need.on_hand}")
