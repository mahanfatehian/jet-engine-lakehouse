"""A test cell is booked only when the whole turnaround fits the slot.

Transit, bay labour and the test itself are one clock. If that sum is
longer than the slot, the cell is not booked: a job that cannot finish
must not sit on the only cell a shorter job could have used. The boundary
is the planning slot's, inclusive. An engine already in a cell keeps it
when the hours fit, and two engines never share one. The lowest cell id
among the cells that match the slot and the model wins.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from parts_lead import SLOT_BUDGET_HOURS
from planning_slot import PlanningSlot
from workscope import Workscope

_BOOKABLE = frozenset({PlanningSlot.THIS_SHIFT, PlanningSlot.NEXT_DAY, PlanningSlot.THIS_WEEK})


class CellStatus(StrEnum):
    """Whether a request received a test cell it can actually finish in."""

    BOOKED = "BOOKED"
    NO_CELL = "NO_CELL"
    NO_SLOT = "NO_SLOT"
    NOT_THIS_WEEK = "NOT_THIS_WEEK"
    OVERSHOOT = "OVERSHOOT"
    UNSPECIFIED = "UNSPECIFIED"


@dataclass(frozen=True, slots=True)
class ShopCell:
    """One cell, open for one slot, able to run the listed models."""

    cell_id: str
    slot: PlanningSlot
    models: frozenset[str]
    booked_engine_id: str | None = None


@dataclass(frozen=True, slots=True)
class CellRequest:
    """An engine asking for a cell after its bay work."""

    engine_id: str
    engine_model: str
    slot: PlanningSlot
    workscope: Workscope
    transit_hours: float
    standard_hours: float
    test_hours: float
    urgency: int
    predicted_rul_cycles_adjusted: float | None


@dataclass(frozen=True, slots=True)
class CellBooking:
    """The cell assigned to one request, or none."""

    engine_id: str
    cell_id: str | None
    status: CellStatus


def turnaround_hours(transit_hours: float, standard_hours: float, test_hours: float) -> float:
    """Hours from the station through the test cell.

    Raises:
        ValueError: an hour count is negative or not finite, or the bay or
        the test is not a positive duration.
    """
    transit = _non_negative(transit_hours, "transit_hours")
    standard = _positive(standard_hours, "standard_hours")
    test = _positive(test_hours, "test_hours")
    return transit + standard + test


def exceeds_slot(hours: float, slot: PlanningSlot) -> bool:
    """True when ``hours`` is strictly longer than the slot budget.

    Unknown and later slots have no budget; the caller reports those itself
    and should not treat them as a fit. A duration equal to the budget fits.

    Raises:
        ValueError: ``slot`` is not a planning slot, or ``hours`` is negative
        or not finite.
    """
    if not isinstance(slot, PlanningSlot):
        raise ValueError(f"slot must be a PlanningSlot, got {slot!r}")
    duration = _non_negative(hours, "hours")
    budget = SLOT_BUDGET_HOURS[slot]
    if budget is None:
        return False
    return duration > budget


def book_cells(
    requests: Sequence[CellRequest],
    cells: Sequence[ShopCell],
) -> tuple[CellBooking, ...]:
    """Book ``requests`` onto ``cells``. Result order follows ``requests``.

    Overshoot is decided before a cell is taken, so the cell stays free.
    A cell whose ``booked_engine_id`` is already set stays taken.

    Raises:
        ValueError: an id is blank or duplicated, a slot or workscope is the
        wrong type, a cell opens outside a bookable slot, or an hour count
        or aged RUL is not usable.
    """
    _check_cells(cells)
    _check_requests(requests)
    free: dict[str, ShopCell] = {}
    held: dict[tuple[str, PlanningSlot], str] = {}
    for cell in cells:
        if cell.booked_engine_id:
            held[(cell.booked_engine_id.strip(), cell.slot)] = cell.cell_id.strip()
            continue
        free[cell.cell_id.strip()] = cell
    bookings: dict[str, CellBooking] = {}
    for request in sorted(requests, key=_request_key):
        bookings[request.engine_id.strip()] = _book_one(request, free, held)
    return tuple(bookings[request.engine_id.strip()] for request in requests)


def _book_one(
    request: CellRequest,
    free: dict[str, ShopCell],
    held: dict[tuple[str, PlanningSlot], str],
) -> CellBooking:
    engine_id = request.engine_id.strip()
    if request.workscope is Workscope.UNSPECIFIED:
        return CellBooking(engine_id, None, CellStatus.UNSPECIFIED)
    if request.slot is PlanningSlot.UNKNOWN:
        return CellBooking(engine_id, None, CellStatus.NO_SLOT)
    if request.slot is PlanningSlot.LATER:
        return CellBooking(engine_id, None, CellStatus.NOT_THIS_WEEK)
    hours = turnaround_hours(request.transit_hours, request.standard_hours, request.test_hours)
    if exceeds_slot(hours, request.slot):
        return CellBooking(engine_id, None, CellStatus.OVERSHOOT)
    already = held.get((engine_id, request.slot))
    if already is not None:
        return CellBooking(engine_id, already, CellStatus.BOOKED)
    model = request.engine_model.strip()
    choices = [
        cell_id
        for cell_id, cell in free.items()
        if cell.slot is request.slot and model in cell.models
    ]
    if not choices:
        return CellBooking(engine_id, None, CellStatus.NO_CELL)
    chosen = min(choices)
    del free[chosen]
    return CellBooking(engine_id, chosen, CellStatus.BOOKED)


def _request_key(request: CellRequest) -> tuple[int, int, float, str]:
    rul = request.predicted_rul_cycles_adjusted
    missing = rul is None
    rul_value = float("inf") if missing else float(rul)
    return (request.urgency, int(missing), rul_value, request.engine_id.strip())


def _check_cells(cells: Sequence[ShopCell]) -> None:
    seen: set[str] = set()
    for cell in cells:
        if not isinstance(cell.slot, PlanningSlot):
            raise ValueError(f"cell slot must be a PlanningSlot, got {cell.slot!r}")
        cell_id = cell.cell_id.strip()
        if not cell_id:
            raise ValueError("cell_id must not be blank")
        if cell_id in seen:
            raise ValueError(f"duplicate cell_id {cell_id}")
        seen.add(cell_id)
        if cell.slot not in _BOOKABLE:
            raise ValueError(f"cell {cell_id} cannot open for {cell.slot.value}")
        if not cell.models or any(not model.strip() for model in cell.models):
            raise ValueError(f"cell {cell_id} must list at least one model")
        if cell.booked_engine_id is not None and not cell.booked_engine_id.strip():
            raise ValueError(f"cell {cell_id} booked_engine_id must be an engine id or None")


def _check_requests(requests: Sequence[CellRequest]) -> None:
    seen: set[str] = set()
    for request in requests:
        if not isinstance(request.slot, PlanningSlot):
            raise ValueError(f"request slot must be a PlanningSlot, got {request.slot!r}")
        if not isinstance(request.workscope, Workscope):
            raise ValueError(f"workscope must be a Workscope, got {request.workscope!r}")
        engine_id = request.engine_id.strip()
        if not engine_id:
            raise ValueError("engine_id must not be blank")
        if engine_id in seen:
            raise ValueError(f"duplicate cell request {engine_id}")
        seen.add(engine_id)
        if request.workscope is not Workscope.UNSPECIFIED and not request.engine_model.strip():
            raise ValueError("engine_model must not be blank")
        if request.urgency < 0:
            raise ValueError(f"urgency must be >= 0, got {request.urgency}")
        if request.workscope is not Workscope.UNSPECIFIED and request.slot in _BOOKABLE:
            turnaround_hours(request.transit_hours, request.standard_hours, request.test_hours)
        rul = request.predicted_rul_cycles_adjusted
        if rul is not None and (not math.isfinite(float(rul)) or float(rul) < 0):
            raise ValueError(f"predicted_rul_cycles_adjusted must be >= 0, got {rul!r}")


def _non_negative(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return number


def _positive(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return number
