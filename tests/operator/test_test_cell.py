"""The test cell stays free when the turnaround is longer than the slot."""

from __future__ import annotations

import pytest
from planning_slot import SHIFT_HOURS, PlanningSlot
from test_cell import (
    CellRequest,
    CellStatus,
    ShopCell,
    book_cells,
    exceeds_slot,
    turnaround_hours,
)
from workscope import Workscope


def _request(
    engine_id: str,
    *,
    slot: PlanningSlot = PlanningSlot.THIS_SHIFT,
    transit: float = 4,
    standard: float = 6,
    test: float = 2,
    urgency: int = 0,
    rul: float | None = 5,
    model: str = "JT9D-7R4",
    workscope: Workscope = Workscope.OIL_SYSTEM,
) -> CellRequest:
    return CellRequest(engine_id, model, slot, workscope, transit, standard, test, urgency, rul)


def _cells() -> tuple[ShopCell, ...]:
    return (
        ShopCell("CELL-2", PlanningSlot.THIS_SHIFT, frozenset({"JT9D-7R4"})),
        ShopCell("CELL-1", PlanningSlot.THIS_SHIFT, frozenset({"JT9D-7R4"})),
        ShopCell("CELL-3", PlanningSlot.NEXT_DAY, frozenset({"GE90-115B"})),
        ShopCell("CELL-4", PlanningSlot.THIS_WEEK, frozenset({"JT9D-7R4"}), "JT9D-001"),
    )


def test_a_job_that_overshoots_does_not_take_the_cell_a_shorter_job_can_use() -> None:
    # 4 + 8 + 2 = 14, past a 12-hour shift. The oil job is 4 + 6 + 2 = 12, which fits.
    long = _request("JT9D-009", standard=8, urgency=0, rul=1)
    short = _request("JT9D-002", urgency=1, rul=10)
    bookings = {item.engine_id: item for item in book_cells((long, short), _cells())}
    assert bookings["JT9D-009"].status is CellStatus.OVERSHOOT
    assert bookings["JT9D-009"].cell_id is None
    assert bookings["JT9D-002"].status is CellStatus.BOOKED
    assert bookings["JT9D-002"].cell_id == "CELL-1"
    assert turnaround_hours(4, 8, 2) == 14
    assert exceeds_slot(SHIFT_HOURS, PlanningSlot.THIS_SHIFT) is False
    assert exceeds_slot(SHIFT_HOURS + 0.1, PlanningSlot.THIS_SHIFT) is True


def test_the_lowest_cell_wins_and_an_engine_already_in_one_keeps_it() -> None:
    first = book_cells((_request("JT9D-002"),), _cells())[0]
    held = book_cells(
        (_request("JT9D-001", slot=PlanningSlot.THIS_WEEK, standard=8, transit=10, test=2),),
        _cells(),
    )[0]
    assert first.cell_id == "CELL-1"
    assert held.cell_id == "CELL-4"
    assert held.status is CellStatus.BOOKED
    # 140 + 36 + 4 is 180, past the 168-hour week, and it must not free the held cell.
    over = book_cells(
        (_request("JT9D-001", slot=PlanningSlot.THIS_WEEK, transit=140, standard=36, test=4),),
        _cells(),
    )[0]
    assert over.status is CellStatus.OVERSHOOT
    still = book_cells(
        (_request("JT9D-008", slot=PlanningSlot.THIS_WEEK, transit=1, standard=6, test=2),),
        _cells(),
    )[0]
    assert still.status is CellStatus.NO_CELL


def test_an_unnamed_job_and_a_later_slot_do_not_book_and_tomorrow_is_not_today() -> None:
    unnamed = book_cells((_request("JT9D-001", workscope=Workscope.UNSPECIFIED),), _cells())[0]
    later = book_cells((_request("JT9D-001", slot=PlanningSlot.LATER),), _cells())[0]
    unknown = book_cells((_request("JT9D-001", slot=PlanningSlot.UNKNOWN),), _cells())[0]
    other_model = book_cells(
        (_request("GE90-1", model="GE90-115B", slot=PlanningSlot.THIS_SHIFT),),
        _cells(),
    )[0]
    tomorrow = book_cells(
        (_request("GE90-1", model="GE90-115B", slot=PlanningSlot.NEXT_DAY, transit=10),),
        _cells(),
    )[0]
    assert unnamed.status is CellStatus.UNSPECIFIED
    assert later.status is CellStatus.NOT_THIS_WEEK
    assert unknown.status is CellStatus.NO_SLOT
    assert other_model.status is CellStatus.NO_CELL
    assert tomorrow.status is CellStatus.BOOKED
    assert tomorrow.cell_id == "CELL-3"
    with pytest.raises(ValueError, match="duplicate cell"):
        book_cells((), (ShopCell("CELL-1", PlanningSlot.THIS_SHIFT, frozenset({"JT9D-7R4"})),) * 2)
    with pytest.raises(ValueError, match="standard_hours"):
        turnaround_hours(1, 0, 2)
