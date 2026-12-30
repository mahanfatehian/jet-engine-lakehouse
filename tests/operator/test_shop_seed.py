"""The shop seeds mean what the spare, parts and bay functions say they mean."""

from __future__ import annotations

import csv
from pathlib import Path

from bay_calendar import Bay, BayRequest, BookStatus, book_bays
from parts_lead import PartNeed, PartsStatus, parts_status
from planning_slot import PlanningSlot
from spare_cover import CoverStatus, SpareRequest, SpareState, SpareUnit, claim_spares, family_cover

REPO = Path(__file__).resolve().parents[2]
SEEDS = REPO / "analytics" / "seeds"


def _rows(name: str) -> list[dict[str, str]]:
    with (SEEDS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _units() -> tuple[SpareUnit, ...]:
    return tuple(
        SpareUnit(
            serial=row["serial"],
            engine_model=row["engine_model"],
            state=SpareState(row["spare_state"]),
        )
        for row in _rows("spare_units.csv")
    )


def _needs(model: str) -> tuple[PartNeed, ...]:
    return tuple(
        PartNeed(
            part_code=row["part_code"],
            lead_hours=float(row["lead_hours"]),
            on_hand=int(row["on_hand"]),
            quantity=int(row["quantity"]),
        )
        for row in _rows("shop_parts.csv")
        if row["engine_model"] == model
    )


def _bays() -> tuple[Bay, ...]:
    bays: list[Bay] = []
    for row in _rows("shop_bays.csv"):
        booked = row["booked_engine_id"].strip() or None
        bays.append(
            Bay(
                bay_id=row["bay_id"],
                slot=PlanningSlot(row["planning_slot"]),
                models=frozenset({row["engine_model"]}),
                booked_engine_id=booked,
            )
        )
    return tuple(bays)


def test_each_bay_id_is_unique_so_the_rank_join_cannot_double_book() -> None:
    bay_ids = [row["bay_id"] for row in _rows("shop_bays.csv")]
    assert len(bay_ids) == len(set(bay_ids))
    assert bay_ids == ["BAY-1", "BAY-2", "BAY-3", "BAY-4"]


def test_the_shelf_covers_jt9d_and_cfm_and_leaves_ge90_short() -> None:
    units = _units()
    assert family_cover("JT9D-7R4", units).status is CoverStatus.COVERED
    assert family_cover("JT9D-7R4", units).leased == 1
    assert family_cover("CFM56-7B", units).on_shelf == 1
    ge90 = family_cover("GE90-115B", units)
    assert ge90.on_shelf == 0
    assert ge90.in_shop == 1
    assert ge90.unserviceable == 1
    assert ge90.status is CoverStatus.SHORT


def test_two_jt9d_removals_share_the_one_on_shelf_serial() -> None:
    requests = (
        SpareRequest("JT9D-002", "JT9D-7R4", 0, 4.0),
        SpareRequest("JT9D-001", "JT9D-7R4", 1, 10.0),
    )
    claims = {claim.engine_id: claim for claim in claim_spares(requests, _units())}
    assert claims["JT9D-002"].serial == "SP-JT9D-01"
    assert claims["JT9D-001"].status is CoverStatus.SHORT


def test_parts_leads_match_the_slot_the_seed_was_written_for() -> None:
    assert parts_status(_needs("JT9D-7R4"), PlanningSlot.THIS_SHIFT) is PartsStatus.LATE
    assert parts_status(_needs("JT9D-7R4"), PlanningSlot.NEXT_DAY) is PartsStatus.WAITING
    assert parts_status(_needs("CFM56-7B"), PlanningSlot.NEXT_DAY) is PartsStatus.LATE
    assert parts_status(_needs("CFM56-7B"), PlanningSlot.THIS_WEEK) is PartsStatus.WAITING
    assert parts_status(_needs("GE90-115B"), PlanningSlot.THIS_SHIFT) is PartsStatus.READY
    assert parts_status((), PlanningSlot.THIS_SHIFT) is PartsStatus.NO_BOM


def test_bays_book_the_open_slot_and_keep_a_bay_already_held() -> None:
    shift = book_bays(
        (BayRequest("JT9D-002", "JT9D-7R4", PlanningSlot.THIS_SHIFT, 0, 5.0),),
        _bays(),
    )[0]
    held = book_bays(
        (BayRequest("JT9D-001", "JT9D-7R4", PlanningSlot.THIS_WEEK, 0, 40.0),),
        _bays(),
    )[0]
    waiting = book_bays(
        (BayRequest("JT9D-002", "JT9D-7R4", PlanningSlot.THIS_WEEK, 1, 40.0),),
        _bays(),
    )[0]
    assert shift.bay_id == "BAY-1"
    assert shift.status is BookStatus.BOOKED
    assert held.bay_id == "BAY-4"
    assert held.status is BookStatus.BOOKED
    assert waiting.status is BookStatus.NO_BAY
