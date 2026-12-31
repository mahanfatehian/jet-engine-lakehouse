"""The induction seeds mean what the route, kit, crew and cell functions say."""

from __future__ import annotations

import csv
from pathlib import Path

from bay_rating import RatingStatus, rating_status
from crew_rating import CrewCard, CrewRequest, CrewStatus, assign_crew
from planning_slot import PlanningSlot
from shop_kit import KitLine, KitRequest, KitStatus, claim_kits
from test_cell import CellRequest, CellStatus, ShopCell, book_cells, exceeds_slot, turnaround_hours
from transit import TransitStatus, transit_status
from workscope import STANDARD_HOURS, TEST_HOURS, Workscope, cell_hours, standard_hours

REPO = Path(__file__).resolve().parents[2]
SEEDS = REPO / "analytics" / "seeds"


def _rows(name: str) -> list[dict[str, str]]:
    with (SEEDS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_standards_match_the_workscope_module_and_full_is_not_the_sum() -> None:
    rows = {row["workscope"]: row for row in _rows("shop_work_standards.csv")}
    assert set(rows) == {scope.value for scope in Workscope if scope is not Workscope.UNSPECIFIED}
    for scope, row in rows.items():
        workscope = Workscope(scope)
        assert float(row["standard_hours"]) == standard_hours(workscope)
        assert float(row["test_hours"]) == cell_hours(workscope)
        assert float(row["standard_hours"]) == STANDARD_HOURS[workscope]
        assert float(row["test_hours"]) == TEST_HOURS[workscope]
    assert float(rows["FULL"]["standard_hours"]) != sum(
        float(rows[scope]["standard_hours"]) for scope in ("FAN", "HOT_SECTION", "OIL_SYSTEM")
    )


def test_routes_fit_or_miss_the_slot_the_seed_was_written_for() -> None:
    routes = {row["station"]: float(row["transit_hours"]) for row in _rows("shop_transit.csv")}
    assert transit_status(routes["IKA"], PlanningSlot.THIS_SHIFT) is TransitStatus.FITS
    assert transit_status(routes["THR"], PlanningSlot.THIS_SHIFT) is TransitStatus.FITS
    assert transit_status(routes["SYZ"], PlanningSlot.THIS_SHIFT) is TransitStatus.MISSES
    assert transit_status(routes["SYZ"], PlanningSlot.NEXT_DAY) is TransitStatus.FITS
    assert transit_status(routes["MHD"], PlanningSlot.NEXT_DAY) is TransitStatus.MISSES
    assert transit_status(routes["MHD"], PlanningSlot.THIS_WEEK) is TransitStatus.FITS
    assert transit_status(None, PlanningSlot.THIS_SHIFT) is TransitStatus.NO_ROUTE
    fan_turn = turnaround_hours(routes["IKA"], STANDARD_HOURS[Workscope.FAN], TEST_HOURS[Workscope.FAN])
    assert fan_turn == 14
    assert exceeds_slot(fan_turn, PlanningSlot.THIS_SHIFT) is True
    assert exceeds_slot(fan_turn, PlanningSlot.NEXT_DAY) is False


def test_bay_ratings_do_not_treat_modules_as_a_full_engine() -> None:
    bay_ids = {row["bay_id"] for row in _rows("shop_bays.csv")}
    ratings: dict[str, list[Workscope]] = {}
    for row in _rows("shop_bay_ratings.csv"):
        assert row["bay_id"] in bay_ids
        ratings.setdefault(row["bay_id"], []).append(Workscope(row["workscope"]))
    assert rating_status(ratings["BAY-1"], Workscope.FAN) is RatingStatus.RATED
    assert rating_status(ratings["BAY-1"], Workscope.HOT_SECTION) is RatingStatus.RATED
    assert rating_status(ratings["BAY-1"], Workscope.FULL) is RatingStatus.UNRATED
    assert rating_status(ratings["BAY-3"], Workscope.FULL) is RatingStatus.RATED
    assert rating_status(ratings["BAY-3"], Workscope.FAN) is RatingStatus.UNRATED
    assert rating_status(ratings["BAY-2"], Workscope.OIL_SYSTEM) is RatingStatus.RATED


def test_crew_cards_are_one_person_each_and_the_hot_section_card_is_expired() -> None:
    rows = _rows("shop_crew.csv")
    assert len({row["person_id"] for row in rows}) == len(rows)
    cards = tuple(
        CrewCard(
            row["person_id"],
            row["engine_model"],
            Workscope(row["workscope"]),
            float(row["hours_remaining"]),
        )
        for row in rows
    )
    fan = assign_crew((CrewRequest("JT9D-001", "JT9D-7R4", Workscope.FAN, 8, 0, 5),), cards)[0]
    hot = assign_crew((CrewRequest("JT9D-002", "JT9D-7R4", Workscope.HOT_SECTION, 18, 0, 5),), cards)[0]
    full = assign_crew((CrewRequest("GE90-201", "GE90-115B", Workscope.FULL, 36, 0, 5),), cards)[0]
    assert fan.status is CrewStatus.COVERED
    assert fan.person_id == "CREW-1"
    assert hot.status is CrewStatus.EXPIRED
    assert full.status is CrewStatus.COVERED
    assert full.person_id == "CREW-4"


def test_kits_and_cells_match_the_seed_counts() -> None:
    lines = tuple(
        KitLine(
            row["engine_model"],
            Workscope(row["workscope"]),
            row["kit_code"],
            int(row["on_hand"]),
            int(row["quantity"]),
        )
        for row in _rows("shop_kits.csv")
    )
    fan_requests = tuple(
        KitRequest(engine_id, "JT9D-7R4", Workscope.FAN, urgency, 5)
        for urgency, engine_id in enumerate(("JT9D-001", "JT9D-002", "JT9D-003"))
    )
    fan = {claim.engine_id: claim.status for claim in claim_kits(fan_requests, lines)}
    assert fan["JT9D-001"] is KitStatus.READY
    assert fan["JT9D-002"] is KitStatus.READY
    assert fan["JT9D-003"] is KitStatus.SHORT
    hot = claim_kits((KitRequest("JT9D-002", "JT9D-7R4", Workscope.HOT_SECTION, 0, 5),), lines)[0]
    assert hot.status is KitStatus.SHORT
    cells = tuple(
        ShopCell(
            row["cell_id"],
            PlanningSlot(row["planning_slot"]),
            frozenset({row["engine_model"]}),
            row["booked_engine_id"].strip() or None,
        )
        for row in _rows("shop_test_cells.csv")
    )
    assert len({cell.cell_id for cell in cells}) == len(cells)
    over = book_cells(
        (CellRequest("JT9D-009", "JT9D-7R4", PlanningSlot.THIS_SHIFT, Workscope.FAN, 4, 8, 2, 0, 5),),
        cells,
    )[0]
    held = book_cells(
        (CellRequest("JT9D-001", "JT9D-7R4", PlanningSlot.THIS_WEEK, Workscope.FAN, 4, 8, 2, 0, 40),),
        cells,
    )[0]
    assert over.status is CellStatus.OVERSHOOT
    assert held.status is CellStatus.BOOKED
    assert held.cell_id == "CELL-4"
