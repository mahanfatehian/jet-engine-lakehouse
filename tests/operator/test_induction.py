"""Induction: a release is not yet a job, and an earlier gate hides a later one."""

from __future__ import annotations

import pytest
from bay_rating import RatingStatus
from crew_rating import CrewStatus
from induction import INDUCTION_URGENCY, InductionAction, InductionReason, decide_induction
from shop_kit import KitStatus
from shop_release import ReleaseAction, ReleaseReason
from test_cell import CellStatus
from transit import TransitStatus
from workscope import Workscope


def _induct(**overrides: object) -> object:
    fields: dict[str, object] = {
        "release_action": "RELEASE",
        "release_reason": "RELEASED",
        "workscope": Workscope.FAN,
        "transit": TransitStatus.FITS,
        "rating": RatingStatus.RATED,
        "crew": CrewStatus.COVERED,
        "kit": KitStatus.READY,
        "cell": CellStatus.BOOKED,
    }
    fields.update(overrides)
    return decide_induction(**fields)  # type: ignore[arg-type]


def test_a_released_engine_with_every_gate_is_inducted() -> None:
    decision = _induct()
    assert decision.action is InductionAction.INDUCT
    assert decision.reason is InductionReason.INDUCTED
    assert decision.urgency == 0
    assert decision.release_action is ReleaseAction.RELEASE
    assert decision.release_reason is ReleaseReason.RELEASED
    assert INDUCTION_URGENCY["INDUCT"] < INDUCTION_URGENCY["HOLD"] < INDUCTION_URGENCY["DEFER"]


def test_a_release_that_is_not_a_release_does_not_read_the_shop() -> None:
    held = _induct(release_action="HOLD", release_reason="HELD_BY_PLAN", workscope=None, transit=None)
    deferred = _induct(release_action="defer", release_reason="no_spare", crew=None, kit=None, cell=None)
    watching = _induct(release_action="WATCH", release_reason="NOT_DUE")
    off_wing = _induct(release_action="SKIP", release_reason="OFF_WING", rating=None)
    assert held.action is InductionAction.HOLD
    assert held.reason is InductionReason.NOT_RELEASED
    assert held.release_reason is ReleaseReason.HELD_BY_PLAN
    assert deferred.action is InductionAction.DEFER
    assert deferred.reason is InductionReason.NOT_RELEASED
    assert watching.action is InductionAction.WATCH
    assert watching.reason is InductionReason.NOT_DUE
    assert off_wing.action is InductionAction.SKIP
    assert off_wing.reason is InductionReason.OFF_WING
    assert off_wing.urgency == 4


def test_an_unnamed_job_holds_before_anyone_looks_at_the_route() -> None:
    decision = _induct(
        workscope=Workscope.UNSPECIFIED,
        transit=None,
        rating=None,
        crew=None,
        kit=None,
        cell=None,
    )
    assert decision.action is InductionAction.HOLD
    assert decision.reason is InductionReason.UNSPECIFIED_SCOPE
    with pytest.raises(ValueError, match="workscope"):
        _induct(workscope=None)
    with pytest.raises(ValueError, match="transit"):
        _induct(transit=None)
    with pytest.raises(ValueError, match="rating cannot be UNSPECIFIED"):
        _induct(rating=RatingStatus.UNSPECIFIED)


def test_the_route_and_the_bay_are_decided_before_the_turnaround() -> None:
    no_slot = _induct(transit=TransitStatus.NO_SLOT, cell=CellStatus.OVERSHOOT)
    later = _induct(transit=TransitStatus.NOT_THIS_WEEK, crew=CrewStatus.EXPIRED)
    no_route = _induct(transit=TransitStatus.NO_ROUTE, cell=CellStatus.OVERSHOOT, crew=CrewStatus.EXPIRED)
    misses = _induct(transit=TransitStatus.MISSES, kit=KitStatus.NO_KIT, crew=CrewStatus.EXPIRED)
    unrated = _induct(rating=RatingStatus.UNRATED, cell=CellStatus.OVERSHOOT)
    overshoot = _induct(cell=CellStatus.OVERSHOOT, kit=KitStatus.NO_KIT)
    assert no_slot.reason is InductionReason.NO_SLOT
    assert no_slot.action is InductionAction.HOLD
    assert later.reason is InductionReason.NOT_THIS_WEEK
    assert later.action is InductionAction.DEFER
    assert no_route.reason is InductionReason.NO_ROUTE
    assert misses.reason is InductionReason.TRANSIT_MISSES
    assert unrated.reason is InductionReason.BAY_UNRATED
    assert overshoot.reason is InductionReason.TURNAROUND_OVERSHOOT
    assert overshoot.urgency == 2


def test_a_hold_on_the_crew_beats_a_short_kit_and_a_missing_cell_is_last() -> None:
    no_kit = _induct(kit=KitStatus.NO_KIT, crew=CrewStatus.EXPIRED)
    no_crew = _induct(crew=CrewStatus.NO_CREW, kit=KitStatus.SHORT)
    expired = _induct(crew=CrewStatus.EXPIRED, kit=KitStatus.SHORT)
    short = _induct(kit=KitStatus.SHORT)
    unqualified = _induct(crew=CrewStatus.UNQUALIFIED)
    no_cell = _induct(cell=CellStatus.NO_CELL)
    assert no_kit.reason is InductionReason.NO_KIT
    assert no_kit.action is InductionAction.HOLD
    assert no_crew.reason is InductionReason.NO_CREW
    assert expired.reason is InductionReason.CREW_EXPIRED
    assert expired.action is InductionAction.HOLD
    assert short.reason is InductionReason.KIT_SHORT
    assert unqualified.reason is InductionReason.CREW_UNQUALIFIED
    assert no_cell.reason is InductionReason.NO_CELL
    assert no_cell.action is InductionAction.DEFER
