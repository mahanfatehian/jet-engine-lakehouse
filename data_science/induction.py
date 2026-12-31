"""Whether a released engine may be inducted on this pass.

``decide_release`` says the wing can give the engine up. Induction still
needs a named workscope, a route that fits the slot, a bay rated for that
workscope, a turnaround that finishes inside the slot, a kit, a current
crew card, and a test cell. An earlier gate wins, including when a later
gate would have been a hold: an engine that cannot arrive is not reported
as an expired rating. Among the crib and the crew, a hold still beats a
defer, so a lapsed card is the reason before a short kit.

The prediction interval and the paging stream are already inside the
release action. This function does not reopen them.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar

from bay_rating import RatingStatus
from crew_rating import CrewStatus
from shop_kit import KitStatus
from shop_release import ReleaseAction, ReleaseReason
from test_cell import CellStatus
from transit import TransitStatus
from workscope import Workscope

# Smaller is more urgent on the induction CSV.
INDUCTION_URGENCY: dict[str, int] = {
    "INDUCT": 0,
    "HOLD": 1,
    "DEFER": 2,
    "WATCH": 3,
    "SKIP": 4,
}


class InductionAction(StrEnum):
    """What the shop may do with a released engine."""

    INDUCT = "INDUCT"
    HOLD = "HOLD"
    DEFER = "DEFER"
    WATCH = "WATCH"
    SKIP = "SKIP"


class InductionReason(StrEnum):
    """Why the induction action was chosen. Stable: the shop CSV filters on it."""

    INDUCTED = "INDUCTED"
    NOT_RELEASED = "NOT_RELEASED"
    NOT_DUE = "NOT_DUE"
    OFF_WING = "OFF_WING"
    UNSPECIFIED_SCOPE = "UNSPECIFIED_SCOPE"
    NO_SLOT = "NO_SLOT"
    NOT_THIS_WEEK = "NOT_THIS_WEEK"
    NO_ROUTE = "NO_ROUTE"
    TRANSIT_MISSES = "TRANSIT_MISSES"
    BAY_UNRATED = "BAY_UNRATED"
    TURNAROUND_OVERSHOOT = "TURNAROUND_OVERSHOOT"
    NO_KIT = "NO_KIT"
    KIT_SHORT = "KIT_SHORT"
    NO_CREW = "NO_CREW"
    CREW_EXPIRED = "CREW_EXPIRED"
    CREW_UNQUALIFIED = "CREW_UNQUALIFIED"
    NO_CELL = "NO_CELL"


@dataclass(frozen=True, slots=True)
class Induction:
    """One engine's induction decision."""

    action: InductionAction
    reason: InductionReason
    release_action: ReleaseAction
    release_reason: ReleaseReason

    @property
    def urgency(self) -> int:
        """0 may come off the wing and onto the stand; 4 is already off wing."""
        return INDUCTION_URGENCY[self.action.value]


def decide_induction(
    *,
    release_action: str,
    release_reason: str,
    workscope: Workscope | None = None,
    transit: TransitStatus | None = None,
    rating: RatingStatus | None = None,
    crew: CrewStatus | None = None,
    kit: KitStatus | None = None,
    cell: CellStatus | None = None,
) -> Induction:
    """Decide whether the shop may induct this engine.

    A release other than ``RELEASE`` does not read the shop gates. A named
    workscope requires every gate. ``UNSPECIFIED`` on a gate that follows a
    named workscope is a caller error, not a hold.

    Raises:
        ValueError: an action, reason, or status is not one this module
        knows, or a released engine is missing a gate.
    """
    action = _enum(ReleaseAction, release_action, "release_action")
    reason = _enum(ReleaseReason, release_reason, "release_reason")
    if action is ReleaseAction.SKIP:
        return _done(InductionAction.SKIP, InductionReason.OFF_WING, action, reason)
    if action is ReleaseAction.WATCH:
        return _done(InductionAction.WATCH, InductionReason.NOT_DUE, action, reason)
    if action is ReleaseAction.HOLD:
        return _done(InductionAction.HOLD, InductionReason.NOT_RELEASED, action, reason)
    if action is ReleaseAction.DEFER:
        return _done(InductionAction.DEFER, InductionReason.NOT_RELEASED, action, reason)
    scope = _workscope(workscope)
    if scope is Workscope.UNSPECIFIED:
        return _done(InductionAction.HOLD, InductionReason.UNSPECIFIED_SCOPE, action, reason)
    return _gates(
        action,
        reason,
        _named(TransitStatus, transit, "transit"),
        _named_scope(RatingStatus, rating, "rating"),
        _named_scope(CrewStatus, crew, "crew"),
        _named_scope(KitStatus, kit, "kit"),
        _named_scope(CellStatus, cell, "cell"),
    )


def _gates(
    action: ReleaseAction,
    reason: ReleaseReason,
    transit: TransitStatus,
    rating: RatingStatus,
    crew: CrewStatus,
    kit: KitStatus,
    cell: CellStatus,
) -> Induction:
    if transit is TransitStatus.NO_SLOT or cell is CellStatus.NO_SLOT:
        return _done(InductionAction.HOLD, InductionReason.NO_SLOT, action, reason)
    if transit is TransitStatus.NOT_THIS_WEEK or cell is CellStatus.NOT_THIS_WEEK:
        return _done(InductionAction.DEFER, InductionReason.NOT_THIS_WEEK, action, reason)
    if transit is TransitStatus.NO_ROUTE:
        return _done(InductionAction.HOLD, InductionReason.NO_ROUTE, action, reason)
    if transit is TransitStatus.MISSES:
        return _done(InductionAction.DEFER, InductionReason.TRANSIT_MISSES, action, reason)
    if transit is not TransitStatus.FITS:
        raise ValueError(f"transit {transit.value} is not an induction gate")
    if rating is RatingStatus.UNRATED:
        return _done(InductionAction.DEFER, InductionReason.BAY_UNRATED, action, reason)
    if rating is not RatingStatus.RATED:
        raise ValueError(f"rating {rating.value} is not an induction gate")
    if cell is CellStatus.OVERSHOOT:
        return _done(InductionAction.DEFER, InductionReason.TURNAROUND_OVERSHOOT, action, reason)
    if kit is KitStatus.NO_KIT:
        return _done(InductionAction.HOLD, InductionReason.NO_KIT, action, reason)
    if crew is CrewStatus.NO_CREW:
        return _done(InductionAction.HOLD, InductionReason.NO_CREW, action, reason)
    if crew is CrewStatus.EXPIRED:
        return _done(InductionAction.HOLD, InductionReason.CREW_EXPIRED, action, reason)
    if kit is KitStatus.SHORT:
        return _done(InductionAction.DEFER, InductionReason.KIT_SHORT, action, reason)
    if crew is CrewStatus.UNQUALIFIED:
        return _done(InductionAction.DEFER, InductionReason.CREW_UNQUALIFIED, action, reason)
    if kit is not KitStatus.READY:
        raise ValueError(f"kit {kit.value} is not an induction gate")
    if crew is not CrewStatus.COVERED:
        raise ValueError(f"crew {crew.value} is not an induction gate")
    if cell is CellStatus.NO_CELL:
        return _done(InductionAction.DEFER, InductionReason.NO_CELL, action, reason)
    if cell is not CellStatus.BOOKED:
        raise ValueError(f"cell {cell.value} is not an induction gate")
    return _done(InductionAction.INDUCT, InductionReason.INDUCTED, action, reason)


def _done(
    action: InductionAction,
    reason: InductionReason,
    release_action: ReleaseAction,
    release_reason: ReleaseReason,
) -> Induction:
    return Induction(
        action=action,
        reason=reason,
        release_action=release_action,
        release_reason=release_reason,
    )


def _workscope(workscope: Workscope | None) -> Workscope:
    if not isinstance(workscope, Workscope):
        raise ValueError(f"workscope must be a Workscope, got {workscope!r}")
    return workscope


def _enum(kind: type[_EnumT], value: str, name: str) -> _EnumT:
    try:
        return kind(value.strip().upper())
    except ValueError as exc:
        known = ", ".join(item.value for item in kind)
        raise ValueError(f"{name} must be one of {known}, got {value!r}") from exc


def _named(kind: type[_EnumT], value: _EnumT | None, name: str) -> _EnumT:
    if value is None:
        raise ValueError(f"{name} is required once the workscope is named")
    if not isinstance(value, kind):
        raise ValueError(f"{name} must be a {kind.__name__}, got {value!r}")
    return value


def _named_scope(kind: type[_EnumT], value: _EnumT | None, name: str) -> _EnumT:
    status = _named(kind, value, name)
    if status.value == "UNSPECIFIED":
        raise ValueError(f"{name} cannot be UNSPECIFIED once the workscope is named")
    return status


_EnumT = TypeVar("_EnumT", bound=StrEnum)
