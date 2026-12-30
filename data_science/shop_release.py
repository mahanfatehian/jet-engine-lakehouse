"""Whether the shop may pull an engine on this planning pass.

``rpt_engine_removal_plan`` says the number is due. A release still needs a
prediction interval that sits inside the horizon, a spare serial, parts that
are on hand, and a bay open in the planning slot. A paging stream or a hold
on the removal plan stops the release before any of those are considered:
a logistics success must not launder an untrusted number.

The SQL mart transcribes the resource gates (spare, parts, bay) and the plan
action. The interval, the stream page, and a later hours-versus-cycles check
are applied here, which is what the shop CSV writes.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar

from bay_calendar import BookStatus
from parts_lead import PartsStatus
from removal_policy import RemovalAction, RemovalReason
from rul_interval import IntervalSupport
from spare_cover import CoverStatus

# Smaller is more urgent on the release CSV. Not a column of the removal mart.
RELEASE_URGENCY: dict[str, int] = {
    "RELEASE": 0,
    "HOLD": 1,
    "DEFER": 2,
    "WATCH": 3,
    "SKIP": 4,
}


class ReleaseAction(StrEnum):
    """What the planner may do with this engine on this pass."""

    RELEASE = "RELEASE"
    DEFER = "DEFER"
    HOLD = "HOLD"
    WATCH = "WATCH"
    SKIP = "SKIP"


class ReleaseReason(StrEnum):
    """Why the release action was chosen. Stable: the shop CSV filters on it."""

    RELEASED = "RELEASED"
    PLAN_NOT_DUE = "PLAN_NOT_DUE"
    NOT_DUE = "NOT_DUE"
    OFF_WING = "OFF_WING"
    HELD_BY_PLAN = "HELD_BY_PLAN"
    STREAM_PAGE = "STREAM_PAGE"
    SLOT_DISAGREES = "SLOT_DISAGREES"
    INTERVAL_TOO_WIDE = "INTERVAL_TOO_WIDE"
    INTERVAL_CROSSES = "INTERVAL_CROSSES"
    INTERVAL_OUTSIDE = "INTERVAL_OUTSIDE"
    NO_BOM = "NO_BOM"
    NO_SLOT = "NO_SLOT"
    NO_SPARE = "NO_SPARE"
    PARTS_LATE = "PARTS_LATE"
    PARTS_WAITING = "PARTS_WAITING"
    NOT_THIS_WEEK = "NOT_THIS_WEEK"
    NO_BAY = "NO_BAY"


@dataclass(frozen=True, slots=True)
class ShopRelease:
    """One engine's release decision."""

    action: ReleaseAction
    reason: ReleaseReason
    removal_action: RemovalAction
    removal_reason: RemovalReason

    @property
    def urgency(self) -> int:
        """0 may leave the wing; 4 is already off wing."""
        return RELEASE_URGENCY[self.action.value]


def decide_release(
    *,
    removal_action: str,
    removal_reason: str,
    interval: IntervalSupport | None = None,
    cover: CoverStatus | None = None,
    parts: PartsStatus | None = None,
    bay: BookStatus | None = None,
    stream_paging: bool = False,
    slots_agree: bool | None = None,
) -> ShopRelease:
    """Decide whether the shop may pull this engine.

    ``interval`` None skips the interval gate (the caller has no bounds).
    ``slots_agree`` None skips the hours-versus-cycles gate. False holds a
    next-slot pull and defers a plan. A removal or a plan must still name a
    spare, a bill of materials, and a bay; ``NOT_REQUIRED`` is refused there.

    Raises:
        ValueError: an action, reason, or resource status is not one this
        module knows, or a removal is missing a resource status.
    """
    action = _enum(RemovalAction, removal_action, "removal_action")
    reason = _enum(RemovalReason, removal_reason, "removal_reason")
    if action is RemovalAction.NOT_IN_SERVICE:
        return _done(ReleaseAction.SKIP, ReleaseReason.OFF_WING, action, reason)
    if action is RemovalAction.HOLD_UNTRUSTED:
        return _done(ReleaseAction.HOLD, ReleaseReason.HELD_BY_PLAN, action, reason)
    if action is RemovalAction.CONTINUE:
        return _done(ReleaseAction.WATCH, ReleaseReason.NOT_DUE, action, reason)
    cover_status = _resource(CoverStatus, cover, "cover")
    parts_status = _resource(PartsStatus, parts, "parts")
    bay_status = _resource(BookStatus, bay, "bay")
    if cover_status is CoverStatus.NOT_REQUIRED:
        raise ValueError("a removal cannot have spare cover NOT_REQUIRED")
    if bay_status is BookStatus.NOT_REQUIRED:
        raise ValueError("a removal cannot have bay status NOT_REQUIRED")
    if stream_paging:
        return _done(ReleaseAction.HOLD, ReleaseReason.STREAM_PAGE, action, reason)
    if slots_agree is False:
        if action is RemovalAction.REMOVE_NEXT_SLOT:
            return _done(ReleaseAction.HOLD, ReleaseReason.SLOT_DISAGREES, action, reason)
        return _done(ReleaseAction.DEFER, ReleaseReason.SLOT_DISAGREES, action, reason)
    gated = _interval_gate(action, reason, interval)
    if gated is not None:
        return gated
    return _resources(action, reason, cover_status, parts_status, bay_status)


def _resources(
    action: RemovalAction,
    reason: RemovalReason,
    cover: CoverStatus,
    parts: PartsStatus,
    bay: BookStatus,
) -> ShopRelease:
    if parts is PartsStatus.NO_BOM:
        return _done(ReleaseAction.HOLD, ReleaseReason.NO_BOM, action, reason)
    if parts is PartsStatus.NO_SLOT or bay is BookStatus.NO_SLOT:
        return _done(ReleaseAction.HOLD, ReleaseReason.NO_SLOT, action, reason)
    if cover is CoverStatus.SHORT:
        return _done(ReleaseAction.DEFER, ReleaseReason.NO_SPARE, action, reason)
    if parts is PartsStatus.LATE:
        return _done(ReleaseAction.DEFER, ReleaseReason.PARTS_LATE, action, reason)
    if parts is PartsStatus.WAITING:
        return _done(ReleaseAction.DEFER, ReleaseReason.PARTS_WAITING, action, reason)
    if bay is BookStatus.NOT_THIS_WEEK:
        return _done(ReleaseAction.DEFER, ReleaseReason.NOT_THIS_WEEK, action, reason)
    if bay is BookStatus.NO_BAY:
        return _done(ReleaseAction.DEFER, ReleaseReason.NO_BAY, action, reason)
    if action is RemovalAction.PLAN_REMOVAL:
        return _done(ReleaseAction.DEFER, ReleaseReason.PLAN_NOT_DUE, action, reason)
    return _done(ReleaseAction.RELEASE, ReleaseReason.RELEASED, action, reason)


def _interval_gate(
    action: RemovalAction,
    reason: RemovalReason,
    interval: IntervalSupport | None,
) -> ShopRelease | None:
    if interval is None:
        return None
    if not isinstance(interval, IntervalSupport):
        raise ValueError(f"interval must be an IntervalSupport, got {interval!r}")
    if interval is IntervalSupport.TOO_WIDE:
        return _done(ReleaseAction.HOLD, ReleaseReason.INTERVAL_TOO_WIDE, action, reason)
    if interval is IntervalSupport.CROSSES:
        return _done(ReleaseAction.DEFER, ReleaseReason.INTERVAL_CROSSES, action, reason)
    if interval is IntervalSupport.OUTSIDE:
        return _done(ReleaseAction.DEFER, ReleaseReason.INTERVAL_OUTSIDE, action, reason)
    if interval is IntervalSupport.INSIDE:
        return None
    raise ValueError(f"interval {interval.value} is not a release gate")


def _done(
    action: ReleaseAction,
    reason: ReleaseReason,
    removal_action: RemovalAction,
    removal_reason: RemovalReason,
) -> ShopRelease:
    return ShopRelease(
        action=action,
        reason=reason,
        removal_action=removal_action,
        removal_reason=removal_reason,
    )


def _enum(kind: type[_EnumT], value: str, name: str) -> _EnumT:
    try:
        return kind(value.strip().upper())
    except ValueError as exc:
        known = ", ".join(item.value for item in kind)
        raise ValueError(f"{name} must be one of {known}, got {value!r}") from exc


def _resource(kind: type[_EnumT], value: _EnumT | None, name: str) -> _EnumT:
    if value is None:
        raise ValueError(f"{name} is required for a removal or a plan")
    if not isinstance(value, kind):
        raise ValueError(f"{name} must be a {kind.__name__}, got {value!r}")
    return value


_EnumT = TypeVar("_EnumT", bound=StrEnum)
