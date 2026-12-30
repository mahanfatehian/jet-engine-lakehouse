"""Shop release: an untrusted plan, a paging stream, or a missing spare does not pull."""

from __future__ import annotations

import pytest
from bay_calendar import BookStatus
from parts_lead import PartsStatus
from removal_policy import RemovalAction, RemovalReason
from rul_interval import IntervalSupport
from shop_release import ReleaseAction, ReleaseReason, decide_release
from spare_cover import CoverStatus


def _release(**overrides: object) -> object:
    fields: dict[str, object] = {
        "removal_action": "REMOVE_NEXT_SLOT",
        "removal_reason": "RUL_WITHIN_HORIZON",
        "interval": IntervalSupport.INSIDE,
        "cover": CoverStatus.COVERED,
        "parts": PartsStatus.READY,
        "bay": BookStatus.BOOKED,
        "stream_paging": False,
    }
    fields.update(overrides)
    return decide_release(**fields)  # type: ignore[arg-type]


def test_a_trusted_next_slot_with_a_spare_parts_and_a_bay_is_released() -> None:
    decision = _release()
    assert decision.action is ReleaseAction.RELEASE
    assert decision.reason is ReleaseReason.RELEASED
    assert decision.urgency == 0
    assert decision.removal_action is RemovalAction.REMOVE_NEXT_SLOT


def test_the_plan_hold_and_an_off_wing_engine_ignore_a_full_shelf() -> None:
    held = _release(
        removal_action="HOLD_UNTRUSTED",
        removal_reason="STALE_TELEMETRY",
        cover=CoverStatus.COVERED,
    )
    off_wing = _release(
        removal_action="not_in_service",
        removal_reason="already_down",
        cover=None,
        parts=None,
        bay=None,
    )
    watching = _release(
        removal_action="CONTINUE",
        removal_reason="OUTSIDE_PLANNING_WINDOW",
        stream_paging=True,
    )
    assert held.action is ReleaseAction.HOLD
    assert held.reason is ReleaseReason.HELD_BY_PLAN
    assert held.removal_reason is RemovalReason.STALE_TELEMETRY
    assert off_wing.action is ReleaseAction.SKIP
    assert off_wing.reason is ReleaseReason.OFF_WING
    assert watching.action is ReleaseAction.WATCH
    assert watching.reason is ReleaseReason.NOT_DUE


def test_a_paging_stream_holds_before_the_interval_or_the_shelf() -> None:
    decision = _release(stream_paging=True, interval=IntervalSupport.TOO_WIDE, cover=CoverStatus.SHORT)
    assert decision.action is ReleaseAction.HOLD
    assert decision.reason is ReleaseReason.STREAM_PAGE
    assert decision.urgency == 1


def test_interval_gates_block_a_pull_before_logistics() -> None:
    wide = _release(interval=IntervalSupport.TOO_WIDE, cover=CoverStatus.SHORT)
    crosses = _release(interval=IntervalSupport.CROSSES)
    outside = _release(interval=IntervalSupport.OUTSIDE)
    assert wide.reason is ReleaseReason.INTERVAL_TOO_WIDE
    assert wide.action is ReleaseAction.HOLD
    assert crosses.reason is ReleaseReason.INTERVAL_CROSSES
    assert crosses.action is ReleaseAction.DEFER
    assert outside.reason is ReleaseReason.INTERVAL_OUTSIDE


def test_missing_bounds_do_not_block_when_the_caller_has_no_interval() -> None:
    decision = _release(interval=None)
    assert decision.reason is ReleaseReason.RELEASED


def test_resource_gates_run_after_the_interval_and_a_hold_beats_a_defer() -> None:
    no_bom = _release(parts=PartsStatus.NO_BOM, cover=CoverStatus.SHORT)
    no_slot = _release(bay=BookStatus.NO_SLOT)
    short = _release(cover=CoverStatus.SHORT, parts=PartsStatus.LATE)
    late = _release(parts=PartsStatus.LATE)
    waiting = _release(parts=PartsStatus.WAITING)
    no_bay = _release(bay=BookStatus.NO_BAY)
    later = _release(bay=BookStatus.NOT_THIS_WEEK)
    assert no_bom.reason is ReleaseReason.NO_BOM
    assert no_bom.action is ReleaseAction.HOLD
    assert no_slot.reason is ReleaseReason.NO_SLOT
    assert short.reason is ReleaseReason.NO_SPARE
    assert late.reason is ReleaseReason.PARTS_LATE
    assert waiting.reason is ReleaseReason.PARTS_WAITING
    assert no_bay.reason is ReleaseReason.NO_BAY
    assert later.reason is ReleaseReason.NOT_THIS_WEEK
    assert short.urgency == 2


def test_a_plan_with_every_resource_is_still_not_a_release() -> None:
    ready = _release(removal_action="PLAN_REMOVAL", removal_reason="RUL_WITHIN_TWICE_HORIZON")
    short = _release(
        removal_action="PLAN_REMOVAL",
        removal_reason="MEDIUM_RISK_BAND",
        cover=CoverStatus.SHORT,
    )
    assert ready.action is ReleaseAction.DEFER
    assert ready.reason is ReleaseReason.PLAN_NOT_DUE
    assert short.reason is ReleaseReason.NO_SPARE


def test_a_disagreed_clock_holds_a_pull_and_defers_a_plan() -> None:
    pull = _release(slots_agree=False)
    plan = _release(removal_action="PLAN_REMOVAL", removal_reason="MEDIUM_RISK_BAND", slots_agree=False)
    agreed = _release(slots_agree=True)
    assert pull.reason is ReleaseReason.SLOT_DISAGREES
    assert pull.action is ReleaseAction.HOLD
    assert plan.reason is ReleaseReason.SLOT_DISAGREES
    assert plan.action is ReleaseAction.DEFER
    assert agreed.reason is ReleaseReason.RELEASED


def test_a_removal_must_name_its_resources() -> None:
    with pytest.raises(ValueError, match="cover is required"):
        _release(cover=None)
    with pytest.raises(ValueError, match="NOT_REQUIRED"):
        _release(cover=CoverStatus.NOT_REQUIRED)
    with pytest.raises(ValueError, match="removal_action"):
        _release(removal_action="SCRAP")
    with pytest.raises(ValueError, match="interval"):
        _release(interval="INSIDE")
