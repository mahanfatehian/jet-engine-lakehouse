"""Hours and cycles name one planning slot, or the release does not trust the hour column."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from bay_calendar import BookStatus
from parts_lead import PartsStatus
from planning_slot import PlanningSlot, planning_slot
from shop_release import ReleaseReason, decide_release
from slot_agreement import DEFAULT_HOURS_PER_CYCLE, expected_hours, slots_agree
from spare_cover import CoverStatus

REPO = Path(__file__).resolve().parents[2]


def test_the_default_rate_is_the_settings_default() -> None:
    settings = (REPO / "data_science" / "ds_settings.py").read_text(encoding="utf-8")
    assert DEFAULT_HOURS_PER_CYCLE == 2.0
    assert 'FLIGHT_HOURS_PER_CYCLE", 2.0' in settings
    project = (REPO / "analytics" / "dbt_project.yml").read_text(encoding="utf-8")
    assert "FLIGHT_HOURS_PER_CYCLE" in project
    assert "'2.0'" in project


def test_six_cycles_at_the_default_rate_is_still_this_shift() -> None:
    assert expected_hours(6) == 12.0
    assert planning_slot(expected_hours(6)) is PlanningSlot.THIS_SHIFT
    assert slots_agree(12.0, 6.0) is True
    assert slots_agree(12.0, 6.0, hours_per_cycle=2) is True


def test_ten_hours_and_twenty_five_cycles_are_not_the_same_slot() -> None:
    """25 cycles at 2 hours is 50 hours: this week, not this shift."""
    assert expected_hours(25) == 50.0
    assert planning_slot(50.0) is PlanningSlot.THIS_WEEK
    assert slots_agree(10.0, 25.0) is False
    assert slots_agree(50.0, 25.0) is True


def test_a_missing_clock_disagrees_and_does_not_look_like_later() -> None:
    assert slots_agree(None, 10.0) is False
    assert slots_agree(10.0, None) is False
    assert slots_agree(None, None) is False


def test_the_boundary_is_the_planning_slot_boundary() -> None:
    assert slots_agree(12.0, 6.0) is True
    assert slots_agree(12.01, 6.0) is False


def test_a_disagreement_holds_the_pull_the_release_already_defines() -> None:
    held = decide_release(
        removal_action="REMOVE_NEXT_SLOT",
        removal_reason="RUL_WITHIN_HORIZON",
        interval=None,
        cover=CoverStatus.COVERED,
        parts=PartsStatus.READY,
        bay=BookStatus.BOOKED,
        slots_agree=slots_agree(10.0, 25.0),
    )
    released = decide_release(
        removal_action="REMOVE_NEXT_SLOT",
        removal_reason="RUL_WITHIN_HORIZON",
        interval=None,
        cover=CoverStatus.COVERED,
        parts=PartsStatus.READY,
        bay=BookStatus.BOOKED,
        slots_agree=slots_agree(12.0, 6.0),
    )
    assert held.reason is ReleaseReason.SLOT_DISAGREES
    assert released.reason is ReleaseReason.RELEASED


def test_a_bad_rate_or_a_bad_cycle_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="hours_per_cycle"):
        expected_hours(6, hours_per_cycle=0)
    with pytest.raises(ValueError, match="predicted_rul_cycles"):
        slots_agree(12.0, math.nan)
    with pytest.raises(ValueError, match="predicted_rul_hours"):
        slots_agree(-1.0, 6.0)
