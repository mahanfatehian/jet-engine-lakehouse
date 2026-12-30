"""The shop-release mart emits the resource decisions shop_release.decide_release emits."""

from __future__ import annotations

from pathlib import Path

from planning_slot import DAY_HOURS, SHIFT_HOURS, WEEK_HOURS
from shop_release import RELEASE_URGENCY, ReleaseAction, ReleaseReason

REPO = Path(__file__).resolve().parents[2]
MACRO = (REPO / "analytics" / "macros" / "shop_release.sql").read_text(encoding="utf-8")
SQL = (REPO / "analytics" / "models" / "gold" / "rpt_shop_release.sql").read_text(encoding="utf-8")

RESOURCE_REASONS = (
    "OFF_WING",
    "HELD_BY_PLAN",
    "NOT_DUE",
    "SLOT_DISAGREES",
    "NO_BOM",
    "NO_SLOT",
    "NO_SPARE",
    "PARTS_LATE",
    "PARTS_WAITING",
    "NOT_THIS_WEEK",
    "NO_BAY",
    "PLAN_NOT_DUE",
    "RELEASED",
)


def _reason_macro() -> str:
    start = MACRO.index("{% macro shop_release_reason")
    end = MACRO.index("endmacro %}", start)
    return MACRO[start:end]


def test_every_release_action_and_resource_reason_is_in_the_macro() -> None:
    for action in ReleaseAction:
        assert f"'{action.value}'" in MACRO
    reason_macro = _reason_macro()
    for reason in RESOURCE_REASONS:
        assert reason in {item.value for item in ReleaseReason}
        assert f"'{reason}'" in reason_macro


def test_resource_reasons_stay_in_the_decision_order() -> None:
    reason_macro = _reason_macro()
    positions = [reason_macro.index(f"'{reason}'") for reason in RESOURCE_REASONS]
    assert positions == sorted(positions)


def test_urgency_ranks_match_the_release_queue() -> None:
    for action, rank in RELEASE_URGENCY.items():
        assert f"'{action}', {rank}" in MACRO


def test_slot_boundaries_match_the_planning_slot() -> None:
    assert f"<= {SHIFT_HOURS:.0f}" in MACRO
    assert f"<= {DAY_HOURS:.0f}" in MACRO
    assert f"<= {WEEK_HOURS:.0f}" in MACRO
    assert "> 12" in MACRO
    assert "> 24" in MACRO
    assert "> 168" in MACRO


def test_the_mart_joins_the_removal_plan_to_the_shop_seeds() -> None:
    compact = " ".join(SQL.split())
    assert "ref('rpt_engine_removal_plan')" in compact
    assert "ref('spare_units')" in compact
    assert "ref('shop_parts')" in compact
    assert "ref('shop_bays')" in compact
    assert "spare_state = 'ON_SHELF'" in compact
    assert "booked_engine_id = ''" in compact
    assert "NOT_REQUIRED" in compact


def test_the_mart_does_not_invent_an_interval_or_a_stream_page() -> None:
    """Those gates live in decide_release. A board that queried them here would be wrong."""
    assert "INTERVAL_TOO_WIDE" not in MACRO
    assert "INTERVAL_CROSSES" not in MACRO
    assert "STREAM_PAGE" not in SQL
    assert "INTERVAL_TOO_WIDE" not in SQL
