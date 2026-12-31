"""The turnaround mart emits the decisions induction.decide_induction emits."""

from __future__ import annotations

from pathlib import Path

from induction import INDUCTION_URGENCY, InductionAction, InductionReason
from planning_slot import DAY_HOURS, SHIFT_HOURS, WEEK_HOURS

REPO = Path(__file__).resolve().parents[2]
MACRO = (REPO / "analytics" / "macros" / "shop_turnaround.sql").read_text(encoding="utf-8")
SQL = (REPO / "analytics" / "models" / "gold" / "rpt_shop_turnaround.sql").read_text(encoding="utf-8")

# First occurrence of each reason in induction_reason, which is also the gate order.
REASON_ORDER = (
    "OFF_WING",
    "NOT_DUE",
    "NOT_RELEASED",
    "UNSPECIFIED_SCOPE",
    "NO_SLOT",
    "NOT_THIS_WEEK",
    "NO_ROUTE",
    "TRANSIT_MISSES",
    "BAY_UNRATED",
    "TURNAROUND_OVERSHOOT",
    "NO_KIT",
    "NO_CREW",
    "CREW_EXPIRED",
    "KIT_SHORT",
    "CREW_UNQUALIFIED",
    "NO_CELL",
    "INDUCTED",
)


def _reason_macro() -> str:
    start = MACRO.index("{% macro induction_reason")
    end = MACRO.index("endmacro %}", start)
    return MACRO[start:end]


def test_every_induction_action_and_reason_is_in_the_macro() -> None:
    for action in InductionAction:
        assert f"'{action.value}'" in MACRO
    reason_macro = _reason_macro()
    for reason in InductionReason:
        assert f"'{reason.value}'" in reason_macro
    assert {item.value for item in InductionReason} == set(REASON_ORDER)


def test_reasons_stay_in_the_decision_order() -> None:
    reason_macro = _reason_macro()
    positions = [reason_macro.index(f"'{reason}'") for reason in REASON_ORDER]
    assert positions == sorted(positions)
    assert reason_macro.index("'TRANSIT_MISSES'") < reason_macro.index("'TURNAROUND_OVERSHOOT'")
    assert reason_macro.index("'CREW_EXPIRED'") < reason_macro.index("'KIT_SHORT'")


def test_urgency_ranks_and_slot_boundaries_match_the_modules() -> None:
    for action, rank in INDUCTION_URGENCY.items():
        assert f"'{action}', {rank}" in MACRO
    assert f"> {SHIFT_HOURS:.0f}" in SQL
    assert f"> {DAY_HOURS:.0f}" in SQL
    assert f"> {WEEK_HOURS:.0f}" in SQL


def test_the_mart_joins_the_release_to_the_induction_seeds() -> None:
    compact = " ".join(SQL.split())
    for seed in (
        "rpt_shop_release",
        "shop_jobs",
        "shop_transit",
        "shop_work_standards",
        "shop_bay_ratings",
        "shop_kits",
        "shop_crew",
        "shop_test_cells",
    ):
        assert f"ref('{seed}')" in compact
    assert "booked_engine_id = ''" in compact
    assert "hours_remaining >= standards.standard_hours" in compact
    assert "intDiv(on_hand, quantity)" in compact


def test_the_mart_does_not_preempt_a_bay_or_return_an_engine() -> None:
    """Those decisions need an inducted flag and a test result this table does not store."""
    for token in ("TAKEN", "REFUSED", "TEST_FAILED", "SERIAL_MISMATCH", "SPARE_MISMATCH", "PREEMPT"):
        assert token not in MACRO
        assert token not in SQL
