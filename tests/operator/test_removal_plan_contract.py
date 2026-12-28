"""The removal mart emits every action and reason the Python policy can, at the same age budget."""

from __future__ import annotations

from pathlib import Path

from removal_policy import (
    DEFAULT_MAX_PREDICTION_AGE_SECONDS,
    URGENCY,
    RemovalAction,
    RemovalReason,
)

REPO = Path(__file__).resolve().parents[2]
MACRO = (REPO / "analytics" / "macros" / "removal.sql").read_text(encoding="utf-8")
SQL = (REPO / "analytics" / "models" / "gold" / "rpt_engine_removal_plan.sql").read_text(encoding="utf-8")


def test_every_action_and_reason_is_in_the_macro() -> None:
    for action in RemovalAction:
        assert f"'{action.value}'" in MACRO
    for reason in RemovalReason:
        assert f"'{reason.value}'" in MACRO


def test_urgency_ranks_match_the_shop_queue() -> None:
    for action, rank in URGENCY.items():
        assert f"'{action}', {rank}" in MACRO


def test_the_prediction_age_budget_matches_the_policy() -> None:
    assert f"> {DEFAULT_MAX_PREDICTION_AGE_SECONDS:.1f}" in MACRO
    assert DEFAULT_MAX_PREDICTION_AGE_SECONDS == 900.0


def test_the_mart_joins_the_board_to_sensor_trust_and_treats_a_miss_as_unknown() -> None:
    compact = " ".join(SQL.split())
    assert "ref('fct_engine_health_status')" in compact
    assert "ref('int_latest_sensor_trust')" in compact
    assert "coalesce(trust.engine_trust, 'UNKNOWN')" in compact
    assert "positive_int_var('rul_failure_horizon_cycles')" in compact
