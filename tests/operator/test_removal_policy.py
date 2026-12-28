"""Removal actions: off-wing engines, untrusted telemetry, and the two RUL windows."""

from __future__ import annotations

import math

import pytest
from removal_policy import (
    DEFAULT_HORIZON_CYCLES,
    RemovalAction,
    RemovalReason,
    plan_removal,
)

HORIZON = DEFAULT_HORIZON_CYCLES


def _plan(**overrides: object) -> object:
    fields: dict[str, object] = {
        "operational_status": "HEALTHY",
        "predicted_rul_cycles_adjusted": 80.0,
        "risk_band_adjusted": "LOW",
        "is_telemetry_stale": False,
        "horizon_cycles": HORIZON,
        "prediction_age_seconds": 30.0,
    }
    fields.update(overrides)
    return plan_removal(**fields)  # type: ignore[arg-type]


def test_default_horizon_matches_the_rul_contract() -> None:
    assert DEFAULT_HORIZON_CYCLES == 25


def test_failure_and_maintenance_are_not_a_removal_even_when_the_number_is_due() -> None:
    for status in ("FAILURE", "failure", " MAINTENANCE_RESET "):
        plan = _plan(
            operational_status=status,
            predicted_rul_cycles_adjusted=0.0,
            risk_band_adjusted="HIGH",
            is_telemetry_stale=True,
        )
        assert plan.action is RemovalAction.NOT_IN_SERVICE
        assert plan.reason is RemovalReason.ALREADY_DOWN
        assert plan.urgency == 4


def test_stale_telemetry_holds_before_a_low_rul_is_acted_on() -> None:
    plan = _plan(predicted_rul_cycles_adjusted=1.0, risk_band_adjusted="HIGH", is_telemetry_stale=True)
    assert plan.action is RemovalAction.HOLD_UNTRUSTED
    assert plan.reason is RemovalReason.STALE_TELEMETRY
    assert plan.predicted_rul_cycles_adjusted == 1.0


@pytest.mark.parametrize("rul", [None, math.nan, math.inf, -math.inf])
def test_a_missing_or_non_finite_prediction_holds(rul: float | None) -> None:
    plan = _plan(predicted_rul_cycles_adjusted=rul, risk_band_adjusted="HIGH")
    assert plan.action is RemovalAction.HOLD_UNTRUSTED
    assert plan.reason is RemovalReason.NO_PREDICTION
    assert plan.predicted_rul_cycles_adjusted is None


def test_rul_inside_the_horizon_is_the_next_slot_even_if_the_band_is_low() -> None:
    plan = _plan(predicted_rul_cycles_adjusted=10.0, risk_band_adjusted="LOW")
    assert plan.action is RemovalAction.REMOVE_NEXT_SLOT
    assert plan.reason is RemovalReason.RUL_WITHIN_HORIZON
    assert plan.urgency == 0


def test_horizon_boundary_is_inclusive() -> None:
    on_horizon = _plan(predicted_rul_cycles_adjusted=float(HORIZON), risk_band_adjusted="LOW")
    just_outside = _plan(predicted_rul_cycles_adjusted=float(HORIZON) + 0.1, risk_band_adjusted="LOW")
    assert on_horizon.reason is RemovalReason.RUL_WITHIN_HORIZON
    assert just_outside.action is RemovalAction.PLAN_REMOVAL
    assert just_outside.reason is RemovalReason.RUL_WITHIN_TWICE_HORIZON


def test_high_band_above_the_horizon_still_removes() -> None:
    """The failure probability can say HIGH while aged cycles are still above the horizon."""
    plan = _plan(predicted_rul_cycles_adjusted=40.0, risk_band_adjusted="HIGH")
    assert plan.action is RemovalAction.REMOVE_NEXT_SLOT
    assert plan.reason is RemovalReason.HIGH_RISK_BAND


def test_twice_horizon_plans_a_removal_and_the_boundary_is_inclusive() -> None:
    planned = _plan(predicted_rul_cycles_adjusted=float(2 * HORIZON), risk_band_adjusted="LOW")
    clear = _plan(predicted_rul_cycles_adjusted=float(2 * HORIZON) + 0.1, risk_band_adjusted="LOW")
    assert planned.action is RemovalAction.PLAN_REMOVAL
    assert planned.reason is RemovalReason.RUL_WITHIN_TWICE_HORIZON
    assert clear.action is RemovalAction.CONTINUE
    assert clear.reason is RemovalReason.OUTSIDE_PLANNING_WINDOW


def test_medium_band_beyond_twice_the_horizon_still_plans() -> None:
    plan = _plan(predicted_rul_cycles_adjusted=90.0, risk_band_adjusted=" medium ")
    assert plan.action is RemovalAction.PLAN_REMOVAL
    assert plan.reason is RemovalReason.MEDIUM_RISK_BAND
    assert plan.risk_band_adjusted == "MEDIUM"


def test_negative_rul_is_already_due() -> None:
    plan = _plan(predicted_rul_cycles_adjusted=-3.0, risk_band_adjusted="LOW")
    assert plan.predicted_rul_cycles_adjusted == 0.0
    assert plan.reason is RemovalReason.RUL_WITHIN_HORIZON


def test_unknown_status_with_a_long_rul_continues() -> None:
    plan = _plan(operational_status="UNKNOWN", predicted_rul_cycles_adjusted=200.0, risk_band_adjusted=None)
    assert plan.action is RemovalAction.CONTINUE
    assert plan.risk_band_adjusted is None


def test_horizon_below_one_is_rejected() -> None:
    with pytest.raises(ValueError, match="horizon_cycles"):
        _plan(horizon_cycles=0)


def test_a_fresh_prediction_at_the_age_budget_still_removes() -> None:
    plan = _plan(predicted_rul_cycles_adjusted=4.0, prediction_age_seconds=900.0)
    assert plan.action is RemovalAction.REMOVE_NEXT_SLOT
    assert plan.reason is RemovalReason.RUL_WITHIN_HORIZON


@pytest.mark.parametrize("age", [None, 900.1, -1.0, math.nan])
def test_a_stale_or_undated_prediction_holds_even_when_rul_is_due(age: float | None) -> None:
    plan = _plan(predicted_rul_cycles_adjusted=1.0, risk_band_adjusted="HIGH", prediction_age_seconds=age)
    assert plan.action is RemovalAction.HOLD_UNTRUSTED
    assert plan.reason is RemovalReason.STALE_PREDICTION
    assert plan.predicted_rul_cycles_adjusted == 1.0


def test_stale_telemetry_wins_over_a_stale_prediction() -> None:
    plan = _plan(is_telemetry_stale=True, prediction_age_seconds=10_000.0, predicted_rul_cycles_adjusted=1.0)
    assert plan.reason is RemovalReason.STALE_TELEMETRY


def test_an_off_wing_engine_is_not_reported_as_a_stale_prediction() -> None:
    plan = _plan(operational_status="FAILURE", prediction_age_seconds=None, predicted_rul_cycles_adjusted=1.0)
    assert plan.reason is RemovalReason.ALREADY_DOWN


def test_negative_prediction_age_budget_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_prediction_age_seconds"):
        _plan(max_prediction_age_seconds=-1.0)


def test_unusable_sensors_hold_a_removal_that_the_rul_would_schedule() -> None:
    plan = _plan(predicted_rul_cycles_adjusted=2.0, risk_band_adjusted="HIGH", sensor_trust="UNUSABLE")
    assert plan.action is RemovalAction.HOLD_UNTRUSTED
    assert plan.reason is RemovalReason.SENSORS_UNUSABLE


def test_degraded_sensors_downgrade_the_next_slot_to_a_plan() -> None:
    plan = _plan(predicted_rul_cycles_adjusted=2.0, sensor_trust=" degraded ")
    assert plan.action is RemovalAction.PLAN_REMOVAL
    assert plan.reason is RemovalReason.SENSORS_DEGRADED
    assert plan.urgency == 1


def test_degraded_sensors_do_not_invent_a_plan_for_a_healthy_engine() -> None:
    plan = _plan(predicted_rul_cycles_adjusted=200.0, risk_band_adjusted="LOW", sensor_trust="DEGRADED")
    assert plan.action is RemovalAction.CONTINUE
    assert plan.reason is RemovalReason.OUTSIDE_PLANNING_WINDOW


def test_unknown_sensor_trust_does_not_change_the_rul_action() -> None:
    for grade in (None, "UNKNOWN", "TRUSTED"):
        plan = _plan(predicted_rul_cycles_adjusted=2.0, sensor_trust=grade)
        assert plan.reason is RemovalReason.RUL_WITHIN_HORIZON


def test_stale_telemetry_is_reported_before_unusable_sensors() -> None:
    plan = _plan(is_telemetry_stale=True, predicted_rul_cycles_adjusted=1.0, sensor_trust="UNUSABLE")
    assert plan.reason is RemovalReason.STALE_TELEMETRY


def test_an_unknown_sensor_grade_is_rejected() -> None:
    with pytest.raises(ValueError, match="sensor_trust"):
        _plan(sensor_trust="BROKEN")


def test_urgency_orders_the_shop_queue() -> None:
    remove = _plan(predicted_rul_cycles_adjusted=1.0)
    plan = _plan(predicted_rul_cycles_adjusted=40.0, risk_band_adjusted="LOW")
    hold = _plan(is_telemetry_stale=True)
    keep = _plan(predicted_rul_cycles_adjusted=200.0)
    down = _plan(operational_status="FAILURE")
    assert [item.urgency for item in (remove, plan, hold, keep, down)] == [0, 1, 2, 3, 4]
