"""Shop removal action from the aged RUL prediction and the registry status.

``fct_engine_health_status`` ages the model's remaining cycles to the current cycle
and escalates the risk band, but it does not say what the shop should do. This
module is that decision. ``rpt_engine_removal_plan`` transcribes the same rules;
``tests/analytics/test_removal_plan_contract.py`` fails if the SQL drops a literal
this module emits.

HIGH means the failure is inside the horizon (or the failure probability already
said so). MEDIUM means it is inside twice the horizon. A band only ever escalates,
matching the fleet board. FAILURE and MAINTENANCE_RESET are already off wing, so
they are not a removal to schedule. Stale telemetry, a missing prediction, or a
prediction older than the planning budget holds the decision: a number the
platform does not trust must not pull an engine. An engine whose supporting
sensors are unusable is held the same way; a degraded supporting channel
downgrades a next-slot removal to a plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

DEFAULT_HORIZON_CYCLES = 25
# dbt rebuilds features every couple of minutes; a prediction older than this was
# not refreshed by the loop and must not schedule a removal.
DEFAULT_MAX_PREDICTION_AGE_SECONDS = 900.0

# Rank used by the shop export: smaller is more urgent. Not a column of the mart.
URGENCY: dict[str, int] = {
    "REMOVE_NEXT_SLOT": 0,
    "PLAN_REMOVAL": 1,
    "HOLD_UNTRUSTED": 2,
    "CONTINUE": 3,
    "NOT_IN_SERVICE": 4,
}

_DOWN_STATUSES = frozenset({"FAILURE", "MAINTENANCE_RESET"})


class RemovalAction(StrEnum):
    """What the shop should do with this engine on the next planning pass."""

    CONTINUE = "CONTINUE"
    PLAN_REMOVAL = "PLAN_REMOVAL"
    REMOVE_NEXT_SLOT = "REMOVE_NEXT_SLOT"
    HOLD_UNTRUSTED = "HOLD_UNTRUSTED"
    NOT_IN_SERVICE = "NOT_IN_SERVICE"


class RemovalReason(StrEnum):
    """Why the action was chosen. Stable: dashboards and the shop export filter on it."""

    OUTSIDE_PLANNING_WINDOW = "OUTSIDE_PLANNING_WINDOW"
    RUL_WITHIN_TWICE_HORIZON = "RUL_WITHIN_TWICE_HORIZON"
    MEDIUM_RISK_BAND = "MEDIUM_RISK_BAND"
    RUL_WITHIN_HORIZON = "RUL_WITHIN_HORIZON"
    HIGH_RISK_BAND = "HIGH_RISK_BAND"
    NO_PREDICTION = "NO_PREDICTION"
    STALE_TELEMETRY = "STALE_TELEMETRY"
    STALE_PREDICTION = "STALE_PREDICTION"
    SENSORS_UNUSABLE = "SENSORS_UNUSABLE"
    SENSORS_DEGRADED = "SENSORS_DEGRADED"
    ALREADY_DOWN = "ALREADY_DOWN"


@dataclass(frozen=True, slots=True)
class RemovalPlan:
    """One engine's removal decision. ``urgency`` orders the shop queue."""

    action: RemovalAction
    reason: RemovalReason
    horizon_cycles: int
    predicted_rul_cycles_adjusted: float | None
    risk_band_adjusted: str | None

    @property
    def urgency(self) -> int:
        """0 is the next slot; 4 is already off wing."""
        return URGENCY[self.action.value]


def plan_removal(
    *,
    operational_status: str,
    predicted_rul_cycles_adjusted: float | None,
    risk_band_adjusted: str | None,
    is_telemetry_stale: bool,
    horizon_cycles: int = DEFAULT_HORIZON_CYCLES,
    prediction_age_seconds: float | None = None,
    max_prediction_age_seconds: float = DEFAULT_MAX_PREDICTION_AGE_SECONDS,
    sensor_trust: str | None = None,
) -> RemovalPlan:
    """Decide the shop action for one engine.

    ``predicted_rul_cycles_adjusted`` is the board's aged RUL (cycles left as of
    ``current_cycle``), not the raw model output. ``risk_band_adjusted`` is the
    escalated band. ``horizon_cycles`` is the model's failure horizon (default 25,
    ``RUL_FAILURE_HORIZON_CYCLES``). ``prediction_age_seconds`` is the board's
    ``prediction_age_seconds`` (refreshed_at minus predicted_at). ``sensor_trust`` is
    the engine grade from :mod:`sensor_trust` (TRUSTED, DEGRADED, UNUSABLE, UNKNOWN).
    UNKNOWN and a missing grade do not block; UNUSABLE holds; DEGRADED downgrades
    a next-slot removal to a plan so a single bad channel cannot pull the engine.

    Raises:
        ValueError: ``horizon_cycles`` is below 1, the age budget is negative, or
        ``sensor_trust`` is not a known grade.
    """
    if horizon_cycles < 1:
        raise ValueError(f"horizon_cycles must be >= 1, got {horizon_cycles}")
    if max_prediction_age_seconds < 0:
        raise ValueError(f"max_prediction_age_seconds must be >= 0, got {max_prediction_age_seconds}")
    status = operational_status.strip().upper()
    band = _band(risk_band_adjusted)
    rul = _rul(predicted_rul_cycles_adjusted)
    if status in _DOWN_STATUSES:
        return _plan(RemovalAction.NOT_IN_SERVICE, RemovalReason.ALREADY_DOWN, horizon_cycles, rul, band)
    if is_telemetry_stale:
        return _plan(RemovalAction.HOLD_UNTRUSTED, RemovalReason.STALE_TELEMETRY, horizon_cycles, rul, band)
    if rul is None:
        return _plan(RemovalAction.HOLD_UNTRUSTED, RemovalReason.NO_PREDICTION, horizon_cycles, None, band)
    if not _prediction_is_fresh(prediction_age_seconds, max_prediction_age_seconds):
        return _plan(RemovalAction.HOLD_UNTRUSTED, RemovalReason.STALE_PREDICTION, horizon_cycles, rul, band)
    action, reason = _from_rul(rul, band, horizon_cycles)
    action, reason = _apply_sensor_trust(action, reason, sensor_trust)
    return _plan(action, reason, horizon_cycles, rul, band)


def _plan(
    action: RemovalAction,
    reason: RemovalReason,
    horizon_cycles: int,
    rul: float | None,
    band: str | None,
) -> RemovalPlan:
    return RemovalPlan(
        action=action,
        reason=reason,
        horizon_cycles=horizon_cycles,
        predicted_rul_cycles_adjusted=rul,
        risk_band_adjusted=band,
    )


def _band(risk_band_adjusted: str | None) -> str | None:
    if risk_band_adjusted is None:
        return None
    band = risk_band_adjusted.strip().upper()
    return band or None


_SENSOR_GRADES = frozenset({"TRUSTED", "DEGRADED", "UNUSABLE", "UNKNOWN"})


def _apply_sensor_trust(
    action: RemovalAction, reason: RemovalReason, sensor_trust: str | None
) -> tuple[RemovalAction, RemovalReason]:
    """Hold on an unusable engine; downgrade a next-slot removal when a channel is degraded."""
    if sensor_trust is None:
        return action, reason
    grade = sensor_trust.strip().upper()
    if grade not in _SENSOR_GRADES:
        known = ", ".join(sorted(_SENSOR_GRADES))
        raise ValueError(f"sensor_trust must be one of {known}, got {sensor_trust!r}")
    if grade == "UNUSABLE":
        return RemovalAction.HOLD_UNTRUSTED, RemovalReason.SENSORS_UNUSABLE
    if grade == "DEGRADED" and action is RemovalAction.REMOVE_NEXT_SLOT:
        return RemovalAction.PLAN_REMOVAL, RemovalReason.SENSORS_DEGRADED
    return action, reason


def _prediction_is_fresh(age_seconds: float | None, budget_seconds: float) -> bool:
    """True when the score is dated and no older than the budget (a future stamp is not)."""
    if age_seconds is None:
        return False
    age = float(age_seconds)
    if not math.isfinite(age) or age < 0:
        return False
    return age <= budget_seconds


def _rul(value: float | None) -> float | None:
    """Aged RUL as a finite non-negative cycle count, or None when there is no prediction."""
    if value is None:
        return None
    rul = float(value)
    if not math.isfinite(rul):
        return None
    return max(rul, 0.0)


def _from_rul(rul: float, band: str | None, horizon_cycles: int) -> tuple[RemovalAction, RemovalReason]:
    """Action from a trusted RUL. The cycle count wins when it is inside a window."""
    if rul <= horizon_cycles:
        return RemovalAction.REMOVE_NEXT_SLOT, RemovalReason.RUL_WITHIN_HORIZON
    if band == "HIGH":
        return RemovalAction.REMOVE_NEXT_SLOT, RemovalReason.HIGH_RISK_BAND
    if rul <= 2 * horizon_cycles:
        return RemovalAction.PLAN_REMOVAL, RemovalReason.RUL_WITHIN_TWICE_HORIZON
    if band == "MEDIUM":
        return RemovalAction.PLAN_REMOVAL, RemovalReason.MEDIUM_RISK_BAND
    return RemovalAction.CONTINUE, RemovalReason.OUTSIDE_PLANNING_WINDOW
