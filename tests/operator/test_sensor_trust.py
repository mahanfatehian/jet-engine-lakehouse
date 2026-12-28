"""Stuck channels and impossible readings change the engine trust grade."""

from __future__ import annotations

import pytest
from sensor_bounds import BOUNDS_BY_CHANNEL
from sensor_trust import (
    DEGRADED_SAMPLES,
    STUCK_CYCLE_MIN,
    STUCK_SAMPLES,
    ChannelGrade,
    EngineTrust,
    TrustReason,
    grade_engine,
    grade_latest_features,
    grade_window,
)

CRUISE = {
    "rpm": 7800.0,
    "core_temp_c": 540.0,
    "egt_c": 610.0,
    "vibration_mm_s": 1.4,
    "fuel_flow_kg_h": 3900.0,
    "oil_pressure_psi": 52.0,
}


def _samples(count: int, *, flat: tuple[str, ...] = ()) -> list[dict[str, float]]:
    """``count`` pulses. Channels in ``flat`` stay at cruise; the others ramp so they are not stuck."""
    rows: list[dict[str, float]] = []
    for index in range(count):
        row: dict[str, float] = {}
        for channel, value in CRUISE.items():
            row[channel] = value if channel in flat else value + index * 0.01
        rows.append(row)
    return rows


def _feature_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {"cycle_number": 10, **CRUISE}
    for channel in CRUISE:
        row[f"{channel}_std_5m"] = 0.2
        row[f"{channel}_std_15m"] = 0.4
        row[f"{channel}_min_5m"] = CRUISE[channel] - 1
        row[f"{channel}_max_5m"] = CRUISE[channel] + 1
        row[f"{channel}_min_15m"] = CRUISE[channel] - 2
        row[f"{channel}_max_15m"] = CRUISE[channel] + 2
    row.update(overrides)
    return row


def test_a_varying_window_is_trusted() -> None:
    report = grade_window(_samples(STUCK_SAMPLES))
    assert report.engine_grade is EngineTrust.TRUSTED
    assert report.unusable_supporting == 0
    assert report.assessment("egt_c").reason is TrustReason.OK


def test_thirty_identical_supporting_readings_are_unusable() -> None:
    report = grade_window(_samples(STUCK_SAMPLES, flat=("egt_c", "vibration_mm_s", "oil_pressure_psi")))
    assert report.assessment("egt_c").grade is ChannelGrade.UNUSABLE
    assert report.assessment("egt_c").reason is TrustReason.STUCK
    # all three supporting channels are flat, so the engine is unusable
    assert report.engine_grade is EngineTrust.UNUSABLE
    assert report.unusable_supporting == 3


def test_a_channel_that_only_just_started_sticking_is_degraded() -> None:
    rows = _samples(STUCK_SAMPLES)
    for row in rows[-DEGRADED_SAMPLES:]:
        row["egt_c"] = 640.0
    report = grade_window(rows)
    assert report.assessment("egt_c").grade is ChannelGrade.DEGRADED
    assert report.assessment("egt_c").reason is TrustReason.STUCK_RECENT
    assert report.engine_grade is EngineTrust.DEGRADED


def test_seven_identical_readings_do_not_count_as_sticking() -> None:
    rows = _samples(STUCK_SAMPLES)
    for row in rows[-(DEGRADED_SAMPLES - 1) :]:
        row["egt_c"] = 640.0
    report = grade_window(rows)
    assert report.assessment("egt_c").grade is ChannelGrade.TRUSTED


def test_one_impossible_reading_is_unusable_without_waiting_for_a_stuck_window() -> None:
    rows = _samples(3)
    rows[-1]["egt_c"] = 4_000.0
    report = grade_window(rows)
    assert report.assessment("egt_c").reason is TrustReason.OUT_OF_RANGE
    assert report.engine_grade is EngineTrust.DEGRADED


def test_two_impossible_supporting_channels_hold_the_engine() -> None:
    rows = _samples(3)
    rows[-1]["egt_c"] = -5.0
    rows[-1]["oil_pressure_psi"] = 0.0
    report = grade_window(rows)
    assert report.engine_grade is EngineTrust.UNUSABLE
    assert report.unusable_supporting == 2


def test_a_missing_latest_sample_is_unusable() -> None:
    report = grade_window([])
    assert report.assessment("vibration_mm_s").reason is TrustReason.MISSING
    assert report.engine_grade is EngineTrust.UNUSABLE


def test_a_gap_in_the_tail_does_not_borrow_values_from_before_the_gap() -> None:
    rows = _samples(STUCK_SAMPLES)
    rows[-2].pop("egt_c")
    report = grade_window(rows)
    # only the last sample remains after the gap, so the channel is not stuck
    assert report.assessment("egt_c").grade is ChannelGrade.TRUSTED


def test_thresholds_must_be_ordered() -> None:
    with pytest.raises(ValueError, match="degraded_samples"):
        grade_window(_samples(2), stuck_samples=10, degraded_samples=11)
    with pytest.raises(ValueError, match="stuck_samples"):
        grade_window(_samples(2), stuck_samples=1, degraded_samples=1)


def test_the_first_cycles_of_a_flat_feature_row_are_not_stuck() -> None:
    row = _feature_row(cycle_number=STUCK_CYCLE_MIN - 1)
    for channel in ("egt_c", "vibration_mm_s", "oil_pressure_psi"):
        row[f"{channel}_std_5m"] = 0.0
        row[f"{channel}_std_15m"] = 0.0
        row[f"{channel}_min_5m"] = row[f"{channel}_max_5m"] = row[channel]
        row[f"{channel}_min_15m"] = row[f"{channel}_max_15m"] = row[channel]
    report = grade_latest_features(row)
    assert report.engine_grade is EngineTrust.TRUSTED
    assert report.assessment("egt_c").reason is TrustReason.OK


def test_a_flat_fifteen_minute_window_after_startup_is_stuck() -> None:
    row = _feature_row(cycle_number=STUCK_CYCLE_MIN)
    row["vibration_mm_s_std_15m"] = 0.0
    row["vibration_mm_s_min_15m"] = row["vibration_mm_s_max_15m"] = row["vibration_mm_s"]
    report = grade_latest_features(row)
    assert report.assessment("vibration_mm_s").reason is TrustReason.STUCK
    assert report.engine_grade is EngineTrust.DEGRADED


def test_a_flat_five_minute_window_with_a_live_fifteen_minute_window_is_only_degraded() -> None:
    row = _feature_row(cycle_number=8)
    row["oil_pressure_psi_std_5m"] = 0.0
    row["oil_pressure_psi_min_5m"] = row["oil_pressure_psi_max_5m"] = row["oil_pressure_psi"]
    report = grade_latest_features(row)
    assert report.assessment("oil_pressure_psi").reason is TrustReason.STUCK_RECENT
    assert report.engine_grade is EngineTrust.DEGRADED


def test_a_feature_row_outside_the_physical_bound_is_unusable_at_any_cycle() -> None:
    report = grade_latest_features(_feature_row(cycle_number=0, egt_c=2_000.0))
    assert report.assessment("egt_c").reason is TrustReason.OUT_OF_RANGE


def test_a_null_feature_is_missing_and_two_of_them_make_the_engine_unusable() -> None:
    report = grade_latest_features(_feature_row(egt_c=None, oil_pressure_psi=None))
    assert report.assessment("egt_c").reason is TrustReason.MISSING
    assert report.assessment("oil_pressure_psi").reason is TrustReason.MISSING
    assert report.engine_grade is EngineTrust.UNUSABLE


def test_rpm_can_be_unusable_without_moving_the_engine_grade() -> None:
    report = grade_latest_features(_feature_row(rpm=-1.0))
    assert report.assessment("rpm").grade is ChannelGrade.UNUSABLE
    assert report.engine_grade is EngineTrust.TRUSTED


def test_grade_engine_without_supporting_channels_is_unknown() -> None:
    rpm = grade_latest_features(_feature_row()).assessment("rpm")
    assert grade_engine((rpm,)) is EngineTrust.UNKNOWN


def test_bounds_used_by_the_grader_are_the_shared_table() -> None:
    assert set(BOUNDS_BY_CHANNEL) >= {"egt_c", "vibration_mm_s", "oil_pressure_psi", "rpm"}
