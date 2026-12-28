"""The sensor-trust mart uses the same bounds, grades and stuck-cycle rule as the Python grader."""

from __future__ import annotations

from pathlib import Path

from sensor_bounds import SENSOR_BOUNDS
from sensor_trust import STUCK_CYCLE_MIN, ChannelGrade, TrustReason

REPO = Path(__file__).resolve().parents[2]
SQL = (REPO / "analytics" / "models" / "silver" / "int_latest_sensor_trust.sql").read_text(encoding="utf-8")
MACRO = (REPO / "analytics" / "macros" / "sensor_trust.sql").read_text(encoding="utf-8")
TEXT = SQL + "\n" + MACRO


def test_every_physical_bound_is_inlined_in_the_mart() -> None:
    for bound in SENSOR_BOUNDS:
        assert f"{bound.channel}" in SQL
        assert f"{bound.low:.1f}" in SQL
        assert f"{bound.high:.1f}" in SQL


def test_stuck_windows_start_at_the_same_cycle_as_the_python_grader() -> None:
    assert f"cycle_number >= {STUCK_CYCLE_MIN}" in MACRO


def test_grades_and_reasons_match_the_python_enums() -> None:
    for grade in ChannelGrade:
        assert f"'{grade.value}'" in MACRO
    for reason in TrustReason:
        assert f"'{reason.value}'" in MACRO


def test_the_engine_roll_up_needs_two_unusable_supporting_channels() -> None:
    assert ">= 2" in MACRO
    assert "egt_c_grade" in SQL and "vibration_mm_s_grade" in SQL and "oil_pressure_psi_grade" in SQL


def test_the_mart_reads_the_current_lifecycle_of_the_rolling_features() -> None:
    compact = " ".join(SQL.split())
    assert "ref('int_sensor_rolling_features')" in compact
    assert "ref('int_engine_lifecycles')" in compact
    assert "is_deleted = 0" in compact
    assert "limit 1 by engine_id" in compact
