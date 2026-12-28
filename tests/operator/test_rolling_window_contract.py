"""The dbt rolling frame partitions by lifecycle, so a repair cannot leak into the next one."""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MACRO = REPO / "analytics" / "macros" / "rolling_features.sql"
MODEL = REPO / "analytics" / "models" / "silver" / "int_sensor_rolling_features.sql"


def _compact(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").split())


def test_time_range_window_partitions_by_engine_and_lifecycle() -> None:
    sql = _compact(MACRO)
    assert re.search(
        r"macro time_range_window\(seconds\).*partition by engine_id, lifecycle_id "
        r"order by event_epoch_s range between \{\{ seconds \}\} preceding and current row",
        sql,
    )


def test_row_order_window_breaks_ties_with_telemetry_id_inside_the_lifecycle() -> None:
    sql = _compact(MACRO)
    assert re.search(
        r"macro row_order_window\(frame\).*partition by engine_id, lifecycle_id "
        r"order by event_epoch_s, telemetry_id",
        sql,
    )


def test_the_feature_model_uses_those_frames_for_both_windows() -> None:
    sql = _compact(MODEL)
    assert "time_range_window(window.seconds)" in sql
    assert "row_order_window(" in sql
    assert "w_{{ window.label }}" in (
        REPO / "analytics" / "models" / "silver" / "int_sensor_rolling_features.sql"
    ).read_text(encoding="utf-8")
