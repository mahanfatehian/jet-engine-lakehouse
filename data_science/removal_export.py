"""CSV the shop can take from rpt_engine_removal_plan without reordering columns.

Rows are sorted by removal_urgency (0 is the next slot), then by aged RUL
(missing RUL last), then by engine_id. The header is EXPORT_COLUMNS and does
not follow the dict order of a row.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence

from planning_slot import planning_slot

EXPORT_COLUMNS: tuple[str, ...] = (
    "engine_id",
    "engine_model",
    "removal_action",
    "removal_reason",
    "removal_urgency",
    "operational_status",
    "sensor_trust",
    "risk_band_adjusted",
    "predicted_rul_cycles_adjusted",
    "predicted_rul_hours_adjusted",
    "horizon_cycles",
    "planning_slot",
)


def sort_plans(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Copy ``rows`` into shop order.

    Raises:
        KeyError: a row is missing an export column.
    """
    copied = [_project(row) for row in rows]
    copied.sort(key=_sort_key)
    return copied


def plans_to_csv(rows: Sequence[Mapping[str, object]]) -> str:
    """UTF-8 CSV with a header and ``\\n`` line endings. Empty input is the header only."""
    ordered = sort_plans(rows)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=EXPORT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(ordered)
    return buffer.getvalue()


def _project(row: Mapping[str, object]) -> dict[str, object]:
    required = [column for column in EXPORT_COLUMNS if column != "planning_slot"]
    missing = [column for column in required if column not in row]
    if missing:
        raise KeyError(f"removal plan row missing {', '.join(missing)}")
    projected: dict[str, object] = {column: row[column] for column in required}
    hours = row["predicted_rul_hours_adjusted"]
    projected["planning_slot"] = planning_slot(None if hours is None else float(hours)).value  # type: ignore[arg-type]
    return projected


def _sort_key(row: Mapping[str, object]) -> tuple[int, int, float, str]:
    urgency = int(row["removal_urgency"])  # type: ignore[arg-type]
    rul = row["predicted_rul_cycles_adjusted"]
    missing_rul = rul is None
    rul_value = float("inf") if missing_rul else float(rul)  # type: ignore[arg-type]
    return urgency, int(missing_rul), rul_value, str(row["engine_id"])
