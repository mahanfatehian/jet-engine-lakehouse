"""CSV the shop takes after decide_induction, without reordering columns.

Rows are sorted by induction urgency (0 may go on the stand), then by the
release urgency when the caller kept it, then by engine id. induction_urgency
in the file is the rank from induction.INDUCTION_URGENCY, not whatever number
the row arrived with, so a stale rank cannot sort an induction behind a hold.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence

from induction import INDUCTION_URGENCY

EXPORT_COLUMNS: tuple[str, ...] = (
    "engine_id",
    "engine_model",
    "induction_action",
    "induction_reason",
    "induction_urgency",
    "release_action",
    "release_reason",
    "release_urgency",
    "planning_slot",
    "workscope",
    "transit_status",
    "bay_id",
    "person_id",
    "kit_status",
    "cell_id",
)

_OPTIONAL = frozenset({"bay_id", "person_id", "cell_id"})


def sort_inductions(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Copy ``rows`` into shop order.

    Raises:
        KeyError: a row is missing a required export column.
        ValueError: ``induction_action`` is not an induction action.
    """
    copied = [_project(row) for row in rows]
    copied.sort(key=_sort_key)
    return copied


def inductions_to_csv(rows: Sequence[Mapping[str, object]]) -> str:
    """UTF-8 CSV with a header and ``\\n`` line endings. Empty input is the header only."""
    ordered = sort_inductions(rows)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=EXPORT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(ordered)
    return buffer.getvalue()


def _project(row: Mapping[str, object]) -> dict[str, object]:
    missing = [column for column in EXPORT_COLUMNS if column not in row and column not in _OPTIONAL]
    if missing:
        raise KeyError(f"induction row missing {', '.join(missing)}")
    action = str(row["induction_action"])
    if action not in INDUCTION_URGENCY:
        known = ", ".join(INDUCTION_URGENCY)
        raise ValueError(f"induction_action must be one of {known}, got {action!r}")
    projected: dict[str, object] = {column: row[column] for column in EXPORT_COLUMNS if column in row}
    projected["induction_urgency"] = INDUCTION_URGENCY[action]
    projected["bay_id"] = row.get("bay_id") or ""
    projected["person_id"] = row.get("person_id") or ""
    projected["cell_id"] = row.get("cell_id") or ""
    if "release_urgency" not in projected:
        raise KeyError("induction row missing release_urgency")
    return projected


def _sort_key(row: Mapping[str, object]) -> tuple[int, int, str]:
    urgency = int(row["induction_urgency"])  # type: ignore[arg-type]
    release = row.get("release_urgency")
    release_urgency = 0 if release is None else int(release)  # type: ignore[arg-type]
    return urgency, release_urgency, str(row["engine_id"])
