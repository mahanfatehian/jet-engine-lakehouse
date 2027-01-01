"""CSV the operator takes after decide_dispatch, without reordering columns.

Rows are sorted by dispatch urgency (0 may leave), then by engine id.
dispatch_urgency in the file is the rank from dispatch_release.DISPATCH_URGENCY,
not whatever number the row arrived with, so a stale rank cannot sort a
dispatch behind a hold.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence

from dispatch_release import DISPATCH_URGENCY

EXPORT_COLUMNS: tuple[str, ...] = (
    "engine_id",
    "engine_model",
    "dispatch_action",
    "dispatch_reason",
    "dispatch_urgency",
    "workscope",
    "claimed_spare",
    "preservation_status",
    "install_status",
    "ground_status",
    "oil_status",
    "llp_status",
    "logbook_status",
)


def sort_dispatches(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Copy ``rows`` into operator order.

    Raises:
        KeyError: a row is missing an export column.
        ValueError: ``dispatch_action`` is not a dispatch action.
    """
    copied = [_project(row) for row in rows]
    copied.sort(key=_sort_key)
    return copied


def dispatches_to_csv(rows: Sequence[Mapping[str, object]]) -> str:
    """UTF-8 CSV with a header and ``\\n`` line endings. Empty input is the header only."""
    ordered = sort_dispatches(rows)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=EXPORT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(ordered)
    return buffer.getvalue()


def _project(row: Mapping[str, object]) -> dict[str, object]:
    missing = [column for column in EXPORT_COLUMNS if column not in row]
    if missing:
        raise KeyError(f"dispatch row missing {', '.join(missing)}")
    action = str(row["dispatch_action"])
    if action not in DISPATCH_URGENCY:
        known = ", ".join(DISPATCH_URGENCY)
        raise ValueError(f"dispatch_action must be one of {known}, got {action!r}")
    projected = {column: row[column] for column in EXPORT_COLUMNS}
    projected["dispatch_urgency"] = DISPATCH_URGENCY[action]
    return projected


def _sort_key(row: Mapping[str, object]) -> tuple[int, str]:
    urgency = int(row["dispatch_urgency"])  # type: ignore[arg-type]
    return urgency, str(row["engine_id"])
