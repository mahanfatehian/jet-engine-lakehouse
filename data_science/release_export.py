"""CSV the shop takes after decide_release, without reordering columns.

Rows are sorted by release urgency (0 may leave the wing), then by the removal
urgency when the caller kept it, then by engine id. release_urgency in the file
is the rank from shop_release.RELEASE_URGENCY, not whatever number the row
arrived with, so a stale rank cannot sort a release behind a hold.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence

from shop_release import RELEASE_URGENCY

EXPORT_COLUMNS: tuple[str, ...] = (
    "engine_id",
    "engine_model",
    "release_action",
    "release_reason",
    "release_urgency",
    "removal_action",
    "removal_reason",
    "removal_urgency",
    "planning_slot",
    "claimed_serial",
    "parts_status",
    "bay_id",
)

_OPTIONAL = frozenset({"claimed_serial", "bay_id"})


def sort_releases(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Copy ``rows`` into shop order.

    Raises:
        KeyError: a row is missing a required export column.
        ValueError: ``release_action`` is not a release action.
    """
    copied = [_project(row) for row in rows]
    copied.sort(key=_sort_key)
    return copied


def releases_to_csv(rows: Sequence[Mapping[str, object]]) -> str:
    """UTF-8 CSV with a header and ``\\n`` line endings. Empty input is the header only."""
    ordered = sort_releases(rows)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=EXPORT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(ordered)
    return buffer.getvalue()


def _project(row: Mapping[str, object]) -> dict[str, object]:
    missing = [column for column in EXPORT_COLUMNS if column not in row and column not in _OPTIONAL]
    if missing:
        raise KeyError(f"shop release row missing {', '.join(missing)}")
    action = str(row["release_action"])
    if action not in RELEASE_URGENCY:
        known = ", ".join(RELEASE_URGENCY)
        raise ValueError(f"release_action must be one of {known}, got {action!r}")
    projected: dict[str, object] = {column: row[column] for column in EXPORT_COLUMNS if column in row}
    projected["release_urgency"] = RELEASE_URGENCY[action]
    projected["claimed_serial"] = row.get("claimed_serial") or ""
    projected["bay_id"] = row.get("bay_id") or ""
    if "removal_urgency" not in projected:
        raise KeyError("shop release row missing removal_urgency")
    return projected


def _sort_key(row: Mapping[str, object]) -> tuple[int, int, str]:
    urgency = int(row["release_urgency"])  # type: ignore[arg-type]
    removal = row.get("removal_urgency")
    removal_urgency = 0 if removal is None else int(removal)  # type: ignore[arg-type]
    return urgency, removal_urgency, str(row["engine_id"])
