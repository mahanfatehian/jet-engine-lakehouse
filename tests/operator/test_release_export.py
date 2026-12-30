"""The shop CSV keeps the release columns in order and rewrites a stale urgency."""

from __future__ import annotations

import pytest
from release_export import EXPORT_COLUMNS, releases_to_csv, sort_releases


def _row(
    engine_id: str,
    action: str = "RELEASE",
    reason: str = "RELEASED",
    removal_urgency: int = 0,
) -> dict[str, object]:
    return {
        "engine_id": engine_id,
        "engine_model": "JT9D-7R4",
        "release_action": action,
        "release_reason": reason,
        "release_urgency": 9,
        "removal_action": "REMOVE_NEXT_SLOT",
        "removal_reason": "RUL_WITHIN_HORIZON",
        "removal_urgency": removal_urgency,
        "planning_slot": "THIS_SHIFT",
        "claimed_serial": "SP-JT9D-01" if action == "RELEASE" else "",
        "parts_status": "READY",
        "bay_id": "BAY-1" if action == "RELEASE" else "",
    }


def test_the_header_is_the_export_contract_and_an_empty_queue_is_only_that() -> None:
    text = releases_to_csv(())
    assert text == ",".join(EXPORT_COLUMNS) + "\n"
    assert "release_urgency" in EXPORT_COLUMNS
    assert EXPORT_COLUMNS.index("release_action") < EXPORT_COLUMNS.index("removal_action")


def test_a_stale_urgency_is_rewritten_and_a_hold_sorts_ahead_of_a_defer() -> None:
    rows = sort_releases(
        (
            _row("GE90-201", "DEFER", "NO_SPARE", removal_urgency=0),
            _row("JT9D-002", "HOLD", "STREAM_PAGE", removal_urgency=0),
            _row("JT9D-001", "RELEASE", "RELEASED", removal_urgency=0),
            _row("CFM56-104", "DEFER", "PARTS_LATE", removal_urgency=1),
        )
    )
    assert [row["engine_id"] for row in rows] == ["JT9D-001", "JT9D-002", "GE90-201", "CFM56-104"]
    assert rows[0]["release_urgency"] == 0
    assert rows[1]["release_urgency"] == 1
    assert rows[2]["release_urgency"] == 2
    text = releases_to_csv(rows)
    assert text.splitlines()[1].startswith("JT9D-001,JT9D-7R4,RELEASE,RELEASED,0,")
    assert "\r\n" not in text


def test_a_missing_serial_is_an_empty_field_and_a_bad_action_is_rejected() -> None:
    row = _row("JT9D-001", "HOLD", "NO_BOM")
    del row["claimed_serial"]
    del row["bay_id"]
    exported = sort_releases((row,))[0]
    assert exported["claimed_serial"] == ""
    assert exported["bay_id"] == ""
    with pytest.raises(KeyError, match="planning_slot"):
        sort_releases(({"engine_id": "JT9D-001", "release_action": "RELEASE"},))
    with pytest.raises(ValueError, match="release_action"):
        sort_releases(({**_row("JT9D-001"), "release_action": "SCRAP"},))
