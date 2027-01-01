"""The dispatch CSV keeps the columns in order and rewrites a stale urgency."""

from __future__ import annotations

import pytest
from dispatch_export import EXPORT_COLUMNS, dispatches_to_csv, sort_dispatches


def _row(engine_id: str, action: str = "DISPATCH", reason: str = "DISPATCHED") -> dict[str, object]:
    return {
        "engine_id": engine_id,
        "engine_model": "JT9D-7R4",
        "dispatch_action": action,
        "dispatch_reason": reason,
        "dispatch_urgency": 9,
        "workscope": "FAN",
        "claimed_spare": "SP-JT9D-01",
        "preservation_status": "FRESH",
        "install_status": "HUNG",
        "ground_status": "ACCEPTED",
        "oil_status": "CLEAN",
        "llp_status": "NOT_REQUIRED",
        "logbook_status": "COMPLETE",
    }


def test_the_header_is_the_export_contract_and_an_empty_queue_is_only_that() -> None:
    text = dispatches_to_csv(())
    assert text == ",".join(EXPORT_COLUMNS) + "\n"
    assert EXPORT_COLUMNS.index("dispatch_action") < EXPORT_COLUMNS.index("preservation_status")
    assert "claimed_spare" in EXPORT_COLUMNS
    assert "logbook_status" in EXPORT_COLUMNS
    assert "watch_action" not in EXPORT_COLUMNS


def test_a_stale_urgency_is_rewritten_and_a_dispatch_sorts_ahead_of_a_hold() -> None:
    rows = sort_dispatches(
        (
            _row("GE90-201", "DEFER", "NOT_INSTALLED"),
            _row("JT9D-002", "HOLD", "PRESERVATION_EXPIRED"),
            _row("JT9D-001", "DISPATCH", "DISPATCHED"),
            _row("CFM56-104", "DEFER", "NOT_INSTALLED"),
        )
    )
    assert [row["engine_id"] for row in rows] == ["JT9D-001", "JT9D-002", "CFM56-104", "GE90-201"]
    assert rows[0]["dispatch_urgency"] == 0
    assert rows[1]["dispatch_urgency"] == 1
    assert rows[2]["dispatch_urgency"] == 2
    text = dispatches_to_csv(rows)
    assert text.splitlines()[1].startswith("JT9D-001,JT9D-7R4,DISPATCH,DISPATCHED,0,")
    assert "\r\n" not in text


def test_a_missing_column_and_a_bad_action_are_rejected() -> None:
    with pytest.raises(KeyError, match="logbook_status"):
        sort_dispatches(({"engine_id": "JT9D-001", "dispatch_action": "DISPATCH"},))
    with pytest.raises(ValueError, match="dispatch_action"):
        sort_dispatches(({**_row("JT9D-001"), "dispatch_action": "RETURN"},))
