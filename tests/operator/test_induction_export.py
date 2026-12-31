"""The induction CSV keeps the columns in order and rewrites a stale urgency."""

from __future__ import annotations

import pytest
from induction_export import EXPORT_COLUMNS, inductions_to_csv, sort_inductions


def _row(
    engine_id: str,
    action: str = "INDUCT",
    reason: str = "INDUCTED",
    release_urgency: int = 0,
) -> dict[str, object]:
    return {
        "engine_id": engine_id,
        "engine_model": "JT9D-7R4",
        "induction_action": action,
        "induction_reason": reason,
        "induction_urgency": 9,
        "release_action": "RELEASE",
        "release_reason": "RELEASED",
        "release_urgency": release_urgency,
        "planning_slot": "THIS_SHIFT",
        "workscope": "FAN",
        "transit_status": "FITS",
        "bay_id": "BAY-1" if action == "INDUCT" else "",
        "person_id": "CREW-1" if action == "INDUCT" else "",
        "kit_status": "READY",
        "cell_id": "CELL-1" if action == "INDUCT" else "",
    }


def test_the_header_is_the_export_contract_and_an_empty_queue_is_only_that() -> None:
    text = inductions_to_csv(())
    assert text == ",".join(EXPORT_COLUMNS) + "\n"
    assert EXPORT_COLUMNS.index("induction_action") < EXPORT_COLUMNS.index("release_action")
    assert "workscope" in EXPORT_COLUMNS
    assert "person_id" in EXPORT_COLUMNS
    assert "cell_id" in EXPORT_COLUMNS


def test_a_stale_urgency_is_rewritten_and_an_induction_sorts_ahead_of_a_hold() -> None:
    rows = sort_inductions(
        (
            _row("GE90-201", "DEFER", "TRANSIT_MISSES", release_urgency=0),
            _row("JT9D-002", "HOLD", "NO_ROUTE", release_urgency=0),
            _row("JT9D-001", "INDUCT", "INDUCTED", release_urgency=0),
            _row("CFM56-104", "DEFER", "NO_CELL", release_urgency=1),
        )
    )
    assert [row["engine_id"] for row in rows] == ["JT9D-001", "JT9D-002", "GE90-201", "CFM56-104"]
    assert rows[0]["induction_urgency"] == 0
    assert rows[1]["induction_urgency"] == 1
    assert rows[2]["induction_urgency"] == 2
    text = inductions_to_csv(rows)
    assert text.splitlines()[1].startswith("JT9D-001,JT9D-7R4,INDUCT,INDUCTED,0,")
    assert "\r\n" not in text


def test_a_missing_person_is_an_empty_field_and_a_bad_action_is_rejected() -> None:
    row = _row("JT9D-001", "HOLD", "CREW_EXPIRED")
    del row["person_id"]
    del row["cell_id"]
    del row["bay_id"]
    exported = sort_inductions((row,))[0]
    assert exported["person_id"] == ""
    assert exported["cell_id"] == ""
    assert exported["bay_id"] == ""
    with pytest.raises(KeyError, match="planning_slot"):
        sort_inductions(({"engine_id": "JT9D-001", "induction_action": "INDUCT"},))
    with pytest.raises(ValueError, match="induction_action"):
        sort_inductions(({**_row("JT9D-001"), "induction_action": "SCRAP"},))
