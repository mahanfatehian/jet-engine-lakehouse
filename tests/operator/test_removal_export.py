"""The shop CSV is stable: urgency, then cycles left, then engine id."""

from __future__ import annotations

import pytest
from removal_export import EXPORT_COLUMNS, plans_to_csv, sort_plans


def _row(engine: str, urgency: int, rul: float | None, action: str = "CONTINUE") -> dict[str, object]:
    return {
        "engine_id": engine,
        "engine_model": "JT9D-7R4",
        "removal_action": action,
        "removal_reason": "OUTSIDE_PLANNING_WINDOW",
        "removal_urgency": urgency,
        "operational_status": "HEALTHY",
        "sensor_trust": "TRUSTED",
        "risk_band_adjusted": "LOW",
        "predicted_rul_cycles_adjusted": rul,
        "predicted_rul_hours_adjusted": None if rul is None else rul * 2,
        "horizon_cycles": 25,
        "ignored": "not exported",
    }


def test_the_queue_is_urgency_then_rul_then_engine_id() -> None:
    rows = sort_plans(
        [
            _row("GE90-202", 0, 12.0, "REMOVE_NEXT_SLOT"),
            _row("JT9D-001", 0, 4.0, "REMOVE_NEXT_SLOT"),
            _row("CFM56-010", 1, None, "PLAN_REMOVAL"),
            _row("JT9D-002", 0, None, "REMOVE_NEXT_SLOT"),
            _row("GE90-201", 3, 40.0),
        ]
    )
    assert [row["engine_id"] for row in rows] == [
        "JT9D-001",
        "GE90-202",
        "JT9D-002",
        "CFM56-010",
        "GE90-201",
    ]


def test_csv_header_is_the_contract_and_extra_keys_are_dropped() -> None:
    text = plans_to_csv([_row("JT9D-001", 3, 80.0)])
    header, body = text.split("\n", 1)
    assert header.split(",") == list(EXPORT_COLUMNS)
    assert "ignored" not in text
    assert body.startswith("JT9D-001,JT9D-7R4,CONTINUE,")
    assert body.rstrip("\n").endswith(",THIS_WEEK")
    assert text.endswith("\n")
    assert "\r" not in text


def test_a_missing_hour_count_is_an_unknown_slot() -> None:
    text = plans_to_csv([_row("JT9D-001", 2, None, "HOLD_UNTRUSTED")])
    assert text.split("\n")[1].endswith(",UNKNOWN")


def test_an_empty_queue_is_the_header_only() -> None:
    assert plans_to_csv([]) == ",".join(EXPORT_COLUMNS) + "\n"


def test_a_row_missing_a_column_is_rejected() -> None:
    broken = _row("JT9D-001", 0, 1.0)
    del broken["sensor_trust"]
    with pytest.raises(KeyError, match="sensor_trust"):
        sort_plans([broken])
