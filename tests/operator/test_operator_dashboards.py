"""Provisioned dashboards stay valid JSON, keep unique uids, and name the marts they chart."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
DASHBOARDS = REPO / "infrastructure" / "grafana" / "dashboards"
EXPOSURES = REPO / "analytics" / "models" / "exposures.yml"


def _boards() -> dict[str, dict]:
    boards = {}
    for path in sorted(DASHBOARDS.glob("*.json")):
        boards[path.name] = json.loads(path.read_text(encoding="utf-8"))
    return boards


def _sql(board: dict) -> str:
    chunks: list[str] = []
    for panel in board["panels"]:
        for query in panel.get("targets", []):
            chunks.append(query.get("rawSql", ""))
    return "\n".join(chunks)


def test_uids_are_unique_and_every_board_is_in_the_lakehouse_folder_tag() -> None:
    boards = _boards()
    assert len(boards) == 9
    uids = [board["uid"] for board in boards.values()]
    assert len(uids) == len(set(uids))
    for board in boards.values():
        assert "jet-engine-lakehouse" in board["tags"]
        assert board["schemaVersion"] >= 30


def test_removal_planning_reads_the_shop_queue() -> None:
    board = _boards()["removal-planning.json"]
    assert board["uid"] == "jet-engine-removal-planning"
    sql = _sql(board)
    assert "rpt_engine_removal_plan" in sql
    for action in ("REMOVE_NEXT_SLOT", "PLAN_REMOVAL", "HOLD_UNTRUSTED", "NOT_IN_SERVICE"):
        assert action in sql
    assert "ORDER BY removal_urgency" in sql


def test_shop_release_reads_the_release_mart() -> None:
    board = _boards()["shop-release.json"]
    assert board["uid"] == "jet-engine-shop-release"
    assert board["title"] == "Shop Release"
    sql = _sql(board)
    assert "rpt_shop_release" in sql
    for action in ("RELEASE", "HOLD", "DEFER"):
        assert action in sql
    assert "ORDER BY release_urgency" in sql
    assert "INTERVAL_TOO_WIDE" not in sql
    assert "STREAM_PAGE" not in sql


def test_shop_turnaround_reads_the_induction_mart() -> None:
    board = _boards()["shop-turnaround.json"]
    assert board["uid"] == "jet-engine-shop-turnaround"
    assert board["title"] == "Shop Turnaround"
    sql = _sql(board)
    assert "rpt_shop_turnaround" in sql
    for action in ("INDUCT", "HOLD", "DEFER"):
        assert action in sql
    for reason in ("UNSPECIFIED_SCOPE", "TRANSIT_MISSES", "TURNAROUND_OVERSHOOT"):
        assert reason in sql
    assert "ORDER BY induction_urgency" in sql
    assert "TEST_FAILED" not in sql
    assert "TAKEN" not in sql


def test_stream_health_reads_the_slo_and_the_reason_codes() -> None:
    board = _boards()["stream-health.json"]
    assert board["uid"] == "jet-engine-stream-health"
    sql = _sql(board)
    assert "rpt_stream_slo" in sql
    assert "rpt_dead_letter_reasons" in sql
    assert "UNCLASSIFIED" in sql
    assert "lag_severity = 'PAGE'" in sql


def test_exposures_name_both_boards_and_their_marts() -> None:
    document = yaml.safe_load(EXPOSURES.read_text(encoding="utf-8"))
    by_name = {item["name"]: item for item in document["exposures"]}
    removal = by_name["removal_planning_dashboard"]
    stream = by_name["stream_health_dashboard"]
    shop = by_name["shop_release_dashboard"]
    turnaround = by_name["shop_turnaround_dashboard"]
    assert removal["url"].endswith("/d/jet-engine-removal-planning")
    assert "ref('rpt_engine_removal_plan')" in removal["depends_on"]
    assert stream["url"].endswith("/d/jet-engine-stream-health")
    assert "ref('rpt_stream_slo')" in stream["depends_on"]
    assert "ref('rpt_dead_letter_reasons')" in stream["depends_on"]
    assert shop["url"].endswith("/d/jet-engine-shop-release")
    assert "ref('rpt_shop_release')" in shop["depends_on"]
    assert turnaround["url"].endswith("/d/jet-engine-shop-turnaround")
    assert "ref('rpt_shop_turnaround')" in turnaround["depends_on"]
    dashboards = [item for item in document["exposures"] if item["type"] == "dashboard"]
    assert len(dashboards) == len(_boards())
