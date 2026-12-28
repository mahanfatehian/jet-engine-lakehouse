"""Stream SLO budgets in the mart match streaming/lag_slo.py."""

from __future__ import annotations

from pathlib import Path

from lag_slo import (
    BATCH_PAGE_MS,
    CDC_PAGE_RECORDS,
    CDC_WARN_RECORDS,
    HF_PAGE_RECORDS,
    HF_QUERIES,
    HF_WARN_RECORDS,
)

REPO = Path(__file__).resolve().parents[2]
SQL = (REPO / "analytics" / "models" / "gold" / "rpt_stream_slo.sql").read_text(encoding="utf-8")


def test_record_budgets_and_the_batch_page_match_the_python_slo() -> None:
    compact = " ".join(SQL.split())
    assert f"'CDC', {CDC_WARN_RECORDS}, {HF_WARN_RECORDS}" in compact
    assert f"'CDC', {CDC_PAGE_RECORDS}, {HF_PAGE_RECORDS}" in compact
    assert f"batch_duration_ms >= {BATCH_PAGE_MS}" in compact


def test_every_hf_query_is_named_and_the_source_is_ops_stream_progress() -> None:
    for name in HF_QUERIES:
        assert f"'{name}'" in SQL
    assert "source('engine_raw', 'ops_stream_progress')" in SQL
    assert "clickhouse_raw" in SQL
