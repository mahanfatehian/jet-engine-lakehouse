"""CDC and HF queries page on different record budgets; a long batch pages on its own."""

from __future__ import annotations

import pytest
from lag_slo import (
    BATCH_PAGE_MS,
    CDC_PAGE_RECORDS,
    CDC_WARN_RECORDS,
    HF_PAGE_RECORDS,
    HF_WARN_RECORDS,
    LagSeverity,
    QueryFamily,
    lag_severity,
    query_family,
    stream_severity,
)


def test_known_queries_land_in_their_family() -> None:
    assert query_family("clickhouse_raw") is QueryFamily.CDC
    assert query_family("bronze_engine_telemetry") is QueryFamily.CDC
    assert query_family("silver_engine_status_registry") is QueryFamily.CDC
    assert query_family("clickhouse_hf_features") is QueryFamily.HF
    assert query_family("bronze_engine_sensor_frames") is QueryFamily.HF
    assert query_family("silver_engine_hf_features") is QueryFamily.HF
    assert query_family("something_new") is QueryFamily.OTHER


def test_hf_pages_before_cdc_does() -> None:
    assert lag_severity("clickhouse_hf_features", HF_WARN_RECORDS) is LagSeverity.WARN
    assert lag_severity("clickhouse_hf_features", HF_PAGE_RECORDS) is LagSeverity.PAGE
    assert lag_severity("clickhouse_raw", HF_PAGE_RECORDS) is LagSeverity.WARN
    assert lag_severity("clickhouse_raw", CDC_PAGE_RECORDS) is LagSeverity.PAGE
    assert lag_severity("clickhouse_raw", CDC_WARN_RECORDS - 1) is LagSeverity.OK


def test_an_unknown_query_uses_the_stricter_budget() -> None:
    assert lag_severity("new_sink", HF_WARN_RECORDS) is LagSeverity.WARN
    assert lag_severity("new_sink", HF_WARN_RECORDS - 1) is LagSeverity.OK


def test_missing_offsets_are_unknown_until_the_batch_runs_too_long() -> None:
    assert lag_severity("clickhouse_raw", None) is LagSeverity.UNKNOWN
    assert stream_severity("clickhouse_raw", None, BATCH_PAGE_MS - 1) is LagSeverity.UNKNOWN
    assert stream_severity("clickhouse_raw", None, BATCH_PAGE_MS) is LagSeverity.PAGE


def test_a_long_batch_pages_even_when_the_lag_is_fine() -> None:
    assert stream_severity("clickhouse_raw", 0, BATCH_PAGE_MS) is LagSeverity.PAGE


def test_negative_lag_and_duration_are_rejected() -> None:
    with pytest.raises(ValueError, match="kafka_lag_records"):
        lag_severity("clickhouse_raw", -1)
    with pytest.raises(ValueError, match="batch_duration_ms"):
        stream_severity("clickhouse_raw", 0, -5)
