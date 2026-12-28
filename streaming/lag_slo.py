"""Consumer-lag SLO for the streaming queries the operator board charts.

``ops_stream_progress.kafka_lag_records`` is how many Kafka records a micro-batch
left behind. HF frames are large, so the HF queries page sooner than the CDC
queries. A query name this module does not recognise uses the HF (stricter)
budget: a new query must not sit on the board as quietly OK.

A batch that runs longer than ``BATCH_PAGE_MS`` pages even when the lag is
unknown (Spark reported no newest offsets). Negative lag is a bug in the
progress row, not a healthy query.
"""

from __future__ import annotations

from enum import StrEnum

CDC_WARN_RECORDS = 5_000
CDC_PAGE_RECORDS = 50_000
HF_WARN_RECORDS = 2_000
HF_PAGE_RECORDS = 20_000
BATCH_PAGE_MS = 120_000

HF_QUERIES = frozenset(
    {
        "bronze_engine_sensor_frames",
        "silver_engine_hf_features",
        "clickhouse_hf_features",
    }
)


class LagSeverity(StrEnum):
    """What the operator should do about one query's latest micro-batch."""

    OK = "OK"
    WARN = "WARN"
    PAGE = "PAGE"
    UNKNOWN = "UNKNOWN"


class QueryFamily(StrEnum):
    """Which budget a query name falls under."""

    CDC = "CDC"
    HF = "HF"
    OTHER = "OTHER"


def query_family(query_name: str) -> QueryFamily:
    """CDC, HF, or OTHER for an unrecognised name (the stricter budget)."""
    if query_name in HF_QUERIES:
        return QueryFamily.HF
    if query_name == "clickhouse_raw" or query_name.startswith(("bronze_", "silver_")):
        return QueryFamily.CDC
    return QueryFamily.OTHER


def lag_severity(query_name: str, kafka_lag_records: int | None) -> LagSeverity:
    """Severity of a record lag. None means Spark did not report newest offsets.

    Raises:
        ValueError: ``kafka_lag_records`` is negative.
    """
    if kafka_lag_records is None:
        return LagSeverity.UNKNOWN
    lag = int(kafka_lag_records)
    if lag < 0:
        raise ValueError(f"kafka_lag_records must be >= 0, got {lag}")
    warn, page = _budget(query_family(query_name))
    if lag >= page:
        return LagSeverity.PAGE
    if lag >= warn:
        return LagSeverity.WARN
    return LagSeverity.OK


def stream_severity(
    query_name: str,
    kafka_lag_records: int | None,
    batch_duration_ms: int | None,
) -> LagSeverity:
    """Lag severity, raised to PAGE when the batch itself ran too long.

    Raises:
        ValueError: ``batch_duration_ms`` is negative.
    """
    if batch_duration_ms is not None and int(batch_duration_ms) < 0:
        raise ValueError(f"batch_duration_ms must be >= 0, got {batch_duration_ms}")
    lag = lag_severity(query_name, kafka_lag_records)
    if batch_duration_ms is not None and int(batch_duration_ms) >= BATCH_PAGE_MS:
        return LagSeverity.PAGE
    return lag


def _budget(family: QueryFamily) -> tuple[int, int]:
    if family is QueryFamily.CDC:
        return CDC_WARN_RECORDS, CDC_PAGE_RECORDS
    return HF_WARN_RECORDS, HF_PAGE_RECORDS
