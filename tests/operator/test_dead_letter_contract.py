"""Dead-letter SQL matches the Python prefixes, in the same order."""

from __future__ import annotations

from pathlib import Path

from dead_letter_reasons import REASON_CODES, REASON_PREFIXES

REPO = Path(__file__).resolve().parents[2]
SQL = (REPO / "analytics" / "models" / "gold" / "rpt_dead_letter_reasons.sql").read_text(encoding="utf-8")


def test_prefixes_appear_in_python_order() -> None:
    cursor = 0
    for prefix, code in REASON_PREFIXES:
        start = SQL.find(f"startsWith(error, '{prefix}')", cursor)
        assert start > cursor, prefix
        assert f"'{code}'" in SQL[start : start + 200]
        cursor = start + 1


def test_the_channel_count_sentence_and_every_code_are_present() -> None:
    assert "vibration or process channels" in SQL
    assert "'TOO_MANY_CHANNELS'" in SQL
    for code in REASON_CODES:
        assert f"'{code}'" in SQL


def test_the_rollup_reads_the_dead_letter_table() -> None:
    compact = " ".join(SQL.split())
    assert "source('engine_raw', 'raw_cdc_dead_letter')" in compact
    assert "group by reason_code, kafka_topic" in compact
