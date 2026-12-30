"""Every dead-letter reason code has one replay disposition, and none of them replay."""

from __future__ import annotations

import pytest
from dead_letter_reasons import REASON_CODES
from replay_policy import (
    DROP_CODES,
    POISON_CODES,
    QUARANTINE_CODES,
    RETRY_CODES,
    ReplayDisposition,
    classified_codes,
    disposition,
    may_replay,
    unclassified_codes,
)


def test_the_four_sets_partition_the_reason_codes() -> None:
    assert classified_codes() == frozenset(REASON_CODES)
    assert unclassified_codes() == frozenset()
    assert not (DROP_CODES & POISON_CODES)
    assert not (DROP_CODES & QUARANTINE_CODES)
    assert not (POISON_CODES & QUARANTINE_CODES)
    assert not RETRY_CODES
    assert len(DROP_CODES) + len(POISON_CODES) + len(QUARANTINE_CODES) + len(RETRY_CODES) == len(REASON_CODES)


def test_decode_failures_are_poison_and_payload_failures_are_dropped() -> None:
    assert disposition("AVRO_DECODE") is ReplayDisposition.POISON
    assert disposition("MALFORMED_ENVELOPE") is ReplayDisposition.POISON
    assert disposition("BAD_MAGIC") is ReplayDisposition.POISON
    assert disposition("SHORT_HEADER") is ReplayDisposition.POISON
    assert disposition("TOO_MANY_CHANNELS") is ReplayDisposition.POISON
    assert disposition("NULL_REQUIRED") is ReplayDisposition.DROP
    assert disposition("MISSING_IMAGE") is ReplayDisposition.DROP
    assert disposition("INVALID_TIMESTAMP") is ReplayDisposition.DROP
    assert disposition("EMPTY_WAVEFORM") is ReplayDisposition.DROP
    assert disposition("UNCLASSIFIED") is ReplayDisposition.QUARANTINE


def test_nothing_the_job_emits_today_is_replayed() -> None:
    for code in REASON_CODES:
        assert may_replay(code) is False
        assert disposition(code) is not ReplayDisposition.RETRY


def test_an_unknown_code_is_refused_rather_than_quarantined_quietly() -> None:
    with pytest.raises(ValueError, match="no replay disposition"):
        disposition("BROKER_TIMEOUT")
    with pytest.raises(ValueError, match="no replay disposition"):
        may_replay("BROKER_TIMEOUT")
