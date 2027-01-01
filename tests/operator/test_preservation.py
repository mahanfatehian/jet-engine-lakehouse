"""Preservation: fourteen days after the pass, inclusive, and not before a return."""

from __future__ import annotations

import math

import pytest
from preservation import PRESERVATION_LIMIT_HOURS, PreservationStatus, preservation_status


def _status(**overrides: object) -> PreservationStatus:
    fields: dict[str, object] = {"returned": True, "hours_since_test": 1.0}
    fields.update(overrides)
    return preservation_status(**fields)  # type: ignore[arg-type]


def test_the_limit_is_fourteen_days_and_the_boundary_is_still_fresh() -> None:
    assert PRESERVATION_LIMIT_HOURS == 14 * 24
    assert _status(hours_since_test=0) is PreservationStatus.FRESH
    assert _status(hours_since_test=PRESERVATION_LIMIT_HOURS) is PreservationStatus.FRESH
    assert _status(hours_since_test=PRESERVATION_LIMIT_HOURS + 0.01) is PreservationStatus.EXPIRED
    assert _status(hours_since_test=24 * 20) is PreservationStatus.EXPIRED


def test_a_missing_clock_is_not_a_long_sit_and_an_unreturned_engine_is_not_expired() -> None:
    assert _status(hours_since_test=None) is PreservationStatus.NO_CLOCK
    # A huge sit does not become the reason when the engine never returned.
    assert _status(returned=False, hours_since_test=10_000) is PreservationStatus.NOT_RETURNED
    assert _status(returned=False, hours_since_test=None) is PreservationStatus.NOT_RETURNED


def test_a_clock_that_is_not_a_hour_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="hours_since_test"):
        _status(hours_since_test=True)
    with pytest.raises(ValueError, match="hours_since_test"):
        _status(hours_since_test=-1)
    with pytest.raises(ValueError, match="hours_since_test"):
        _status(hours_since_test=math.nan)
    with pytest.raises(ValueError, match="hours_since_test"):
        _status(hours_since_test=math.inf)
    with pytest.raises(ValueError, match="returned"):
        _status(returned=1)
