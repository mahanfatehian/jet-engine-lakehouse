"""How long a passed engine may sit before it is hung.

A return is not a dispatch. The test cell's pass starts a preservation
clock. Fourteen days is the limit, inclusive: 336 hours is still fresh
and the next hour is not. A missing clock is not fresh. An engine that
was not returned does not get a preservation verdict, because that
verdict would hide the earlier gate.
"""

from __future__ import annotations

import math
from enum import StrEnum

# Fourteen days. The boundary is inclusive.
PRESERVATION_LIMIT_HOURS = 24.0 * 14


class PreservationStatus(StrEnum):
    """Whether the passed engine is still inside its preservation life."""

    FRESH = "FRESH"
    EXPIRED = "EXPIRED"
    NO_CLOCK = "NO_CLOCK"
    NOT_RETURNED = "NOT_RETURNED"


def preservation_status(*, returned: bool, hours_since_test: float | None) -> PreservationStatus:
    """Status of the preservation clock.

    ``hours_since_test`` is measured from the passing test to the moment
    the operator wants to hang the engine. Zero is fresh. A clock that
    was never written down is ``NO_CLOCK``, not a long sit.

    Raises:
        ValueError: ``returned`` is not a bool, or the hour count is
        negative, non-finite, or not a number.
    """
    if not isinstance(returned, bool):
        raise ValueError(f"returned must be a bool, got {returned!r}")
    if not returned:
        return PreservationStatus.NOT_RETURNED
    if hours_since_test is None:
        return PreservationStatus.NO_CLOCK
    hours = _hours(hours_since_test)
    if hours <= PRESERVATION_LIMIT_HOURS:
        return PreservationStatus.FRESH
    return PreservationStatus.EXPIRED


def _hours(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"hours_since_test must be a number of hours, got {value!r}")
    hours = float(value)
    if not math.isfinite(hours) or hours < 0:
        raise ValueError(f"hours_since_test must be a finite hour count >= 0, got {value!r}")
    return hours
