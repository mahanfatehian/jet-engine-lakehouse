"""Whether a RUL prediction interval is tight enough to pull an engine.

The removal plan acts on a point estimate. A next-slot pull needs more than
that: the whole interval has to sit inside the failure horizon, so the
optimistic bound is still a removal and the pessimistic bound is not a
different decision. An interval wider than the horizon cannot support a pull
even when it covers the horizon. An interval whose pessimistic bound is
already beyond the horizon does not say "due", however wide it is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum


class IntervalSupport(StrEnum):
    """How the interval sits on the failure horizon."""

    INSIDE = "INSIDE"
    CROSSES = "CROSSES"
    OUTSIDE = "OUTSIDE"
    TOO_WIDE = "TOO_WIDE"


@dataclass(frozen=True, slots=True)
class RulInterval:
    """Cycle bounds around one aged RUL. ``lower`` is the sooner failure."""

    lower_cycles: float
    point_cycles: float
    upper_cycles: float

    def width(self) -> float:
        """Cycles from the pessimistic bound to the optimistic bound."""
        return self.upper_cycles - self.lower_cycles


def interval_support(interval: RulInterval, *, horizon_cycles: int) -> IntervalSupport:
    """Where ``interval`` sits relative to ``horizon_cycles``.

    ``OUTSIDE`` wins over ``TOO_WIDE``: a pessimistic bound beyond the horizon
    is not a removal, even when the interval is loose. ``TOO_WIDE`` is an
    interval that still touches the horizon and is wider than it.

    Raises:
        ValueError: the horizon is below 1, a bound is not finite or is negative,
        or the point sits outside ``[lower, upper]``.
    """
    if horizon_cycles < 1:
        raise ValueError(f"horizon_cycles must be >= 1, got {horizon_cycles}")
    lower, _point, upper = _bounds(interval)
    if lower > horizon_cycles:
        return IntervalSupport.OUTSIDE
    if upper - lower > horizon_cycles:
        return IntervalSupport.TOO_WIDE
    if upper <= horizon_cycles:
        return IntervalSupport.INSIDE
    return IntervalSupport.CROSSES


def supports_next_slot(support: IntervalSupport) -> bool:
    """True only when the whole interval is inside the horizon."""
    if not isinstance(support, IntervalSupport):
        raise ValueError(f"support must be an IntervalSupport, got {support!r}")
    return support is IntervalSupport.INSIDE


def _bounds(interval: RulInterval) -> tuple[float, float, float]:
    lower = _finite(interval.lower_cycles, "lower_cycles")
    point = _finite(interval.point_cycles, "point_cycles")
    upper = _finite(interval.upper_cycles, "upper_cycles")
    if lower > point or point > upper:
        raise ValueError(
            f"point_cycles must lie in [lower_cycles, upper_cycles], got {lower}, {point}, {upper}"
        )
    return lower, point, upper


def _finite(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return number
