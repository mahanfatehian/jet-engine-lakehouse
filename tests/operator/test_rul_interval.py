"""A next-slot pull needs the whole RUL interval inside the failure horizon."""

from __future__ import annotations

import math

import pytest
from rul_interval import IntervalSupport, RulInterval, interval_support, supports_next_slot

HORIZON = 25


def _interval(lower: float, point: float, upper: float) -> RulInterval:
    return RulInterval(lower_cycles=lower, point_cycles=point, upper_cycles=upper)


def test_the_optimistic_bound_on_the_horizon_is_inside_and_supports_a_pull() -> None:
    support = interval_support(_interval(5.0, 10.0, float(HORIZON)), horizon_cycles=HORIZON)
    assert support is IntervalSupport.INSIDE
    assert supports_next_slot(support) is True
    assert _interval(5.0, 10.0, 25.0).width() == 20.0


def test_an_interval_that_touches_both_sides_of_the_horizon_crosses_it() -> None:
    support = interval_support(_interval(20.0, 24.0, 30.0), horizon_cycles=HORIZON)
    assert support is IntervalSupport.CROSSES
    assert supports_next_slot(support) is False


def test_a_wide_interval_that_still_touches_the_horizon_cannot_pull() -> None:
    support = interval_support(_interval(10.0, 20.0, 40.0), horizon_cycles=HORIZON)
    assert support is IntervalSupport.TOO_WIDE
    assert _interval(10.0, 20.0, 40.0).width() == 30.0
    assert supports_next_slot(support) is False


def test_a_pessimistic_bound_beyond_the_horizon_is_outside_even_when_it_is_wide() -> None:
    wide = interval_support(_interval(30.0, 40.0, 80.0), horizon_cycles=HORIZON)
    tight = interval_support(_interval(26.0, 28.0, 30.0), horizon_cycles=HORIZON)
    assert wide is IntervalSupport.OUTSIDE
    assert tight is IntervalSupport.OUTSIDE
    assert supports_next_slot(wide) is False


def test_width_equal_to_the_horizon_can_still_sit_inside() -> None:
    support = interval_support(_interval(0.0, 12.0, float(HORIZON)), horizon_cycles=HORIZON)
    assert support is IntervalSupport.INSIDE


def test_only_inside_supports_the_next_slot() -> None:
    for support in IntervalSupport:
        assert supports_next_slot(support) is (support is IntervalSupport.INSIDE)


def test_inverted_non_finite_and_a_zero_horizon_are_rejected() -> None:
    with pytest.raises(ValueError, match="point_cycles"):
        interval_support(_interval(10.0, 4.0, 12.0), horizon_cycles=HORIZON)
    with pytest.raises(ValueError, match="lower_cycles"):
        interval_support(_interval(math.nan, 1.0, 2.0), horizon_cycles=HORIZON)
    with pytest.raises(ValueError, match="upper_cycles"):
        interval_support(_interval(0.0, 0.0, -1.0), horizon_cycles=HORIZON)
    with pytest.raises(ValueError, match="horizon_cycles"):
        interval_support(_interval(1.0, 1.0, 1.0), horizon_cycles=0)
    with pytest.raises(ValueError, match="IntervalSupport"):
        supports_next_slot("INSIDE")  # type: ignore[arg-type]
