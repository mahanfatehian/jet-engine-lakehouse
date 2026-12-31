"""Module ratings do not add up to a full-engine rating."""

from __future__ import annotations

import pytest
from bay_rating import RatingStatus, rating_status
from workscope import Workscope


def test_the_bay_must_list_the_workscope_itself() -> None:
    modules = (Workscope.FAN, Workscope.HOT_SECTION, Workscope.OIL_SYSTEM)
    assert rating_status(modules, Workscope.FAN) is RatingStatus.RATED
    assert rating_status(modules, Workscope.HOT_SECTION) is RatingStatus.RATED
    assert rating_status(modules, Workscope.OIL_SYSTEM) is RatingStatus.RATED
    assert rating_status(modules, Workscope.FULL) is RatingStatus.UNRATED
    assert rating_status((Workscope.FULL,), Workscope.FULL) is RatingStatus.RATED
    assert rating_status((Workscope.FULL,), Workscope.FAN) is RatingStatus.UNRATED
    assert rating_status((), Workscope.FAN) is RatingStatus.UNRATED


def test_an_unnamed_job_is_not_an_unrated_bay() -> None:
    assert rating_status((Workscope.FULL,), Workscope.UNSPECIFIED) is RatingStatus.UNSPECIFIED
    assert rating_status((), Workscope.UNSPECIFIED) is RatingStatus.UNSPECIFIED
    with pytest.raises(ValueError, match="UNSPECIFIED"):
        rating_status((Workscope.UNSPECIFIED,), Workscope.FAN)
    with pytest.raises(ValueError, match="Workscope"):
        rating_status(("FAN",), Workscope.FAN)  # type: ignore[arg-type]
