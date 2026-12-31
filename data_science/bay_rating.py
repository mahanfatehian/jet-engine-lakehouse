"""A bay booked for the model still has to be rated for the workscope.

The release mart matches a bay on the engine family and the slot. That is
not the tooling. A bay rated for the fan and the hot section and the oil
system is three module bays, not a full-engine bay: a full visit needs the
build fixture, and listing the three modules does not grant it. Listing
``FULL`` does not grant the modules either.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from workscope import Workscope


class RatingStatus(StrEnum):
    """Whether the bay's rating covers the job in front of it."""

    RATED = "RATED"
    UNRATED = "UNRATED"
    UNSPECIFIED = "UNSPECIFIED"


def rating_status(rated: Sequence[Workscope], workscope: Workscope) -> RatingStatus:
    """Status of ``workscope`` against the bay's ratings.

    An unspecified job is not unrated. The job has not been named, so the
    bay is not the thing that failed.

    Raises:
        ValueError: ``workscope`` or an entry of ``rated`` is not a workscope,
        or a rating list contains ``UNSPECIFIED``.
    """
    if not isinstance(workscope, Workscope):
        raise ValueError(f"workscope must be a Workscope, got {workscope!r}")
    granted = _granted(rated)
    if workscope is Workscope.UNSPECIFIED:
        return RatingStatus.UNSPECIFIED
    if workscope in granted:
        return RatingStatus.RATED
    return RatingStatus.UNRATED


def _granted(rated: Sequence[Workscope]) -> frozenset[Workscope]:
    granted: set[Workscope] = set()
    for item in rated:
        if not isinstance(item, Workscope):
            raise ValueError(f"rating must be a Workscope, got {item!r}")
        if item is Workscope.UNSPECIFIED:
            raise ValueError("a bay cannot be rated UNSPECIFIED")
        granted.add(item)
    return frozenset(granted)
