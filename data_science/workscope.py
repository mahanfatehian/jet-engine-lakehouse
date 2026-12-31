"""The shop job a removal actually is, named from the supporting channels.

A vibration driver is a fan visit. EGT is the hot section. Oil pressure is
the oil system. Two or more drivers are a full engine, and a full engine is
not the three visits stacked: the standard hours include build-up the
modules do not. No driver is not a small job. It is an unspecified one,
and an unspecified job is not inducted.

The channels are the supporting sensors in ``sensor_trust``. Rpm, core
temperature and fuel flow do not name a workscope.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum


class Workscope(StrEnum):
    """What the bay is being asked to open."""

    FAN = "FAN"
    HOT_SECTION = "HOT_SECTION"
    OIL_SYSTEM = "OIL_SYSTEM"
    FULL = "FULL"
    UNSPECIFIED = "UNSPECIFIED"


# Sensor column → the visit that channel can justify on its own.
CHANNEL_WORKSCOPE: dict[str, Workscope] = {
    "vibration_mm_s": Workscope.FAN,
    "egt_c": Workscope.HOT_SECTION,
    "oil_pressure_psi": Workscope.OIL_SYSTEM,
}

# Shop-standard labour, not a guess from the RUL. FULL is its own number.
STANDARD_HOURS: dict[Workscope, float] = {
    Workscope.FAN: 8.0,
    Workscope.HOT_SECTION: 18.0,
    Workscope.OIL_SYSTEM: 6.0,
    Workscope.FULL: 36.0,
}

# Hours the test cell keeps the engine after the bay hands it over.
TEST_HOURS: dict[Workscope, float] = {
    Workscope.FAN: 2.0,
    Workscope.HOT_SECTION: 3.0,
    Workscope.OIL_SYSTEM: 2.0,
    Workscope.FULL: 4.0,
}


def workscope_from_channels(channels: Sequence[str]) -> Workscope:
    """Workscope justified by ``channels``.

    The same channel repeated is still one driver. An empty list is
    ``UNSPECIFIED``, not ``FULL``.

    Raises:
        ValueError: a channel is blank or is not a supporting sensor.
    """
    scopes = {_scope(channel) for channel in channels}
    if not scopes:
        return Workscope.UNSPECIFIED
    if len(scopes) == 1:
        return next(iter(scopes))
    return Workscope.FULL


def standard_hours(workscope: Workscope) -> float | None:
    """Labour hours of ``workscope``, or None when the job was not named.

    Raises:
        ValueError: ``workscope`` is not a workscope.
    """
    return _hours(STANDARD_HOURS, workscope)


def cell_hours(workscope: Workscope) -> float | None:
    """Test-cell hours of ``workscope``, or None when the job was not named.

    Raises:
        ValueError: ``workscope`` is not a workscope.
    """
    return _hours(TEST_HOURS, workscope)


def _scope(channel: str) -> Workscope:
    name = channel.strip().lower()
    if not name:
        raise ValueError("channel must not be blank")
    try:
        return CHANNEL_WORKSCOPE[name]
    except KeyError as exc:
        known = ", ".join(sorted(CHANNEL_WORKSCOPE))
        raise ValueError(f"channel must be one of {known}, got {channel!r}") from exc


def _hours(table: dict[Workscope, float], workscope: Workscope) -> float | None:
    if not isinstance(workscope, Workscope):
        raise ValueError(f"workscope must be a Workscope, got {workscope!r}")
    if workscope is Workscope.UNSPECIFIED:
        return None
    return table[workscope]
