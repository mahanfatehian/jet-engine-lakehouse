"""The serial that was hung has to be the spare the return claimed.

A return names a spare, a tail and a station. Hanging a different serial,
or hanging the right serial on a different tail or at a different station,
is not the install the plan released. An empty install form is not a
mismatch: nothing has been hung yet. A half-filled form is an attempted
hang, and the first field that does not match is the reason. The serial
is checked before the station, and the station before the tail.
"""

from __future__ import annotations

from enum import StrEnum


class InstallStatus(StrEnum):
    """Whether the returned spare is on the planned tail at the planned station."""

    HUNG = "HUNG"
    NOT_INSTALLED = "NOT_INSTALLED"
    SERIAL_MISMATCH = "SERIAL_MISMATCH"
    STATION_MISMATCH = "STATION_MISMATCH"
    TAIL_MISMATCH = "TAIL_MISMATCH"
    NOT_RETURNED = "NOT_RETURNED"


def confirm_install(
    *,
    returned: bool,
    planned_tail: str,
    planned_station: str,
    claimed_spare: str,
    installed_tail: str | None,
    installed_station: str | None,
    hung_serial: str | None,
) -> InstallStatus:
    """Compare the hang to the return.

    The planned identity is required even when the engine was not returned,
    so a blank plan is a caller error rather than a mismatch. The hang
    itself is not read until the engine has returned. Case is kept: a
    lower-case serial is a different string.

    Raises:
        ValueError: ``returned`` is not a bool, or a planned field is blank.
    """
    if not isinstance(returned, bool):
        raise ValueError(f"returned must be a bool, got {returned!r}")
    tail = _required(planned_tail, "planned_tail")
    station = _required(planned_station, "planned_station")
    spare = _required(claimed_spare, "claimed_spare")
    if not returned:
        return InstallStatus.NOT_RETURNED
    hung = _optional(hung_serial)
    installed_at = _optional(installed_station)
    on_tail = _optional(installed_tail)
    if hung == "" and installed_at == "" and on_tail == "":
        return InstallStatus.NOT_INSTALLED
    if hung != spare:
        return InstallStatus.SERIAL_MISMATCH
    if installed_at != station:
        return InstallStatus.STATION_MISMATCH
    if on_tail != tail:
        return InstallStatus.TAIL_MISMATCH
    return InstallStatus.HUNG


def _required(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {value!r}")
    text = value.strip()
    if not text:
        raise ValueError(f"{name} must not be blank")
    return text


def _optional(value: str | None) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"install field must be a string, got {value!r}")
    return value.strip()
