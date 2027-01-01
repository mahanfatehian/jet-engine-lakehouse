"""Whether the returned engine may leave, once every gate has been graded.

Preservation, the hang, the idle run, the idle oil, the LLP stamp and
the logbook are graded by their own modules. This one only orders them.
An earlier gate wins, including when a later gate would also have held:
an engine whose preservation has expired is not reported as a missing
page. A later status that contradicts an earlier pass is a caller error,
not a second opinion.

``NOT_INSTALLED`` is the only defer. Every other failing gate holds.
The watch after dispatch is not a gate here: the aircraft has not left
yet, so there is no first-flight clock to close.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ground_run import GroundRunStatus
from idle_oil import IdleOilStatus
from install_confirm import InstallStatus
from llp_life import LlpStatus
from logbook import LogbookStatus
from preservation import PreservationStatus

# Smaller is more urgent on the dispatch CSV. A hold sorts ahead of a defer.
DISPATCH_URGENCY: dict[str, int] = {
    "DISPATCH": 0,
    "HOLD": 1,
    "DEFER": 2,
}

# First occurrence is the gate order. The dbt macro copies this sequence.
REASON_ORDER: tuple[str, ...] = (
    "NOT_RETURNED",
    "NO_CLOCK",
    "PRESERVATION_EXPIRED",
    "NOT_INSTALLED",
    "SERIAL_MISMATCH",
    "STATION_MISMATCH",
    "TAIL_MISMATCH",
    "UNSPECIFIED_SCOPE",
    "NO_GROUND_RUN",
    "WRONG_SERIAL",
    "EGT_OUT_OF_BAND",
    "NO_OIL_READING",
    "OIL_LEAK",
    "CHIP_LIGHT",
    "IDLE_OIL_PRESSURE",
    "NO_LLP_STAMP",
    "LLP_SERIAL",
    "LLP_SHORT",
    "LOGBOOK_WRONG_SERIAL",
    "LOGBOOK_GAP",
    "DISPATCHED",
)


class DispatchAction(StrEnum):
    """Whether the aircraft may leave with this engine."""

    DISPATCH = "DISPATCH"
    HOLD = "HOLD"
    DEFER = "DEFER"


class DispatchReason(StrEnum):
    """Why the dispatch action was chosen. Stable: the dispatch CSV filters on it."""

    DISPATCHED = "DISPATCHED"
    NOT_RETURNED = "NOT_RETURNED"
    NO_CLOCK = "NO_CLOCK"
    PRESERVATION_EXPIRED = "PRESERVATION_EXPIRED"
    NOT_INSTALLED = "NOT_INSTALLED"
    SERIAL_MISMATCH = "SERIAL_MISMATCH"
    STATION_MISMATCH = "STATION_MISMATCH"
    TAIL_MISMATCH = "TAIL_MISMATCH"
    UNSPECIFIED_SCOPE = "UNSPECIFIED_SCOPE"
    NO_GROUND_RUN = "NO_GROUND_RUN"
    WRONG_SERIAL = "WRONG_SERIAL"
    EGT_OUT_OF_BAND = "EGT_OUT_OF_BAND"
    NO_OIL_READING = "NO_OIL_READING"
    OIL_LEAK = "OIL_LEAK"
    CHIP_LIGHT = "CHIP_LIGHT"
    IDLE_OIL_PRESSURE = "IDLE_OIL_PRESSURE"
    NO_LLP_STAMP = "NO_LLP_STAMP"
    LLP_SERIAL = "LLP_SERIAL"
    LLP_SHORT = "LLP_SHORT"
    LOGBOOK_WRONG_SERIAL = "LOGBOOK_WRONG_SERIAL"
    LOGBOOK_GAP = "LOGBOOK_GAP"


def action_for(reason: DispatchReason) -> DispatchAction:
    """Action implied by ``reason``. Only a missing hang defers."""
    if reason is DispatchReason.DISPATCHED:
        return DispatchAction.DISPATCH
    if reason is DispatchReason.NOT_INSTALLED:
        return DispatchAction.DEFER
    return DispatchAction.HOLD


@dataclass(frozen=True, slots=True)
class Dispatch:
    """One engine's dispatch decision."""

    action: DispatchAction
    reason: DispatchReason

    @property
    def urgency(self) -> int:
        """0 may leave; 1 is a hold; 2 is still waiting to be hung."""
        return DISPATCH_URGENCY[self.action.value]


def decide_dispatch(
    *,
    preservation: PreservationStatus,
    install: InstallStatus,
    ground: GroundRunStatus,
    oil: IdleOilStatus,
    llp: LlpStatus,
    logbook: LogbookStatus,
) -> Dispatch:
    """Order the gates. The first failing gate is the reason.

    Raises:
        ValueError: a status is the wrong type, or a later gate says the
        engine was not returned or not hung after an earlier gate passed.
    """
    _check(PreservationStatus, preservation, "preservation")
    _check(InstallStatus, install, "install")
    _check(GroundRunStatus, ground, "ground")
    _check(IdleOilStatus, oil, "oil")
    _check(LlpStatus, llp, "llp")
    _check(LogbookStatus, logbook, "logbook")
    if preservation is PreservationStatus.NOT_RETURNED:
        return _done(DispatchReason.NOT_RETURNED)
    if preservation is PreservationStatus.NO_CLOCK:
        return _done(DispatchReason.NO_CLOCK)
    if preservation is PreservationStatus.EXPIRED:
        return _done(DispatchReason.PRESERVATION_EXPIRED)
    if preservation is not PreservationStatus.FRESH:
        raise ValueError(f"preservation {preservation.value} is not a dispatch gate")
    if install is InstallStatus.NOT_RETURNED:
        raise ValueError("install is NOT_RETURNED after a fresh preservation")
    if install is InstallStatus.NOT_INSTALLED:
        return _done(DispatchReason.NOT_INSTALLED)
    if install is InstallStatus.SERIAL_MISMATCH:
        return _done(DispatchReason.SERIAL_MISMATCH)
    if install is InstallStatus.STATION_MISMATCH:
        return _done(DispatchReason.STATION_MISMATCH)
    if install is InstallStatus.TAIL_MISMATCH:
        return _done(DispatchReason.TAIL_MISMATCH)
    if install is not InstallStatus.HUNG:
        raise ValueError(f"install {install.value} is not a dispatch gate")
    if ground is GroundRunStatus.NOT_HUNG:
        raise ValueError("ground run is NOT_HUNG after the spare was hung")
    if ground is GroundRunStatus.UNSPECIFIED:
        return _done(DispatchReason.UNSPECIFIED_SCOPE)
    if ground is GroundRunStatus.NO_RUN:
        return _done(DispatchReason.NO_GROUND_RUN)
    if ground is GroundRunStatus.WRONG_SERIAL:
        return _done(DispatchReason.WRONG_SERIAL)
    if ground is GroundRunStatus.OUT_OF_BAND:
        return _done(DispatchReason.EGT_OUT_OF_BAND)
    if ground is not GroundRunStatus.ACCEPTED:
        raise ValueError(f"ground {ground.value} is not a dispatch gate")
    if oil is IdleOilStatus.NOT_ACCEPTED:
        raise ValueError("oil is NOT_ACCEPTED after an accepted ground run")
    if oil is IdleOilStatus.NO_READING:
        return _done(DispatchReason.NO_OIL_READING)
    if oil is IdleOilStatus.LEAK:
        return _done(DispatchReason.OIL_LEAK)
    if oil is IdleOilStatus.CHIP:
        return _done(DispatchReason.CHIP_LIGHT)
    if oil is IdleOilStatus.PRESSURE:
        return _done(DispatchReason.IDLE_OIL_PRESSURE)
    if oil is not IdleOilStatus.CLEAN:
        raise ValueError(f"oil {oil.value} is not a dispatch gate")
    if llp is LlpStatus.NOT_RETURNED:
        raise ValueError("llp is NOT_RETURNED after a fresh preservation")
    if llp is LlpStatus.NO_STAMP:
        return _done(DispatchReason.NO_LLP_STAMP)
    if llp is LlpStatus.SERIAL_MISMATCH:
        return _done(DispatchReason.LLP_SERIAL)
    if llp is LlpStatus.SHORT:
        return _done(DispatchReason.LLP_SHORT)
    if llp not in (LlpStatus.COVERED, LlpStatus.NOT_REQUIRED):
        raise ValueError(f"llp {llp.value} is not a dispatch gate")
    if logbook is LogbookStatus.NOT_RETURNED:
        raise ValueError("logbook is NOT_RETURNED after a fresh preservation")
    if logbook is LogbookStatus.WRONG_SERIAL:
        return _done(DispatchReason.LOGBOOK_WRONG_SERIAL)
    if logbook is LogbookStatus.GAP:
        return _done(DispatchReason.LOGBOOK_GAP)
    if logbook is not LogbookStatus.COMPLETE:
        raise ValueError(f"logbook {logbook.value} is not a dispatch gate")
    return _done(DispatchReason.DISPATCHED)


def _done(reason: DispatchReason) -> Dispatch:
    return Dispatch(action=action_for(reason), reason=reason)


def _check(kind: type[StrEnum], value: StrEnum, name: str) -> None:
    if not isinstance(value, kind):
        raise ValueError(f"{name} must be a {kind.__name__}, got {value!r}")
