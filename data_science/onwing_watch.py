"""The first flights after dispatch, which are not a new removal.

Ten cycles and twenty-five hours, whichever ends first. The window is
inclusive: cycle 10 at 25 hours is still inside. Inside it, an
exceedance recalls the engine. That recall is not a removal action and
it does not carry one: the removal plan is a different decision, taken
on aged RUL, and this watch must not open it.

A clean borescope and a clean oil-debris check close the watch only
while it is still inside. The same two clean checks after the window
are late. A failed check is dirty whether or not the window has ended.
An unsigned check after the window is overdue. An engine that was not
dispatched has no watch, including when a sensor is already loud.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

# Inclusive. Either clock ending is enough to leave the window.
WATCH_CYCLES = 10
WATCH_HOURS = 25.0


class WatchAction(StrEnum):
    """What the first-flight watch asks of the operator."""

    OPEN = "OPEN"
    CLOSED = "CLOSED"
    RECALL = "RECALL"
    HOLD = "HOLD"


class WatchReason(StrEnum):
    """Why the watch action was chosen. None of these is a removal."""

    WATCH_OPEN = "WATCH_OPEN"
    WATCH_CLOSED = "WATCH_CLOSED"
    NOT_DISPATCHED = "NOT_DISPATCHED"
    RECALL_EXCEEDANCE = "RECALL_EXCEEDANCE"
    CHECK_DIRTY = "CHECK_DIRTY"
    CHECK_OVERDUE = "CHECK_OVERDUE"
    CHECK_LATE = "CHECK_LATE"


@dataclass(frozen=True, slots=True)
class WatchDecision:
    """The watch, and only the watch."""

    action: WatchAction
    reason: WatchReason


def decide_watch(
    *,
    dispatched: bool,
    cycles_since_dispatch: int | None,
    hours_since_dispatch: float | None,
    borescope_clean: bool | None,
    debris_clean: bool | None,
    exceedance: bool,
) -> WatchDecision:
    """Decide the first-flight watch.

    ``borescope_clean`` and ``debris_clean`` are None when that check has
    not been signed. False is a failed check, not an unsigned one. An
    exceedance inside the window wins over a dirty check and over two
    clean ones. An exceedance outside the window is not this function's
    recall.

    Raises:
        ValueError: a flag is not a bool, or a dispatched engine has no
        finite clock.
    """
    if not isinstance(dispatched, bool):
        raise ValueError(f"dispatched must be a bool, got {dispatched!r}")
    if not isinstance(exceedance, bool):
        raise ValueError(f"exceedance must be a bool, got {exceedance!r}")
    borescope = _check(borescope_clean, "borescope_clean")
    debris = _check(debris_clean, "debris_clean")
    if not dispatched:
        return WatchDecision(WatchAction.HOLD, WatchReason.NOT_DISPATCHED)
    cycles = _cycles(cycles_since_dispatch)
    hours = _hours(hours_since_dispatch)
    inside = cycles <= WATCH_CYCLES and hours <= WATCH_HOURS
    if inside and exceedance:
        return WatchDecision(WatchAction.RECALL, WatchReason.RECALL_EXCEEDANCE)
    if borescope is False or debris is False:
        return WatchDecision(WatchAction.HOLD, WatchReason.CHECK_DIRTY)
    if inside:
        if borescope is None or debris is None:
            return WatchDecision(WatchAction.OPEN, WatchReason.WATCH_OPEN)
        return WatchDecision(WatchAction.CLOSED, WatchReason.WATCH_CLOSED)
    if borescope is None or debris is None:
        return WatchDecision(WatchAction.HOLD, WatchReason.CHECK_OVERDUE)
    return WatchDecision(WatchAction.HOLD, WatchReason.CHECK_LATE)


def _check(value: bool | None, name: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _cycles(value: int | None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"cycles_since_dispatch must be a whole number of cycles, got {value!r}")
    if value < 0:
        raise ValueError(f"cycles_since_dispatch must be >= 0, got {value!r}")
    return value


def _hours(value: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"hours_since_dispatch must be a number of hours, got {value!r}")
    hours = float(value)
    if not math.isfinite(hours) or hours < 0:
        raise ValueError(f"hours_since_dispatch must be a finite hour count >= 0, got {value!r}")
    return hours
