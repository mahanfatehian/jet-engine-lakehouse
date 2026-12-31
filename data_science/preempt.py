"""An AOG may take a bay a plan is sitting on. It may not move an inducted engine.

AOG is a this-shift removal whose aged RUL is still inside the failure
horizon (25 cycles, the same horizon the removal plan uses). A missing
RUL is not AOG. A next-day removal is not AOG, and an engine that already
has a bay does not collect a second one. Two AOG requests are ordered the
way the shop queue is: urgency, then aged RUL, then engine id. The hotter
one keeps the bay.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from planning_slot import PlanningSlot

# removal_policy.DEFAULT_HORIZON_CYCLES. Inside it, a this-shift pull is AOG.
AOG_CYCLES = 25.0


class PreemptStatus(StrEnum):
    """What happened when a challenger asked for a bay someone else holds."""

    TAKEN = "TAKEN"
    KEPT = "KEPT"
    REFUSED = "REFUSED"
    NO_BAY = "NO_BAY"
    NOT_AOG = "NOT_AOG"


@dataclass(frozen=True, slots=True)
class BayHold:
    """An engine occupying a bay, or asking to."""

    engine_id: str
    bay_id: str
    slot: PlanningSlot
    engine_model: str
    inducted: bool
    urgency: int
    predicted_rul_cycles_adjusted: float | None


@dataclass(frozen=True, slots=True)
class PreemptResult:
    """The bay a challenger ended on, and who was displaced if anyone."""

    engine_id: str
    bay_id: str | None
    status: PreemptStatus
    displaced_engine_id: str | None


def apply_preempt(
    holders: Sequence[BayHold],
    challengers: Sequence[BayHold],
) -> tuple[PreemptResult, ...]:
    """Let AOG challengers take a displaceable bay. Result order follows ``challengers``.

    A holder with ``inducted`` set is never displaced. A challenger who
    already holds a bay keeps that bay and does not take another. Bays are
    taken most urgent challenger first, lowest bay id among the bays they
    may take.

    Raises:
        ValueError: an id or a bay is blank or duplicated, a slot is not a
        planning slot, or an aged RUL is negative or not finite.
    """
    _check(holders, challengers)
    holder_bay = {hold.engine_id.strip(): hold for hold in holders}
    taken: set[str] = set()
    results: dict[str, PreemptResult] = {}
    for challenger in sorted(challengers, key=_key):
        results[challenger.engine_id.strip()] = _one(challenger, holders, holder_bay, taken)
    return tuple(results[challenger.engine_id.strip()] for challenger in challengers)


def _one(
    challenger: BayHold,
    holders: Sequence[BayHold],
    holder_bay: dict[str, BayHold],
    taken: set[str],
) -> PreemptResult:
    engine_id = challenger.engine_id.strip()
    if not _is_aog(challenger):
        return PreemptResult(engine_id, None, PreemptStatus.NOT_AOG, None)
    own = holder_bay.get(engine_id)
    if own is not None:
        return PreemptResult(engine_id, own.bay_id.strip(), PreemptStatus.KEPT, None)
    same = [
        hold
        for hold in holders
        if hold.slot is challenger.slot
        and hold.engine_model.strip() == challenger.engine_model.strip()
        and hold.bay_id.strip() not in taken
    ]
    displaceable = [hold for hold in same if not hold.inducted and _ahead(challenger, hold)]
    if displaceable:
        chosen = min(displaceable, key=lambda hold: hold.bay_id.strip())
        taken.add(chosen.bay_id.strip())
        return PreemptResult(engine_id, chosen.bay_id.strip(), PreemptStatus.TAKEN, chosen.engine_id.strip())
    if any(hold.inducted for hold in same):
        return PreemptResult(engine_id, None, PreemptStatus.REFUSED, None)
    if same:
        return PreemptResult(engine_id, None, PreemptStatus.KEPT, None)
    return PreemptResult(engine_id, None, PreemptStatus.NO_BAY, None)


def _is_aog(challenger: BayHold) -> bool:
    if challenger.inducted or challenger.slot is not PlanningSlot.THIS_SHIFT:
        return False
    rul = challenger.predicted_rul_cycles_adjusted
    if rul is None:
        return False
    return float(rul) <= AOG_CYCLES


def _ahead(challenger: BayHold, holder: BayHold) -> bool:
    return _key(challenger) < _key(holder)


def _key(hold: BayHold) -> tuple[int, int, float, str]:
    rul = hold.predicted_rul_cycles_adjusted
    missing = rul is None
    rul_value = float("inf") if missing else float(rul)
    return (hold.urgency, int(missing), rul_value, hold.engine_id.strip())


def _check(holders: Sequence[BayHold], challengers: Sequence[BayHold]) -> None:
    bays: set[str] = set()
    engines: set[str] = set()
    for hold in (*holders, *challengers):
        _check_one(hold)
    for hold in holders:
        bay_id = hold.bay_id.strip()
        engine_id = hold.engine_id.strip()
        if bay_id in bays:
            raise ValueError(f"duplicate bay_id {bay_id}")
        if engine_id in engines:
            raise ValueError(f"duplicate holder {engine_id}")
        bays.add(bay_id)
        engines.add(engine_id)
    seen: set[str] = set()
    for challenger in challengers:
        engine_id = challenger.engine_id.strip()
        if engine_id in seen:
            raise ValueError(f"duplicate challenger {engine_id}")
        seen.add(engine_id)


def _check_one(hold: BayHold) -> None:
    if not isinstance(hold.slot, PlanningSlot):
        raise ValueError(f"slot must be a PlanningSlot, got {hold.slot!r}")
    if not hold.engine_id.strip():
        raise ValueError("engine_id must not be blank")
    if not hold.bay_id.strip():
        raise ValueError("bay_id must not be blank")
    if not hold.engine_model.strip():
        raise ValueError("engine_model must not be blank")
    if not isinstance(hold.inducted, bool):
        raise ValueError(f"inducted must be a bool, got {hold.inducted!r}")
    if hold.urgency < 0:
        raise ValueError(f"urgency must be >= 0, got {hold.urgency}")
    rul = hold.predicted_rul_cycles_adjusted
    if rul is not None and (not math.isfinite(float(rul)) or float(rul) < 0):
        raise ValueError(f"predicted_rul_cycles_adjusted must be >= 0, got {rul!r}")
