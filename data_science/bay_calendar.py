"""Shop bays: one engine per bay in the slot the bay is open.

A bay lists the models it can take and the slot it is open for. A this-shift
removal cannot borrow a bay that opens tomorrow. A later removal is not booked
at all: the planning week has no bay for it yet, which is not the same as a
full shop. Requests are booked most urgent first, and the lowest bay id among
the bays that fit wins, so a re-run books the same bay.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from planning_slot import PlanningSlot

_BOOKABLE = frozenset({PlanningSlot.THIS_SHIFT, PlanningSlot.NEXT_DAY, PlanningSlot.THIS_WEEK})


class BookStatus(StrEnum):
    """Whether a request received a bay."""

    BOOKED = "BOOKED"
    NO_BAY = "NO_BAY"
    NO_SLOT = "NO_SLOT"
    NOT_THIS_WEEK = "NOT_THIS_WEEK"
    NOT_REQUIRED = "NOT_REQUIRED"


@dataclass(frozen=True, slots=True)
class Bay:
    """One bay, open for one slot, able to take the listed models."""

    bay_id: str
    slot: PlanningSlot
    models: frozenset[str]
    booked_engine_id: str | None = None


@dataclass(frozen=True, slots=True)
class BayRequest:
    """An engine asking for a bay in one slot."""

    engine_id: str
    engine_model: str
    slot: PlanningSlot
    urgency: int
    predicted_rul_cycles_adjusted: float | None


@dataclass(frozen=True, slots=True)
class BayBooking:
    """The bay assigned to one request, or none."""

    engine_id: str
    bay_id: str | None
    slot: PlanningSlot
    status: BookStatus


def book_bays(requests: Sequence[BayRequest], bays: Sequence[Bay]) -> tuple[BayBooking, ...]:
    """Book ``requests`` onto ``bays``. Result order follows ``requests``.

    A bay whose ``booked_engine_id`` is already set stays taken. If that engine
    is in ``requests`` for the same slot, it keeps the bay. Two requests never
    receive the same bay.

    Raises:
        ValueError: a bay id or engine id is duplicated or blank, a slot is not a
        planning slot, a model list is empty, or an aged RUL is negative or not finite.
    """
    _check_bays(bays)
    _check_requests(requests)
    free: dict[str, Bay] = {}
    held: dict[tuple[str, PlanningSlot], str] = {}
    for bay in bays:
        if bay.booked_engine_id:
            held[(bay.booked_engine_id.strip(), bay.slot)] = bay.bay_id.strip()
            continue
        free[bay.bay_id.strip()] = bay
    bookings: dict[str, BayBooking] = {}
    for request in sorted(requests, key=_request_key):
        bookings[request.engine_id.strip()] = _book_one(request, free, held)
    return tuple(bookings[request.engine_id.strip()] for request in requests)


def _book_one(
    request: BayRequest,
    free: dict[str, Bay],
    held: dict[tuple[str, PlanningSlot], str],
) -> BayBooking:
    engine_id = request.engine_id.strip()
    slot = request.slot
    if slot is PlanningSlot.UNKNOWN:
        return BayBooking(engine_id, None, slot, BookStatus.NO_SLOT)
    if slot is PlanningSlot.LATER:
        return BayBooking(engine_id, None, slot, BookStatus.NOT_THIS_WEEK)
    already = held.get((engine_id, slot))
    if already is not None:
        return BayBooking(engine_id, already, slot, BookStatus.BOOKED)
    model = request.engine_model.strip()
    choices = [
        bay_id
        for bay_id, bay in free.items()
        if bay.slot is slot and model in bay.models
    ]
    if not choices:
        return BayBooking(engine_id, None, slot, BookStatus.NO_BAY)
    chosen = min(choices)
    del free[chosen]
    return BayBooking(engine_id, chosen, slot, BookStatus.BOOKED)


def _request_key(request: BayRequest) -> tuple[int, int, float, str]:
    rul = request.predicted_rul_cycles_adjusted
    missing = rul is None
    rul_value = float("inf") if missing else float(rul)
    return (request.urgency, int(missing), rul_value, request.engine_id.strip())


def _check_bays(bays: Sequence[Bay]) -> None:
    seen: set[str] = set()
    for bay in bays:
        if not isinstance(bay.slot, PlanningSlot):
            raise ValueError(f"bay slot must be a PlanningSlot, got {bay.slot!r}")
        bay_id = bay.bay_id.strip()
        if not bay_id:
            raise ValueError("bay_id must not be blank")
        if bay_id in seen:
            raise ValueError(f"duplicate bay_id {bay_id}")
        seen.add(bay_id)
        if not bay.models or any(not model.strip() for model in bay.models):
            raise ValueError(f"bay {bay_id} must list at least one model")
        # LATER and UNKNOWN are not bay windows. A seed that opens one would never be booked.
        if bay.slot not in _BOOKABLE:
            raise ValueError(f"bay {bay_id} cannot open for {bay.slot.value}")
        if bay.booked_engine_id is not None and not bay.booked_engine_id.strip():
            raise ValueError(f"bay {bay_id} booked_engine_id must be an engine id or None")


def _check_requests(requests: Sequence[BayRequest]) -> None:
    seen: set[str] = set()
    for request in requests:
        if not isinstance(request.slot, PlanningSlot):
            raise ValueError(f"request slot must be a PlanningSlot, got {request.slot!r}")
        engine_id = request.engine_id.strip()
        if not engine_id:
            raise ValueError("engine_id must not be blank")
        if engine_id in seen:
            raise ValueError(f"duplicate bay request {engine_id}")
        seen.add(engine_id)
        if not request.engine_model.strip():
            raise ValueError("engine_model must not be blank")
        if request.urgency < 0:
            raise ValueError(f"urgency must be >= 0, got {request.urgency}")
        rul = request.predicted_rul_cycles_adjusted
        if rul is not None and (not math.isfinite(float(rul)) or float(rul) < 0):
            raise ValueError(f"predicted_rul_cycles_adjusted must be >= 0, got {rul!r}")
