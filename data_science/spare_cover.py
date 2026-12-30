"""On-shelf spare engines a removal is allowed to claim.

A leased serial is already promised to another tail. A serial in the shop is
the one being repaired. An unserviceable serial covers nobody. Only
``ON_SHELF`` serials can be claimed, and two engines cannot share one.

:func:`family_cover` is the shelf count for a model. :func:`claim_spares`
hands those serials to the most urgent requests first, in the shop CSV order:
urgency, then aged RUL (a missing RUL last), then engine id. One spare and
two due engines of that family covers the first and leaves the second short.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum


class SpareState(StrEnum):
    """Where a spare serial sits. Only ``ON_SHELF`` can be claimed."""

    ON_SHELF = "ON_SHELF"
    LEASED = "LEASED"
    IN_SHOP = "IN_SHOP"
    UNSERVICEABLE = "UNSERVICEABLE"


class CoverStatus(StrEnum):
    """Whether a request received an on-shelf serial."""

    COVERED = "COVERED"
    SHORT = "SHORT"
    NOT_REQUIRED = "NOT_REQUIRED"


@dataclass(frozen=True, slots=True)
class SpareUnit:
    """One spare serial of one engine model."""

    serial: str
    engine_model: str
    state: SpareState


@dataclass(frozen=True, slots=True)
class FamilyCover:
    """Shelf counts for one model. ``status`` is covered when on-shelf meets ``required``."""

    engine_model: str
    required: int
    on_shelf: int
    leased: int
    in_shop: int
    unserviceable: int

    @property
    def status(self) -> CoverStatus:
        """Covered only by serials that are physically on the shelf."""
        if self.on_shelf >= self.required:
            return CoverStatus.COVERED
        return CoverStatus.SHORT


@dataclass(frozen=True, slots=True)
class SpareRequest:
    """An engine that needs one serial of its own model."""

    engine_id: str
    engine_model: str
    urgency: int
    predicted_rul_cycles_adjusted: float | None


@dataclass(frozen=True, slots=True)
class SpareClaim:
    """The serial assigned to one request, or none when the shelf ran out."""

    engine_id: str
    engine_model: str
    serial: str | None
    status: CoverStatus


def family_cover(engine_model: str, units: Sequence[SpareUnit], *, required: int = 1) -> FamilyCover:
    """Count every state of ``engine_model``. Other models are ignored.

    Raises:
        ValueError: the model is blank, ``required`` is below 1, or a unit is malformed.
    """
    model = _model(engine_model)
    if required < 1:
        raise ValueError(f"required must be >= 1, got {required}")
    counts = {state: 0 for state in SpareState}
    for unit in units:
        _check_unit(unit)
        if unit.engine_model.strip() != model:
            continue
        counts[unit.state] += 1
    return FamilyCover(
        engine_model=model,
        required=required,
        on_shelf=counts[SpareState.ON_SHELF],
        leased=counts[SpareState.LEASED],
        in_shop=counts[SpareState.IN_SHOP],
        unserviceable=counts[SpareState.UNSERVICEABLE],
    )


def claim_spares(requests: Sequence[SpareRequest], units: Sequence[SpareUnit]) -> tuple[SpareClaim, ...]:
    """Assign one on-shelf serial per request, most urgent first.

    The returned order is the request order, not the urgency order, so a caller
    can zip claims back onto its own rows. Serials of one model are handed out
    from the lowest serial upward, which keeps a re-run on the same shelf stable.

    Raises:
        ValueError: a serial or an engine id is duplicated or blank, a state is not
        a :class:`SpareState`, or an aged RUL is negative or not finite.
    """
    _check_units(units)
    _check_requests(requests)
    shelves: dict[str, list[str]] = {}
    for unit in units:
        if unit.state is not SpareState.ON_SHELF:
            continue
        shelves.setdefault(unit.engine_model.strip(), []).append(unit.serial.strip())
    for serials in shelves.values():
        serials.sort()
    pools = {model: list(serials) for model, serials in shelves.items()}
    claims: list[SpareClaim] = []
    for request in sorted(requests, key=_request_key):
        pool = pools.get(request.engine_model.strip(), [])
        serial = pool.pop(0) if pool else None
        claims.append(
            SpareClaim(
                engine_id=request.engine_id.strip(),
                engine_model=request.engine_model.strip(),
                serial=serial,
                status=CoverStatus.COVERED if serial is not None else CoverStatus.SHORT,
            )
        )
    by_engine = {claim.engine_id: claim for claim in claims}
    return tuple(by_engine[request.engine_id.strip()] for request in requests)


def _request_key(request: SpareRequest) -> tuple[int, int, float, str]:
    rul = request.predicted_rul_cycles_adjusted
    missing = rul is None
    rul_value = float("inf") if missing else float(rul)
    return (request.urgency, int(missing), rul_value, request.engine_id.strip())


def _model(engine_model: str) -> str:
    model = engine_model.strip()
    if not model:
        raise ValueError("engine_model must not be blank")
    return model


def _check_unit(unit: SpareUnit) -> None:
    if not isinstance(unit.state, SpareState):
        raise ValueError(f"spare state must be a SpareState, got {unit.state!r}")
    if not unit.serial.strip():
        raise ValueError("spare serial must not be blank")
    _model(unit.engine_model)


def _check_units(units: Sequence[SpareUnit]) -> None:
    seen: set[str] = set()
    for unit in units:
        _check_unit(unit)
        serial = unit.serial.strip()
        if serial in seen:
            raise ValueError(f"duplicate spare serial {serial}")
        seen.add(serial)


def _check_requests(requests: Sequence[SpareRequest]) -> None:
    seen: set[str] = set()
    for request in requests:
        engine_id = request.engine_id.strip()
        if not engine_id:
            raise ValueError("engine_id must not be blank")
        if engine_id in seen:
            raise ValueError(f"duplicate spare request {engine_id}")
        seen.add(engine_id)
        _model(request.engine_model)
        if request.urgency < 0:
            raise ValueError(f"urgency must be >= 0, got {request.urgency}")
        rul = request.predicted_rul_cycles_adjusted
        if rul is None:
            continue
        if not math.isfinite(float(rul)) or float(rul) < 0:
            raise ValueError(f"predicted_rul_cycles_adjusted must be >= 0, got {rul!r}")
