"""Consumable kits are not the rotable bill of materials.

A kit is on the crib shelf or it is not. There is no lead time to hide
behind, and a fan kit does not cover a hot-section visit. A full-engine
kit is its own line: the three module kits on the shelf are not a full
kit. Each induction consumes ``quantity`` of every line of that model and
workscope. A claim that would drive a line negative consumes nothing, so
the next engine still sees what is physically there. Most urgent first,
and the result follows the request order.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from workscope import Workscope


class KitStatus(StrEnum):
    """Whether the crib can issue the kit for this workscope."""

    READY = "READY"
    SHORT = "SHORT"
    NO_KIT = "NO_KIT"
    UNSPECIFIED = "UNSPECIFIED"


@dataclass(frozen=True, slots=True)
class KitLine:
    """One crib line of one model's workscope."""

    engine_model: str
    workscope: Workscope
    kit_code: str
    on_hand: int
    quantity: int


@dataclass(frozen=True, slots=True)
class KitRequest:
    """An engine asking for the kit of its workscope."""

    engine_id: str
    engine_model: str
    workscope: Workscope
    urgency: int
    predicted_rul_cycles_adjusted: float | None


@dataclass(frozen=True, slots=True)
class KitClaim:
    """Whether one request was issued a kit."""

    engine_id: str
    status: KitStatus


def claim_kits(requests: Sequence[KitRequest], lines: Sequence[KitLine]) -> tuple[KitClaim, ...]:
    """Issue kits to ``requests``, most urgent first.

    Raises:
        ValueError: a code or id is blank or duplicated, a workscope is not
        a named workscope on a line, a quantity is below 1, on-hand is
        negative, or an aged RUL is negative or not finite.
    """
    _check_lines(lines)
    _check_requests(requests)
    stock: dict[tuple[str, Workscope], dict[str, list[int]]] = {}
    for line in lines:
        key = (line.engine_model.strip(), line.workscope)
        bucket = stock.setdefault(key, {})
        bucket[line.kit_code.strip()] = [line.on_hand, line.quantity]
    claims: dict[str, KitClaim] = {}
    for request in sorted(requests, key=_request_key):
        claims[request.engine_id.strip()] = _claim_one(request, stock)
    return tuple(claims[request.engine_id.strip()] for request in requests)


def _claim_one(
    request: KitRequest,
    stock: dict[tuple[str, Workscope], dict[str, list[int]]],
) -> KitClaim:
    engine_id = request.engine_id.strip()
    if request.workscope is Workscope.UNSPECIFIED:
        return KitClaim(engine_id, KitStatus.UNSPECIFIED)
    key = (request.engine_model.strip(), request.workscope)
    lines = stock.get(key)
    if not lines:
        return KitClaim(engine_id, KitStatus.NO_KIT)
    if any(on_hand < quantity for on_hand, quantity in lines.values()):
        return KitClaim(engine_id, KitStatus.SHORT)
    for code, counts in lines.items():
        counts[0] -= counts[1]
        lines[code] = counts
    return KitClaim(engine_id, KitStatus.READY)


def _request_key(request: KitRequest) -> tuple[int, int, float, str]:
    rul = request.predicted_rul_cycles_adjusted
    missing = rul is None
    rul_value = float("inf") if missing else float(rul)
    return (request.urgency, int(missing), rul_value, request.engine_id.strip())


def _check_lines(lines: Sequence[KitLine]) -> None:
    seen: set[tuple[str, Workscope, str]] = set()
    for line in lines:
        if not isinstance(line.workscope, Workscope) or line.workscope is Workscope.UNSPECIFIED:
            raise ValueError(f"kit workscope must be a named Workscope, got {line.workscope!r}")
        model = line.engine_model.strip()
        code = line.kit_code.strip()
        if not model:
            raise ValueError("engine_model must not be blank")
        if not code:
            raise ValueError("kit_code must not be blank")
        key = (model, line.workscope, code)
        if key in seen:
            raise ValueError(f"duplicate kit line {model} {line.workscope.value} {code}")
        seen.add(key)
        if line.quantity < 1:
            raise ValueError(f"quantity must be >= 1, got {line.quantity}")
        if line.on_hand < 0:
            raise ValueError(f"on_hand must be >= 0, got {line.on_hand}")


def _check_requests(requests: Sequence[KitRequest]) -> None:
    seen: set[str] = set()
    for request in requests:
        if not isinstance(request.workscope, Workscope):
            raise ValueError(f"workscope must be a Workscope, got {request.workscope!r}")
        engine_id = request.engine_id.strip()
        if not engine_id:
            raise ValueError("engine_id must not be blank")
        if engine_id in seen:
            raise ValueError(f"duplicate kit request {engine_id}")
        seen.add(engine_id)
        if request.workscope is not Workscope.UNSPECIFIED and not request.engine_model.strip():
            raise ValueError("engine_model must not be blank")
        if request.urgency < 0:
            raise ValueError(f"urgency must be >= 0, got {request.urgency}")
        rul = request.predicted_rul_cycles_adjusted
        if rul is not None and (not math.isfinite(float(rul)) or float(rul) < 0):
            raise ValueError(f"predicted_rul_cycles_adjusted must be >= 0, got {rul!r}")
