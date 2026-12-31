"""One current crew card per engine, for that model and that workscope.

A card for the full engine does not sign a fan visit, and a card for the
fan does not sign the full engine. The card has to be current for the
standard hours of the job: a rating with fewer hours left than the visit
is expired, not almost qualified. Expired cards are not assigned. Two
engines do not share a person. The most urgent engine takes the lowest
person id among the cards that fit, so a re-run signs the same name.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from workscope import Workscope


class CrewStatus(StrEnum):
    """Whether a request received a person who may sign the visit."""

    COVERED = "COVERED"
    EXPIRED = "EXPIRED"
    UNQUALIFIED = "UNQUALIFIED"
    NO_CREW = "NO_CREW"
    UNSPECIFIED = "UNSPECIFIED"


@dataclass(frozen=True, slots=True)
class CrewCard:
    """One rating: a person, a model, a workscope, hours until it lapses."""

    person_id: str
    engine_model: str
    workscope: Workscope
    hours_remaining: float


@dataclass(frozen=True, slots=True)
class CrewRequest:
    """An engine that needs one signer for its workscope."""

    engine_id: str
    engine_model: str
    workscope: Workscope
    standard_hours: float
    urgency: int
    predicted_rul_cycles_adjusted: float | None


@dataclass(frozen=True, slots=True)
class CrewAssignment:
    """The person assigned to one request, or none."""

    engine_id: str
    person_id: str | None
    status: CrewStatus


def assign_crew(
    requests: Sequence[CrewRequest],
    cards: Sequence[CrewCard],
) -> tuple[CrewAssignment, ...]:
    """Assign ``cards`` to ``requests``, most urgent first.

    The returned order is the request order. An unspecified workscope does
    not consume a person. An empty card list is ``NO_CREW`` for every named
    job. A list that has people, none of them rated for this model and
    workscope, is ``UNQUALIFIED``. A matching card whose hours are short of
    the job, and no current card left, is ``EXPIRED``. A current card that
    a more urgent engine already took leaves ``NO_CREW``: the skill exists
    and nobody is free.

    Raises:
        ValueError: an id is blank, a card or an engine is duplicated, a
        workscope is not a workscope, or an hour count or aged RUL is
        negative or not finite.
    """
    _check_cards(cards)
    _check_requests(requests)
    if not cards:
        return tuple(_empty(request) for request in requests)
    pool = list(cards)
    taken: set[str] = set()
    assigned: dict[str, CrewAssignment] = {}
    for request in sorted(requests, key=_request_key):
        assigned[request.engine_id.strip()] = _assign_one(request, pool, taken)
    return tuple(assigned[request.engine_id.strip()] for request in requests)


def _empty(request: CrewRequest) -> CrewAssignment:
    engine_id = request.engine_id.strip()
    if request.workscope is Workscope.UNSPECIFIED:
        return CrewAssignment(engine_id, None, CrewStatus.UNSPECIFIED)
    return CrewAssignment(engine_id, None, CrewStatus.NO_CREW)


def _assign_one(
    request: CrewRequest,
    pool: Sequence[CrewCard],
    taken: set[str],
) -> CrewAssignment:
    engine_id = request.engine_id.strip()
    if request.workscope is Workscope.UNSPECIFIED:
        return CrewAssignment(engine_id, None, CrewStatus.UNSPECIFIED)
    model = request.engine_model.strip()
    matching = [
        card
        for card in pool
        if card.person_id.strip() not in taken
        and card.engine_model.strip() == model
        and card.workscope is request.workscope
    ]
    current = [card for card in matching if card.hours_remaining >= request.standard_hours]
    if current:
        chosen = min(current, key=lambda card: card.person_id.strip())
        taken.add(chosen.person_id.strip())
        return CrewAssignment(engine_id, chosen.person_id.strip(), CrewStatus.COVERED)
    if matching:
        return CrewAssignment(engine_id, None, CrewStatus.EXPIRED)
    qualified_anywhere = [
        card
        for card in pool
        if card.engine_model.strip() == model
        and card.workscope is request.workscope
        and card.hours_remaining >= request.standard_hours
    ]
    if qualified_anywhere:
        return CrewAssignment(engine_id, None, CrewStatus.NO_CREW)
    return CrewAssignment(engine_id, None, CrewStatus.UNQUALIFIED)


def _request_key(request: CrewRequest) -> tuple[int, int, float, str]:
    rul = request.predicted_rul_cycles_adjusted
    missing = rul is None
    rul_value = float("inf") if missing else float(rul)
    return (request.urgency, int(missing), rul_value, request.engine_id.strip())


def _check_cards(cards: Sequence[CrewCard]) -> None:
    seen: set[tuple[str, str, Workscope]] = set()
    for card in cards:
        if not isinstance(card.workscope, Workscope) or card.workscope is Workscope.UNSPECIFIED:
            raise ValueError(f"crew workscope must be a named Workscope, got {card.workscope!r}")
        person_id = card.person_id.strip()
        model = card.engine_model.strip()
        if not person_id:
            raise ValueError("person_id must not be blank")
        if not model:
            raise ValueError("engine_model must not be blank")
        key = (person_id, model, card.workscope)
        if key in seen:
            raise ValueError(f"duplicate crew card {person_id} {model} {card.workscope.value}")
        seen.add(key)
        hours = float(card.hours_remaining)
        if not math.isfinite(hours) or hours < 0:
            raise ValueError(f"hours_remaining must be >= 0, got {card.hours_remaining!r}")


def _check_requests(requests: Sequence[CrewRequest]) -> None:
    seen: set[str] = set()
    for request in requests:
        if not isinstance(request.workscope, Workscope):
            raise ValueError(f"workscope must be a Workscope, got {request.workscope!r}")
        engine_id = request.engine_id.strip()
        if not engine_id:
            raise ValueError("engine_id must not be blank")
        if engine_id in seen:
            raise ValueError(f"duplicate crew request {engine_id}")
        seen.add(engine_id)
        if request.workscope is not Workscope.UNSPECIFIED and not request.engine_model.strip():
            raise ValueError("engine_model must not be blank")
        if request.workscope is not Workscope.UNSPECIFIED:
            hours = float(request.standard_hours)
            if not math.isfinite(hours) or hours <= 0:
                raise ValueError(f"standard_hours must be > 0, got {request.standard_hours!r}")
        if request.urgency < 0:
            raise ValueError(f"urgency must be >= 0, got {request.urgency}")
        rul = request.predicted_rul_cycles_adjusted
        if rul is not None and (not math.isfinite(float(rul)) or float(rul) < 0):
            raise ValueError(f"predicted_rul_cycles_adjusted must be >= 0, got {rul!r}")
