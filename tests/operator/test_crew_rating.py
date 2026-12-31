"""Crew: one person, the exact workscope, and enough hours left to finish it."""

from __future__ import annotations

import pytest
from crew_rating import CrewCard, CrewRequest, CrewStatus, assign_crew
from workscope import Workscope


def _card(person_id: str, workscope: Workscope, hours: float, model: str = "JT9D-7R4") -> CrewCard:
    return CrewCard(person_id, model, workscope, hours)


def _request(
    engine_id: str,
    workscope: Workscope = Workscope.FAN,
    hours: float = 8,
    urgency: int = 0,
    rul: float | None = 5,
    model: str = "JT9D-7R4",
) -> CrewRequest:
    return CrewRequest(engine_id, model, workscope, hours, urgency, rul)


def test_the_more_urgent_engine_takes_the_lowest_current_person_id() -> None:
    cards = (
        _card("CREW-2", Workscope.FAN, 40),
        _card("CREW-1", Workscope.FAN, 8),
        _card("CREW-9", Workscope.FULL, 40),
    )
    requests = (
        _request("JT9D-002", urgency=1, rul=4),
        _request("JT9D-001", urgency=0, rul=20),
    )
    assigned = {item.engine_id: item for item in assign_crew(requests, cards)}
    assert assigned["JT9D-001"].person_id == "CREW-1"
    assert assigned["JT9D-001"].status is CrewStatus.COVERED
    assert assigned["JT9D-002"].person_id == "CREW-2"
    assert assigned["JT9D-002"].status is CrewStatus.COVERED
    again = assign_crew(requests, cards)
    assert [item.person_id for item in again] == ["CREW-2", "CREW-1"]


def test_a_full_engine_card_does_not_sign_a_module_and_a_short_rating_is_expired() -> None:
    cards = (
        _card("CREW-FULL", Workscope.FULL, 40),
        _card("CREW-HOT", Workscope.HOT_SECTION, 10),
    )
    fan = assign_crew((_request("JT9D-001", Workscope.FAN, 8),), cards)[0]
    hot = assign_crew((_request("JT9D-002", Workscope.HOT_SECTION, 18),), cards)[0]
    full = assign_crew((_request("JT9D-003", Workscope.FULL, 36),), cards)[0]
    assert fan.status is CrewStatus.UNQUALIFIED
    assert fan.person_id is None
    assert hot.status is CrewStatus.EXPIRED
    assert hot.person_id is None
    assert full.status is CrewStatus.COVERED
    assert full.person_id == "CREW-FULL"


def test_a_taken_signer_is_no_crew_and_an_empty_roster_is_not_unqualified() -> None:
    cards = (_card("CREW-1", Workscope.FAN, 40),)
    requests = (
        _request("JT9D-001", urgency=0),
        _request("JT9D-002", urgency=1),
    )
    assigned = {item.engine_id: item for item in assign_crew(requests, cards)}
    assert assigned["JT9D-001"].status is CrewStatus.COVERED
    assert assigned["JT9D-002"].status is CrewStatus.NO_CREW
    empty = assign_crew((_request("JT9D-001"),), ())[0]
    assert empty.status is CrewStatus.NO_CREW
    unnamed = assign_crew((_request("JT9D-001", Workscope.UNSPECIFIED, 0),), cards)[0]
    assert unnamed.status is CrewStatus.UNSPECIFIED
    assert unnamed.person_id is None


def test_equal_hours_still_cover_and_a_bad_card_is_rejected() -> None:
    covered = assign_crew((_request("JT9D-001", hours=8),), (_card("CREW-1", Workscope.FAN, 8),))[0]
    assert covered.status is CrewStatus.COVERED
    with pytest.raises(ValueError, match="duplicate crew"):
        assign_crew((), (_card("CREW-1", Workscope.FAN, 8), _card("CREW-1", Workscope.FAN, 9)))
    with pytest.raises(ValueError, match="hours_remaining"):
        assign_crew((), (_card("CREW-1", Workscope.FAN, -1),))
    with pytest.raises(ValueError, match="standard_hours"):
        assign_crew((_request("JT9D-001", hours=0),), ())
