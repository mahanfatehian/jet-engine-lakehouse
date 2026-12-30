"""Bay booking: one engine per bay, and only in the slot that bay is open."""

from __future__ import annotations

import pytest
from bay_calendar import Bay, BayBooking, BayRequest, BookStatus, book_bays
from planning_slot import PlanningSlot

JT9D = "JT9D-7R4"
CFM = "CFM56-7B"


def _bay(
    bay_id: str,
    slot: PlanningSlot = PlanningSlot.THIS_SHIFT,
    models: frozenset[str] | None = None,
    booked: str | None = None,
) -> Bay:
    return Bay(bay_id=bay_id, slot=slot, models=models or frozenset({JT9D}), booked_engine_id=booked)


def _request(
    engine_id: str,
    slot: PlanningSlot = PlanningSlot.THIS_SHIFT,
    urgency: int = 0,
    rul: float | None = 10.0,
    model: str = JT9D,
) -> BayRequest:
    return BayRequest(
        engine_id=engine_id,
        engine_model=model,
        slot=slot,
        urgency=urgency,
        predicted_rul_cycles_adjusted=rul,
    )


def test_the_most_urgent_engine_gets_the_lowest_free_bay() -> None:
    bookings = book_bays(
        (_request("JT9D-002", urgency=1), _request("JT9D-001", urgency=0)),
        (_bay("BAY-2"), _bay("BAY-1")),
    )
    by_id = {booking.engine_id: booking for booking in bookings}
    assert by_id["JT9D-001"] == BayBooking("JT9D-001", "BAY-1", PlanningSlot.THIS_SHIFT, BookStatus.BOOKED)
    assert by_id["JT9D-002"] == BayBooking("JT9D-002", "BAY-2", PlanningSlot.THIS_SHIFT, BookStatus.BOOKED)


def test_a_single_bay_goes_to_the_more_urgent_engine_and_the_other_waits() -> None:
    bookings = book_bays(
        (_request("JT9D-002", urgency=0), _request("JT9D-001", urgency=1)),
        (_bay("BAY-9"),),
    )
    by_id = {booking.engine_id: booking for booking in bookings}
    assert by_id["JT9D-002"].bay_id == "BAY-9"
    assert by_id["JT9D-001"].status is BookStatus.NO_BAY


def test_a_this_shift_removal_cannot_borrow_tomorrow_bay_or_another_family() -> None:
    bays = (
        _bay("BAY-N", slot=PlanningSlot.NEXT_DAY),
        _bay("BAY-C", models=frozenset({CFM})),
    )
    booking = book_bays((_request("JT9D-001"),), bays)[0]
    assert booking.status is BookStatus.NO_BAY
    assert booking.bay_id is None


def test_an_already_booked_bay_stays_taken_and_the_holder_keeps_it() -> None:
    bays = (_bay("BAY-1", booked="JT9D-001"), _bay("BAY-2"))
    bookings = book_bays((_request("JT9D-009"), _request("JT9D-001", urgency=1)), bays)
    by_id = {booking.engine_id: booking for booking in bookings}
    assert by_id["JT9D-001"] == BayBooking("JT9D-001", "BAY-1", PlanningSlot.THIS_SHIFT, BookStatus.BOOKED)
    assert by_id["JT9D-009"].bay_id == "BAY-2"


def test_unknown_is_not_a_full_shop_and_later_is_not_this_week() -> None:
    unknown = book_bays((_request("JT9D-001", slot=PlanningSlot.UNKNOWN),), (_bay("BAY-1"),))[0]
    later = book_bays((_request("JT9D-001", slot=PlanningSlot.LATER),), (_bay("BAY-1"),))[0]
    assert unknown.status is BookStatus.NO_SLOT
    assert later.status is BookStatus.NOT_THIS_WEEK
    assert unknown.bay_id is None
    assert later.bay_id is None


def test_equal_urgency_books_the_lower_rul_first() -> None:
    bookings = book_bays(
        (_request("JT9D-002", rul=30.0), _request("JT9D-001", rul=4.0), _request("JT9D-003", rul=None)),
        (_bay("BAY-1"),),
    )
    by_id = {booking.engine_id: booking for booking in bookings}
    assert by_id["JT9D-001"].status is BookStatus.BOOKED
    assert by_id["JT9D-002"].status is BookStatus.NO_BAY
    assert by_id["JT9D-003"].status is BookStatus.NO_BAY


def test_two_slots_do_not_share_a_bay() -> None:
    bays = (_bay("BAY-S", slot=PlanningSlot.THIS_SHIFT), _bay("BAY-N", slot=PlanningSlot.NEXT_DAY))
    bookings = book_bays(
        (
            _request("JT9D-001", slot=PlanningSlot.THIS_SHIFT),
            _request("JT9D-002", slot=PlanningSlot.NEXT_DAY),
        ),
        bays,
    )
    assert bookings[0].bay_id == "BAY-S"
    assert bookings[1].bay_id == "BAY-N"


def test_a_bay_that_is_not_a_bookable_window_and_duplicate_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="LATER"):
        book_bays((), (_bay("BAY-1", slot=PlanningSlot.LATER),))
    with pytest.raises(ValueError, match="duplicate bay_id"):
        book_bays((), (_bay("BAY-1"), _bay(" BAY-1 ")))
    with pytest.raises(ValueError, match="at least one model"):
        book_bays((), (Bay("BAY-1", PlanningSlot.THIS_SHIFT, frozenset()),))
    with pytest.raises(ValueError, match="duplicate bay request"):
        book_bays((_request("JT9D-001"), _request(" JT9D-001 ")), ())
    with pytest.raises(ValueError, match="booked_engine_id"):
        book_bays((), (_bay("BAY-1", booked="  "),))
