"""A page for another serial does not close the book, and a duplicate does not count twice."""

from __future__ import annotations

import pytest
from logbook import REQUIRED_PAGES, LogbookPage, LogbookStatus, PageKind, judge_logbook


def _page(kind: PageKind, serial: str = "SP-JT9D-01") -> LogbookPage:
    return LogbookPage(serial, kind)


def _complete() -> tuple[LogbookPage, ...]:
    return tuple(_page(kind) for kind in REQUIRED_PAGES)


def _status(**overrides: object) -> LogbookStatus:
    fields: dict[str, object] = {
        "returned": True,
        "returned_serial": "SP-JT9D-01",
        "pages": _complete(),
    }
    fields.update(overrides)
    return judge_logbook(**fields)  # type: ignore[arg-type]


def test_three_pages_on_the_returned_serial_are_complete_and_a_copy_changes_nothing() -> None:
    assert _status() is LogbookStatus.COMPLETE
    doubled = (*_complete(), _page(PageKind.CRS), _page(PageKind.CRS, "SP-OTHER"))
    assert _status(pages=doubled) is LogbookStatus.COMPLETE
    padded = tuple(_page(kind, " SP-JT9D-01 ") for kind in REQUIRED_PAGES)
    assert _status(returned_serial=" SP-JT9D-01 ", pages=padded) is LogbookStatus.COMPLETE


def test_a_page_that_left_on_another_serial_is_not_a_plain_gap() -> None:
    gap = (_page(PageKind.TEST_SHEET), _page(PageKind.WORKSCOPE_CARD))
    assert _status(pages=gap) is LogbookStatus.GAP
    assert _status(pages=()) is LogbookStatus.GAP
    wrong = (*gap, _page(PageKind.CRS, "SP-OTHER"))
    assert _status(pages=wrong) is LogbookStatus.WRONG_SERIAL
    # One wrong kind is enough even when another kind was never filed.
    mixed = (_page(PageKind.CRS, "SP-OTHER"),)
    assert _status(pages=mixed) is LogbookStatus.WRONG_SERIAL


def test_an_engine_that_was_not_returned_is_not_a_missing_book() -> None:
    assert _status(returned=False, pages=()) is LogbookStatus.NOT_RETURNED
    with pytest.raises(ValueError, match="returned_serial"):
        _status(returned_serial=" ")
    with pytest.raises(ValueError, match="logbook serial"):
        LogbookPage("  ", PageKind.CRS)
    with pytest.raises(ValueError, match="LogbookPage"):
        _status(pages=("CRS",))
    with pytest.raises(ValueError, match="PageKind"):
        LogbookPage("SP-JT9D-01", "CRS")  # type: ignore[arg-type]
