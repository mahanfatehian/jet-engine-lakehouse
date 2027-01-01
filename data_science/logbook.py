"""The book that travels with the engine, not a page that left on another serial.

Three pages have to name the serial that returned: the certificate of
release, the test sheet, and the workscope card. A second copy of a page
does not count twice. A page of the right kind for a different serial
does not fill the gap, and it is the reason when that is why the gap is
there. An engine that was not returned is not a missing book.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum


class PageKind(StrEnum):
    """A page the return is not allowed to travel without."""

    CRS = "CRS"
    TEST_SHEET = "TEST_SHEET"
    WORKSCOPE_CARD = "WORKSCOPE_CARD"


REQUIRED_PAGES: tuple[PageKind, ...] = (
    PageKind.CRS,
    PageKind.TEST_SHEET,
    PageKind.WORKSCOPE_CARD,
)


class LogbookStatus(StrEnum):
    """Whether the returned serial's book is complete."""

    COMPLETE = "COMPLETE"
    GAP = "GAP"
    WRONG_SERIAL = "WRONG_SERIAL"
    NOT_RETURNED = "NOT_RETURNED"


@dataclass(frozen=True, slots=True)
class LogbookPage:
    """One page, already tied to a serial."""

    serial: str
    kind: PageKind

    def __post_init__(self) -> None:
        if not isinstance(self.kind, PageKind):
            raise ValueError(f"kind must be a PageKind, got {self.kind!r}")
        if not isinstance(self.serial, str):
            raise ValueError(f"serial must be a string, got {self.serial!r}")
        serial = self.serial.strip()
        if not serial:
            raise ValueError("logbook serial must not be blank")
        if serial != self.serial:
            object.__setattr__(self, "serial", serial)


def judge_logbook(
    *,
    returned: bool,
    returned_serial: str,
    pages: Sequence[LogbookPage],
) -> LogbookStatus:
    """Whether ``pages`` complete the book of ``returned_serial``.

    A missing kind that does exist for another serial is
    ``WRONG_SERIAL``. A missing kind that nobody filed is ``GAP``.
    One wrong page is enough for ``WRONG_SERIAL`` even when another
    required kind is simply absent.

    Raises:
        ValueError: the return flag or the serial is unusable, or a page
        is not a ``LogbookPage``.
    """
    if not isinstance(returned, bool):
        raise ValueError(f"returned must be a bool, got {returned!r}")
    serial = _serial(returned_serial)
    filed = _filed(pages)
    if not returned:
        return LogbookStatus.NOT_RETURNED
    present = filed.get(serial, frozenset())
    missing = [kind for kind in REQUIRED_PAGES if kind not in present]
    if not missing:
        return LogbookStatus.COMPLETE
    wrong = set().union(*(kinds for owner, kinds in filed.items() if owner != serial))
    if any(kind in wrong for kind in missing):
        return LogbookStatus.WRONG_SERIAL
    return LogbookStatus.GAP


def _serial(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"returned_serial must be a string, got {value!r}")
    serial = value.strip()
    if not serial:
        raise ValueError("returned_serial must not be blank")
    return serial


def _filed(pages: Sequence[LogbookPage]) -> dict[str, frozenset[PageKind]]:
    found: dict[str, set[PageKind]] = {}
    for page in pages:
        if not isinstance(page, LogbookPage):
            raise ValueError(f"pages must be LogbookPage values, got {page!r}")
        found.setdefault(page.serial, set()).add(page.kind)
    return {serial: frozenset(kinds) for serial, kinds in found.items()}
