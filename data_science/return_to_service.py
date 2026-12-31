"""Return to the wing only the serial that was inducted and passed test.

A release is not a return, and a passing test on a different serial is not
a return of the engine that left the wing. The spare that went on the wing
has to be the serial the release claimed. A failed test holds even when
every serial matches. A pending test defers. A missing test holds: there
is nothing to wait for a result of.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class TestResult(StrEnum):
    """What the test cell wrote down."""

    PASS = "PASS"
    FAIL = "FAIL"
    PENDING = "PENDING"


class RtsAction(StrEnum):
    """Whether the engine may go back on the wing."""

    RETURN = "RETURN"
    HOLD = "HOLD"
    DEFER = "DEFER"


class RtsReason(StrEnum):
    """Why the return action was chosen."""

    RETURNED = "RETURNED"
    NOT_INDUCTED = "NOT_INDUCTED"
    NO_TEST = "NO_TEST"
    SERIAL_MISMATCH = "SERIAL_MISMATCH"
    TEST_FAILED = "TEST_FAILED"
    TEST_PENDING = "TEST_PENDING"
    SPARE_MISMATCH = "SPARE_MISMATCH"


@dataclass(frozen=True, slots=True)
class ReturnDecision:
    """One engine's return-to-service decision."""

    action: RtsAction
    reason: RtsReason


def decide_return(
    *,
    inducted: bool,
    test_result: str | None,
    inducted_serial: str,
    tested_serial: str | None,
    claimed_spare: str,
    on_wing_serial: str | None,
) -> ReturnDecision:
    """Decide whether this engine may return to the wing.

    A serial check runs once a test row exists, including a pending or a
    failed row: waiting on the wrong engine is not a pending test. A failed
    test of the right serial is the failure, not the serial.

    Raises:
        ValueError: a required serial is blank, or ``test_result`` is not a
        test result.
    """
    if not isinstance(inducted, bool):
        raise ValueError(f"inducted must be a bool, got {inducted!r}")
    inducted_id = _serial(inducted_serial, "inducted_serial")
    spare = _serial(claimed_spare, "claimed_spare")
    if not inducted:
        return ReturnDecision(RtsAction.HOLD, RtsReason.NOT_INDUCTED)
    if test_result is None:
        return ReturnDecision(RtsAction.HOLD, RtsReason.NO_TEST)
    result = _result(test_result)
    tested = _present_serial(tested_serial, "tested_serial")
    if tested != inducted_id:
        return ReturnDecision(RtsAction.HOLD, RtsReason.SERIAL_MISMATCH)
    if result is TestResult.FAIL:
        return ReturnDecision(RtsAction.HOLD, RtsReason.TEST_FAILED)
    if result is TestResult.PENDING:
        return ReturnDecision(RtsAction.DEFER, RtsReason.TEST_PENDING)
    on_wing = _present_serial(on_wing_serial, "on_wing_serial")
    if on_wing != spare:
        return ReturnDecision(RtsAction.HOLD, RtsReason.SPARE_MISMATCH)
    return ReturnDecision(RtsAction.RETURN, RtsReason.RETURNED)


def _result(value: str) -> TestResult:
    try:
        return TestResult(value.strip().upper())
    except ValueError as exc:
        known = ", ".join(item.value for item in TestResult)
        raise ValueError(f"test_result must be one of {known}, got {value!r}") from exc


def _serial(value: str, name: str) -> str:
    serial = value.strip()
    if not serial:
        raise ValueError(f"{name} must not be blank")
    return serial


def _present_serial(value: str | None, name: str) -> str:
    if value is None:
        return ""
    return value.strip() or ""
