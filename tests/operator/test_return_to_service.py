"""Return to service: the serial that passed, and the spare that was claimed."""

from __future__ import annotations

import pytest
from return_to_service import RtsAction, RtsReason, decide_return


def _return(**overrides: object) -> object:
    fields: dict[str, object] = {
        "inducted": True,
        "test_result": "PASS",
        "inducted_serial": "ESN-100",
        "tested_serial": "ESN-100",
        "claimed_spare": "SP-JT9D-01",
        "on_wing_serial": "SP-JT9D-01",
    }
    fields.update(overrides)
    return decide_return(**fields)  # type: ignore[arg-type]


def test_a_passed_test_of_the_inducted_serial_returns_the_claimed_spare() -> None:
    decision = _return()
    assert decision.action is RtsAction.RETURN
    assert decision.reason is RtsReason.RETURNED
    lower = _return(test_result="pass", tested_serial=" esn-100 ")
    # The serial is not case-folded: the cell wrote a different string.
    assert lower.reason is RtsReason.SERIAL_MISMATCH


def test_a_release_that_never_inducted_does_not_return_on_a_passing_test() -> None:
    decision = _return(inducted=False, test_result="PASS")
    assert decision.action is RtsAction.HOLD
    assert decision.reason is RtsReason.NOT_INDUCTED
    missing = _return(test_result=None)
    assert missing.reason is RtsReason.NO_TEST
    assert missing.action is RtsAction.HOLD


def test_the_wrong_serial_is_not_a_failed_test_and_a_failure_of_the_right_one_is() -> None:
    wrong = _return(test_result="FAIL", tested_serial="ESN-999")
    pending_wrong = _return(test_result="PENDING", tested_serial="ESN-999")
    failed = _return(test_result="FAIL")
    pending = _return(test_result="pending")
    spare = _return(on_wing_serial="SP-OTHER")
    missing_wing = _return(on_wing_serial=None)
    missing_tested = _return(tested_serial=None)
    assert wrong.reason is RtsReason.SERIAL_MISMATCH
    assert wrong.action is RtsAction.HOLD
    assert pending_wrong.reason is RtsReason.SERIAL_MISMATCH
    assert failed.reason is RtsReason.TEST_FAILED
    assert failed.action is RtsAction.HOLD
    assert pending.reason is RtsReason.TEST_PENDING
    assert pending.action is RtsAction.DEFER
    assert spare.reason is RtsReason.SPARE_MISMATCH
    assert missing_wing.reason is RtsReason.SPARE_MISMATCH
    assert missing_tested.reason is RtsReason.SERIAL_MISMATCH
    with pytest.raises(ValueError, match="test_result"):
        _return(test_result="GROUND")
    with pytest.raises(ValueError, match="inducted_serial"):
        _return(inducted_serial=" ")
