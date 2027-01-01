"""Dispatch reads the gates in order. An expired preservation is not a missing page."""

from __future__ import annotations

import pytest
from dispatch_release import (
    DISPATCH_URGENCY,
    REASON_ORDER,
    DispatchAction,
    DispatchReason,
    action_for,
    decide_dispatch,
)
from ground_run import GroundRunStatus
from idle_oil import IdleOilStatus
from install_confirm import InstallStatus
from llp_life import LlpStatus
from logbook import LogbookStatus
from preservation import PreservationStatus


def _dispatch(**overrides: object) -> object:
    fields: dict[str, object] = {
        "preservation": PreservationStatus.FRESH,
        "install": InstallStatus.HUNG,
        "ground": GroundRunStatus.ACCEPTED,
        "oil": IdleOilStatus.CLEAN,
        "llp": LlpStatus.NOT_REQUIRED,
        "logbook": LogbookStatus.COMPLETE,
    }
    fields.update(overrides)
    return decide_dispatch(**fields)  # type: ignore[arg-type]


def test_a_fresh_hang_with_a_clean_book_may_leave_and_the_reason_names_the_action() -> None:
    decision = _dispatch()
    assert decision.action is DispatchAction.DISPATCH
    assert decision.reason is DispatchReason.DISPATCHED
    assert decision.urgency == 0
    covered = _dispatch(llp=LlpStatus.COVERED)
    assert covered.reason is DispatchReason.DISPATCHED
    assert {item.value for item in DispatchReason} == set(REASON_ORDER)
    for reason in DispatchReason:
        action = action_for(reason)
        assert action.value in DISPATCH_URGENCY
        if reason is DispatchReason.DISPATCHED:
            assert action is DispatchAction.DISPATCH
        elif reason is DispatchReason.NOT_INSTALLED:
            assert action is DispatchAction.DEFER
        else:
            assert action is DispatchAction.HOLD


def test_an_earlier_gate_wins_when_a_later_one_would_also_hold() -> None:
    expired = _dispatch(
        preservation=PreservationStatus.EXPIRED,
        install=InstallStatus.NOT_INSTALLED,
        logbook=LogbookStatus.GAP,
    )
    assert expired.reason is DispatchReason.PRESERVATION_EXPIRED
    assert expired.action is DispatchAction.HOLD
    assert expired.urgency == 1
    waiting = _dispatch(install=InstallStatus.NOT_INSTALLED, ground=GroundRunStatus.NO_RUN)
    assert waiting.reason is DispatchReason.NOT_INSTALLED
    assert waiting.action is DispatchAction.DEFER
    assert waiting.urgency == 2
    leak = _dispatch(oil=IdleOilStatus.LEAK, llp=LlpStatus.SHORT, logbook=LogbookStatus.GAP)
    assert leak.reason is DispatchReason.OIL_LEAK
    short = _dispatch(llp=LlpStatus.SHORT, logbook=LogbookStatus.GAP)
    assert short.reason is DispatchReason.LLP_SHORT
    wrong_book = _dispatch(logbook=LogbookStatus.WRONG_SERIAL)
    assert wrong_book.reason is DispatchReason.LOGBOOK_WRONG_SERIAL
    gap = _dispatch(logbook=LogbookStatus.GAP)
    assert gap.reason is DispatchReason.LOGBOOK_GAP
    assert gap.action is DispatchAction.HOLD


def test_each_failing_gate_keeps_its_own_reason() -> None:
    cases = (
        (PreservationStatus.NOT_RETURNED, "preservation", DispatchReason.NOT_RETURNED),
        (PreservationStatus.NO_CLOCK, "preservation", DispatchReason.NO_CLOCK),
        (InstallStatus.SERIAL_MISMATCH, "install", DispatchReason.SERIAL_MISMATCH),
        (InstallStatus.STATION_MISMATCH, "install", DispatchReason.STATION_MISMATCH),
        (InstallStatus.TAIL_MISMATCH, "install", DispatchReason.TAIL_MISMATCH),
        (GroundRunStatus.UNSPECIFIED, "ground", DispatchReason.UNSPECIFIED_SCOPE),
        (GroundRunStatus.NO_RUN, "ground", DispatchReason.NO_GROUND_RUN),
        (GroundRunStatus.WRONG_SERIAL, "ground", DispatchReason.WRONG_SERIAL),
        (GroundRunStatus.OUT_OF_BAND, "ground", DispatchReason.EGT_OUT_OF_BAND),
        (IdleOilStatus.NO_READING, "oil", DispatchReason.NO_OIL_READING),
        (IdleOilStatus.CHIP, "oil", DispatchReason.CHIP_LIGHT),
        (IdleOilStatus.PRESSURE, "oil", DispatchReason.IDLE_OIL_PRESSURE),
        (LlpStatus.NO_STAMP, "llp", DispatchReason.NO_LLP_STAMP),
        (LlpStatus.SERIAL_MISMATCH, "llp", DispatchReason.LLP_SERIAL),
    )
    for status, field, reason in cases:
        decision = _dispatch(**{field: status})
        assert decision.reason is reason
        assert decision.action is action_for(reason)


def test_a_later_gate_that_contradicts_an_earlier_pass_is_a_caller_error() -> None:
    with pytest.raises(ValueError, match="NOT_RETURNED"):
        _dispatch(install=InstallStatus.NOT_RETURNED)
    with pytest.raises(ValueError, match="NOT_HUNG"):
        _dispatch(ground=GroundRunStatus.NOT_HUNG)
    with pytest.raises(ValueError, match="NOT_ACCEPTED"):
        _dispatch(oil=IdleOilStatus.NOT_ACCEPTED)
    with pytest.raises(ValueError, match="preservation"):
        _dispatch(preservation="FRESH")
