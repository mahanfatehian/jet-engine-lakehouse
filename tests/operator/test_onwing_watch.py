"""Inside the watch an exceedance recalls. It does not become a removal."""

from __future__ import annotations

from dataclasses import fields

import pytest
from onwing_watch import WATCH_CYCLES, WATCH_HOURS, WatchAction, WatchDecision, WatchReason, decide_watch


def _watch(**overrides: object) -> WatchDecision:
    base: dict[str, object] = {
        "dispatched": True,
        "cycles_since_dispatch": 3,
        "hours_since_dispatch": 6.0,
        "borescope_clean": None,
        "debris_clean": None,
        "exceedance": False,
    }
    base.update(overrides)
    return decide_watch(**base)  # type: ignore[arg-type]


def test_the_window_is_ten_cycles_and_twenty_five_hours_and_the_corner_still_closes() -> None:
    assert WATCH_CYCLES == 10
    assert WATCH_HOURS == 25.0
    assert [field.name for field in fields(WatchDecision)] == ["action", "reason"]
    assert _watch().reason is WatchReason.WATCH_OPEN
    closed = _watch(
        cycles_since_dispatch=WATCH_CYCLES,
        hours_since_dispatch=WATCH_HOURS,
        borescope_clean=True,
        debris_clean=True,
    )
    assert closed.action is WatchAction.CLOSED
    assert closed.reason is WatchReason.WATCH_CLOSED
    # Either clock ending leaves the window.
    past_cycles = _watch(cycles_since_dispatch=WATCH_CYCLES + 1, hours_since_dispatch=1)
    assert past_cycles.reason is WatchReason.CHECK_OVERDUE
    assert _watch(hours_since_dispatch=WATCH_HOURS + 0.01).reason is WatchReason.CHECK_OVERDUE


def test_an_exceedance_inside_recalls_and_one_outside_does_not_open_a_removal() -> None:
    recall = _watch(exceedance=True, borescope_clean=True, debris_clean=True)
    assert recall.action is WatchAction.RECALL
    assert recall.reason is WatchReason.RECALL_EXCEEDANCE
    dirty_and_loud = _watch(exceedance=True, borescope_clean=False)
    assert dirty_and_loud.reason is WatchReason.RECALL_EXCEEDANCE
    # Outside, the exceedance is somebody else's decision. The watch only sees the checks.
    late = _watch(
        cycles_since_dispatch=11,
        exceedance=True,
        borescope_clean=True,
        debris_clean=True,
    )
    assert late.action is WatchAction.HOLD
    assert late.reason is WatchReason.CHECK_LATE
    overdue = _watch(cycles_since_dispatch=11, exceedance=True)
    assert overdue.reason is WatchReason.CHECK_OVERDUE
    assert not any(reason.value.startswith("REMOVE") for reason in WatchReason)


def test_a_failed_check_is_dirty_and_an_undispatched_engine_has_no_watch() -> None:
    assert _watch(borescope_clean=False, debris_clean=True).reason is WatchReason.CHECK_DIRTY
    assert _watch(cycles_since_dispatch=12, debris_clean=False).reason is WatchReason.CHECK_DIRTY
    assert _watch(borescope_clean=True, debris_clean=None).reason is WatchReason.WATCH_OPEN
    quiet = _watch(dispatched=False, exceedance=True, cycles_since_dispatch=None, hours_since_dispatch=None)
    assert quiet.action is WatchAction.HOLD
    assert quiet.reason is WatchReason.NOT_DISPATCHED


def test_a_dispatched_engine_without_a_clock_is_rejected() -> None:
    with pytest.raises(ValueError, match="cycles_since_dispatch"):
        _watch(cycles_since_dispatch=None)
    with pytest.raises(ValueError, match="hours_since_dispatch"):
        _watch(hours_since_dispatch=-1)
    with pytest.raises(ValueError, match="cycles_since_dispatch"):
        _watch(cycles_since_dispatch=True)
    with pytest.raises(ValueError, match="exceedance"):
        _watch(exceedance=1)
    with pytest.raises(ValueError, match="dispatched"):
        _watch(dispatched="yes")
