"""A repair must drop the previous lifecycle out of a rolling window."""

from __future__ import annotations

import pytest
from window_integrity import PulsePoint, crosses_lifecycle, lifecycle_window

ENGINE = "JT9D-001"
FIVE_MINUTES = 300


def _pulse(lifecycle: int, second: float, telemetry_id: int) -> PulsePoint:
    return PulsePoint(ENGINE, lifecycle, telemetry_id, second)


# Failure pulse of lifecycle 1, then the first pulse of lifecycle 2 one second later.
HISTORY = (
    _pulse(1, 0.0, 1),
    _pulse(1, 100.0, 2),
    _pulse(1, 290.0, 3),
    _pulse(2, 291.0, 4),
    _pulse(2, 400.0, 5),
)


def test_the_first_pulse_after_a_repair_does_not_see_the_failed_lifecycle() -> None:
    members = lifecycle_window(HISTORY, 3, FIVE_MINUTES)
    assert [pulse.telemetry_id for pulse in members] == [4]
    assert not crosses_lifecycle(members)


def test_an_engine_only_window_would_leak_and_this_one_does_not() -> None:
    """The leak a partition that forgets lifecycle_id produces, stated as the members it would take."""
    current = HISTORY[3]
    start = current.event_epoch_s - FIVE_MINUTES
    leaked = tuple(
        pulse
        for pulse in HISTORY
        if pulse.engine_id == current.engine_id and start <= pulse.event_epoch_s <= current.event_epoch_s
    )
    assert crosses_lifecycle(leaked)
    assert not crosses_lifecycle(lifecycle_window(HISTORY, 3, FIVE_MINUTES))


def test_a_later_pulse_of_the_new_lifecycle_still_excludes_the_old_one() -> None:
    members = lifecycle_window(HISTORY, 4, FIVE_MINUTES)
    assert {pulse.lifecycle_id for pulse in members} == {2}
    assert [pulse.telemetry_id for pulse in members] == [4, 5]


def test_the_window_is_closed_at_the_current_pulse_and_open_at_the_far_edge() -> None:
    # 290 is inside [290 - 300, 290]; a pulse at exactly the start is included.
    members = lifecycle_window(HISTORY, 2, FIVE_MINUTES)
    assert [pulse.telemetry_id for pulse in members] == [1, 2, 3]
    just_outside = lifecycle_window((_pulse(1, 0.0, 1), _pulse(1, 300.01, 2)), 1, FIVE_MINUTES)
    assert [pulse.telemetry_id for pulse in just_outside] == [2]


def test_another_engine_at_the_same_instant_is_not_a_member() -> None:
    other = PulsePoint("CFM56-010", 1, 9, 290.0)
    members = lifecycle_window((*HISTORY, other), 2, FIVE_MINUTES)
    assert all(pulse.engine_id == ENGINE for pulse in members)


def test_equal_timestamps_break_ties_by_telemetry_id() -> None:
    tied = (_pulse(1, 10.0, 8), _pulse(1, 10.0, 7))
    members = lifecycle_window(tied, 0, 0)
    assert [pulse.telemetry_id for pulse in members] == [7, 8]


def test_a_zero_window_is_the_current_pulse_only_when_timestamps_differ() -> None:
    members = lifecycle_window(HISTORY, 4, 0)
    assert [pulse.telemetry_id for pulse in members] == [5]


def test_negative_window_and_a_bad_index_are_rejected() -> None:
    with pytest.raises(ValueError, match="window_seconds"):
        lifecycle_window(HISTORY, 0, -1)
    with pytest.raises(IndexError):
        lifecycle_window(HISTORY, 9, FIVE_MINUTES)


def test_an_empty_window_does_not_count_as_leakage() -> None:
    assert not crosses_lifecycle(())
