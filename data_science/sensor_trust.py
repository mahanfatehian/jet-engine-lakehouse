"""Trust grade of the pulse sensors that a removal decision is allowed to use.

Two views of the same rule:

* :func:`grade_window` reads a raw pulse window (oldest first, one lifecycle).
  The last ``STUCK_SAMPLES`` identical values are an unusable stuck channel; the
  last ``DEGRADED_SAMPLES`` identical values are a channel that has started to
  stick. A value outside :mod:`sensor_bounds` is unusable immediately.
* :func:`grade_latest_features` reads one row of ``int_sensor_rolling_features``
  (the latest pulse of the current lifecycle). A 15-minute population standard
  deviation of 0 with min equal to max, once the lifecycle has reached
  ``STUCK_CYCLE_MIN``, is the stuck channel. A 5-minute flat window that the
  15-minute window does not confirm is only degraded. The first cycles are not
  stuck: a one-pulse window also has standard deviation 0.

The engine grade looks only at the supporting channels (EGT, vibration, oil
pressure). Two unusable supporting channels hold a removal. One unusable or
degraded supporting channel downgrades a next-slot removal to a plan. The
other pulse sensors are graded and reported, and they do not move the engine
grade.

The window must already be a single lifecycle. Mixing a repair into the window
is a leakage bug; :mod:`window_integrity` is the guard for that, not this grade.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from sensor_bounds import BOUNDS_BY_CHANNEL, SUPPORTING_CHANNELS, SensorBound

STUCK_SAMPLES = 30
DEGRADED_SAMPLES = 8
STUCK_CYCLE_MIN = 2


class ChannelGrade(StrEnum):
    """How far one channel can be trusted on this pulse."""

    TRUSTED = "TRUSTED"
    DEGRADED = "DEGRADED"
    UNUSABLE = "UNUSABLE"


class EngineTrust(StrEnum):
    """Roll-up of the supporting channels. UNKNOWN means they were not graded."""

    TRUSTED = "TRUSTED"
    DEGRADED = "DEGRADED"
    UNUSABLE = "UNUSABLE"
    UNKNOWN = "UNKNOWN"


class TrustReason(StrEnum):
    """Why a channel received its grade. Stable strings, shared with the dbt model."""

    OK = "OK"
    MISSING = "MISSING"
    OUT_OF_RANGE = "OUT_OF_RANGE"
    STUCK = "STUCK"
    STUCK_RECENT = "STUCK_RECENT"


@dataclass(frozen=True, slots=True)
class ChannelAssessment:
    """Grade of one channel."""

    channel: str
    grade: ChannelGrade
    reason: TrustReason

    @property
    def supporting(self) -> bool:
        """True when a removal decision looks at this channel."""
        return self.channel in SUPPORTING_CHANNELS


@dataclass(frozen=True, slots=True)
class TrustReport:
    """Per-channel grades plus the engine roll-up a removal plan consumes."""

    engine_grade: EngineTrust
    channels: tuple[ChannelAssessment, ...]

    def assessment(self, channel: str) -> ChannelAssessment:
        """The grade of ``channel``.

        Raises:
            KeyError: ``channel`` was not graded.
        """
        for item in self.channels:
            if item.channel == channel:
                return item
        raise KeyError(channel)

    @property
    def unusable_supporting(self) -> int:
        """Supporting channels graded UNUSABLE."""
        return sum(1 for item in self.channels if item.supporting and item.grade is ChannelGrade.UNUSABLE)


def grade_window(
    samples: Sequence[Mapping[str, float]],
    *,
    stuck_samples: int = STUCK_SAMPLES,
    degraded_samples: int = DEGRADED_SAMPLES,
) -> TrustReport:
    """Grade every pulse channel from a raw window (oldest first, one lifecycle).

    Raises:
        ValueError: a stuck threshold is below 2, or the degraded threshold exceeds it.
    """
    _check_thresholds(stuck_samples, degraded_samples)
    channels = tuple(
        _grade_channel_window(samples, bound, stuck_samples, degraded_samples)
        for bound in BOUNDS_BY_CHANNEL.values()
    )
    return TrustReport(engine_grade=grade_engine(channels), channels=channels)


def grade_latest_features(
    row: Mapping[str, object], *, stuck_cycle_min: int = STUCK_CYCLE_MIN
) -> TrustReport:
    """Grade every pulse channel from one ``int_sensor_rolling_features`` row.

    Raises:
        ValueError: ``stuck_cycle_min`` is below 1.
    """
    if stuck_cycle_min < 1:
        raise ValueError(f"stuck_cycle_min must be >= 1, got {stuck_cycle_min}")
    channels = tuple(
        _grade_channel_features(row, bound, stuck_cycle_min) for bound in BOUNDS_BY_CHANNEL.values()
    )
    return TrustReport(engine_grade=grade_engine(channels), channels=channels)


def grade_engine(channels: Sequence[ChannelAssessment]) -> EngineTrust:
    """Roll the supporting channels up. Non-supporting grades are ignored."""
    supporting = [item for item in channels if item.supporting]
    if not supporting:
        return EngineTrust.UNKNOWN
    unusable = sum(1 for item in supporting if item.grade is ChannelGrade.UNUSABLE)
    if unusable >= 2:
        return EngineTrust.UNUSABLE
    if any(item.grade is not ChannelGrade.TRUSTED for item in supporting):
        return EngineTrust.DEGRADED
    return EngineTrust.TRUSTED


def _grade_channel_window(
    samples: Sequence[Mapping[str, float]],
    bound: SensorBound,
    stuck_samples: int,
    degraded_samples: int,
) -> ChannelAssessment:
    if not samples or bound.channel not in samples[-1] or samples[-1][bound.channel] is None:
        return ChannelAssessment(bound.channel, ChannelGrade.UNUSABLE, TrustReason.MISSING)
    latest = float(samples[-1][bound.channel])
    if not bound.contains(latest):
        return ChannelAssessment(bound.channel, ChannelGrade.UNUSABLE, TrustReason.OUT_OF_RANGE)
    values = _tail(samples, bound.channel, stuck_samples)
    if len(values) >= stuck_samples and _flat(values):
        return ChannelAssessment(bound.channel, ChannelGrade.UNUSABLE, TrustReason.STUCK)
    recent = values[-degraded_samples:]
    if len(values) >= degraded_samples and _flat(recent):
        return ChannelAssessment(bound.channel, ChannelGrade.DEGRADED, TrustReason.STUCK_RECENT)
    return ChannelAssessment(bound.channel, ChannelGrade.TRUSTED, TrustReason.OK)


def _grade_channel_features(
    row: Mapping[str, object], bound: SensorBound, stuck_cycle_min: int
) -> ChannelAssessment:
    value = row.get(bound.channel)
    if value is None:
        return ChannelAssessment(bound.channel, ChannelGrade.UNUSABLE, TrustReason.MISSING)
    latest = float(value)  # type: ignore[arg-type]
    if not bound.contains(latest):
        return ChannelAssessment(bound.channel, ChannelGrade.UNUSABLE, TrustReason.OUT_OF_RANGE)
    cycle = _cycle(row.get("cycle_number"))
    if cycle >= stuck_cycle_min and _window_flat(row, bound.channel, "15m"):
        return ChannelAssessment(bound.channel, ChannelGrade.UNUSABLE, TrustReason.STUCK)
    if cycle >= stuck_cycle_min and _window_flat(row, bound.channel, "5m"):
        return ChannelAssessment(bound.channel, ChannelGrade.DEGRADED, TrustReason.STUCK_RECENT)
    return ChannelAssessment(bound.channel, ChannelGrade.TRUSTED, TrustReason.OK)


def _window_flat(row: Mapping[str, object], channel: str, label: str) -> bool:
    """True when the rolling window is a single repeated value (std 0 and min == max)."""
    std = row.get(f"{channel}_std_{label}")
    low = row.get(f"{channel}_min_{label}")
    high = row.get(f"{channel}_max_{label}")
    if std is None or low is None or high is None:
        return False
    return float(std) == 0.0 and float(low) == float(high)  # type: ignore[arg-type]


def _tail(samples: Sequence[Mapping[str, float]], channel: str, count: int) -> list[float]:
    values: list[float] = []
    for sample in samples[-count:]:
        if channel not in sample or sample[channel] is None:
            values.clear()
            continue
        values.append(float(sample[channel]))
    return values


def _flat(values: Sequence[float]) -> bool:
    return len(values) >= 2 and all(value == values[0] for value in values)


def _cycle(value: object) -> int:
    if value is None:
        return 0
    return int(value)  # type: ignore[arg-type]


def _check_thresholds(stuck_samples: int, degraded_samples: int) -> None:
    if stuck_samples < 2:
        raise ValueError(f"stuck_samples must be >= 2, got {stuck_samples}")
    if not 2 <= degraded_samples <= stuck_samples:
        raise ValueError(
            f"degraded_samples must be between 2 and stuck_samples ({stuck_samples}), got {degraded_samples}"
        )
