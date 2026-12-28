"""Point-in-time pulse windows that cannot cross a shop visit.

``int_sensor_rolling_features`` builds its 5- and 15-minute statistics with
``time_range_window`` (``analytics/macros/rolling_features.sql``):

```
partition by engine_id, lifecycle_id
order by event_epoch_s
range between <seconds> preceding and current row
```

A repair starts a new lifecycle a second after the failure pulse. A window
partitioned only by engine would average the failed engine into the fresh one,
and the model would train on that leak. :func:`lifecycle_window` is the same
frame in Python. ``tests/operator/test_window_integrity.py`` fails if a repair
boundary is included, and ``tests/operator/test_rolling_window_contract.py``
fails if the dbt macro drops the lifecycle partition.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PulsePoint:
    """One pulse the window can see. ``event_epoch_s`` is UTC epoch seconds."""

    engine_id: str
    lifecycle_id: int
    telemetry_id: int
    event_epoch_s: float


def lifecycle_window(pulses: Sequence[PulsePoint], index: int, window_seconds: int) -> tuple[PulsePoint, ...]:
    """Pulses in ``[t - window_seconds, t]`` that share engine and lifecycle with ``pulses[index]``.

    The current pulse is included. Order is ``(event_epoch_s, telemetry_id)``,
    which is what makes a tie in the dbt ``row_order_window`` deterministic.
    Pulses of another engine or another lifecycle are never members, however
    close in time they are.

    Raises:
        IndexError: ``index`` is outside ``pulses``.
        ValueError: ``window_seconds`` is negative.
    """
    if window_seconds < 0:
        raise ValueError(f"window_seconds must be >= 0, got {window_seconds}")
    current = pulses[index]
    start = current.event_epoch_s - window_seconds
    members = [
        pulse
        for pulse in pulses
        if pulse.engine_id == current.engine_id
        and pulse.lifecycle_id == current.lifecycle_id
        and start <= pulse.event_epoch_s <= current.event_epoch_s
    ]
    return tuple(sorted(members, key=lambda pulse: (pulse.event_epoch_s, pulse.telemetry_id)))


def crosses_lifecycle(members: Sequence[PulsePoint]) -> bool:
    """True when a window holds more than one lifecycle of its engine.

    An empty window does not cross. Two engines in one window is a different
    bug (the frame is not a partition); this predicate only answers the
    leakage question the feature contract forbids.
    """
    return len({(pulse.engine_id, pulse.lifecycle_id) for pulse in members}) > 1
