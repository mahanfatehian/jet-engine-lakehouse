"""Physical bounds of the six 1 Hz pulse sensors.

These are not health thresholds. An EGT of 800 °C can be a real hot-section
engine; an EGT of -20 °C or 4 000 °C cannot be a reading the removal decision
is allowed to trust. Anomaly flags (``fct_engine_health_status``) still decide
whether a reading inside these bounds is healthy.

The intervals sit wide of the simulator's cruise baselines and of the failure
envelope in ``docs/machine-learning.md`` (EGT about 657–786 °C, vibration about
1.3–6 mm/s plus rare spikes, oil pressure about 45–52 psi). A value outside an
interval is a broken, saturated, or mis-scaled channel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Channels the removal decision treats as supporting evidence. The other three
# pulse sensors are graded too, but two unusable supporting channels are what
# holds a shop action (see sensor_trust.grade_engine).
SUPPORTING_CHANNELS: tuple[str, ...] = ("egt_c", "vibration_mm_s", "oil_pressure_psi")


@dataclass(frozen=True, slots=True)
class SensorBound:
    """Inclusive physical interval of one channel, in ``unit``."""

    channel: str
    low: float
    high: float
    unit: str
    story: str

    def __post_init__(self) -> None:
        if not self.channel:
            raise ValueError("channel name is empty")
        if self.low >= self.high:
            raise ValueError(f"{self.channel}: low {self.low} must be below high {self.high}")

    def contains(self, value: float) -> bool:
        """True when ``value`` is finite and inside the interval."""
        number = float(value)
        if not math.isfinite(number):
            return False
        return self.low <= number <= self.high


# Order matches simulator.engine_generator.CHANNELS.
SENSOR_BOUNDS: tuple[SensorBound, ...] = (
    SensorBound(
        "rpm",
        500.0,
        22_000.0,
        "rev/min",
        "Core spool N2. Cruise baselines are 7 800 (JT9D), 14 400 (CFM56) and 9 300 (GE90).",
    ),
    SensorBound(
        "core_temp_c",
        0.0,
        1_000.0,
        "degC",
        "Core temperature. Cruise baselines are 540–600 °C; failure adds well under 200 °C.",
    ),
    SensorBound(
        "egt_c",
        0.0,
        1_200.0,
        "degC",
        "Exhaust gas temperature. Cruise is 610–680 °C; a failed hot section stays under 1 000 °C.",
    ),
    SensorBound(
        "vibration_mm_s",
        0.0,
        80.0,
        "mm/s",
        "Broadband vibration. Cruise is about 1 mm/s; a bearing failure plus a spike stays under 80 mm/s.",
    ),
    SensorBound(
        "fuel_flow_kg_h",
        100.0,
        20_000.0,
        "kg/h",
        "Fuel flow. Cruise baselines are 1 250 (CFM56) to about 4 200 (GE90 and JT9D).",
    ),
    SensorBound(
        "oil_pressure_psi",
        5.0,
        100.0,
        "psi",
        "Oil pressure. Cruise baselines are 45–60 psi; a late leak dips but does not cross 5 psi.",
    ),
)

BOUNDS_BY_CHANNEL: dict[str, SensorBound] = {bound.channel: bound for bound in SENSOR_BOUNDS}


def bound_for(channel: str) -> SensorBound:
    """The physical interval of ``channel``.

    Raises:
        KeyError: the channel is not one of the six pulse sensors.
    """
    try:
        return BOUNDS_BY_CHANNEL[channel]
    except KeyError:
        known = ", ".join(BOUNDS_BY_CHANNEL)
        raise KeyError(f"unknown pulse channel {channel!r}; known: {known}") from None
