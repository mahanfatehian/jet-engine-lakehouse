"""Aged hours and aged cycles have to name the same planning slot.

``predict_rul`` stores ``predicted_rul_hours`` as cycles times
``FLIGHT_HOURS_PER_CYCLE`` (default 2, ``data_science/ds_settings.py``). A row
that shows 10 hours and 25 cycles is not one clock: 25 cycles at 2 hours each
is 50 hours, which is this week, not this shift. ``decide_release`` holds a
next-slot pull when this returns False. A missing clock is a disagreement,
not a comfortable margin.
"""

from __future__ import annotations

import math

from planning_slot import planning_slot

# ds_settings.flight_hours_per_cycle default. tests/operator/test_slot_agreement.py
# fails if that default moves and this constant does not.
DEFAULT_HOURS_PER_CYCLE = 2.0


def expected_hours(
    predicted_rul_cycles_adjusted: float,
    hours_per_cycle: float = DEFAULT_HOURS_PER_CYCLE,
) -> float:
    """Hours the cycle count implies at ``hours_per_cycle``.

    Raises:
        ValueError: the cycle count is negative or not finite, or the rate is not positive.
    """
    cycles = float(predicted_rul_cycles_adjusted)
    if not math.isfinite(cycles) or cycles < 0:
        raise ValueError(f"predicted_rul_cycles_adjusted must be >= 0, got {predicted_rul_cycles_adjusted!r}")
    return cycles * _rate(hours_per_cycle)


def slots_agree(
    predicted_rul_hours_adjusted: float | None,
    predicted_rul_cycles_adjusted: float | None,
    hours_per_cycle: float = DEFAULT_HOURS_PER_CYCLE,
) -> bool:
    """True when both clocks exist and :func:`planning_slot.planning_slot` names one slot.

    Raises:
        ValueError: a present clock is negative or not finite, or the rate is not positive.
    """
    if predicted_rul_hours_adjusted is None or predicted_rul_cycles_adjusted is None:
        return False
    implied = expected_hours(predicted_rul_cycles_adjusted, hours_per_cycle)
    return planning_slot(predicted_rul_hours_adjusted) is planning_slot(implied)


def _rate(hours_per_cycle: float) -> float:
    rate = float(hours_per_cycle)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"hours_per_cycle must be > 0, got {hours_per_cycle!r}")
    return rate
