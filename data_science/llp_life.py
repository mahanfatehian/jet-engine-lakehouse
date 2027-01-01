"""The wing burns the life the shop stamped, not the life the engine arrived with.

A hot-section visit and a full engine open life-limited parts. The stamp
has to name the serial that returned, and the cycles left on it have to
cover the cycles the planner still wants to fly. A fan visit and an oil
system visit do not open those parts: a short stamp on a fan does not
ground it, and a missing stamp does not either. An unspecified workscope
cannot use that waiver.
"""

from __future__ import annotations

from enum import StrEnum

from workscope import Workscope

# Workscopes that open a life-limited part. The modules that do not are not "zero life".
LLP_WORKSCOPES: frozenset[Workscope] = frozenset({Workscope.HOT_SECTION, Workscope.FULL})


class LlpStatus(StrEnum):
    """Whether the stamped remaining life covers the cycles still to fly."""

    COVERED = "COVERED"
    NOT_REQUIRED = "NOT_REQUIRED"
    NO_STAMP = "NO_STAMP"
    SERIAL_MISMATCH = "SERIAL_MISMATCH"
    SHORT = "SHORT"
    NOT_RETURNED = "NOT_RETURNED"


def judge_llp(
    *,
    returned: bool,
    workscope: Workscope,
    returned_serial: str,
    stamp_serial: str | None,
    remaining_cycles: int | None,
    cycles_to_fly: int,
) -> LlpStatus:
    """Judge the LLP stamp against the serial that returned.

    A number with no serial is not this engine's stamp. A serial that
    does not match is the reason before a missing number. Remaining life
    equal to the cycles still to fly is covered. The pre-induction life
    is not an argument of this function: it must not be passed in.

    Raises:
        ValueError: a flag, workscope, serial, or cycle count is unusable.
    """
    if not isinstance(returned, bool):
        raise ValueError(f"returned must be a bool, got {returned!r}")
    if not isinstance(workscope, Workscope):
        raise ValueError(f"workscope must be a Workscope, got {workscope!r}")
    serial = _serial(returned_serial, "returned_serial")
    fly = _cycles(cycles_to_fly, "cycles_to_fly")
    if not returned:
        return LlpStatus.NOT_RETURNED
    if workscope not in LLP_WORKSCOPES:
        if workscope is Workscope.UNSPECIFIED:
            return LlpStatus.NO_STAMP
        return LlpStatus.NOT_REQUIRED
    stamped = _optional_serial(stamp_serial)
    if stamped != "" and stamped != serial:
        return LlpStatus.SERIAL_MISMATCH
    if stamped == "" or remaining_cycles is None:
        return LlpStatus.NO_STAMP
    remaining = _cycles(remaining_cycles, "remaining_cycles")
    if remaining < fly:
        return LlpStatus.SHORT
    return LlpStatus.COVERED


def _serial(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {value!r}")
    serial = value.strip()
    if not serial:
        raise ValueError(f"{name} must not be blank")
    return serial


def _optional_serial(value: str | None) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"stamp_serial must be a string, got {value!r}")
    if not value.strip():
        return ""
    return _serial(value, "stamp_serial")


def _cycles(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a whole number of cycles, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return value
