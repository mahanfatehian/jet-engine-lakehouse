"""AOG preempts a plan. An engine already on the stand stays there."""

from __future__ import annotations

import pytest
from planning_slot import PlanningSlot
from preempt import AOG_CYCLES, BayHold, PreemptStatus, apply_preempt


def _hold(
    engine_id: str,
    bay_id: str,
    *,
    inducted: bool = False,
    urgency: int = 1,
    rul: float | None = 40,
    slot: PlanningSlot = PlanningSlot.THIS_SHIFT,
    model: str = "JT9D-7R4",
) -> BayHold:
    return BayHold(engine_id, bay_id, slot, model, inducted, urgency, rul)


def _aog(engine_id: str, bay_id: str = "ASK", rul: float = 4, urgency: int = 0) -> BayHold:
    return _hold(engine_id, bay_id, urgency=urgency, rul=rul)


def test_an_aog_takes_the_lowest_plan_bay_and_leaves_an_inducted_engine() -> None:
    holders = (
        _hold("JT9D-010", "BAY-2", inducted=True, urgency=0, rul=3),
        _hold("JT9D-011", "BAY-1", urgency=1, rul=30),
    )
    result = apply_preempt(holders, (_aog("JT9D-001"),))[0]
    assert result.status is PreemptStatus.TAKEN
    assert result.bay_id == "BAY-1"
    assert result.displaced_engine_id == "JT9D-011"
    refused = apply_preempt(
        (_hold("JT9D-010", "BAY-2", inducted=True, urgency=1, rul=30),),
        (_aog("JT9D-001"),),
    )[0]
    assert refused.status is PreemptStatus.REFUSED
    assert refused.bay_id is None
    assert refused.displaced_engine_id is None


def test_the_hotter_aog_keeps_the_only_displaceable_bay() -> None:
    holders = (_hold("JT9D-011", "BAY-1", urgency=0, rul=10),)
    challengers = (_aog("JT9D-002", rul=20), _aog("JT9D-001", rul=4))
    results = {item.engine_id: item for item in apply_preempt(holders, challengers)}
    assert results["JT9D-001"].status is PreemptStatus.TAKEN
    assert results["JT9D-001"].displaced_engine_id == "JT9D-011"
    assert results["JT9D-002"].status is PreemptStatus.NO_BAY
    hotter = apply_preempt((_hold("JT9D-011", "BAY-1", urgency=0, rul=4),), (_aog("JT9D-002", rul=20),))[0]
    assert hotter.status is PreemptStatus.KEPT
    assert hotter.bay_id is None
    own = apply_preempt((_hold("JT9D-001", "BAY-9", urgency=0, rul=4),), (_aog("JT9D-001", rul=4),))[0]
    assert own.status is PreemptStatus.KEPT
    assert own.bay_id == "BAY-9"
    assert own.displaced_engine_id is None


def test_outside_the_horizon_or_off_this_shift_is_not_aog() -> None:
    holder = _hold("JT9D-011", "BAY-1")
    later = apply_preempt((holder,), (_aog("JT9D-001", rul=AOG_CYCLES + 0.1),))[0]
    on_horizon = apply_preempt((holder,), (_aog("JT9D-001", rul=AOG_CYCLES),))[0]
    missing = apply_preempt((holder,), (_hold("JT9D-001", "ASK", urgency=0, rul=None),))[0]
    tomorrow = apply_preempt(
        (holder,),
        (_hold("JT9D-001", "ASK", slot=PlanningSlot.NEXT_DAY, urgency=0, rul=4),),
    )[0]
    other_model = apply_preempt((holder,), (_hold("CFM-1", "ASK", model="CFM56-7B", urgency=0, rul=4),))[0]
    # CFM challenger against a JT9D bay has no bay of its own model.
    no_bay = apply_preempt(
        (_hold("CFM-1", "BAY-2", model="CFM56-7B", slot=PlanningSlot.NEXT_DAY),),
        (_aog("JT9D-001"),),
    )[0]
    inducted_challenger = apply_preempt(
        (holder,),
        (_hold("JT9D-001", "ASK", inducted=True, urgency=0, rul=4),),
    )[0]
    assert later.status is PreemptStatus.NOT_AOG
    assert on_horizon.status is PreemptStatus.TAKEN
    assert missing.status is PreemptStatus.NOT_AOG
    assert tomorrow.status is PreemptStatus.NOT_AOG
    assert other_model.status is PreemptStatus.NO_BAY
    assert no_bay.status is PreemptStatus.NO_BAY
    assert inducted_challenger.status is PreemptStatus.NOT_AOG
    with pytest.raises(ValueError, match="duplicate bay"):
        apply_preempt((_hold("JT9D-010", "BAY-1"), _hold("JT9D-011", "BAY-1")), ())
