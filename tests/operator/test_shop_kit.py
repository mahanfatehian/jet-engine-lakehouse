"""A kit claim consumes the lines of that workscope and no other."""

from __future__ import annotations

import pytest
from shop_kit import KitClaim, KitLine, KitRequest, KitStatus, claim_kits
from workscope import Workscope


def _line(
    code: str,
    workscope: Workscope,
    on_hand: int,
    quantity: int = 1,
    model: str = "JT9D-7R4",
) -> KitLine:
    return KitLine(model, workscope, code, on_hand, quantity)


def _request(
    engine_id: str,
    workscope: Workscope = Workscope.FAN,
    urgency: int = 0,
    rul: float | None = 5,
    model: str = "JT9D-7R4",
) -> KitRequest:
    return KitRequest(engine_id, model, workscope, urgency, rul)


def test_two_kits_cover_two_engines_and_the_third_is_short_without_going_negative() -> None:
    lines = (_line("KIT-FAN", Workscope.FAN, 2), _line("SEAL", Workscope.FAN, 2))
    requests = (
        _request("JT9D-003", urgency=2, rul=1),
        _request("JT9D-001", urgency=0, rul=20),
        _request("JT9D-002", urgency=1, rul=4),
    )
    claims = {claim.engine_id: claim for claim in claim_kits(requests, lines)}
    assert claims["JT9D-001"].status is KitStatus.READY
    assert claims["JT9D-002"].status is KitStatus.READY
    assert claims["JT9D-003"].status is KitStatus.SHORT
    # The short claim did not consume, so a fresh single request is still covered.
    again = claim_kits((_request("JT9D-009"),), lines)[0]
    assert again.status is KitStatus.READY


def test_another_workscope_and_a_full_engine_are_not_the_module_kits() -> None:
    lines = (
        _line("KIT-FAN", Workscope.FAN, 1),
        _line("KIT-HOT", Workscope.HOT_SECTION, 0),
        _line("KIT-OIL", Workscope.OIL_SYSTEM, 1),
    )
    hot = claim_kits((_request("JT9D-001", Workscope.HOT_SECTION),), lines)[0]
    full = claim_kits((_request("JT9D-001", Workscope.FULL),), lines)[0]
    oil = claim_kits((_request("CFM-1", Workscope.OIL_SYSTEM, model="CFM56-7B"),), lines)[0]
    assert hot.status is KitStatus.SHORT
    assert full.status is KitStatus.NO_KIT
    assert oil.status is KitStatus.NO_KIT
    unnamed = claim_kits((_request("JT9D-001", Workscope.UNSPECIFIED),), lines)[0]
    assert unnamed == KitClaim("JT9D-001", KitStatus.UNSPECIFIED)


def test_one_short_line_blocks_the_whole_kit() -> None:
    lines = (_line("KIT-FAN", Workscope.FAN, 2), _line("SEAL", Workscope.FAN, 0))
    claim = claim_kits((_request("JT9D-001"),), lines)[0]
    assert claim.status is KitStatus.SHORT
    with pytest.raises(ValueError, match="duplicate kit"):
        claim_kits((), (_line("KIT-FAN", Workscope.FAN, 1), _line("KIT-FAN", Workscope.FAN, 1)))
    with pytest.raises(ValueError, match="quantity"):
        claim_kits((), (_line("KIT-FAN", Workscope.FAN, 1, quantity=0),))
    with pytest.raises(ValueError, match="duplicate kit request"):
        claim_kits((_request("JT9D-001"), _request("JT9D-001")), ())
