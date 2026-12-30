"""Spare cover: only an on-shelf serial counts, and the most urgent engine takes it."""

from __future__ import annotations

import math

import pytest
from spare_cover import (
    CoverStatus,
    FamilyCover,
    SpareClaim,
    SpareRequest,
    SpareState,
    SpareUnit,
    claim_spares,
    family_cover,
)

JT9D = "JT9D-7R4"


def _unit(serial: str, state: SpareState, model: str = JT9D) -> SpareUnit:
    return SpareUnit(serial=serial, engine_model=model, state=state)


def _request(
    engine_id: str,
    urgency: int = 0,
    rul: float | None = 10.0,
    model: str = JT9D,
) -> SpareRequest:
    return SpareRequest(
        engine_id=engine_id,
        engine_model=model,
        urgency=urgency,
        predicted_rul_cycles_adjusted=rul,
    )


def test_family_cover_counts_every_state_and_ignores_other_models() -> None:
    units = (
        _unit("SP-1", SpareState.ON_SHELF),
        _unit("SP-2", SpareState.ON_SHELF),
        _unit("SP-3", SpareState.LEASED),
        _unit("SP-4", SpareState.IN_SHOP),
        _unit("SP-5", SpareState.UNSERVICEABLE),
        _unit("SP-9", SpareState.ON_SHELF, model="CFM56-7B"),
    )
    cover = family_cover(f" {JT9D} ", units, required=2)
    assert cover == FamilyCover(
        engine_model=JT9D,
        required=2,
        on_shelf=2,
        leased=1,
        in_shop=1,
        unserviceable=1,
    )
    assert cover.status is CoverStatus.COVERED
    assert family_cover(JT9D, units, required=3).status is CoverStatus.SHORT


def test_a_leased_or_in_shop_serial_does_not_cover_the_family() -> None:
    units = (_unit("SP-L", SpareState.LEASED), _unit("SP-S", SpareState.IN_SHOP))
    cover = family_cover(JT9D, units)
    assert cover.on_shelf == 0
    assert cover.status is CoverStatus.SHORT


def test_the_most_urgent_engine_takes_the_only_serial() -> None:
    units = (_unit("SP-B", SpareState.ON_SHELF), _unit("SP-A", SpareState.LEASED))
    claims = claim_spares(
        (_request("JT9D-002", urgency=1, rul=4.0), _request("JT9D-001", urgency=0, rul=20.0)),
        units,
    )
    assert claims == (
        SpareClaim("JT9D-002", JT9D, None, CoverStatus.SHORT),
        SpareClaim("JT9D-001", JT9D, "SP-B", CoverStatus.COVERED),
    )


def test_equal_urgency_gives_the_serial_to_the_lower_rul_and_a_missing_rul_waits() -> None:
    units = (_unit("SP-1", SpareState.ON_SHELF),)
    claims = claim_spares(
        (
            _request("JT9D-002", urgency=0, rul=None),
            _request("JT9D-001", urgency=0, rul=12.0),
            _request("JT9D-003", urgency=0, rul=4.0),
        ),
        units,
    )
    by_id = {claim.engine_id: claim for claim in claims}
    assert by_id["JT9D-003"].serial == "SP-1"
    assert by_id["JT9D-001"].status is CoverStatus.SHORT
    assert by_id["JT9D-002"].status is CoverStatus.SHORT


def test_serials_of_one_model_are_handed_out_in_serial_order() -> None:
    units = (_unit("SP-B", SpareState.ON_SHELF), _unit("SP-A", SpareState.ON_SHELF))
    claims = claim_spares((_request("JT9D-002", rul=1.0), _request("JT9D-001", rul=2.0)), units)
    assert claims[0].serial == "SP-A"
    assert claims[1].serial == "SP-B"


def test_two_families_do_not_share_a_shelf() -> None:
    units = (_unit("SP-C", SpareState.ON_SHELF, model="CFM56-7B"),)
    claims = claim_spares(
        (_request("JT9D-001"), _request("CFM56-104", model="CFM56-7B")),
        units,
    )
    assert claims[0].status is CoverStatus.SHORT
    assert claims[1].serial == "SP-C"


def test_blank_model_duplicate_serial_and_a_bad_rul_are_rejected() -> None:
    with pytest.raises(ValueError, match="engine_model"):
        family_cover("  ", ())
    with pytest.raises(ValueError, match="required"):
        family_cover(JT9D, (), required=0)
    with pytest.raises(ValueError, match="duplicate spare serial"):
        claim_spares((), (_unit("SP-1", SpareState.ON_SHELF), _unit("SP-1", SpareState.LEASED)))
    with pytest.raises(ValueError, match="duplicate spare request"):
        claim_spares((_request("JT9D-001"), _request(" JT9D-001 ")), ())
    with pytest.raises(ValueError, match="predicted_rul"):
        claim_spares((_request("JT9D-001", rul=math.nan),), ())
    with pytest.raises(ValueError, match="SpareState"):
        claim_spares((), (SpareUnit("SP-1", JT9D, "ON_SHELF"),))  # type: ignore[arg-type]


def test_an_empty_shelf_and_no_requests_claim_nothing() -> None:
    assert claim_spares((), ()) == ()
    claim = claim_spares((_request("JT9D-001"),), ())[0]
    assert claim.serial is None
    assert claim.status is CoverStatus.SHORT
