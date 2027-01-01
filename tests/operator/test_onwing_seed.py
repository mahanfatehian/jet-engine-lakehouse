"""The return seeds name each dispatch gate, and an earlier gate still wins."""

from __future__ import annotations

import csv
from pathlib import Path

from dispatch_release import DispatchReason, decide_dispatch
from ground_run import GroundRunStatus, judge_ground_run
from idle_oil import judge_idle_oil
from install_confirm import InstallStatus, confirm_install
from llp_life import judge_llp
from logbook import LogbookPage, PageKind, judge_logbook
from preservation import PRESERVATION_LIMIT_HOURS, preservation_status
from workscope import Workscope

REPO = Path(__file__).resolve().parents[2]
SEEDS = REPO / "analytics" / "seeds"

# NO_CLOCK needs a null hour, which this seed does not store.
SEEDED = {
    "JT9D-001": DispatchReason.DISPATCHED,
    "JT9D-002": DispatchReason.PRESERVATION_EXPIRED,
    "CFM56-104": DispatchReason.NOT_INSTALLED,
    "GE90-201": DispatchReason.NOT_RETURNED,
    "JT9D-010": DispatchReason.SERIAL_MISMATCH,
    "JT9D-014": DispatchReason.STATION_MISMATCH,
    "JT9D-015": DispatchReason.TAIL_MISMATCH,
    "CFM56-110": DispatchReason.NO_GROUND_RUN,
    "JT9D-016": DispatchReason.WRONG_SERIAL,
    "JT9D-011": DispatchReason.EGT_OUT_OF_BAND,
    "JT9D-018": DispatchReason.IDLE_OIL_PRESSURE,
    "JT9D-012": DispatchReason.OIL_LEAK,
    "JT9D-017": DispatchReason.CHIP_LIGHT,
    "GE90-202": DispatchReason.NO_LLP_STAMP,
    "GE90-203": DispatchReason.LLP_SERIAL,
    "GE90-204": DispatchReason.LLP_SHORT,
    "CFM56-111": DispatchReason.LOGBOOK_GAP,
    "CFM56-112": DispatchReason.LOGBOOK_WRONG_SERIAL,
    "JT9D-019": DispatchReason.DISPATCHED,
    "JT9D-020": DispatchReason.UNSPECIFIED_SCOPE,
    "JT9D-021": DispatchReason.NO_OIL_READING,
}


def _rows(name: str) -> list[dict[str, str]]:
    with (SEEDS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _decisions() -> dict[str, DispatchReason]:
    installs = {row["engine_id"]: row for row in _rows("onwing_installs.csv")}
    runs = {row["engine_id"]: row for row in _rows("onwing_ground_runs.csv")}
    oils = {row["engine_id"]: row for row in _rows("onwing_idle_oil.csv")}
    stamps = {row["engine_id"]: row for row in _rows("onwing_llp.csv")}
    pages: dict[str, list[LogbookPage]] = {}
    for row in _rows("onwing_logbook.csv"):
        pages.setdefault(row["engine_id"], []).append(LogbookPage(row["serial"], PageKind(row["page_kind"])))
    decided: dict[str, DispatchReason] = {}
    for row in _rows("onwing_returns.csv"):
        engine = row["engine_id"]
        returned = row["returned"] == "1"
        spare = row["claimed_spare"]
        workscope = Workscope(row["workscope"])
        preservation = preservation_status(returned=returned, hours_since_test=float(row["hours_since_test"]))
        hang = installs.get(engine)
        install = confirm_install(
            returned=returned,
            planned_tail=row["planned_tail"],
            planned_station=row["planned_station"],
            claimed_spare=spare,
            installed_tail=None if hang is None else hang["installed_tail"],
            installed_station=None if hang is None else hang["installed_station"],
            hung_serial=None if hang is None else hang["hung_serial"],
        )
        run = runs.get(engine)
        ground = judge_ground_run(
            hung=install is InstallStatus.HUNG,
            workscope=workscope,
            hung_serial=spare,
            run_serial=None if run is None else run["run_serial"],
            idle_egt_c=None if run is None else float(run["idle_egt_c"]),
        )
        oil_row = oils.get(engine)
        oil = judge_idle_oil(
            ground_run_accepted=ground is GroundRunStatus.ACCEPTED,
            oil_pressure_psi=None if oil_row is None else float(oil_row["oil_pressure_psi"]),
            leak=None if oil_row is None else oil_row["leak"] == "1",
            chip=None if oil_row is None else oil_row["chip"] == "1",
        )
        stamp = stamps.get(engine)
        llp = judge_llp(
            returned=returned,
            workscope=workscope,
            returned_serial=spare,
            stamp_serial=None if stamp is None else stamp["stamp_serial"],
            remaining_cycles=None if stamp is None else int(stamp["remaining_cycles"]),
            cycles_to_fly=int(row["cycles_to_fly"]),
        )
        logbook = judge_logbook(returned=returned, returned_serial=spare, pages=pages.get(engine, ()))
        decided[engine] = decide_dispatch(
            preservation=preservation,
            install=install,
            ground=ground,
            oil=oil,
            llp=llp,
            logbook=logbook,
        ).reason
    return decided


def test_every_return_names_one_gate_and_the_seed_covers_each_stored_reason() -> None:
    returns = _rows("onwing_returns.csv")
    assert len({row["engine_id"] for row in returns}) == len(returns)
    assert set(_decisions()) == set(SEEDED)
    missing = set(DispatchReason) - set(SEEDED.values()) - {DispatchReason.NO_CLOCK}
    assert missing == set()
    assert DispatchReason.NO_CLOCK not in set(SEEDED.values())


def test_a_long_sit_with_a_complete_book_is_still_the_preservation() -> None:
    sat = next(row for row in _rows("onwing_returns.csv") if row["engine_id"] == "JT9D-002")
    assert float(sat["hours_since_test"]) > PRESERVATION_LIMIT_HOURS
    assert "JT9D-002" in {row["engine_id"] for row in _rows("onwing_installs.csv")}
    pages = [row for row in _rows("onwing_logbook.csv") if row["engine_id"] == "JT9D-002"]
    assert {row["page_kind"] for row in pages} == {"CRS", "TEST_SHEET", "WORKSCOPE_CARD"}
    assert _decisions()["JT9D-002"] is DispatchReason.PRESERVATION_EXPIRED


def test_a_fan_dispatches_without_a_stamp_and_a_hot_section_does_not() -> None:
    stamped = {row["engine_id"] for row in _rows("onwing_llp.csv")}
    decisions = _decisions()
    assert "JT9D-001" not in stamped
    assert decisions["JT9D-001"] is DispatchReason.DISPATCHED
    assert "GE90-202" not in stamped
    assert decisions["GE90-202"] is DispatchReason.NO_LLP_STAMP
    assert decisions["JT9D-019"] is DispatchReason.DISPATCHED
    # The leak row also has the chip on. The leak is the reason.
    leak = next(row for row in _rows("onwing_idle_oil.csv") if row["engine_id"] == "JT9D-012")
    assert leak["leak"] == "1"
    assert leak["chip"] == "1"
    assert decisions["JT9D-012"] is DispatchReason.OIL_LEAK
    assert decisions["JT9D-014"] is DispatchReason.STATION_MISMATCH
