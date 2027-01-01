"""The acceptance mart emits the decisions dispatch_release.decide_dispatch emits."""

from __future__ import annotations

from pathlib import Path

from dispatch_release import DISPATCH_URGENCY, REASON_ORDER, DispatchAction, DispatchReason
from ground_run import IDLE_EGT_HIGH, IDLE_EGT_LOW, GroundRunStatus
from idle_oil import IDLE_OIL_HIGH_PSI, IDLE_OIL_LOW_PSI, IdleOilStatus
from install_confirm import InstallStatus
from llp_life import LlpStatus
from logbook import LogbookStatus
from preservation import PRESERVATION_LIMIT_HOURS, PreservationStatus
from workscope import Workscope

REPO = Path(__file__).resolve().parents[2]
MACRO = (REPO / "analytics" / "macros" / "onwing_acceptance.sql").read_text(encoding="utf-8")
SQL = (REPO / "analytics" / "models" / "gold" / "rpt_onwing_acceptance.sql").read_text(encoding="utf-8")


def _slice(name: str) -> str:
    start = MACRO.index(f"{{% macro {name}")
    end = MACRO.index("endmacro %}", start)
    return MACRO[start:end]


def test_every_gate_status_and_reason_is_in_the_macro() -> None:
    reason = _slice("dispatch_reason")
    for action in DispatchAction:
        assert f"'{action.value}'" in _slice("dispatch_action")
    for item in DispatchReason:
        assert f"'{item.value}'" in reason
    assert {item.value for item in DispatchReason} == set(REASON_ORDER)
    for status in PreservationStatus:
        assert f"'{status.value}'" in _slice("preservation_status")
    for status in InstallStatus:
        assert f"'{status.value}'" in _slice("install_status")
    for status in GroundRunStatus:
        assert f"'{status.value}'" in _slice("ground_status")
    for status in IdleOilStatus:
        assert f"'{status.value}'" in _slice("oil_status")
    for status in LlpStatus:
        assert f"'{status.value}'" in _slice("llp_status")
    for status in LogbookStatus:
        assert f"'{status.value}'" in _slice("logbook_status")


def test_reasons_stay_in_the_decision_order() -> None:
    reason = _slice("dispatch_reason")
    positions = [reason.index(f"'{item}'") for item in REASON_ORDER]
    assert positions == sorted(positions)
    assert reason.index("'PRESERVATION_EXPIRED'") < reason.index("'NOT_INSTALLED'")
    assert reason.index("'OIL_LEAK'") < reason.index("'LLP_SHORT'")
    assert reason.index("'LLP_SHORT'") < reason.index("'LOGBOOK_GAP'")
    assert reason.index("'LOGBOOK_GAP'") < reason.index("'DISPATCHED'")


def test_urgency_ranks_and_acceptance_bands_match_the_modules() -> None:
    urgency = _slice("dispatch_urgency")
    for action, rank in DISPATCH_URGENCY.items():
        assert f"'{action}', {rank}" in urgency
    assert f"> {PRESERVATION_LIMIT_HOURS:.0f}" in _slice("preservation_status")
    ground = _slice("ground_status")
    assert f"< {IDLE_EGT_LOW:.0f}" in ground
    assert f"> {IDLE_EGT_HIGH[Workscope.FULL]:.0f}" in ground
    assert f"> {IDLE_EGT_HIGH[Workscope.HOT_SECTION]:.0f}" in ground
    assert f"> {IDLE_EGT_HIGH[Workscope.FAN]:.0f}" in ground
    oil = _slice("oil_status")
    assert f"< {IDLE_OIL_LOW_PSI:.0f}" in oil
    assert f"> {IDLE_OIL_HIGH_PSI:.0f}" in oil


def test_the_mart_joins_the_return_seeds_and_does_not_close_the_watch() -> None:
    compact = " ".join(SQL.split())
    for seed in (
        "onwing_returns",
        "onwing_installs",
        "onwing_ground_runs",
        "onwing_idle_oil",
        "onwing_llp",
        "onwing_logbook",
    ):
        assert f"ref('{seed}')" in compact
    assert "dispatch_reason(" in compact
    assert "page_kind = 'CRS'" in compact
    assert "page_kind = 'TEST_SHEET'" in compact
    assert "page_kind = 'WORKSCOPE_CARD'" in compact
    # The watch needs cycles since dispatch. A recall is not a column of this mart.
    for token in ("RECALL_EXCEEDANCE", "WATCH_CLOSED", "WATCH_OPEN", "REMOVE_NEXT_SLOT"):
        assert token not in MACRO
        assert token not in SQL
