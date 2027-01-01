"""The operator page names the same limits the dispatch and watch modules use."""

from __future__ import annotations

from pathlib import Path

from dispatch_release import REASON_ORDER
from ground_run import IDLE_EGT_HIGH, IDLE_EGT_LOW
from idle_oil import IDLE_OIL_HIGH_PSI, IDLE_OIL_LOW_PSI
from onwing_watch import WATCH_CYCLES, WATCH_HOURS
from preservation import PRESERVATION_LIMIT_HOURS
from workscope import Workscope

PAGE = (Path(__file__).resolve().parents[2] / "docs" / "operator-watch.md").read_text(encoding="utf-8")


def _acceptance() -> str:
    start = PAGE.index("## On-wing acceptance")
    return PAGE[start:]


def test_the_page_names_the_preservation_limit_and_the_idle_bands() -> None:
    page = _acceptance()
    assert f"{PRESERVATION_LIMIT_HOURS:.0f} hours" in page
    assert f"{IDLE_EGT_LOW:.0f}" in page
    assert f"{IDLE_EGT_HIGH[Workscope.FAN]:.0f}" in page
    assert f"{IDLE_EGT_HIGH[Workscope.HOT_SECTION]:.0f}" in page
    assert f"{IDLE_EGT_HIGH[Workscope.FULL]:.0f}" in page
    assert f"{IDLE_OIL_LOW_PSI:.0f}" in page
    assert f"{IDLE_OIL_HIGH_PSI:.0f}" in page
    assert "not the hot-section ceiling" in page


def test_the_page_names_every_dispatch_reason_and_refuses_a_watch_recall_as_a_removal() -> None:
    page = _acceptance()
    for reason in REASON_ORDER:
        assert reason in page
    assert f"{WATCH_CYCLES} cycles" in page
    assert f"{WATCH_HOURS:.0f} hours" in page
    assert "not a removal" in page
    assert "rpt_onwing_acceptance" in page
    assert "does not close the watch" in page
    assert "dispatch_export.py" in page
