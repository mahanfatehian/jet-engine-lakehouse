"""Hang the claimed spare on the planned tail, or do not call it installed."""

from __future__ import annotations

import pytest
from install_confirm import InstallStatus, confirm_install


def _status(**overrides: object) -> InstallStatus:
    fields: dict[str, object] = {
        "returned": True,
        "planned_tail": "EP-ITA",
        "planned_station": "IKA",
        "claimed_spare": "SP-JT9D-01",
        "installed_tail": "EP-ITA",
        "installed_station": "IKA",
        "hung_serial": "SP-JT9D-01",
    }
    fields.update(overrides)
    return confirm_install(**fields)  # type: ignore[arg-type]


def test_the_claimed_spare_on_the_planned_tail_is_hung() -> None:
    assert _status() is InstallStatus.HUNG
    assert _status(planned_tail=" EP-ITA ", installed_tail="EP-ITA") is InstallStatus.HUNG
    # The serial is not case-folded.
    assert _status(hung_serial="sp-jt9d-01") is InstallStatus.SERIAL_MISMATCH


def test_an_empty_form_is_not_installed_and_a_half_filled_form_is_a_mismatch() -> None:
    empty = _status(installed_tail=None, installed_station=None, hung_serial=None)
    assert empty is InstallStatus.NOT_INSTALLED
    assert _status(installed_tail="  ", installed_station="", hung_serial=None) is InstallStatus.NOT_INSTALLED
    # The serial matches and the station was left blank: that is the station, not "not installed".
    partial = _status(installed_station=None, installed_tail="EP-ITA")
    assert partial is InstallStatus.STATION_MISMATCH
    assert _status(installed_tail=None) is InstallStatus.TAIL_MISMATCH


def test_the_serial_wins_over_the_station_and_the_station_wins_over_the_tail() -> None:
    wrong = _status(hung_serial="SP-OTHER", installed_station="THR", installed_tail="EP-OTHER")
    assert wrong is InstallStatus.SERIAL_MISMATCH
    station = _status(installed_station="THR", installed_tail="EP-OTHER")
    assert station is InstallStatus.STATION_MISMATCH
    assert _status(installed_tail="EP-OTHER") is InstallStatus.TAIL_MISMATCH


def test_an_engine_that_was_not_returned_is_not_a_bad_hang() -> None:
    decision = _status(returned=False, hung_serial="SP-OTHER", installed_tail=None, installed_station=None)
    assert decision is InstallStatus.NOT_RETURNED
    with pytest.raises(ValueError, match="planned_tail"):
        _status(planned_tail=" ")
    with pytest.raises(ValueError, match="claimed_spare"):
        _status(claimed_spare="")
    with pytest.raises(ValueError, match="returned"):
        _status(returned="yes")
    with pytest.raises(ValueError, match="install field"):
        _status(hung_serial=12)  # type: ignore[arg-type]
