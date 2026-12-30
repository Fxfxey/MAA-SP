"""Validate the local marker and process lock without game captures."""

from pathlib import Path

import pytest

from agent.coffee.claim_guard import ClaimGuard
from agent.core.controller_io import ControlStopped


def test_claim_marker_persists_and_does_not_allow_second_submission(tmp_path: Path) -> None:
    first = ClaimGuard(tmp_path)
    second = ClaimGuard(tmp_path)
    assert not first.pending()
    first.submit()
    assert second.pending()
    with pytest.raises(ControlStopped, match="待确认"):
        second.submit()
    second.clear()
    assert not first.pending()


def test_second_runner_cannot_reconcile_while_first_is_active(tmp_path: Path) -> None:
    first = ClaimGuard(tmp_path)
    second = ClaimGuard(tmp_path)
    with first.session(), pytest.raises(ControlStopped, match="无法锁定"), second.session():
        pytest.fail("Second runner acquired the lock")
    with second.session():
        assert not second.pending()
