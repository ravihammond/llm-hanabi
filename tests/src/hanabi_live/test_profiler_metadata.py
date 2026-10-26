"""Profiler launch metadata reserves the label row without a separate user switch."""

from pathlib import Path

import pytest

from hanabi_live.control_api import ResearchControlClient
from hanabi_live.live_hsm_profiler import profiler_control_client_factory
from profiler_note_test_support import ProfilerTerminal, note_authority


@pytest.mark.parametrize("unified", [False, True])
def test_profiler_wrapper_marks_creation_without_mutating_the_callers_payload(unified):
    """Both profiler modes advertise the same internal layout metadata.

    Args:
        unified: Scenario value for unified.
    """
    # Exercise the profiler wrapper marks creation without mutating the callers payload
    # scenario and check its observable outcome.
    payload = {"unified": unified, "game": {"game_seed": 0}, "roster_players": [{}] * 5}
    with note_authority() as authority:
        client = profiler_control_client_factory(
            ResearchControlClient, ProfilerTerminal(Path("/tmp/unused-hsm.sock"))
        )(base_url=authority.url, admin_token="test-token")
        client.create_single_game(payload)
        created = authority.creations.get(timeout=2)
    assert created["hsm_profiler_enabled"] is True
    assert "hsm_profiler_enabled" not in payload
