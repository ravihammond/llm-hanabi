"""Check the local browser destination shared by console links and launch."""

import pytest

from hanabi_live.cli_links import _join_link_rows, _open_local_human_links
from hanabi_live.control_api import CreatedSingleGame


@pytest.mark.parametrize("player_type,location", [("bot", None), ("human", "remote")])
def test_no_local_player_uses_the_seatless_viewer(
    player_type, location, monkeypatch
) -> None:
    """Open the ordinary local viewer without rewriting it through a remote tunnel.

    Args:
        player_type: Scenario value for player type.
        location: Scenario value for location.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the no local player uses the seatless viewer scenario and check its
    # observable outcome.
    created = CreatedSingleGame(
        "single_game_0",
        "single_game",
        0,
        "payload",
        [0, 1],
        {"roster_0": "http://localhost:1212/join/player"},
        viewer_join_link="http://localhost:1212/join/viewer",
    )
    payload = {
        "roster_players": [
            {"roster_player_id": "roster_0", "type": player_type, "location": location}
        ]
    }
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    _open_local_human_links(created, payload)
    rows = _join_link_rows(created, payload, tunnel=None, locations={"local"})
    assert rows == [("Local viewer", "http://localhost:1212/join/viewer")]
    assert opened == ["http://localhost:1212/join/viewer"]


def test_local_human_link_remains_the_browser_destination(monkeypatch) -> None:
    """Keep player links when a local participant already supplies the viewer.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the local human link remains the browser destination scenario and check its
    # observable outcome.
    created = CreatedSingleGame(
        "single_game_0",
        "single_game",
        0,
        "payload",
        [0, 1],
        {"roster_0": "http://localhost:1212/join/player"},
        viewer_join_link="http://localhost:1212/join/viewer",
    )
    payload = {
        "roster_players": [
            {"roster_player_id": "roster_0", "type": "human", "location": "local"}
        ]
    }
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    _open_local_human_links(created, payload)
    assert opened == ["http://localhost:1212/join/player"]
