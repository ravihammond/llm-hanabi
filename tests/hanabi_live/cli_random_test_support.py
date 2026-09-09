"""Isolated package imports and external boundaries for ordinary bot CLI runs."""

import importlib
import importlib.abc
import sys
from functools import partial
from pathlib import Path

import pytest

from hanabi_live.layout import SeededInitialLayout
from tests.hanabi_live.cli_test_support import _valid_deck


class MissingHSMModules(importlib.abc.MetaPathFinder):
    """Reject HSM imports while exercising the ordinary live route."""

    def find_spec(self, fullname, path, target=None):
        """Fail immediately if ordinary live execution imports an HSM module."""
        if fullname in {
            "hanabi_live.hsm_diagnostics",
            "hanabi_live.hsm_inspector",
        } or fullname.startswith("obl.obl_train.conventions.h_group"):
            raise ModuleNotFoundError(f"{fullname} is unavailable")
        return None


@pytest.fixture
def isolated_live_cli(monkeypatch):
    """Reload the entire live package and restore its original module graph together."""
    for module_name in (
        "hanabi_live.hsm_capability",
        "hanabi_live.hsm_diagnostics",
        "hanabi_live.hsm_inspector",
    ):
        assert importlib.util.find_spec(module_name) is None
    for module_name in tuple(sys.modules):
        if _is_live_module(module_name) or module_name.startswith(
            "obl.obl_train.conventions.h_group"
        ):
            monkeypatch.delitem(sys.modules, module_name)
    monkeypatch.setattr(sys, "meta_path", [MissingHSMModules(), *sys.meta_path])
    try:
        yield importlib.import_module("hanabi_live.cli")
    finally:
        for module_name in tuple(sys.modules):
            if _is_live_module(module_name):
                del sys.modules[module_name]


def _is_live_module(module_name: str) -> bool:
    """Match the package object together with every one of its submodules."""
    return module_name == "hanabi_live" or module_name.startswith("hanabi_live.")


class RecordingStack:
    """Record ownership cleanup for a CLI-started local stack."""

    control_base_url = "http://127.0.0.1:8081"

    def __init__(self, stops, *, compose_file, control_port):
        """Retain shutdown observations and validate standard stack arguments."""
        assert compose_file == Path("docker-compose.hanabi-live.yml")
        assert control_port == 8081
        self.stops = stops

    def start(self) -> None:
        """Represent successful stack startup."""
        return None

    def stop(self, **_kwargs) -> None:
        """Record shutdown of the owned stack."""
        self.stops.append("stop")


class RandomGameAuthority:
    """Accept one real random bot action, report completion, then interrupt polling."""

    def __init__(self, *, base_url, admin_token):
        """Validate the authority destination and initialize this game's history."""
        assert base_url == "http://127.0.0.1:8081"
        assert admin_token
        self.submitted_actions = []
        self.status_calls = 0

    def create_single_game(self, payload: dict) -> object:
        """Return the seeded game and its local human join link."""
        from hanabi_live.control_api import CreatedSingleGame

        return CreatedSingleGame(
            game_id="single_game_407",
            mode="single_game",
            game_seed=407,
            layout_source="payload",
            seat_order=[1, 0],
            join_links={"roster_player_0": "http://127.0.0.1:8081/join/local-human"},
        )

    def get_session_status(self, game_id: str) -> dict:
        """Expose the authoritative turn before and after the accepted action."""
        assert game_id == "single_game_407"
        self.status_calls += 1
        if self.status_calls > 2:
            raise KeyboardInterrupt
        if self.submitted_actions:
            return _completed_random_game(game_id)
        return {
            "game_id": game_id,
            "active_game_started": True,
            "game_finished": False,
            "current_turn_roster_player_id": "roster_player_1",
            "legal_actions": ['{"type":0,"target":0,"value":0}'],
            "canonical_public_events": [],
            "actions": [],
        }

    def submit_bot_action(
        self, game_id: str, *, roster_player_id: str, action: str
    ) -> dict:
        """Validate and accept the real bot bridge's only legal action."""
        assert game_id == "single_game_407"
        assert roster_player_id == "roster_player_1"
        assert action == '{"type":0,"target":0,"value":0}'
        self.submitted_actions.append(
            {"roster_player_id": roster_player_id, "action": action}
        )
        return {"ok": True}


def _completed_random_game(game_id: str) -> dict:
    """Describe the accepted action and final score independently of the live mirror."""
    return {
        "game_id": game_id,
        "active_game_started": True,
        "game_finished": True,
        "current_turn_roster_player_id": None,
        "legal_actions": [],
        "canonical_public_events": [
            {
                "type": "action_applied",
                "turn_index": 0,
                "action": {"type": 0, "target": 0, "value": 0},
            },
            {"type": "game_finished", "terminal_reason": "normal", "final_score": 1},
        ],
        "actions": [{"turn_index": 0, "type": 0, "target": 0, "value": 0}],
        "final_score": 1,
        "terminal_reason": "normal",
    }


def install_random_game(monkeypatch, live_cli, stack_stops) -> None:
    """Replace external stack and authority processes while retaining the real bot runner."""
    monkeypatch.setattr(live_cli, "resolve_seeded_initial_layout", _random_layout)
    monkeypatch.setattr(
        live_cli, "DockerComposeStack", partial(RecordingStack, stack_stops)
    )
    monkeypatch.setattr(live_cli, "ResearchControlClient", RandomGameAuthority)
    monkeypatch.setattr(live_cli.secrets, "token_urlsafe", lambda _n: "token")


def _random_layout(seed: int, *, num_players: int) -> SeededInitialLayout:
    """Return the known Game Seed 407 layout without importing a policy environment."""
    assert seed == 407
    assert num_players == 2
    return SeededInitialLayout(
        deck_order=_valid_deck(),
        seat_order=[1, 0],
        roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
    )
