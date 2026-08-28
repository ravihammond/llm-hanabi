"""Installed forward-HSM profiler behavior tests."""

from __future__ import annotations

import re

import jax.numpy as jnp
import jaxmarl
import pytest

from llm_hanabi.game_seed import key_from_game_seed
from obl.obl_train.conventions.h_group.profiler.command import main
from obl.obl_train.conventions.h_group.profiler.configuration import ProfilerConfig
from obl.obl_train.conventions.h_group.profiler.rollout import time_rollout


@pytest.mark.jax
def test_boundary_command_prints_forward_catalogue_without_search(capsys) -> None:
    """Boundary inspection retains useful sections and removes search output."""

    status = main(
        [
            "--inspect-boundary",
            "--num-players",
            "2",
            "--seed",
            "0",
            "--turn",
            "0",
        ]
    )
    output = capsys.readouterr().out

    assert status == 0
    for heading in (
        "HANABI CONVENTION PROFILER",
        "RUN CONTEXT",
        "GAME STATE",
        "HSM CARD BELIEFS",
        "ACTIONS",
        "TECHNICAL APPENDIX",
    ):
        assert heading in output
    assert "HSM catalogue calls: 1" in output
    assert "HSM SEARCH" not in output
    action_section = output.split("ACTIONS\n───────\n", maxsplit=1)[1].split(
        "\nTECHNICAL APPENDIX", maxsplit=1
    )[0]
    printed_ids = {
        int(match.group(1))
        for line in action_section.splitlines()
        if (match := re.search(r"\((\d+)\)", line)) is not None
    }
    environment = jaxmarl.make("hanabi", num_agents=2)
    _, authority = environment.reset(key_from_game_seed(0))
    acting_seat = int(jnp.argmax(authority.cur_player_idx))
    acting_roster = int(authority.seat_order[acting_seat])
    legal = environment.get_legal_moves(authority)[
        environment.agents[acting_roster]
    ].astype(jnp.bool_)
    expected_ids = set(map(int, jnp.nonzero(legal)[0].tolist()))

    assert printed_ids == expected_ids


@pytest.mark.jax
def test_selected_timing_reports_one_hsm_call_per_synchronized_turn() -> None:
    """The timed rollout exposes exactly one selected HSM call per turn row."""

    document = time_rollout(
        ProfilerConfig(
            inspect_boundary=False,
            num_games=2,
            num_players=2,
            disable_hsm=False,
            seed=0,
            game_index=0,
            turn=0,
            preset_actions=(),
            json_output=None,
        )
    )
    result = document["result"]

    assert result["hsm_enabled"] is True
    assert result["hsm_call_count"] == len(result["timed_turns"])
    assert result["hsm_call_count"] == max(
        game["action_count"] for game in result["games"]
    )
