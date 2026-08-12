"""Acceptance scenarios observed only through the two durable H-Group seams."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jaxmarl
import pytest
from jaxmarl.wrappers.baselines import JaxMARLWrapper

from llm_hanabi.game_seed import keys_from_game_seed_range
from obl.obl_train.conventions.h_group import HGroupRuntime
from tests.obl.obl_train.conventions.h_group.physical_csp_oracle import (
    CardinalityRelation,
    KnowledgeQuery,
    PhysicalCSPCase,
    SignedRestriction,
    enumerate_feasible_assignments,
    evaluate_query,
    supported_identities,
)


_DUPLICATE_RANK_FIVE_CASE = PhysicalCSPCase(
    name="boundary-zero-duplicate-rank-five",
    identity_copy_counts=(1, 3),
    cell_domains=((0, 1), (0, 1)),
    expected_assignments=(),
    restrictions=(
        SignedRestriction(cell=0, identities=(0,), positive=True),
        SignedRestriction(cell=1, identities=(1,), positive=False),
    ),
)

_MATCHING_KNOWLEDGE_CASE = PhysicalCSPCase(
    name="boundary-zero-matching-known-playable",
    identity_copy_counts=(3, 2),
    cell_domains=((0, 1), (1,)),
    cardinalities=(
        CardinalityRelation(
            cells=(0, 1),
            identities=(1,),
            minimum=1,
            maximum=1,
        ),
    ),
    queries=(
        KnowledgeQuery(cell=0, identities=(0,), possible=True, known=True),
        KnowledgeQuery(cell=0, identities=(1,), possible=False, known=False),
    ),
    expected_assignments=((0, 1),),
    expected_supported_identities=((0,), (1,)),
)


class _CurrentActorHiddenTruthAuthority(JaxMARLWrapper):
    """Vary only current-actor hidden truth at the real authority seam."""

    def __init__(self, env: Any, *, swap_hidden_slots: bool) -> None:
        super().__init__(env)
        self._swap_hidden_slots = swap_hidden_slots

    def reset(self, key: jnp.ndarray, **kwargs: Any) -> tuple[Any, Any]:
        """Reset JAXMARL and optionally exchange two actor-hidden cards."""

        observations, state = self._env.reset(key, **kwargs)
        if self._swap_hidden_slots:
            actor = jnp.argmax(state.cur_player_idx)
            hand = state.player_hands[actor]
            swapped = hand.at[0].set(hand[3]).at[3].set(hand[0])
            state = state.replace(
                player_hands=state.player_hands.at[actor].set(swapped)
            )
        return observations, state


def _step_selected_training(
    *,
    game_seed: int,
    num_players: int,
    action_ids: tuple[int, ...],
    authority: Any | None = None,
) -> dict[str, Any]:
    """Run accepted actions through the selected-training environment seam."""

    environment = HGroupRuntime().wrap_environment(
        authority or jaxmarl.make("hanabi", num_agents=num_players)
    )
    reset_key = keys_from_game_seed_range(game_seed, 1)[0]
    _, state = environment.reset(reset_key)
    info: dict[str, Any] = {}
    for index, action_id in enumerate(action_ids):
        actor_seat = int(jnp.argmax(state.env_state.cur_player_idx))
        acting_agent = int(state.env_state.seat_order[actor_seat])
        hand_size = 5 if num_players <= 3 else 4
        noop_action_id = 2 * hand_size + 10 * (num_players - 1)
        actions = {
            agent: jnp.asarray(
                action_id if agent_index == acting_agent else noop_action_id,
                dtype=jnp.int32,
            )
            for agent_index, agent in enumerate(environment.agents)
        }
        _, state, _, _, info = environment.step(
            jax.random.fold_in(reset_key, index),
            state,
            actions,
        )
    return info


def _selected_pair(info: dict[str, Any]) -> tuple[bool, bool]:
    """Return the acting row's published Follow and Violation pair."""

    acting_agent = int(jnp.argmax(info["is_acting_player"]))
    return (
        bool(info["hsm_follow"][acting_agent]),
        bool(info["hsm_violation"][acting_agent]),
    )


def _run_installed_profiler(
    json_output: Path,
    *arguments: str,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    """Run the installed profiler and read its versioned structured output."""

    completed = subprocess.run(
        (
            "uv",
            "run",
            "hsm-profiler",
            *arguments,
            "--json-output",
            str(json_output),
            "--timeout-seconds",
            "300",
        ),
        check=False,
        capture_output=True,
        text=True,
        timeout=310,
    )
    assert completed.returncode == 0, completed.stderr
    return completed, json.loads(json_output.read_text(encoding="utf-8"))


def _profiled_actions(structured: dict[str, Any]) -> list[dict[str, Any]]:
    """Return durable action classifications from the profiler report."""

    return [
        {
            "action_id": action["action_id"],
            "follows": action["follows"],
            "violates": action["violates"],
        }
        for action in structured["outcome"]["classifications"]
    ]


@pytest.mark.jax
def test_boundary_zero_blind_play_violates_through_selected_training() -> None:
    """Boundary zero uses the ordinary wrapped selected-action pathway."""

    info = _step_selected_training(game_seed=0, num_players=2, action_ids=(5,))

    assert _selected_pair(info) == (False, True)


@pytest.mark.jax
def test_recorded_action_chronology_reaches_selected_training() -> None:
    """A second action observes chronology recorded by the wrapped authority."""

    info = _step_selected_training(
        game_seed=0,
        num_players=2,
        action_ids=(5, 5),
    )

    assert _selected_pair(info) == (False, True)


@pytest.mark.jax
def test_selected_training_ignores_current_actor_hidden_truth_through_wrapped_authority() -> (
    None
):
    """Observer-equivalent actor hands publish the same selected classification."""

    def observe(swap_hidden_slots: bool) -> tuple[bool, bool]:
        info = _step_selected_training(
            game_seed=0,
            num_players=2,
            action_ids=(5,),
            authority=_CurrentActorHiddenTruthAuthority(
                jaxmarl.make("hanabi", num_agents=2),
                swap_hidden_slots=swap_hidden_slots,
            ),
        )
        return _selected_pair(info)

    assert observe(False) == observe(True) == (False, True)


@pytest.mark.jax
def test_selected_runtime_reports_terminal_generation_before_reset() -> None:
    """Publish terminal replay identity before activating replacement Boundary zero."""

    info = _step_selected_training(
        game_seed=0,
        num_players=2,
        action_ids=(5, 5, 5),
    )

    assert info["hsm_generation_was_reset"].tolist() == [True, True]
    assert info["hsm_completed_transition_count"].tolist() == [3, 3]
    assert info["hsm_completed_terminal"].tolist() == [True, True]
    assert all(value != 0 for value in info["hsm_completed_generation_id"].tolist())


def test_boundary_zero_duplicate_copy_case_is_oracle_infeasible() -> None:
    """Confirm the signed duplicate-copy fixture has no physical assignment."""

    assert enumerate_feasible_assignments(_DUPLICATE_RANK_FIVE_CASE) == ()


def test_boundary_zero_matching_case_is_known_playable_in_oracle() -> None:
    """Exact cardinality and matching support prove one playable identity."""

    assignments = enumerate_feasible_assignments(_MATCHING_KNOWLEDGE_CASE)

    assert assignments == _MATCHING_KNOWLEDGE_CASE.expected_assignments
    assert supported_identities(_MATCHING_KNOWLEDGE_CASE, assignments) == (
        _MATCHING_KNOWLEDGE_CASE.expected_supported_identities
    )
    assert tuple(
        evaluate_query(assignments, query) for query in _MATCHING_KNOWLEDGE_CASE.queries
    ) == ((True, True), (False, False))


@pytest.mark.jax
def test_post_opening_chop_discard_matches_installed_profiler(tmp_path: Path) -> None:
    """Publish one chronological classification from both durable seams."""

    completed, structured = _run_installed_profiler(
        tmp_path / "current-discard.json",
        "--seed",
        "0",
        "--turn",
        "3",
        "--preset-actions",
        "10,1,10",
        "--num-players",
        "2",
    )
    profiled = next(
        action for action in _profiled_actions(structured) if action["action_id"] == 1
    )
    selected_info = _step_selected_training(
        game_seed=0,
        num_players=2,
        action_ids=(10, 1, 10, 1),
    )

    assert re.search(r"^Discard card 1 \(1\).*FOLLOWS$", completed.stdout, re.MULTILINE)
    assert profiled == {"action_id": 1, "follows": True, "violates": False}
    assert _selected_pair(selected_info) == (profiled["follows"], profiled["violates"])


@pytest.mark.jax
def test_compaction_chronology_blind_play_violates_in_installed_profiler(
    tmp_path: Path,
) -> None:
    """The installed command reports the post-compaction blind Play."""

    completed, structured = _run_installed_profiler(
        tmp_path / "compaction.json",
        "--seed",
        "0",
        "--turn",
        "1",
        "--preset-actions",
        "5",
        "--num-players",
        "2",
    )

    assert re.search(r"^Play card 0 \(5\).*VIOLATES$", completed.stdout, re.MULTILINE)
    selected = next(
        action for action in _profiled_actions(structured) if action["action_id"] == 5
    )
    assert selected == {"action_id": 5, "follows": False, "violates": True}
    assert all(
        not (action["follows"] and action["violates"])
        for action in _profiled_actions(structured)
    )
