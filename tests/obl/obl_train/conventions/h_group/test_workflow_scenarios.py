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
from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from obl.obl_train.conventions.h_group.runtime import (
    evaluate_h_group_selected_action,
)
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


class _PresetDeckAuthority(JaxMARLWrapper):
    """Expose one physically valid Deck Order through the real authority seam."""

    def __init__(
        self,
        env: Any,
        *,
        deck_order: tuple[int, ...],
        first_player: int = 0,
    ) -> None:
        super().__init__(env)
        self._deck_order = deck_order
        self._first_player = first_player

    def reset(self, key: jnp.ndarray, **kwargs: Any) -> tuple[Any, Any]:
        """Reset authority with the supplied standard physical Deck Order."""

        observations, state = self._env.reset(key, **kwargs)
        cards = jnp.stack(
            [
                jnp.outer(
                    jax.nn.one_hot(identity // 5, 5),
                    jax.nn.one_hot(identity % 5, 5),
                )
                for identity in self._deck_order
            ]
        )
        dealt = state.player_hands.shape[0] * state.player_hands.shape[1]
        hands = cards[:dealt].reshape(state.player_hands.shape)
        deck = jnp.zeros_like(state.deck).at[dealt:].set(cards[dealt:])
        current_player = jax.nn.one_hot(
            self._first_player,
            state.player_hands.shape[0],
        )
        state = state.replace(
            player_hands=hands,
            deck=deck,
            cur_player_idx=current_player,
            seat_order=jnp.arange(state.player_hands.shape[0], dtype=jnp.int32),
        )
        return observations, state


def _standard_identity_deck() -> tuple[int, ...]:
    """Return the complete standard Deck Order as physical identity indices."""

    return tuple(
        identity for identity in range(25) for _ in range((3, 2, 2, 2, 1)[identity % 5])
    )


def _deck_with_prefix(identities: tuple[int, ...]) -> tuple[int, ...]:
    """Return a standard Deck Order beginning with exact physical identities."""

    deck = list(_standard_identity_deck())
    for destination, identity in enumerate(identities):
        source = deck.index(identity, destination)
        deck[destination], deck[source] = deck[source], deck[destination]
    return tuple(deck)


def _step_selected_training(
    *,
    game_seed: int,
    num_players: int,
    action_ids: tuple[int, ...],
    authority: Any | None = None,
    mcvp_enabled: bool = False,
) -> dict[str, Any]:
    """Run accepted actions through the selected-training environment seam."""

    environment = HGroupRuntime(mcvp_enabled=mcvp_enabled).wrap_environment(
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


def _selected_after_canonical_replay(
    *,
    game_seed: int,
    num_players: int,
    accepted_action_ids: tuple[int, ...],
    candidate_action_id: int,
) -> tuple[bool, bool]:
    """Replay accepted history and classify one selected runtime candidate."""

    reset_key = keys_from_game_seed_range(game_seed, 1)[0]
    authority = jaxmarl.make("hanabi", num_agents=num_players)
    _, authority_state = authority.reset(reset_key)
    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(reset_key),
        authority_state=authority_state,
    )
    for action_id in accepted_action_ids:
        lane = replay.advance(
            lane,
            selected_action_id=jnp.asarray(action_id, dtype=jnp.int32),
        )
    result = evaluate_h_group_selected_action(
        lane,
        selected_action_id=jnp.asarray(candidate_action_id, dtype=jnp.int32),
        num_players=num_players,
    )
    return bool(result.follows), bool(result.violates)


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


def _classify_direct_clue(
    actor_hand: tuple[int, ...],
    *,
    recipient_hand: tuple[int, ...] = (1, 2, 5, 3, 4),
    future_swap: bool = False,
    response: bool = False,
) -> tuple[bool, bool]:
    """Classify one identity-sensitive direct clue through selected training."""

    deck = list(_deck_with_prefix(actor_hand + recipient_hand))
    if future_swap:
        deck[10], deck[11] = deck[11], deck[10]
    info = _step_selected_training(
        game_seed=0,
        num_players=2,
        action_ids=(15, 7) if response else (15,),
        authority=_PresetDeckAuthority(
            jaxmarl.make("hanabi", num_agents=2),
            deck_order=tuple(deck),
        ),
    )
    return _selected_pair(info)


def _classify_preset_history(
    dealt_prefix: tuple[int, ...],
    action_ids: tuple[int, ...],
    *,
    num_players: int = 2,
    mcvp_enabled: bool = False,
) -> tuple[bool, bool]:
    """Classify the final action of one physical supported-workflow history."""

    info = _step_selected_training(
        game_seed=0,
        num_players=num_players,
        action_ids=action_ids,
        authority=_PresetDeckAuthority(
            jaxmarl.make("hanabi", num_agents=num_players),
            deck_order=_deck_with_prefix(dealt_prefix),
        ),
        mcvp_enabled=mcvp_enabled,
    )
    return _selected_pair(info)


@pytest.mark.jax
def test_current_actor_hidden_truth_cannot_affect_observer_preparation() -> None:
    """Vary hidden truth while retaining a discriminating visible-clue control."""

    first_hidden_hand = (5, 6, 7, 8, 9)
    second_hidden_hand = (10, 11, 12, 13, 14)
    assert _classify_direct_clue(
        first_hidden_hand,
        recipient_hand=(5, 5, 6, 7, 8),
    ) == (False, True)
    assert _classify_direct_clue(first_hidden_hand) == (True, False)
    assert _classify_direct_clue(first_hidden_hand) == _classify_direct_clue(
        second_hidden_hand
    )


@pytest.mark.jax
@pytest.mark.parametrize("num_players", (2, 3, 4, 5))
def test_boundary_zero_replay_supports_every_player_topology(num_players: int) -> None:
    """The ordinary wrapper path classifies all supported 2-5 player shapes."""

    hand_size = 5 if num_players <= 3 else 4
    info = _step_selected_training(
        game_seed=num_players,
        num_players=num_players,
        action_ids=(hand_size,),
    )

    assert _selected_pair(info) == (False, True)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("dealt_prefix", "action_ids"),
    (
        (
            (0, 4, 10, 15, 20, 0, 3, 1, 2, 5, 0, 6, 7),
            (10, 0, 18, 4, 17, 15, 0, 0),
        ),
        ((3, 5, 6, 7, 8, 3, 10, 11, 12, 13), (18, 18, 10, 10, 0)),
    ),
    ids=("dead-suit", "duplicate-trash"),
)
def test_trash_evidence_preserves_selected_workflows(
    dealt_prefix: tuple[int, ...], action_ids: tuple[int, ...]
) -> None:
    """Dead-suit and duplicate-copy evidence outrank ordinary chop geometry."""

    assert _classify_preset_history(dealt_prefix, action_ids) == (True, False)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("dealt_prefix", "action_ids", "mcvp_enabled", "expected"),
    (
        (
            (5, 6, 7, 8, 9, 0, 11, 12, 13, 14),
            (0,),
            False,
            (False, True),
        ),
        (
            (10, 11, 12, 13, 14, 0, 1, 2, 3, 4),
            (15, 15, 15),
            False,
            (True, False),
        ),
        (
            (10, 11, 12, 13, 14, 0, 1, 2, 3, 4),
            (15, 15, 15),
            True,
            (False, True),
        ),
    ),
    ids=("early-game", "tempo-default", "tempo-mcvp"),
)
def test_early_game_and_mcvp_preserve_selected_workflows(
    dealt_prefix: tuple[int, ...],
    action_ids: tuple[int, ...],
    mcvp_enabled: bool,
    expected: tuple[bool, bool],
) -> None:
    """Early Game and optional MCVP retain their distinct clue/discard rules."""

    assert (
        _classify_preset_history(dealt_prefix, action_ids, mcvp_enabled=mcvp_enabled)
        == expected
    )


@pytest.mark.jax
def test_prompt_meaning_constraint_and_response_connection_are_preserved() -> None:
    """Prompt ownership and its ordered response survive canonical replay."""

    unique_owner = _step_selected_training(
        game_seed=7,
        num_players=3,
        action_ids=(20, 13, 26),
    )
    split_owner = _step_selected_training(
        game_seed=7,
        num_players=3,
        action_ids=(20, 25, 26),
    )
    response = _step_selected_training(
        game_seed=7,
        num_players=3,
        action_ids=(20, 13, 26, 18, 7),
    )

    assert _selected_pair(unique_owner) == (True, False)
    assert _selected_pair(split_owner) == (False, True)
    assert _selected_pair(response) == (True, False)


@pytest.mark.jax
def test_finesse_source_justification_and_retraction_are_preserved() -> None:
    """Historical Sources license a Finesse response until its source retracts."""

    response = _classify_preset_history(
        (3, 15, 0, 10, 1, 10, 0, 1, 7, 15, 7, 23, 13, 16, 23),
        (18, 9),
        num_players=3,
    )
    failed_prerequisite = _classify_preset_history(
        (5, 4, 0, 2, 3, 6, 7, 10, 11, 12),
        (16, 19, 5, 19, 17),
    )

    assert response == (True, False)
    assert failed_prerequisite == (False, True)


@pytest.mark.jax
def test_unavailable_later_evidence_cannot_affect_observer_preparation() -> None:
    """Exchange future draw identities without changing the current clue result."""

    hidden_hand = (5, 6, 7, 8, 9)
    assert _classify_direct_clue(hidden_hand) == _classify_direct_clue(
        hidden_hand,
        future_swap=True,
    )


@pytest.mark.jax
def test_historical_actor_preparation_does_not_gain_hidden_truth() -> None:
    """Interpret a prior clue at its actor boundary without hindsight truth."""

    assert _classify_direct_clue((5, 6, 7, 8, 9), response=True) == (
        _classify_direct_clue((10, 11, 12, 13, 14), response=True)
    )


@pytest.mark.jax
def test_wrapped_selected_training_keeps_multiple_games_independent() -> None:
    """Interleaving one wrapped environment cannot leak chronology across lanes."""

    environment = HGroupRuntime().wrap_environment(jaxmarl.make("hanabi", num_agents=2))
    first_key, second_key = keys_from_game_seed_range(20, 2)
    _, first_state = environment.reset(first_key)
    _, second_state = environment.reset(second_key)

    def step(
        state: Any, key: jnp.ndarray, action_id: int
    ) -> tuple[Any, dict[str, Any]]:
        actor_seat = int(jnp.argmax(state.env_state.cur_player_idx))
        acting_agent = int(state.env_state.seat_order[actor_seat])
        actions = {
            agent: jnp.asarray(
                action_id if index == acting_agent else 20,
                dtype=jnp.int32,
            )
            for index, agent in enumerate(environment.agents)
        }
        _, next_state, _, _, info = environment.step(key, state, actions)
        return next_state, info

    _, isolated_second = step(second_state, second_key, 5)
    advanced_first, first_info = step(first_state, first_key, 10)
    _, first_info = step(advanced_first, jax.random.fold_in(first_key, 1), 5)
    _, interleaved_second = step(second_state, second_key, 5)

    assert _selected_pair(isolated_second) == _selected_pair(interleaved_second)
    assert isolated_second["hsm_generation_was_reset"].tolist() == [False, False]
    assert interleaved_second["hsm_generation_was_reset"].tolist() == [False, False]
    assert _selected_pair(first_info) == (False, True)


@pytest.mark.jax
def test_selected_runtime_keeps_terminal_replay_diagnostics_private() -> None:
    """Terminal reset preserves the Follow/Violation-only selected contract."""

    info = _step_selected_training(
        game_seed=0,
        num_players=2,
        action_ids=(5, 5, 5),
    )

    assert info["hsm_generation_was_reset"].tolist() == [True, True]
    assert {
        "hsm_completed_generation_id",
        "hsm_completed_transition_count",
        "hsm_completed_terminal",
    }.isdisjoint(info)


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
    selected = _selected_after_canonical_replay(
        game_seed=0,
        num_players=2,
        accepted_action_ids=(10, 1, 10),
        candidate_action_id=1,
    )

    assert re.search(r"^Discard card 1 \(1\).*FOLLOWS$", completed.stdout, re.MULTILINE)
    assert profiled == {"action_id": 1, "follows": True, "violates": False}
    assert selected == (profiled["follows"], profiled["violates"])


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
