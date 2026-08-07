"""First boundary-zero behavior through both retained H-Group workflows."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import jaxmarl
import pytest

from llm_hanabi.game_seed import keys_from_game_seed_range
from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.config import semantic_profile_from_config
from obl.obl_train.conventions.h_group.contract import Classifier, MAX_ACTIONS
from tests.obl.obl_train.conventions.h_group.physical_csp_oracle import (
    CardinalityRelation,
    PhysicalCSPCase,
    SignedRestriction,
    enumerate_feasible_assignments,
    evaluate_query,
    KnowledgeQuery,
    supported_identities,
)

_DUPLICATE_RANK_FIVE_CASE = PhysicalCSPCase(
    name="boundary-zero-duplicate-rank-five",
    # Oracle identity 0 maps to physical red rank five; identity 1 maps to
    # physical red rank one in the workflow input below.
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
    # Oracle identity 0 maps to red rank one; identity 1 maps to red rank five.
    # The loose base multiplicity keeps the named exact-cardinality relation
    # independently observable in this test-owned exhaustive model.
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


def _standard_deck() -> list[tuple[int, int]]:
    """Return a complete standard Deck Order for Boundary 0."""

    return [
        (color, rank)
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    ]


def _deck_with_prefix(identities: tuple[int, ...]) -> list[tuple[int, int]]:
    """Return a standard Deck Order beginning with exact physical identities."""

    deck = [
        identity
        for identity in range(25)
        for _ in range((3, 2, 2, 2, 1)[identity % 5])
    ]
    for destination, identity in enumerate(identities):
        source = deck.index(identity, destination)
        deck[destination], deck[source] = deck[source], deck[destination]
    return [(identity // 5, identity % 5) for identity in deck]


def _seed_deck(
    game_seed: int,
    num_players: int,
) -> tuple[list[tuple[int, int]], int]:
    """Return one profiler Game Seed's Deck Order and first seat."""

    authority = jaxmarl.make("hanabi", num_agents=num_players)
    _, state = authority.reset(keys_from_game_seed_range(game_seed, 1)[0])
    game = h_group.boundary_zero_from_jaxmarl_state(state)
    identities = [
        int(identity)
        for identity, valid in zip(
            game.initial_hand_identity.reshape(-1).tolist(),
            game.initial_hand_valid.reshape(-1).tolist(),
            strict=True,
        )
        if valid
    ]
    identities.extend(
        int(identity)
        for identity, valid in zip(
            game.draw_pile_identity.tolist(),
            game.draw_pile_valid.tolist(),
            strict=True,
        )
        if valid
    )
    return (
        [(identity // 5, identity % 5) for identity in identities],
        int(game.first_player),
    )


def _seed_zero_deck() -> tuple[list[tuple[int, int]], int]:
    """Return the profiler's two-player Game Seed 0 Deck Order and first seat."""

    return _seed_deck(0, 2)


def _run_installed_profiler(
    json_output: Path,
    *arguments: str,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    """Run the installed profiler and return its process and structured report.

    Args:
        json_output: Temporary path that receives the command-owned JSON report.
        *arguments: Profiler arguments preceding output and timeout options.

    Returns:
        The completed process and parsed structured report.
    """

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


def _assert_selected_profiler_parity(
    adapter: h_group.JAXMARLHSMAdapter,
    history: Any,
    *,
    boundary: int,
    structured: dict[str, Any],
) -> jnp.ndarray:
    """Require selected-action parity for every profiler-legal action.

    Args:
        adapter: Selected-action training adapter for the profiler topology.
        history: Training history reconstructed from the profiler preset.
        boundary: Replay Boundary inspected by both workflows.
        structured: Installed-profiler structured report for that boundary.

    Returns:
        Authority-legal action mask shared by every selected evaluation.
    """

    profiled_actions = structured["hsm"]["actions"]
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[
        jnp.asarray(
            [action["action_id"] for action in profiled_actions],
            dtype=jnp.int32,
        )
    ].set(True)
    perspective_player = int(history.archive.current_player[boundary])
    for profiled in profiled_actions:
        action_id = int(profiled["action_id"])
        training = adapter.evaluate_selected_action(
            history,
            target_boundary=boundary,
            evidence_boundary=boundary,
            perspective_player=perspective_player,
            legal_action_mask=legal,
            semantic_profile=semantic_profile_from_config({}),
            selected_action_id=action_id,
        )
        assert bool(training.success_valid)
        assert {
            "action_id": action_id,
            "follows": bool(training.success.final_follow),
            "violates": bool(training.success.final_violation),
        } == profiled
    return legal


@pytest.mark.jax
def test_boundary_zero_blind_play_violates_in_selected_action_training() -> None:
    """Keep an UNRESOLVED playable meaning symbolic until rule reduction."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=195,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="shared-core-tracer",
    )
    legal = jnp.arange(MAX_ACTIONS, dtype=jnp.int16) < 20

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=legal,
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=5,
    )

    assert bool(outcome.success_valid)
    assert not bool(outcome.success.final_follow)
    assert bool(outcome.success.final_violation)


@pytest.mark.jax
def test_boundary_zero_grounded_selected_card_remains_physically_feasible() -> None:
    """Reduce a FALSE playable application without losing feasibility."""

    deck = _standard_deck()
    rank_five_index = deck.index((0, 4))
    deck[0], deck[rank_five_index] = deck[rank_five_index], deck[0]
    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=195,
        deck_order=deck,
        num_players=2,
        source_id="shared-core-grounded-tracer",
    )
    history = adapter.admit_grounded_repair(
        history,
        h_group.GroundedRepair(
            generation_id=jnp.asarray(195, dtype=jnp.uint32),
            available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
            card_id=jnp.asarray(0, dtype=jnp.int8),
            allowed_identity_mask=jnp.asarray(1 << 4, dtype=jnp.uint32),
            excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
        ),
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=legal,
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=5,
    )

    assert bool(outcome.success_valid)
    assert not bool(outcome.success.final_follow)
    assert bool(outcome.success.final_violation)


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
def test_boundary_zero_matching_support_makes_selected_play_known() -> None:
    """Reduce a TRUE playable application from exact matching support."""

    deck = _standard_deck()
    rank_five_index = deck.index((0, 4))
    deck[1], deck[rank_five_index] = deck[rank_five_index], deck[1]
    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=198,
        deck_order=deck,
        num_players=2,
        source_id="shared-core-matching-knowledge",
    )
    for card_id, allowed in ((0, (1 << 0) | (1 << 4)), (1, 1 << 4)):
        history = adapter.admit_grounded_repair(
            history,
            h_group.GroundedRepair(
                generation_id=jnp.asarray(198, dtype=jnp.uint32),
                available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
                card_id=jnp.asarray(card_id, dtype=jnp.int8),
                allowed_identity_mask=jnp.asarray(allowed, dtype=jnp.uint32),
                excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
            ),
        )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=legal,
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=5,
    )

    assert bool(outcome.success_valid)
    assert not bool(outcome.failure_valid)
    assert bool(outcome.success.final_follow)
    assert not bool(outcome.success.final_violation)


@pytest.mark.jax
def test_false_application_and_physical_witness_match_both_projections() -> None:
    """Keep FALSE application semantics equal in both workflow projections."""

    deck = _standard_deck()
    rank_five_index = deck.index((0, 4))
    deck[0], deck[rank_five_index] = deck[rank_five_index], deck[0]
    deck[3], deck[rank_five_index] = deck[rank_five_index], deck[3]
    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=199,
        deck_order=deck,
        num_players=2,
        source_id="semantic-physical-correlation",
    )
    restrictions = (
        (0, (1 << 0) | (1 << 4)),
        (1, 1 << 0),
        (2, 1 << 0),
        (3, 1 << 0),
    )
    for card_id, allowed in restrictions:
        history = adapter.admit_grounded_repair(
            history,
            h_group.GroundedRepair(
                generation_id=jnp.asarray(199, dtype=jnp.uint32),
                available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
                card_id=jnp.asarray(card_id, dtype=jnp.int8),
                allowed_identity_mask=jnp.asarray(allowed, dtype=jnp.uint32),
                excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
            ),
        )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)

    selected = adapter.evaluate_selected_action(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=legal,
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=5,
    )
    assert bool(selected.success_valid)
    assert not bool(selected.success.final_follow)
    assert bool(selected.success.final_violation)

    request = h_group.HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=semantic_profile_from_config({}),
    )
    profiled = implementation.evaluate_hsm_profiled_catalogue(
        history.archive,
        request,
    )
    classification = profiled.telemetry.action_classification
    assert bool(profiled.success_valid)
    assert not bool(classification.final_follow_mask[5])
    assert bool(classification.final_violation_mask[5])


@pytest.mark.jax
def test_boundary_zero_duplicate_copy_infeasibility_reaches_training() -> None:
    """Reject jointly impossible domains despite nonempty local masks."""

    deck = _standard_deck()
    rank_five_index = deck.index((0, 4))
    deck[0], deck[rank_five_index] = deck[rank_five_index], deck[0]
    implementation = h_group.ArchiveReplaySpine(selected_action_num_players=2)
    adapter = h_group.JAXMARLHSMAdapter(implementation)
    history = adapter.initialize_history(
        generation_id=197,
        deck_order=deck,
        num_players=2,
        source_id="shared-core-duplicate-copy",
    )
    restrictions = (
        (0, 1 << 4, 0),
        (1, (1 << 4) | (1 << 0), 1 << 0),
    )
    for card_id, allowed, excluded in restrictions:
        history = adapter.admit_grounded_repair(
            history,
            h_group.GroundedRepair(
                generation_id=jnp.asarray(197, dtype=jnp.uint32),
                available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
                card_id=jnp.asarray(card_id, dtype=jnp.int8),
                allowed_identity_mask=jnp.asarray(allowed, dtype=jnp.uint32),
                excluded_identity_mask=jnp.asarray(excluded, dtype=jnp.uint32),
            ),
        )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=legal,
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=5,
    )

    assert bool(outcome.success_valid)
    assert not bool(outcome.failure_valid)
    assert not bool(outcome.success.final_follow)
    assert not bool(outcome.success.final_violation)


@pytest.mark.jax
def test_compaction_chronology_does_not_expose_current_actors_hidden_truth() -> None:
    """Stable IDs survive a draw and hidden self truth cannot change meaning."""

    left_deck, first_player = _seed_zero_deck()
    right_deck = left_deck.copy()
    current_actor = (first_player + 1) % 2
    hidden_start = current_actor * 5
    right_deck[hidden_start], right_deck[hidden_start + 3] = (
        right_deck[hidden_start + 3],
        right_deck[hidden_start],
    )
    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )

    def classify(deck: list[tuple[int, int]]) -> tuple[bool, bool]:
        """Classify the same post-compaction action for one hidden Deck Order."""

        history = adapter.initialize_history(
            generation_id=196,
            deck_order=deck,
            num_players=2,
            source_id="boundary-plan-chronology-privacy",
            first_player=first_player,
        )
        legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)
        accepted = adapter.evaluate_selected_action(
            history,
            target_boundary=0,
            evidence_boundary=0,
            perspective_player=first_player,
            legal_action_mask=legal,
            semantic_profile=semantic_profile_from_config({}),
            selected_action_id=5,
        )
        assert bool(accepted.success_valid)
        assert not bool(accepted.success.final_follow)
        assert bool(accepted.success.final_violation)

        history = adapter.record_action(history, action_id=5)
        first_card = first_player * 5
        assert history.archive.hand_card_ids[1, first_player].tolist() == [
            first_card + offset for offset in (1, 2, 3, 4)
        ] + [10]
        outcome = adapter.evaluate_selected_action(
            history,
            target_boundary=1,
            evidence_boundary=1,
            perspective_player=current_actor,
            legal_action_mask=legal,
            semantic_profile=semantic_profile_from_config({}),
            selected_action_id=5,
        )
        assert bool(outcome.success_valid)
        return (
            bool(outcome.success.final_follow),
            bool(outcome.success.final_violation),
        )

    assert classify(left_deck) == (False, True)
    assert classify(right_deck) == (False, True)


@pytest.mark.jax
def test_post_opening_chop_discard_follows_in_selected_action_training() -> None:
    """Classify the compacted oldest untouched card after Early Game ends."""

    deck, first_player = _seed_zero_deck()
    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=202,
        deck_order=deck,
        num_players=2,
        source_id="current-discard-migration",
        first_player=first_player,
    )
    for action_id in (10, 1, 10):
        history = adapter.record_action(history, action_id=action_id)

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=3,
        evidence_boundary=3,
        perspective_player=1,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[1]
        .set(True),
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=1,
    )

    assert bool(outcome.success_valid)
    assert bool(outcome.success.final_follow)
    assert not bool(outcome.success.final_violation)
    assert bool(
        outcome.success.rule_follow_mask[int(Classifier.PROMPT_RESPONSE)]
    )


@pytest.mark.jax
def test_dead_suit_discard_follows_before_chop_in_selected_action_training() -> None:
    """Classify a known Red 4 as Trash after every Red 1 is discarded."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=202,
        deck_order=_deck_with_prefix(
            (0, 4, 10, 15, 20, 0, 3, 1, 2, 5, 0, 6, 7)
        ),
        num_players=2,
        source_id="current-dead-suit-migration",
    )
    for action_id in (10, 0, 18, 4, 17, 15, 0):
        history = adapter.record_action(history, action_id=action_id)

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=7,
        evidence_boundary=7,
        perspective_player=1,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[0]
        .set(True),
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=0,
    )

    assert bool(outcome.success_valid)
    assert bool(outcome.success.final_follow)
    assert not bool(outcome.success.final_violation)


@pytest.mark.jax
def test_duplicate_gotten_copy_is_trash_before_chop_in_selected_training() -> None:
    """Classify an exact duplicate only after two copies are literally gotten."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=202,
        deck_order=_deck_with_prefix((3, 5, 6, 7, 8, 3, 10, 11, 12, 13)),
        num_players=2,
        source_id="current-duplicate-trash-migration",
    )
    for action_id in (18, 18, 10, 10):
        history = adapter.record_action(history, action_id=action_id)

    def classify(action_id: int) -> tuple[bool, bool]:
        """Return selected-action classification for one legal discard."""

        outcome = adapter.evaluate_selected_action(
            history,
            target_boundary=4,
            evidence_boundary=4,
            perspective_player=0,
            legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[action_id]
            .set(True),
            semantic_profile=semantic_profile_from_config({}),
            selected_action_id=action_id,
        )
        assert bool(outcome.success_valid)
        return (
            bool(outcome.success.final_follow),
            bool(outcome.success.final_violation),
        )

    assert classify(0) == (True, False)
    assert classify(1) == (False, True)


@pytest.mark.jax
def test_ready_play_is_independent_of_hidden_focus_truth_in_selected_training() -> None:
    """Keep a ready Play response invariant across observer-equivalent decks."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )

    def classify(hidden_focus: int) -> tuple[bool, bool]:
        """Classify the same color-clued focus for one hidden identity."""

        history = adapter.initialize_history(
            generation_id=202,
            deck_order=_deck_with_prefix(
                (10, 11, 12, 13, 14, hidden_focus, 5, 6, 7, 8)
            ),
            num_players=2,
            source_id="current-ready-play-migration",
        )
        history = adapter.record_action(history, action_id=10)
        outcome = adapter.evaluate_selected_action(
            history,
            target_boundary=1,
            evidence_boundary=1,
            perspective_player=1,
            legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[5]
            .set(True),
            semantic_profile=semantic_profile_from_config({}),
            selected_action_id=5,
        )
        assert bool(outcome.success_valid)
        return (
            bool(outcome.success.final_follow),
            bool(outcome.success.final_violation),
        )

    assert classify(0) == (True, False)
    assert classify(2) == (True, False)


@pytest.mark.jax
def test_early_game_clue_vetoes_chop_discard_in_selected_training() -> None:
    """Resolve an opening chop discard as Violation-only while a clue remains."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=202,
        deck_order=_deck_with_prefix((5, 6, 7, 8, 9, 0, 11, 12, 13, 14)),
        num_players=2,
        source_id="current-early-game-migration",
    )
    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[0]
        .set(True)
        .at[10]
        .set(True),
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=0,
    )

    assert bool(outcome.success_valid)
    assert not bool(outcome.success.final_follow)
    assert bool(outcome.success.final_violation)


@pytest.mark.jax
def test_direct_clue_rules_share_selected_action_projection() -> None:
    """Classify direct Play, side Bad Touch, and focused Save through training."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )

    def classify(
        dealt_identities: tuple[int, ...],
        action_id: int,
    ) -> tuple[bool, bool]:
        """Classify one worked authority-legal direct clue."""

        history = adapter.initialize_history(
            generation_id=203,
            deck_order=_deck_with_prefix(dealt_identities),
            num_players=2,
            source_id="direct-clue-migration",
        )
        archive_before = history.archive
        outcome = adapter.evaluate_selected_action(
            history,
            target_boundary=0,
            evidence_boundary=0,
            perspective_player=0,
            legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[action_id]
            .set(True),
            semantic_profile=semantic_profile_from_config({}),
            selected_action_id=action_id,
        )

        assert bool(outcome.success_valid)
        assert history.archive is archive_before
        return (
            bool(outcome.success.final_follow),
            bool(outcome.success.final_violation),
        )

    # The giver's hidden hand differs while the recipient-visible clue facts do
    # not; observer-equivalent hidden truth cannot change the direct Play clue.
    assert classify((5, 6, 7, 8, 9, 1, 2, 5, 3, 4), 15) == (True, False)
    assert classify((10, 11, 12, 13, 14, 1, 2, 5, 3, 4), 15) == (True, False)
    # Two newly touched copies make Good Touch independently violating even
    # though the focus retains a direct Play meaning.
    assert classify((10, 11, 12, 13, 14, 5, 5, 6, 7, 8), 15) == (False, True)
    # An unplayable chop 5 is protected by its exact focused rank clue.
    assert classify((5, 6, 7, 8, 9, 4, 5, 6, 7, 8), 19) == (True, False)


@pytest.mark.jax
def test_prompt_requires_one_owner_in_selected_action_training() -> None:
    """Accept one Prompt owner and reject the same candidates when split."""

    deck, first_player = _seed_deck(7, 3)
    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=3)
    )

    def classify(prefix: tuple[int, int]) -> tuple[bool, bool]:
        """Classify the same rank-2 clue after one worked clue prefix."""

        history = adapter.initialize_history(
            generation_id=204,
            deck_order=deck,
            num_players=3,
            source_id="prompt-owner-migration",
            first_player=first_player,
        )
        for action_id in prefix:
            history = adapter.record_action(history, action_id=action_id)
        outcome = adapter.evaluate_selected_action(
            history,
            target_boundary=2,
            evidence_boundary=2,
            perspective_player=2,
            legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[26]
            .set(True),
            semantic_profile=semantic_profile_from_config({}),
            selected_action_id=26,
        )
        assert bool(outcome.success_valid)
        return (
            bool(outcome.success.final_follow),
            bool(outcome.success.final_violation),
        )

    # Rank 1 to player 1 establishes two left-to-right candidates owned by
    # that player. A harmless color clue to player 2 preserves unique ownership.
    assert classify((20, 13)) == (True, False)
    # Giving player 0 rank 1 instead makes both players possible owners; the
    # current rank-2 clue cannot choose one with a hidden-truth tie-breaker.
    assert classify((20, 25)) == (False, True)


@pytest.mark.jax
def test_prompt_obligation_licenses_first_ordered_owner_response() -> None:
    """License only the unique owner's leftmost Prompt candidate."""

    deck, first_player = _seed_deck(7, 3)
    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=3)
    )
    history = adapter.initialize_history(
        generation_id=204,
        deck_order=deck,
        num_players=3,
        source_id="prompt-response-migration",
        first_player=first_player,
    )
    for action_id in (20, 13, 26, 18):
        history = adapter.record_action(history, action_id=action_id)

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=4,
        evidence_boundary=4,
        perspective_player=1,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[7]
        .set(True),
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=7,
    )

    assert bool(outcome.success_valid)
    assert bool(outcome.success.final_follow)
    assert not bool(outcome.success.final_violation)


@pytest.mark.jax
def test_prompt_ownership_ignores_clue_giver_hidden_truth() -> None:
    """Keep Prompt classification equal across observer-equivalent histories."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )

    def classify(hidden_rank_one: int) -> tuple[bool, bool]:
        """Classify a waiting rank-2 clue for one giver-hidden color."""

        history = adapter.initialize_history(
            generation_id=204,
            deck_order=_deck_with_prefix(
                (hidden_rank_one, 1, 2, 3, 4, 6, 9, 10, 11, 12)
            ),
            num_players=2,
            source_id="prompt-hidden-truth-migration",
        )
        for action_id in (19, 15):
            history = adapter.record_action(history, action_id=action_id)
        outcome = adapter.evaluate_selected_action(
            history,
            target_boundary=2,
            evidence_boundary=2,
            perspective_player=0,
            legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[16]
            .set(True),
            semantic_profile=semantic_profile_from_config({}),
            selected_action_id=16,
        )
        assert bool(outcome.success_valid)
        return (
            bool(outcome.success.final_follow),
            bool(outcome.success.final_violation),
        )

    assert classify(5) == classify(0)


@pytest.mark.jax
def test_effectively_gotten_card_does_not_establish_prompt_owner() -> None:
    """Keep deferred effective-gotten evidence out of Prompt ownership."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=3)
    )
    history = adapter.initialize_history(
        generation_id=204,
        deck_order=_deck_with_prefix(
            (10, 11, 12, 13, 14, 15, 16, 17, 18, 0, 5, 1, 6, 7, 8)
        ),
        num_players=3,
        source_id="prompt-effective-gotten-boundary",
    )
    # The first clue creates an unresolved Finesse on Stable Card 9. That
    # obligation-derived invisible clue affects focus/chop geometry but cannot
    # establish literal Prompt ownership for the final red clue.
    for action_id in (15, 11, 12):
        history = adapter.record_action(history, action_id=action_id)

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=3,
        evidence_boundary=3,
        perspective_player=0,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[15]
        .set(True),
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=15,
    )

    assert bool(outcome.success_valid)
    assert not bool(outcome.success.final_follow)
    assert bool(outcome.success.final_violation)


@pytest.mark.jax
def test_surviving_finesse_is_not_discardable_chop_in_selected_training() -> None:
    """Exclude an observer-legal Finesse candidate from ordinary chop."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=3)
    )
    history = adapter.initialize_history(
        generation_id=205,
        deck_order=_deck_with_prefix(
            (10, 11, 12, 13, 14, 0, 20, 21, 22, 23, 1, 5, 6, 7, 8)
        ),
        num_players=3,
        source_id="response-effective-gotten-migration",
    )
    # Blue to Bob gets slots 1-4. After two harmless Alice clues, Red to Cathy
    # establishes a Finesse on Bob's only still-unclued card in slot 0. That
    # invisible clue removes the card from ordinary chop geometry.
    for action_id in (14, 17, 20, 15):
        history = adapter.record_action(history, action_id=action_id)

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=4,
        evidence_boundary=4,
        perspective_player=1,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[0]
        .set(True),
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=0,
    )

    assert bool(outcome.success_valid)
    assert not bool(outcome.success.final_follow)
    assert bool(outcome.success.final_violation)


@pytest.mark.jax
def test_successful_nonmatching_prompt_play_advances_selected_response() -> None:
    """Advance to the next ordered Prompt candidate after an off-color play."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=3)
    )
    history = adapter.initialize_history(
        generation_id=205,
        deck_order=_deck_with_prefix(
            (10, 11, 12, 13, 14, 5, 0, 6, 2, 3, 20, 21, 22, 23, 24)
        ),
        num_players=3,
        source_id="response-candidate-advancement-migration",
    )
    for action_id in (20, 24, 26, 29, 6, 24, 29):
        history = adapter.record_action(history, action_id=action_id)

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=7,
        evidence_boundary=7,
        perspective_player=1,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[5]
        .set(True),
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=5,
    )

    assert bool(outcome.success_valid)
    assert bool(outcome.success.final_follow)
    assert not bool(outcome.success.final_violation)


@pytest.mark.jax
def test_removed_finesse_candidate_retracts_selected_response() -> None:
    """Do not transfer a discarded Finesse to the replacement draw."""

    deck, first_player = _seed_deck(10, 3)
    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=3)
    )
    history = adapter.initialize_history(
        generation_id=205,
        deck_order=deck,
        num_players=3,
        source_id="response-candidate-retraction-migration",
        first_player=first_player,
    )
    for action_id in (18, 4, 10, 10):
        history = adapter.record_action(history, action_id=action_id)

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=4,
        evidence_boundary=4,
        perspective_player=1,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[9]
        .set(True),
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=9,
    )

    assert bool(outcome.success_valid)
    assert not bool(outcome.success.final_follow)
    assert bool(outcome.success.final_violation)


@pytest.mark.jax
def test_finesse_response_ignores_unrelated_owner_hidden_truth() -> None:
    """Keep a Finesse response stable across observer-equivalent owner hands."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=3)
    )

    def classify(unrelated_hidden_identity: int) -> tuple[bool, bool]:
        """Classify the same Finesse while varying an unrelated owner card."""

        history = adapter.initialize_history(
            generation_id=205,
            deck_order=_deck_with_prefix(
                (
                    3,
                    15,
                    0,
                    10,
                    1,
                    unrelated_hidden_identity,
                    0,
                    1,
                    7,
                    15,
                    7,
                    23,
                    13,
                    16,
                    23,
                )
            ),
            num_players=3,
            source_id="finesse-hidden-truth-stability",
        )
        history = adapter.record_action(history, action_id=18)
        outcome = adapter.evaluate_selected_action(
            history,
            target_boundary=1,
            evidence_boundary=1,
            perspective_player=1,
            legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[9]
            .set(True),
            semantic_profile=semantic_profile_from_config({}),
            selected_action_id=9,
        )
        assert bool(outcome.success_valid)
        return (
            bool(outcome.success.final_follow),
            bool(outcome.success.final_violation),
        )

    assert classify(10) == classify(11) == (True, False)


@pytest.mark.jax
def test_failed_prompt_prerequisite_violates_in_selected_action_training() -> None:
    """Do not create a waiting Play when one ordered prerequisite is absent."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=204,
        deck_order=_deck_with_prefix((5, 4, 0, 2, 3, 6, 7, 10, 11, 12)),
        num_players=2,
        source_id="prompt-prerequisite-migration",
    )
    for action_id in (16, 19, 5, 19):
        history = adapter.record_action(history, action_id=action_id)

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=4,
        evidence_boundary=4,
        perspective_player=0,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[17]
        .set(True),
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=17,
    )

    assert bool(outcome.success_valid)
    assert not bool(outcome.success.final_follow)
    assert bool(outcome.success.final_violation)


@pytest.mark.jax
def test_tempo_mcvp_uses_static_selected_action_profile() -> None:
    """Keep Tempo legal by default and let only static MCVP reject it."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=203,
        deck_order=_deck_with_prefix((10, 11, 12, 13, 14, 0, 1, 2, 3, 4)),
        num_players=2,
        source_id="direct-clue-static-mcvp",
    )
    history = adapter.record_action(history, action_id=15)
    history = adapter.record_action(history, action_id=15)
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[15].set(True)

    def classify(mcvp_enabled: bool) -> tuple[bool, bool]:
        """Classify the same Tempo clue under one static semantic profile."""

        outcome = adapter.evaluate_selected_action(
            history,
            target_boundary=2,
            evidence_boundary=2,
            perspective_player=0,
            legal_action_mask=legal,
            semantic_profile=semantic_profile_from_config(
                {"HSM_ENABLE_MCVP": mcvp_enabled}
            ),
            selected_action_id=15,
        )
        assert bool(outcome.success_valid)
        return (
            bool(outcome.success.final_follow),
            bool(outcome.success.final_violation),
        )

    assert classify(False) == (True, False)
    assert classify(True) == (False, True)


@pytest.mark.jax
def test_correlated_known_trash_discard_keeps_early_game_veto() -> None:
    """Keep Early Game after exact support identifies an untouched Trash card."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=202,
        deck_order=_deck_with_prefix(
            (
                0,
                0,
                10,
                20,
                1,
                5,
                15,
                2,
                7,
                12,
                6,
                17,
                2,
                22,
                3,
                8,
                4,
                13,
                5,
                18,
                11,
            )
        ),
        num_players=2,
        source_id="current-correlated-early-game-migration",
    )
    # Negative rank evidence and exact copy support identify player 0's
    # untouched slot 0 as Trash. Discarding it must not end Early Game.
    for action_id in (6, 5, 6, 5, 6, 16, 6, 17, 6, 18, 6, 19, 0):
        history = adapter.record_action(history, action_id=action_id)

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=13,
        evidence_boundary=13,
        perspective_player=1,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[0]
        .set(True)
        .at[19]
        .set(True),
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=0,
    )

    assert bool(outcome.success_valid)
    assert not bool(outcome.success.final_follow)
    assert bool(outcome.success.final_violation)


@pytest.mark.jax
def test_post_opening_chop_discard_matches_installed_profiler(
    tmp_path: Path,
) -> None:
    """Publish the same compacted chop classification from the command seam."""

    json_output = tmp_path / "current-discard-migration.json"
    completed, structured = _run_installed_profiler(
        json_output,
        "--seed",
        "0",
        "--turn",
        "3",
        "--preset-actions",
        "10,1,10",
        "--num-players",
        "2",
    )

    assert re.search(
        r"^Discard card 1 \(1\).*FOLLOWS$",
        completed.stdout,
        re.MULTILINE,
    )
    profiled_actions = structured["hsm"]["actions"]
    selected = next(
        action for action in profiled_actions if action["action_id"] == 1
    )
    assert selected == {"action_id": 1, "follows": True, "violates": False}

    deck, first_player = _seed_zero_deck()
    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=202,
        deck_order=deck,
        num_players=2,
        source_id="current-profiler-parity-migration",
        first_player=first_player,
    )
    for action_id in (10, 1, 10):
        history = adapter.record_action(history, action_id=action_id)
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[
        jnp.asarray(
            [action["action_id"] for action in profiled_actions],
            dtype=jnp.int32,
        )
    ].set(True)
    for profiled in profiled_actions:
        action_id = profiled["action_id"]
        training = adapter.evaluate_selected_action(
            history,
            target_boundary=3,
            evidence_boundary=3,
            perspective_player=1,
            legal_action_mask=legal,
            semantic_profile=semantic_profile_from_config({}),
            selected_action_id=action_id,
        )
        assert bool(training.success_valid)
        assert {
            "action_id": action_id,
            "follows": bool(training.success.final_follow),
            "violates": bool(training.success.final_violation),
        } == profiled


@pytest.mark.jax
def test_direct_play_clue_matches_installed_profiler(tmp_path: Path) -> None:
    """Publish the same direct Play clue from both durable workflow seams."""

    json_output = tmp_path / "direct-clue-migration.json"
    _, structured = _run_installed_profiler(
        json_output,
        "--seed",
        "0",
        "--turn",
        "1",
        "--preset-actions",
        "10",
        "--num-players",
        "2",
    )

    profiled = next(
        action for action in structured["hsm"]["actions"] if action["action_id"] == 15
    )
    assert profiled == {"action_id": 15, "follows": True, "violates": False}

    deck, first_player = _seed_zero_deck()
    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=203,
        deck_order=deck,
        num_players=2,
        source_id="direct-clue-profiler-parity",
        first_player=first_player,
    )
    history = adapter.record_action(history, action_id=10)
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[
        jnp.asarray(
            [action["action_id"] for action in structured["hsm"]["actions"]],
            dtype=jnp.int32,
        )
    ].set(True)
    training = adapter.evaluate_selected_action(
        history,
        target_boundary=1,
        evidence_boundary=1,
        perspective_player=1,
        legal_action_mask=legal,
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=15,
    )

    assert bool(training.success_valid)
    assert {
        "action_id": 15,
        "follows": bool(training.success.final_follow),
        "violates": bool(training.success.final_violation),
    } == profiled


@pytest.mark.jax
def test_prompt_owner_uniqueness_matches_installed_profiler(tmp_path: Path) -> None:
    """Publish unique and ambiguous Prompt outcomes from the command seam."""

    deck, first_player = _seed_deck(7, 3)
    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=3)
    )
    for name, turn, prefix, action_id, expected in (
        ("unique", "2", "20,13", 26, (True, False)),
        ("ambiguous", "2", "20,25", 26, (False, True)),
        ("response", "4", "20,13,26,18", 7, (True, False)),
        (
            "advanced-response",
            "7",
            "20,13,26,18,7,10,10",
            5,
            (True, False),
        ),
    ):
        json_output = tmp_path / f"prompt-owner-{name}.json"
        completed, structured = _run_installed_profiler(
            json_output,
            "--seed",
            "7",
            "--turn",
            turn,
            "--preset-actions",
            prefix,
            "--num-players",
            "3",
        )
        if name == "response":
            # The worked owner sequence is Stable Card IDs [7, 5]. Only card
            # 7 is the current Prompt response; card 5 remains later in order.
            assert re.search(
                r"^Play card 2 \(7\).*FOLLOWS\n"
                r"  Responses: Play [✓✗], Prompt ✓, Finesse ✗$",
                completed.stdout,
                re.MULTILINE,
            )
            assert re.search(
                r"^Play card 0 \(5\).*\n"
                r"  Responses: Play [✓✗], Prompt ✗, Finesse ✗$",
                completed.stdout,
                re.MULTILINE,
            )
        profiled = next(
            action
            for action in structured["hsm"]["actions"]
            if action["action_id"] == action_id
        )
        assert (profiled["follows"], profiled["violates"]) == expected

        history = adapter.initialize_history(
            generation_id=204,
            deck_order=deck,
            num_players=3,
            source_id=f"prompt-profiler-parity-{name}",
            first_player=first_player,
        )
        for prefix_action_id in (int(value) for value in prefix.split(",")):
            history = adapter.record_action(
                history,
                action_id=prefix_action_id,
            )
        _assert_selected_profiler_parity(
            adapter,
            history,
            boundary=int(turn),
            structured=structured,
        )


@pytest.mark.jax
def test_finesse_response_matches_installed_profiler(tmp_path: Path) -> None:
    """Publish one exact next-player Finesse response through both seams."""

    json_output = tmp_path / "finesse-response-migration.json"
    completed, structured = _run_installed_profiler(
        json_output,
        "--seed",
        "10",
        "--turn",
        "1",
        "--preset-actions",
        "18",
        "--num-players",
        "3",
    )
    assert re.search(
        r"^Play card 4 \(9\).*FOLLOWS\n"
        r"  Responses: Play [✓✗], Prompt ✗, Finesse ✓$",
        completed.stdout,
        re.MULTILINE,
    )
    profiled = next(
        action for action in structured["hsm"]["actions"] if action["action_id"] == 9
    )
    assert profiled == {"action_id": 9, "follows": True, "violates": False}

    deck, first_player = _seed_deck(10, 3)
    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=3)
    )
    history = adapter.initialize_history(
        generation_id=205,
        deck_order=deck,
        num_players=3,
        source_id="finesse-profiler-parity-migration",
        first_player=first_player,
    )
    history = adapter.record_action(history, action_id=18)
    legal = _assert_selected_profiler_parity(
        adapter,
        history,
        boundary=1,
        structured=structured,
    )

    history = adapter.record_action(history, action_id=9)
    hindsight = adapter.evaluate_selected_action(
        history,
        target_boundary=1,
        evidence_boundary=2,
        perspective_player=1,
        legal_action_mask=legal,
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=9,
    )
    assert bool(hindsight.success_valid)
    assert (
        bool(hindsight.success.final_follow),
        bool(hindsight.success.final_violation),
    ) == (True, False)

    retracted_output = tmp_path / "finesse-response-retracted.json"
    _, retracted_report = _run_installed_profiler(
        retracted_output,
        "--seed",
        "10",
        "--turn",
        "4",
        "--preset-actions",
        "18,4,10,10",
        "--num-players",
        "3",
    )
    retracted = next(
        action
        for action in retracted_report["hsm"]["actions"]
        if action["action_id"] == 9
    )
    assert retracted == {"action_id": 9, "follows": False, "violates": True}
    assert retracted_report["hsm"]["program"]["historical_roots"] == 4
    assert (
        retracted_report["hsm"]["search"][
            "mistaken_action_fixed_point_passes"
        ]
        >= 1
    )
    assert retracted_report["replay"] == {
        "device_dispatches": 1,
        "canonical_transitions": 4,
        "convention_evaluations": 0,
        "policy_evaluations": 0,
    }

    # Reconstruct the exact accepted history through the training adapter. The
    # removed candidate and every dependent application must reach the same
    # fixed point before either workflow classifies the current catalogue.
    retracted_history = adapter.initialize_history(
        generation_id=206,
        deck_order=deck,
        num_players=3,
        source_id="historical-fixed-point-profiler-parity",
        first_player=first_player,
    )
    for action_id in (18, 4, 10, 10):
        retracted_history = adapter.record_action(
            retracted_history,
            action_id=action_id,
        )
    _assert_selected_profiler_parity(
        adapter,
        retracted_history,
        boundary=4,
        structured=retracted_report,
    )


@pytest.mark.jax
def test_two_player_clue_has_no_finesse_response_in_both_seams(
    tmp_path: Path,
) -> None:
    """Do not invent an intervening Finesse owner in a two-player game."""

    json_output = tmp_path / "two-player-finesse-absence.json"
    completed, structured = _run_installed_profiler(
        json_output,
        "--seed",
        "10",
        "--turn",
        "1",
        "--preset-actions",
        "11",
        "--num-players",
        "2",
    )
    assert "Finesse ✓" not in completed.stdout

    deck, first_player = _seed_deck(10, 2)
    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=205,
        deck_order=deck,
        num_players=2,
        source_id="two-player-finesse-absence",
        first_player=first_player,
    )
    history = adapter.record_action(history, action_id=11)
    _assert_selected_profiler_parity(
        adapter,
        history,
        boundary=1,
        structured=structured,
    )


@pytest.mark.jax
def test_compaction_chronology_blind_play_violates_in_installed_profiler(
    tmp_path: Path,
) -> None:
    """Report the same post-compaction classification from the profiler."""

    json_output = tmp_path / "shared-core-tracer.json"
    completed, structured = _run_installed_profiler(
        json_output,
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
        action for action in structured["hsm"]["actions"] if action["action_id"] == 5
    )
    assert selected == {"action_id": 5, "follows": False, "violates": True}
    assert all(
        not (action["follows"] and action["violates"])
        for action in structured["hsm"]["actions"]
    )
