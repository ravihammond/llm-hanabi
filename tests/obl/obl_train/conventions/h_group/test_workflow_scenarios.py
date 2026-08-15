"""Reusable H-Group scenarios through the two retained workflows."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from llm_hanabi.game_seed import keys_from_game_seed_range
from obl.obl_train.conventions.h_group import FollowViolation, HGroupRuntime
from obl.obl_train.conventions.h_group import runtime as h_group_runtime
from obl.obl_train.conventions.h_group.history.chronology import (
    HistoricalSourceDependencies,
    resolve_mistaken_actions,
)
from obl.obl_train.conventions.h_group.projections.chronological_knowledge import (
    CompiledMultiRootSemantics,
    finalize_current_semantics,
)
from obl.obl_train.conventions.h_group.projections.evaluation import (
    _profile_telemetry_from_result,
)
from obl.obl_train.conventions.h_group.projections.profile_status import (
    profiled_catalogue_status,
)
from obl.obl_train.conventions.h_group.projections.semantic import empty_hsm_result
from obl.obl_train.conventions.h_group.replay import (
    BoundaryZeroGame,
    CanonicalReplay,
    GroundedRepair,
    HGroupLaneState,
)
from obl.obl_train.conventions.h_group.replay.limits import MAX_ACTIONS, MAX_TRANSITIONS
from obl.obl_train.conventions.h_group.rules.clues.history import (
    compile_historical_semantic_tape,
)
from obl.obl_train.conventions.h_group.rules.meaning import Classifier, EvidenceFlag
from obl.obl_train.conventions.h_group.rules.relationships.replay import (
    replay_relationships_at_boundary,
)
from obl.obl_train.conventions.h_group.rules.relationships.responses import (
    compile_current_relationship_catalogue,
)
from obl.obl_train.conventions.h_group.rules.relationships.schema import ObligationKind
from obl.obl_train.conventions.h_group.solver.capacities import ProgramTable
from obl.obl_train.conventions.h_group.solver.program_initialization import (
    empty_constraint_program,
)
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    KnowledgeFrameKind,
    LicenseKind,
)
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
        identity for identity in range(25) for _ in range((3, 2, 2, 2, 1)[identity % 5])
    ]
    for destination, identity in enumerate(identities):
        source = deck.index(identity, destination)
        deck[destination], deck[source] = deck[source], deck[destination]
    return [(identity // 5, identity % 5) for identity in deck]


def _initialize_lane(
    *,
    generation_id: int,
    deck_order: list[tuple[int, int]],
    num_players: int,
    source_id: str,
    first_player: int = 0,
) -> HGroupLaneState:
    """Initialize the durable replay seam from an explicit standard deck."""

    del source_id
    hand_size = 5 if num_players <= 3 else 4
    identities = jnp.asarray(
        [color * 5 + rank for color, rank in deck_order],
        dtype=jnp.uint8,
    )
    dealt = num_players * hand_size
    hand_valid = (jnp.arange(5, dtype=jnp.int8)[:, None] < num_players) & (
        jnp.arange(5, dtype=jnp.int8)[None, :] < hand_size
    )
    hand_identity = jnp.zeros((5, 5), dtype=jnp.uint8)
    hand_identity = hand_identity.at[:num_players, :hand_size].set(
        identities[:dealt].reshape(num_players, hand_size)
    )
    draw_count = 50 - dealt
    draw_valid = jnp.arange(50, dtype=jnp.int16) < draw_count
    draw_identity = jnp.zeros((50,), dtype=jnp.uint8)
    draw_identity = draw_identity.at[:draw_count].set(identities[dealt:])
    return h_group_runtime.initialize_h_group_lane(
        generation_id=jnp.asarray(generation_id, dtype=jnp.uint32),
        boundary_zero_game=BoundaryZeroGame(
            num_players=jnp.asarray(num_players, dtype=jnp.int8),
            hand_size=jnp.asarray(hand_size, dtype=jnp.int8),
            first_player=jnp.asarray(first_player, dtype=jnp.int8),
            initial_hand_valid=hand_valid,
            initial_hand_identity=hand_identity,
            draw_pile_valid=draw_valid,
            draw_pile_identity=draw_identity,
        ),
    )


def _record_action(
    lane: HGroupLaneState,
    *,
    action_id: int,
) -> HGroupLaneState:
    """Append one accepted action through the durable runtime seam."""

    return h_group_runtime.advance_h_group_lane(
        lane,
        selected_action_id=jnp.asarray(action_id, dtype=jnp.int8),
    )


def _resolved_mistaken_prompt_mask(
    history: HGroupLaneState,
    request: Any,
) -> jnp.ndarray:
    """Prove the fixture's two accepted clue Sources Mistaken exactly.

    Args:
        history: Canonical two-clue archive whose actions are 15 and 26.
        request: Boundary-two profiler coordinate for outer observer Cathy.

    Returns:
        The exact fixed point's ``[MAX_TRANSITIONS]`` disabled-Source mask.
    """

    program = empty_constraint_program(
        SimpleNamespace(
            compiler=SimpleNamespace(table_rows=(8,) * len(ProgramTable))
        )
    )
    frames = program.knowledge_frames
    licenses = program.action_licenses
    program = program.replace(
        knowledge_frames=frames.replace(
            count=jnp.asarray(2, dtype=jnp.int32),
            valid=frames.valid.at[:2].set(True),
            kind=frames.kind.at[:2].set(int(KnowledgeFrameKind.ONTIC)),
            boundary=frames.boundary.at[:2].set(
                jnp.asarray((0, 1), dtype=frames.boundary.dtype)
            ),
            observer_player=frames.observer_player.at[:2].set(
                request.perspective_player
            ),
        ),
        action_licenses=licenses.replace(
            count=jnp.asarray(2, dtype=jnp.int32),
            valid=licenses.valid.at[:2].set(True),
            positive=licenses.positive.at[:2].set(True),
            root_boundary=licenses.root_boundary.at[:2].set(
                jnp.asarray((0, 1), dtype=licenses.root_boundary.dtype)
            ),
            action_id=licenses.action_id.at[:2].set(
                jnp.asarray((15, 26), dtype=licenses.action_id.dtype)
            ),
            classifier_id=licenses.classifier_id.at[:2].set(
                jnp.asarray(
                    (int(Classifier.GOOD_TOUCH), int(Classifier.FOCUSED_CLUE)),
                    dtype=licenses.classifier_id.dtype,
                )
            ),
            kind=licenses.kind.at[:2].set(int(LicenseKind.VIOLATION)),
        ),
    )
    root_legal = (
        jnp.zeros((3, MAX_ACTIONS), dtype=jnp.bool_)
        .at[0, 15]
        .set(True)
        .at[1, 26]
        .set(True)
    )
    dependencies = HistoricalSourceDependencies(
        outer_observer=request.perspective_player,
        root_valid=jnp.asarray((True, True, False)),
        root_boundary=jnp.asarray((0, 1, 2), dtype=jnp.int16),
        root_actor=jnp.asarray((0, 1, 2), dtype=jnp.int8),
        accepted_action_id=jnp.asarray((15, 26, -1), dtype=jnp.int8),
        root_legal_action_mask=root_legal,
        root_source_transition_mask=jnp.asarray(
            ((False, False), (True, False), (True, True))
        ),
    )
    seed = empty_hsm_result(
        generation_id=history.archive.generation_id,
        request=request,
    )
    mistaken, _work, within_capacity = resolve_mistaken_actions(
        request,
        program,
        dependencies,
        seed.mistaken_actions,
        iteration_bound=2,
        knowledge_queries_enabled=False,
        license_row_capacity=4,
        physical_predicate_width=5,
    )
    assert bool(within_capacity)
    assert mistaken.valid[:2].tolist() == [True, True]
    assert bool(
        mistaken.rule_violation_mask[0, int(Classifier.GOOD_TOUCH)]
    )
    assert bool(
        mistaken.rule_violation_mask[1, int(Classifier.FOCUSED_CLUE)]
    )
    return mistaken.valid


def _admit_grounded_repair(
    lane: HGroupLaneState,
    repair: GroundedRepair,
) -> HGroupLaneState:
    """Admit one Grounded Repair through the durable runtime seam."""

    return h_group_runtime.admit_h_group_repair(lane, repair)


def _seed_deck(
    game_seed: int,
    num_players: int,
) -> tuple[list[tuple[int, int]], int]:
    """Return one profiler Game Seed's Deck Order and first seat."""

    authority = jaxmarl.make("hanabi", num_agents=num_players)
    reset_key = keys_from_game_seed_range(game_seed, 1)[0]
    _, state = authority.reset(reset_key)
    lane = h_group_runtime.initialize_h_group_lane_from_authority(
        generation_id=h_group_runtime.h_group_generation_id(reset_key),
        authority_state=state,
    )
    archive = lane.archive
    dealt = int(archive.num_players) * int(archive.hand_size)
    identities = [int(identity) for identity in archive.card_identity[:dealt]]
    identities.extend(
        int(identity)
        for identity in archive.draw_pile_identity[: int(archive.draw_count)]
    )
    return (
        [(identity // 5, identity % 5) for identity in identities],
        int(archive.current_player[0]),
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


def _profile_actions(structured: dict[str, Any]) -> list[dict[str, Any]]:
    """Project the command report to its durable behavioral action rows."""

    return [
        {
            "action_id": int(action["action_id"]),
            "follows": bool(action["follows"]),
            "violates": bool(action["violates"]),
        }
        for action in structured["outcome"]["classifications"]
    ]


def _evaluate_selected_action(
    history: HGroupLaneState,
    *,
    target_boundary: int,
    evidence_boundary: int,
    perspective_player: int,
    legal_action_mask: jnp.ndarray,
    selected_action_id: int,
    mcvp_enabled: bool = False,
) -> FollowViolation:
    """Classify one explicitly coordinated scenario through training.

    The retained training seam trusts its authority-owned inputs, so this
    test helper asserts that the scenario names the archive's current Replay
    Boundary, acting player, and an authority-legal selected action before it
    invokes that seam.

    Args:
        history: Authority-normalized history at the classification boundary.
        target_boundary: Replay Boundary the scenario asks to classify.
        evidence_boundary: Latest boundary whose evidence the scenario permits.
        perspective_player: Acting player whose selected action is classified.
        legal_action_mask: Authority-legal actions at the Replay Boundary.
        selected_action_id: Authority-selected Canonical Action ID.
        mcvp_enabled: Whether the static, default-off MCVP rule is enabled.

    Returns:
        The selected action's Follow and Violation classification.

    Raises:
        AssertionError: If the scenario coordinates do not describe the current
            trusted selected-action training input.
    """

    boundary = int(history.archive.transition_count)
    assert target_boundary == evidence_boundary == boundary
    assert perspective_player == int(history.archive.current_player[boundary])
    assert bool(legal_action_mask[selected_action_id])
    return h_group_runtime.evaluate_h_group_selected_action(
        h_group_runtime.HGroupLaneState(archive=history.archive),
        selected_action_id=jnp.asarray(selected_action_id, dtype=jnp.int8),
        num_players=int(history.archive.num_players),
        mcvp_enabled=mcvp_enabled,
        authority_legal_action_mask=legal_action_mask[:49],
    )


def _assert_selected_profiler_parity(
    history: HGroupLaneState,
    *,
    boundary: int,
    structured: dict[str, Any],
) -> None:
    """Require selected-action parity for every profiler-legal action.

    Args:
        history: Training history reconstructed from the profiler preset.
        boundary: Replay Boundary inspected by both workflows.
        structured: Installed-profiler structured report for that boundary.

    """

    profiled_actions = _profile_actions(structured)
    legal = (
        jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[
            jnp.asarray(
                [action["action_id"] for action in profiled_actions],
                dtype=jnp.int32,
            )
        ]
        .set(True)
    )
    perspective_player = int(history.archive.current_player[boundary])
    for profiled in profiled_actions:
        action_id = int(profiled["action_id"])
        training = _evaluate_selected_action(
            history,
            target_boundary=boundary,
            evidence_boundary=boundary,
            perspective_player=perspective_player,
            legal_action_mask=legal,
            mcvp_enabled=False,
            selected_action_id=action_id,
        )
        assert {
            "action_id": action_id,
            "follows": bool(training.follows),
            "violates": bool(training.violates),
        } == profiled


@pytest.mark.jax
def test_boundary_zero_blind_play_violates_in_selected_action_training() -> None:
    """Keep an UNRESOLVED playable meaning symbolic until rule reduction."""

    history = _initialize_lane(
        generation_id=195,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="canonical-exact-solver",
    )
    outcome = h_group_runtime.evaluate_h_group_selected_action(
        h_group_runtime.HGroupLaneState(archive=history.archive),
        selected_action_id=jnp.asarray(5, dtype=jnp.int8),
        num_players=2,
    )

    assert len(jax.tree.leaves(outcome)) == 2
    assert not bool(outcome.follows)
    assert bool(outcome.violates)


@pytest.mark.jax
def test_recorded_action_chronology_reaches_selected_action_training() -> None:
    """Preserve recorded Canonical Action chronology through selected training."""

    history = _initialize_lane(
        generation_id=229,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="canonical-action-chronology",
    )
    history = _record_action(history, action_id=5)
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)

    outcome = _evaluate_selected_action(
        history,
        target_boundary=1,
        evidence_boundary=1,
        perspective_player=1,
        legal_action_mask=legal,
        selected_action_id=5,
    )

    assert not bool(outcome.follows)
    assert bool(outcome.violates)


@pytest.mark.jax
def test_boundary_zero_grounded_selected_card_remains_physically_feasible() -> None:
    """Reduce a FALSE playable application without losing feasibility."""

    deck = _standard_deck()
    rank_five_index = deck.index((0, 4))
    deck[0], deck[rank_five_index] = deck[rank_five_index], deck[0]
    history = _initialize_lane(
        generation_id=195,
        deck_order=deck,
        num_players=2,
        source_id="canonical-grounded-exact-solver",
    )
    history = _admit_grounded_repair(
        history,
        GroundedRepair(
            generation_id=jnp.asarray(195, dtype=jnp.uint32),
            available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
            card_id=jnp.asarray(0, dtype=jnp.int8),
            allowed_identity_mask=jnp.asarray(1 << 4, dtype=jnp.uint32),
            excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
        ),
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)

    outcome = _evaluate_selected_action(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=legal,
        mcvp_enabled=False,
        selected_action_id=5,
    )

    assert not bool(outcome.follows)
    assert bool(outcome.violates)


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
    history = _initialize_lane(
        generation_id=198,
        deck_order=deck,
        num_players=2,
        source_id="canonical-matching-knowledge",
    )
    for card_id, allowed in ((0, (1 << 0) | (1 << 4)), (1, 1 << 4)):
        history = _admit_grounded_repair(
            history,
            GroundedRepair(
                generation_id=jnp.asarray(198, dtype=jnp.uint32),
                available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
                card_id=jnp.asarray(card_id, dtype=jnp.int8),
                allowed_identity_mask=jnp.asarray(allowed, dtype=jnp.uint32),
                excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
            ),
        )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)

    outcome = _evaluate_selected_action(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=legal,
        mcvp_enabled=False,
        selected_action_id=5,
    )

    assert bool(outcome.follows)
    assert not bool(outcome.violates)


@pytest.mark.jax
def test_selected_action_training_keeps_multiple_games_independent() -> None:
    """Verify that outer ``vmap`` preserves per-game training observations."""

    runtime = HGroupRuntime()
    environment = runtime.wrap_environment(jaxmarl.make("hanabi", num_agents=2))
    reset_keys = keys_from_game_seed_range(0, 2)
    _, states = jax.vmap(environment.reset)(reset_keys)
    actor_seats = jnp.argmax(states.env_state.cur_player_idx, axis=1)
    acting_agents = jnp.take_along_axis(
        states.env_state.seat_order,
        actor_seats[:, None],
        axis=1,
    ).squeeze(axis=1)
    actions = {
        agent: jnp.where(acting_agents == agent_index, 5, 20)
        for agent_index, agent in enumerate(environment.agents)
    }

    _, next_states, _, _, info = jax.vmap(environment.step)(
        jax.random.split(jax.random.PRNGKey(215), 2),
        states,
        actions,
    )

    expected_owners = jnp.arange(2)[None, :] == acting_agents[:, None]
    assert info["is_acting_player"].tolist() == expected_owners.tolist()
    assert info["hsm_follow"].tolist() == jnp.zeros((2, 2)).tolist()
    assert (
        info["hsm_violation"].tolist() == expected_owners.astype(jnp.float32).tolist()
    )
    assert next_states.hsm_lane.archive.transition_count.tolist() == [1, 1]


@pytest.mark.jax
def test_false_application_and_physical_witness_reach_training() -> None:
    """Keep the FALSE application physically feasible in training."""

    deck = _standard_deck()
    rank_five_index = deck.index((0, 4))
    deck[0], deck[rank_five_index] = deck[rank_five_index], deck[0]
    deck[3], deck[rank_five_index] = deck[rank_five_index], deck[3]
    history = _initialize_lane(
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
        history = _admit_grounded_repair(
            history,
            GroundedRepair(
                generation_id=jnp.asarray(199, dtype=jnp.uint32),
                available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
                card_id=jnp.asarray(card_id, dtype=jnp.int8),
                allowed_identity_mask=jnp.asarray(allowed, dtype=jnp.uint32),
                excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
            ),
        )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)

    selected = _evaluate_selected_action(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=legal,
        mcvp_enabled=False,
        selected_action_id=5,
    )
    assert not bool(selected.follows)
    assert bool(selected.violates)


@pytest.mark.jax
def test_boundary_zero_duplicate_copy_infeasibility_reaches_training() -> None:
    """Reject jointly impossible domains despite nonempty local masks."""

    deck = _standard_deck()
    rank_five_index = deck.index((0, 4))
    deck[0], deck[rank_five_index] = deck[rank_five_index], deck[0]
    history = _initialize_lane(
        generation_id=197,
        deck_order=deck,
        num_players=2,
        source_id="canonical-duplicate-copy",
    )
    restrictions = (
        (0, 1 << 4, 0),
        (1, (1 << 4) | (1 << 0), 1 << 0),
    )
    for card_id, allowed, excluded in restrictions:
        history = _admit_grounded_repair(
            history,
            GroundedRepair(
                generation_id=jnp.asarray(197, dtype=jnp.uint32),
                available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
                card_id=jnp.asarray(card_id, dtype=jnp.int8),
                allowed_identity_mask=jnp.asarray(allowed, dtype=jnp.uint32),
                excluded_identity_mask=jnp.asarray(excluded, dtype=jnp.uint32),
            ),
        )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)

    outcome = _evaluate_selected_action(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=legal,
        mcvp_enabled=False,
        selected_action_id=5,
    )

    assert not bool(outcome.follows)
    assert not bool(outcome.violates)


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

    def classify(deck: list[tuple[int, int]]) -> tuple[bool, bool]:
        """Classify the same post-compaction action for one hidden Deck Order."""

        history = _initialize_lane(
            generation_id=196,
            deck_order=deck,
            num_players=2,
            source_id="boundary-plan-chronology-privacy",
            first_player=first_player,
        )
        legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)
        accepted = _evaluate_selected_action(
            history,
            target_boundary=0,
            evidence_boundary=0,
            perspective_player=first_player,
            legal_action_mask=legal,
            mcvp_enabled=False,
            selected_action_id=5,
        )
        assert not bool(accepted.follows)
        assert bool(accepted.violates)

        history = _record_action(history, action_id=5)
        first_card = first_player * 5
        assert history.archive.hand_card_ids[1, first_player].tolist() == [
            first_card + offset for offset in (1, 2, 3, 4)
        ] + [10]
        outcome = _evaluate_selected_action(
            history,
            target_boundary=1,
            evidence_boundary=1,
            perspective_player=current_actor,
            legal_action_mask=legal,
            mcvp_enabled=False,
            selected_action_id=5,
        )
        return (
            bool(outcome.follows),
            bool(outcome.violates),
        )

    assert classify(left_deck) == (False, True)
    assert classify(right_deck) == (False, True)


@pytest.mark.jax
def test_post_opening_chop_discard_follows_in_selected_action_training() -> None:
    """Classify the compacted oldest untouched card after Early Game ends."""

    deck, first_player = _seed_zero_deck()
    history = _initialize_lane(
        generation_id=202,
        deck_order=deck,
        num_players=2,
        source_id="current-discard-migration",
        first_player=first_player,
    )
    for action_id in (10, 1, 10):
        history = _record_action(history, action_id=action_id)

    outcome = _evaluate_selected_action(
        history,
        target_boundary=3,
        evidence_boundary=3,
        perspective_player=1,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[1].set(True),
        mcvp_enabled=False,
        selected_action_id=1,
    )

    assert bool(outcome.follows)
    assert not bool(outcome.violates)


@pytest.mark.jax
def test_dead_suit_discard_follows_before_chop_in_selected_action_training() -> None:
    """Classify a known Red 4 as Trash after every Red 1 is discarded."""

    history = _initialize_lane(
        generation_id=202,
        deck_order=_deck_with_prefix((0, 4, 10, 15, 20, 0, 3, 1, 2, 5, 0, 6, 7)),
        num_players=2,
        source_id="current-dead-suit-migration",
    )
    for action_id in (10, 0, 18, 4, 17, 15, 0):
        history = _record_action(history, action_id=action_id)

    outcome = _evaluate_selected_action(
        history,
        target_boundary=7,
        evidence_boundary=7,
        perspective_player=1,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[0].set(True),
        mcvp_enabled=False,
        selected_action_id=0,
    )

    assert bool(outcome.follows)
    assert not bool(outcome.violates)


@pytest.mark.jax
def test_duplicate_gotten_copy_is_trash_before_chop_in_selected_training() -> None:
    """Classify an exact duplicate only after two copies are literally gotten."""

    history = _initialize_lane(
        generation_id=202,
        deck_order=_deck_with_prefix((3, 5, 6, 7, 8, 3, 10, 11, 12, 13)),
        num_players=2,
        source_id="current-duplicate-trash-migration",
    )
    for action_id in (18, 18, 10, 10):
        history = _record_action(history, action_id=action_id)

    def classify(action_id: int) -> tuple[bool, bool]:
        """Return selected-action classification for one legal discard."""

        outcome = _evaluate_selected_action(
            history,
            target_boundary=4,
            evidence_boundary=4,
            perspective_player=0,
            legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[action_id]
            .set(True),
            mcvp_enabled=False,
            selected_action_id=action_id,
        )
        return (
            bool(outcome.follows),
            bool(outcome.violates),
        )

    assert classify(0) == (True, False)
    assert classify(1) == (False, True)


@pytest.mark.jax
def test_ready_play_is_independent_of_hidden_focus_truth_in_selected_training() -> None:
    """Keep a ready Play response invariant across observer-equivalent decks."""

    def classify(hidden_focus: int) -> tuple[bool, bool]:
        """Classify the same color-clued focus for one hidden identity."""

        history = _initialize_lane(
            generation_id=202,
            deck_order=_deck_with_prefix(
                (10, 11, 12, 13, 14, hidden_focus, 5, 6, 7, 8)
            ),
            num_players=2,
            source_id="current-ready-play-migration",
        )
        history = _record_action(history, action_id=10)
        outcome = _evaluate_selected_action(
            history,
            target_boundary=1,
            evidence_boundary=1,
            perspective_player=1,
            legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[5]
            .set(True),
            mcvp_enabled=False,
            selected_action_id=5,
        )
        return (
            bool(outcome.follows),
            bool(outcome.violates),
        )

    assert classify(0) == (True, False)
    assert classify(2) == (True, False)


@pytest.mark.jax
def test_early_game_clue_vetoes_chop_discard_in_selected_training() -> None:
    """Resolve an opening chop discard as Violation-only while a clue remains."""

    history = _initialize_lane(
        generation_id=202,
        deck_order=_deck_with_prefix((5, 6, 7, 8, 9, 0, 11, 12, 13, 14)),
        num_players=2,
        source_id="current-early-game-migration",
    )
    outcome = _evaluate_selected_action(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[0]
        .set(True)
        .at[10]
        .set(True),
        mcvp_enabled=False,
        selected_action_id=0,
    )

    assert not bool(outcome.follows)
    assert bool(outcome.violates)


@pytest.mark.jax
def test_direct_clue_rules_share_selected_action_projection() -> None:
    """Classify direct Play, side Bad Touch, and focused Save through training."""

    def classify(
        dealt_identities: tuple[int, ...],
        action_id: int,
    ) -> tuple[bool, bool]:
        """Classify one worked authority-legal direct clue."""

        history = _initialize_lane(
            generation_id=203,
            deck_order=_deck_with_prefix(dealt_identities),
            num_players=2,
            source_id="direct-clue-migration",
        )
        archive_before = history.archive
        outcome = _evaluate_selected_action(
            history,
            target_boundary=0,
            evidence_boundary=0,
            perspective_player=0,
            legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[action_id]
            .set(True),
            mcvp_enabled=False,
            selected_action_id=action_id,
        )

        assert history.archive is archive_before
        return (
            bool(outcome.follows),
            bool(outcome.violates),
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
def test_two_save_and_critical_save_share_selected_action_projection() -> None:
    """Preserve ordinary 2 Save and exhausted-copy Critical Save meaning."""

    ordinary = _initialize_lane(
        generation_id=207,
        deck_order=_deck_with_prefix((5, 6, 7, 8, 9, 1, 10, 11, 12, 13)),
        num_players=2,
        source_id="focused-two-save",
    )
    ordinary_outcome = _evaluate_selected_action(
        ordinary,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[16].set(True),
        selected_action_id=16,
    )
    ordinary = _record_action(ordinary, action_id=16)
    shared_historical_current_outcome = _evaluate_selected_action(
        ordinary,
        target_boundary=1,
        evidence_boundary=1,
        perspective_player=1,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[16].set(True),
        selected_action_id=16,
    )

    critical = _initialize_lane(
        generation_id=208,
        deck_order=_deck_with_prefix((0, 2, 3, 4, 5, 1, 1, 10, 6, 7)),
        num_players=2,
        source_id="focused-critical-save",
    )
    for action_id in (12, 0):
        critical = _record_action(critical, action_id=action_id)
    critical_outcome = _evaluate_selected_action(
        critical,
        target_boundary=2,
        evidence_boundary=2,
        perspective_player=0,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[16].set(True),
        selected_action_id=16,
    )

    assert (bool(ordinary_outcome.follows), bool(ordinary_outcome.violates)) == (
        True,
        False,
    )
    # The current clue retains its 2 Save meaning, but possible duplication of
    # the previously saved rank 2 independently violates Good Touch.
    assert (
        bool(shared_historical_current_outcome.follows),
        bool(shared_historical_current_outcome.violates),
    ) == (False, True)
    assert (bool(critical_outcome.follows), bool(critical_outcome.violates)) == (
        True,
        False,
    )


@pytest.mark.jax
def test_save_principle_preserves_independent_bad_touch_at_selected_seam() -> None:
    """An urgent 5 Save cannot erase an independent side-card Bad Touch."""

    history = _initialize_lane(
        generation_id=209,
        deck_order=_deck_with_prefix((0, 1, 2, 3, 5, 6, 6, 4, 9, 10)),
        num_players=2,
        source_id="save-principle-independent-bad-touch",
    )
    for action_id in (12, 0, 12, 0):
        history = _record_action(history, action_id=action_id)
    outcome = _evaluate_selected_action(
        history,
        target_boundary=4,
        evidence_boundary=4,
        perspective_player=0,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[19].set(True),
        selected_action_id=19,
    )

    assert not bool(outcome.follows)
    assert bool(outcome.violates)


@pytest.mark.jax
def test_prompt_requires_one_owner_in_selected_action_training() -> None:
    """Accept one Prompt owner and reject the same candidates when split."""

    deck, first_player = _seed_deck(7, 3)

    def classify(prefix: tuple[int, int]) -> tuple[bool, bool]:
        """Classify the same rank-2 clue after one worked clue prefix."""

        history = _initialize_lane(
            generation_id=204,
            deck_order=deck,
            num_players=3,
            source_id="prompt-owner-migration",
            first_player=first_player,
        )
        for action_id in prefix:
            history = _record_action(history, action_id=action_id)
        outcome = _evaluate_selected_action(
            history,
            target_boundary=2,
            evidence_boundary=2,
            perspective_player=2,
            legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[26]
            .set(True),
            mcvp_enabled=False,
            selected_action_id=26,
        )
        return (
            bool(outcome.follows),
            bool(outcome.violates),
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
    history = _initialize_lane(
        generation_id=204,
        deck_order=deck,
        num_players=3,
        source_id="prompt-response-migration",
        first_player=first_player,
    )
    for action_id in (20, 13, 26, 18):
        history = _record_action(history, action_id=action_id)

    outcome = _evaluate_selected_action(
        history,
        target_boundary=4,
        evidence_boundary=4,
        perspective_player=1,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[7].set(True),
        mcvp_enabled=False,
        selected_action_id=7,
    )

    assert bool(outcome.follows)
    assert not bool(outcome.violates)


@pytest.mark.jax
def test_prompt_ownership_ignores_clue_giver_hidden_truth() -> None:
    """Keep Prompt classification equal across observer-equivalent histories."""

    def classify(hidden_rank_one: int) -> tuple[bool, bool]:
        """Classify a waiting rank-2 clue for one giver-hidden color."""

        history = _initialize_lane(
            generation_id=204,
            deck_order=_deck_with_prefix(
                (hidden_rank_one, 1, 2, 3, 4, 6, 9, 10, 11, 12)
            ),
            num_players=2,
            source_id="prompt-hidden-truth-migration",
        )
        for action_id in (19, 15):
            history = _record_action(history, action_id=action_id)
        outcome = _evaluate_selected_action(
            history,
            target_boundary=2,
            evidence_boundary=2,
            perspective_player=0,
            legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[16]
            .set(True),
            mcvp_enabled=False,
            selected_action_id=16,
        )
        return (
            bool(outcome.follows),
            bool(outcome.violates),
        )

    assert classify(5) == classify(0)


@pytest.mark.jax
def test_effectively_gotten_card_does_not_establish_prompt_owner() -> None:
    """Keep deferred effective-gotten evidence out of Prompt ownership."""

    history = _initialize_lane(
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
        history = _record_action(history, action_id=action_id)

    outcome = _evaluate_selected_action(
        history,
        target_boundary=3,
        evidence_boundary=3,
        perspective_player=0,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[15].set(True),
        mcvp_enabled=False,
        selected_action_id=15,
    )

    assert not bool(outcome.follows)
    assert bool(outcome.violates)


@pytest.mark.jax
def test_surviving_finesse_is_not_discardable_chop_in_selected_training() -> None:
    """Exclude an observer-legal Finesse candidate from ordinary chop."""

    history = _initialize_lane(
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
        history = _record_action(history, action_id=action_id)

    outcome = _evaluate_selected_action(
        history,
        target_boundary=4,
        evidence_boundary=4,
        perspective_player=1,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[0].set(True),
        mcvp_enabled=False,
        selected_action_id=0,
    )

    assert not bool(outcome.follows)
    assert bool(outcome.violates)


@pytest.mark.jax
def test_resolved_mistaken_sources_retract_relationship_contributions() -> None:
    """Retract Prompt/Finesse lifecycle facts through canonical Source masks."""

    history = _initialize_lane(
        generation_id=232,
        deck_order=_deck_with_prefix(
            (1, 17, 18, 19, 14, 10, 11, 12, 13, 9, 0, 2, 2, 5, 6)
        ),
        num_players=3,
        source_id="mistaken-prompt-lifecycle",
    )
    # The second clue is the sole Prompt-producing Source. The fixed point
    # retracts it after its prerequisite clue Source is proven Mistaken.
    for action_id in (15, 26):
        history = _record_action(history, action_id=action_id)

    replay = CanonicalReplay()
    legal = (
        jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[5]
        .set(True)
        .at[7]
        .set(True)
    )
    request = replay.profile_evaluation_request(
        history.archive,
        boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(2, dtype=jnp.int8),
        legal_action_mask=legal,
    )
    boundary = replay.prepare(history.archive, request)
    enabled_tape, _ = compile_historical_semantic_tape(
        boundary,
        request.target_boundary,
        jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_),
        transition_capacity=2,
    )
    resolved_mask = _resolved_mistaken_prompt_mask(history, request)
    resolved_tape, _ = compile_historical_semantic_tape(
        boundary,
        request.target_boundary,
        resolved_mask,
        transition_capacity=2,
    )
    enabled = replay_relationships_at_boundary(enabled_tape, request.target_boundary)
    resolved = replay_relationships_at_boundary(resolved_tape, request.target_boundary)
    enabled_facts = compile_current_relationship_catalogue(
        boundary,
        request,
        enabled.relationships.play_connections,
        enabled.relationships.obligations,
    )
    resolved_facts = compile_current_relationship_catalogue(
        boundary,
        request,
        resolved.relationships.play_connections,
        resolved.relationships.obligations,
    )

    assert int(jnp.sum(enabled.relationships.play_connections.valid)) == 2
    assert int(jnp.sum(enabled.relationships.obligations.valid)) == 1
    assert int(enabled.relationships.obligations.kind[0]) == int(
        ObligationKind.PROMPT
    )
    assert bool(enabled_facts.ready_play[5])
    assert bool(enabled_facts.prompt_follow[7])
    assert not bool(jnp.any(resolved.relationships.play_connections.valid))
    assert not bool(jnp.any(resolved.relationships.obligations.valid))
    assert not bool(resolved_facts.ready_play[5])
    assert not bool(resolved_facts.prompt_follow[7])
    assert boundary.hand_card_ids.tolist() == [10, 11, 12, 13, 14]

    program = empty_constraint_program(
        SimpleNamespace(
            compiler=SimpleNamespace(table_rows=(256,) * len(ProgramTable))
        )
    )
    roots = SimpleNamespace(
        valid=jnp.asarray((False,)),
        root_boundary=jnp.asarray((2,), dtype=jnp.int16),
        historical_actor=jnp.asarray((2,), dtype=jnp.int8),
    )
    dependencies = HistoricalSourceDependencies(
        outer_observer=jnp.asarray(2, dtype=jnp.int8),
        root_valid=roots.valid,
        root_boundary=roots.root_boundary,
        root_actor=roots.historical_actor,
        accepted_action_id=jnp.asarray((-1,), dtype=jnp.int16),
        root_legal_action_mask=jnp.zeros((1, MAX_ACTIONS), dtype=jnp.bool_),
        root_source_transition_mask=jnp.zeros((1, 2), dtype=jnp.bool_),
    )
    multi_root = CompiledMultiRootSemantics(
        program=program,
        roots=roots,
        historical_dependencies=dependencies,
        source_by_transition=jnp.full(
            (MAX_TRANSITIONS,), -1, dtype=jnp.int32
        ),
        early_game=jnp.asarray(False),
        within_capacity=jnp.asarray(True),
    )
    compilation = SimpleNamespace(
        candidate_identity_masks=boundary.replay.card_identity_mask[
            jnp.maximum(boundary.hand_card_ids, 0)
        ]
    )
    enabled_program = finalize_current_semantics(
        boundary,
        compilation,
        request,
        multi_root,
        jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_),
        selected_action_id=None,
    ).program
    resolved_program = finalize_current_semantics(
        boundary,
        compilation,
        request,
        multi_root,
        resolved_mask,
        selected_action_id=None,
    ).program

    def has_license(
        candidate_program: Any,
        action_id: int,
        classifier: Classifier,
        kind: LicenseKind,
    ) -> bool:
        """Return whether one finalized current classification row exists."""

        licenses = candidate_program.action_licenses
        return bool(
            jnp.any(
                licenses.valid
                & (licenses.action_id == action_id)
                & (licenses.classifier_id == int(classifier))
                & (licenses.kind == int(kind))
            )
        )

    assert has_license(
        enabled_program, 5, Classifier.PLAY_RESPONSE, LicenseKind.FOLLOW
    )
    assert has_license(
        enabled_program, 7, Classifier.PROMPT_RESPONSE, LicenseKind.FOLLOW
    )
    assert not has_license(
        resolved_program, 7, Classifier.PROMPT_RESPONSE, LicenseKind.FOLLOW
    )
    assert has_license(
        resolved_program, 5, Classifier.PLAY_RESPONSE, LicenseKind.VIOLATION
    )
    assert has_license(
        resolved_program, 7, Classifier.PLAY_RESPONSE, LicenseKind.VIOLATION
    )

    # A sole Finesse Source contributes response and effective-gotten state.
    # Masking it removes those facts while relationships from unrelated Sources
    # retain their creation-time stable identities and readiness.
    finesse_history = _initialize_lane(
        generation_id=233,
        deck_order=_deck_with_prefix(
            (10, 11, 12, 13, 14, 0, 20, 21, 22, 23, 1, 5, 6, 7, 8)
        ),
        num_players=3,
        source_id="mistaken-finesse-lifecycle",
    )
    for action_id in (14, 17, 20, 15):
        finesse_history = _record_action(finesse_history, action_id=action_id)
    finesse_request = replay.profile_evaluation_request(
        finesse_history.archive,
        boundary=jnp.asarray(4, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[:10]
        .set(True),
    )
    finesse_boundary = replay.prepare(finesse_history.archive, finesse_request)
    finesse_enabled_tape, _ = compile_historical_semantic_tape(
        finesse_boundary,
        finesse_request.target_boundary,
        jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_),
        transition_capacity=4,
    )
    finesse_resolved_tape, _ = compile_historical_semantic_tape(
        finesse_boundary,
        finesse_request.target_boundary,
        jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_).at[3].set(True),
        transition_capacity=4,
    )
    finesse_enabled = replay_relationships_at_boundary(
        finesse_enabled_tape, finesse_request.target_boundary
    )
    finesse_resolved = replay_relationships_at_boundary(
        finesse_resolved_tape, finesse_request.target_boundary
    )
    finesse_enabled_facts = compile_current_relationship_catalogue(
        finesse_boundary,
        finesse_request,
        finesse_enabled.relationships.play_connections,
        finesse_enabled.relationships.obligations,
    )
    finesse_resolved_facts = compile_current_relationship_catalogue(
        finesse_boundary,
        finesse_request,
        finesse_resolved.relationships.play_connections,
        finesse_resolved.relationships.obligations,
    )

    assert int(finesse_enabled.relationships.obligations.kind[0]) == int(
        ObligationKind.FINESSE
    )
    assert bool(finesse_enabled_facts.finesse_follow[5])
    assert bool(finesse_enabled_facts.effective_gotten_by_slot[0, 0])
    assert not bool(jnp.any(finesse_resolved.relationships.obligations.valid))
    assert not bool(finesse_resolved_facts.finesse_follow[5])
    assert not bool(finesse_resolved_facts.effective_gotten_by_slot[0, 0])
    assert bool(finesse_resolved_facts.ready_play[9])
    enabled_unrelated_ids = sorted(
        int(relationship_id)
        for valid, source, relationship_id in zip(
            finesse_enabled.relationships.play_connections.valid,
            finesse_enabled.relationships.play_connections.source_transition_index,
            finesse_enabled.relationships.play_connections.relationship_id,
            strict=True,
        )
        if bool(valid) and int(source) != 3
    )
    resolved_ids = sorted(
        int(relationship_id)
        for valid, relationship_id in zip(
            finesse_resolved.relationships.play_connections.valid,
            finesse_resolved.relationships.play_connections.relationship_id,
            strict=True,
        )
        if bool(valid)
    )

    assert resolved_ids == enabled_unrelated_ids


@pytest.mark.jax
def test_profiler_statistics_exclude_retracted_relationship_sources() -> None:
    """Filter profiler relationship rows through resolved canonical Sources."""

    history = _initialize_lane(
        generation_id=234,
        deck_order=_deck_with_prefix(
            (1, 17, 18, 19, 14, 10, 11, 12, 13, 9, 0, 2, 2, 5, 6)
        ),
        num_players=3,
        source_id="mistaken-profiler-lifecycle",
    )
    for action_id in (15, 26):
        history = _record_action(history, action_id=action_id)
    replay = CanonicalReplay()
    request = replay.profile_evaluation_request(
        history.archive,
        boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(2, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
    )
    boundary = replay.prepare(history.archive, request)

    # The profiler projection consumes the real canonical Source schema. Tiny
    # capacities keep this projection-only integration independent of solving.
    program = empty_constraint_program(
        SimpleNamespace(
            compiler=SimpleNamespace(table_rows=(2,) * len(ProgramTable))
        )
    )
    program = program.replace(
        sources=program.sources.replace(
            count=jnp.asarray(2, dtype=jnp.int32),
            valid=jnp.ones((2,), dtype=jnp.bool_),
            source_transition_index=jnp.asarray((0, 1), dtype=jnp.int16),
        ),
        play_connections=program.play_connections.replace(
            count=jnp.asarray(2, dtype=jnp.int32),
            valid=jnp.ones((2,), dtype=jnp.bool_),
            source_id=jnp.asarray((0, 1), dtype=jnp.int32),
        ),
        obligations=program.obligations.replace(
            count=jnp.asarray(2, dtype=jnp.int32),
            valid=jnp.ones((2,), dtype=jnp.bool_),
            source_id=jnp.asarray((0, 1), dtype=jnp.int32),
        ),
    )
    roots = SimpleNamespace(
        valid=jnp.asarray((True, True, True)),
        root_boundary=jnp.asarray((0, 1, 2), dtype=jnp.int16),
    )
    result = empty_hsm_result(
        generation_id=history.archive.generation_id,
        request=request,
    )
    result = result.replace(
        mistaken_actions=result.mistaken_actions.replace(
            valid=jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_).at[:2].set(True)
        )
    )
    success, failure = profiled_catalogue_status(result, request)
    telemetry = _profile_telemetry_from_result(
        result,
        request,
        SimpleNamespace(program=program, roots=roots),
        boundary.replay,
        success_valid=success,
        failure=failure,
        include_decisions=False,
    )

    assert int(telemetry.program.connections) == 0
    assert int(telemetry.program.obligations) == 0


@pytest.mark.jax
def test_successful_nonmatching_prompt_play_advances_selected_response() -> None:
    """Advance to the next ordered Prompt candidate after an off-color play."""

    history = _initialize_lane(
        generation_id=205,
        deck_order=_deck_with_prefix(
            (10, 11, 12, 13, 14, 5, 0, 6, 2, 3, 20, 21, 22, 23, 24)
        ),
        num_players=3,
        source_id="response-candidate-advancement-migration",
    )
    for action_id in (20, 24, 26, 29, 6, 24, 29):
        history = _record_action(history, action_id=action_id)

    outcome = _evaluate_selected_action(
        history,
        target_boundary=7,
        evidence_boundary=7,
        perspective_player=1,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True),
        mcvp_enabled=False,
        selected_action_id=5,
    )

    assert bool(outcome.follows)
    assert not bool(outcome.violates)


@pytest.mark.jax
def test_removed_finesse_candidate_retracts_selected_response() -> None:
    """Do not transfer a discarded Finesse to the replacement draw."""

    deck, first_player = _seed_deck(10, 3)
    history = _initialize_lane(
        generation_id=205,
        deck_order=deck,
        num_players=3,
        source_id="response-candidate-retraction-migration",
        first_player=first_player,
    )
    for action_id in (18, 4, 10, 10):
        history = _record_action(history, action_id=action_id)

    outcome = _evaluate_selected_action(
        history,
        target_boundary=4,
        evidence_boundary=4,
        perspective_player=1,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[9].set(True),
        mcvp_enabled=False,
        selected_action_id=9,
    )

    assert not bool(outcome.follows)
    assert bool(outcome.violates)


@pytest.mark.jax
def test_finesse_response_ignores_unrelated_owner_hidden_truth() -> None:
    """Keep a Finesse response stable across observer-equivalent owner hands."""

    def classify(unrelated_hidden_identity: int) -> tuple[bool, bool]:
        """Classify the same Finesse while varying an unrelated owner card."""

        history = _initialize_lane(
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
        history = _record_action(history, action_id=18)
        outcome = _evaluate_selected_action(
            history,
            target_boundary=1,
            evidence_boundary=1,
            perspective_player=1,
            legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[9]
            .set(True),
            mcvp_enabled=False,
            selected_action_id=9,
        )
        return (
            bool(outcome.follows),
            bool(outcome.violates),
        )

    assert classify(10) == classify(11) == (True, False)


@pytest.mark.jax
def test_failed_prompt_prerequisite_violates_in_selected_action_training() -> None:
    """Do not create a waiting Play when one ordered prerequisite is absent."""

    history = _initialize_lane(
        generation_id=204,
        deck_order=_deck_with_prefix((5, 4, 0, 2, 3, 6, 7, 10, 11, 12)),
        num_players=2,
        source_id="prompt-prerequisite-migration",
    )
    # Color 1 gets the lower candidate before ranks 1 and 2 are clued. That
    # makes identity 12 the unique focus while its rank-0 prerequisite remains
    # neither played nor gotten, so no Prompt connection can be grounded.
    for action_id in (11, 19, 16, 19):
        history = _record_action(history, action_id=action_id)

    outcome = _evaluate_selected_action(
        history,
        target_boundary=4,
        evidence_boundary=4,
        perspective_player=0,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[17].set(True),
        mcvp_enabled=False,
        selected_action_id=17,
    )

    assert not bool(outcome.follows)
    assert bool(outcome.violates)


@pytest.mark.jax
def test_tempo_mcvp_uses_static_selected_action_profile() -> None:
    """Keep Tempo legal by default and let only static MCVP reject it."""

    history = _initialize_lane(
        generation_id=203,
        deck_order=_deck_with_prefix((10, 11, 12, 13, 14, 0, 1, 2, 3, 4)),
        num_players=2,
        source_id="direct-clue-static-mcvp",
    )
    history = _record_action(history, action_id=15)
    history = _record_action(history, action_id=15)
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[15].set(True)

    def classify(mcvp_enabled: bool) -> tuple[bool, bool]:
        """Classify the same Tempo clue under one static MCVP option."""

        outcome = _evaluate_selected_action(
            history,
            target_boundary=2,
            evidence_boundary=2,
            perspective_player=0,
            legal_action_mask=legal,
            mcvp_enabled=mcvp_enabled,
            selected_action_id=15,
        )
        return (
            bool(outcome.follows),
            bool(outcome.violates),
        )

    assert classify(False) == (True, False)
    assert classify(True) == (False, True)


@pytest.mark.jax
def test_correlated_known_trash_discard_keeps_early_game_veto() -> None:
    """Keep Early Game after exact support identifies an untouched Trash card."""

    history = _initialize_lane(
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
        history = _record_action(history, action_id=action_id)

    outcome = _evaluate_selected_action(
        history,
        target_boundary=13,
        evidence_boundary=13,
        perspective_player=1,
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[0]
        .set(True)
        .at[19]
        .set(True),
        mcvp_enabled=False,
        selected_action_id=0,
    )

    assert not bool(outcome.follows)
    assert bool(outcome.violates)


@pytest.mark.jax
def test_post_opening_chop_discard_matches_installed_profiler(
    tmp_path: Path,
) -> None:
    """Share canonical preparation for one installed/profiled candidate.

    The neighboring selected-action node proves the candidate's width-one
    semantic result. This parity node keeps its second workflow check focused
    on replay/preparation ownership so Sandcastle does not lower another large
    JAX semantic executable after the real installed command has completed.
    """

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
    profiled_actions = _profile_actions(structured)
    selected = next(action for action in profiled_actions if action["action_id"] == 1)
    assert selected == {"action_id": 1, "follows": True, "violates": False}
    retained = next(
        action
        for action in structured["outcome"]["classifications"]
        if action["action_id"] == 1
    )
    assert retained["rule_follows"][int(Classifier.TRASH_BEFORE_CHOP)]
    assert not retained["rule_violations"][int(Classifier.TRASH_BEFORE_CHOP)]
    assert retained["semantic_evidence"][int(EvidenceFlag.CHOP_DISCARD)]
    assert not retained["semantic_evidence"][int(EvidenceFlag.KNOWN_TRASH_DISCARD)]
    assert "hierarchy_work" not in structured["outcome"]["calculation"]
    assert structured["outcome"]["calculation"]["search"][
        "exact_solver_invocations"
    ] == len(profiled_actions)

    deck, first_player = _seed_zero_deck()
    history = _initialize_lane(
        generation_id=202,
        deck_order=deck,
        num_players=2,
        source_id="current-profiler-parity-migration",
        first_player=first_player,
    )
    for action_id in (10, 1, 10):
        history = _record_action(history, action_id=action_id)
    legal = (
        jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[
            jnp.asarray(
                [action["action_id"] for action in profiled_actions],
                dtype=jnp.int32,
            )
        ]
        .set(True)
    )
    training = _evaluate_selected_action(
        history,
        target_boundary=3,
        evidence_boundary=3,
        perspective_player=1,
        legal_action_mask=legal,
        mcvp_enabled=False,
        selected_action_id=1,
    )
    assert {
        "action_id": 1,
        "follows": bool(training.follows),
        "violates": bool(training.violates),
    } == selected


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
        action for action in _profile_actions(structured) if action["action_id"] == 15
    )
    assert profiled == {"action_id": 15, "follows": True, "violates": False}
    historical_response = next(
        action for action in _profile_actions(structured) if action["action_id"] == 5
    )
    assert historical_response == {
        "action_id": 5,
        "follows": True,
        "violates": False,
    }
    current_detail = next(
        action
        for action in structured["outcome"]["classifications"]
        if action["action_id"] == 15
    )
    historical_detail = next(
        action
        for action in structured["outcome"]["classifications"]
        if action["action_id"] == 5
    )
    assert current_detail["focused_meanings"] == [True, False, False, False]
    assert current_detail["semantic_evidence"][int(EvidenceFlag.PLAY_READY)]
    assert historical_detail["rule_follows"][int(Classifier.PLAY_RESPONSE)]

    deck, first_player = _seed_zero_deck()
    history = _initialize_lane(
        generation_id=203,
        deck_order=deck,
        num_players=2,
        source_id="direct-clue-profiler-parity",
        first_player=first_player,
    )
    history = _record_action(history, action_id=10)
    legal = (
        jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[
            jnp.asarray(
                [action["action_id"] for action in _profile_actions(structured)],
                dtype=jnp.int32,
            )
        ]
        .set(True)
    )
    training = _evaluate_selected_action(
        history,
        target_boundary=1,
        evidence_boundary=1,
        perspective_player=1,
        legal_action_mask=legal,
        mcvp_enabled=False,
        selected_action_id=15,
    )

    assert {
        "action_id": 15,
        "follows": bool(training.follows),
        "violates": bool(training.violates),
    } == profiled


@pytest.mark.jax
def test_historical_two_save_and_current_focus_share_profiler_selected_plan(
    tmp_path: Path,
) -> None:
    """Retain historical 2 Save notes and current clue geometry across seams."""

    json_output = tmp_path / "focused-two-save-shared-owner.json"
    _, structured = _run_installed_profiler(
        json_output,
        "--seed",
        "2",
        "--turn",
        "1",
        "--preset-actions",
        "16",
        "--num-players",
        "2",
    )
    outcome = structured["outcome"]
    historical_focus = next(
        belief
        for belief in outcome["beliefs"]
        if belief["seat"] == 1 and belief["hand_slot"] == 0
    )
    rank_two_mask = sum(1 << identity for identity in range(1, 25, 5))
    assert historical_focus["candidate_identity_mask"] == rank_two_mask
    assert historical_focus["semantic_evidence"][
        "Could be saved because it may be a 2"
    ] == rank_two_mask

    current = next(
        action for action in outcome["classifications"] if action["action_id"] == 16
    )
    assert current["focused_meanings"] == [False, False, True, False]
    assert current["focus_slot"] == 0

    deck, first_player = _seed_deck(2, 2)
    history = _initialize_lane(
        generation_id=231,
        deck_order=deck,
        num_players=2,
        source_id="focused-two-save-selected-profiler",
        first_player=first_player,
    )
    history = _record_action(history, action_id=16)
    profiled = next(
        action for action in _profile_actions(structured) if action["action_id"] == 16
    )
    legal = (
        jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[
            jnp.asarray(
                [action["action_id"] for action in _profile_actions(structured)],
                dtype=jnp.int32,
            )
        ]
        .set(True)
    )
    training = _evaluate_selected_action(
        history,
        target_boundary=1,
        evidence_boundary=1,
        perspective_player=int(history.archive.current_player[1]),
        legal_action_mask=legal,
        selected_action_id=16,
    )
    assert {
        "action_id": 16,
        "follows": bool(training.follows),
        "violates": bool(training.violates),
    } == profiled
    assert outcome["calculation"]["search"]["exact_solver_invocations"] == outcome[
        "summary"
    ]["legal_action_count"]


@pytest.mark.jax
def test_prompt_owner_uniqueness_matches_installed_profiler(tmp_path: Path) -> None:
    """Publish unique and ambiguous Prompt outcomes from the command seam."""

    deck, first_player = _seed_deck(7, 3)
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
            for action in _profile_actions(structured)
            if action["action_id"] == action_id
        )
        assert (profiled["follows"], profiled["violates"]) == expected

        history = _initialize_lane(
            generation_id=204,
            deck_order=deck,
            num_players=3,
            source_id=f"prompt-profiler-parity-{name}",
            first_player=first_player,
        )
        for prefix_action_id in (int(value) for value in prefix.split(",")):
            history = _record_action(
                history,
                action_id=prefix_action_id,
            )
        _assert_selected_profiler_parity(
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
        action for action in _profile_actions(structured) if action["action_id"] == 9
    )
    assert profiled == {"action_id": 9, "follows": True, "violates": False}

    deck, first_player = _seed_deck(10, 3)
    history = _initialize_lane(
        generation_id=205,
        deck_order=deck,
        num_players=3,
        source_id="finesse-profiler-parity-migration",
        first_player=first_player,
    )
    history = _record_action(history, action_id=18)
    _assert_selected_profiler_parity(
        history,
        boundary=1,
        structured=structured,
    )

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
        for action in _profile_actions(retracted_report)
        if action["action_id"] == 9
    )
    assert retracted == {"action_id": 9, "follows": False, "violates": True}
    assert retracted_report["replay"] == {
        "device_dispatches": 1,
        "canonical_transitions": 4,
        "convention_evaluations": 0,
    }

    # Reconstruct the exact accepted history through the training adapter. The
    # removed candidate and every dependent application must reach the same
    # fixed point before either workflow classifies the current catalogue.
    retracted_history = _initialize_lane(
        generation_id=206,
        deck_order=deck,
        num_players=3,
        source_id="historical-fixed-point-profiler-parity",
        first_player=first_player,
    )
    for action_id in (18, 4, 10, 10):
        retracted_history = _record_action(
            retracted_history,
            action_id=action_id,
        )
    _assert_selected_profiler_parity(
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
    history = _initialize_lane(
        generation_id=205,
        deck_order=deck,
        num_players=2,
        source_id="two-player-finesse-absence",
        first_player=first_player,
    )
    history = _record_action(history, action_id=11)
    _assert_selected_profiler_parity(
        history,
        boundary=1,
        structured=structured,
    )


@pytest.mark.jax
def test_compaction_chronology_blind_play_violates_in_installed_profiler(
    tmp_path: Path,
) -> None:
    """Report the same post-compaction classification from the profiler."""

    json_output = tmp_path / "canonical-exact-solver.json"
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
        action for action in _profile_actions(structured) if action["action_id"] == 5
    )
    assert selected == {"action_id": 5, "follows": False, "violates": True}
    assert all(
        not (action["follows"] and action["violates"])
        for action in _profile_actions(structured)
    )
