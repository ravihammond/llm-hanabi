"""Canonical authority-normalization and replay behavior tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.contract import MAX_ACTIONS
from obl.obl_train.conventions.h_group.replay.archive import ArchiveReplay
from obl.obl_train.conventions.h_group.replay.normalization import (
    JAXMARLHSMAdapter,
    canonical_transition_from_action_id,
)
from obl.obl_train.conventions.h_group.replay.preparation import (
    prepare_observer_boundary,
)
from obl.obl_train.conventions.h_group.replay.projection import HSMEvaluationRequest
from obl.obl_train.conventions.h_group.replay.state import GroundedRepair
from tests.obl.obl_train.conventions.h_group.replay_fixtures import (
    ReplayScenarioBuilder,
)


def _standard_deck() -> list[tuple[int, int]]:
    return [
        (color, rank)
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    ]


def _bomb_deck() -> list[tuple[int, int]]:
    """Put unplayable high ranks in every initial slot."""

    return sorted(_standard_deck(), key=lambda card: card[1], reverse=True)


def test_prepared_boundary_excludes_observers_hidden_physical_identity() -> None:
    """Prepared inputs cannot change with still-hidden authority truth."""

    first_deck = _standard_deck()
    second_deck = list(first_deck)
    second_deck[0], second_deck[10] = second_deck[10], second_deck[0]
    builder = ReplayScenarioBuilder()
    first = builder.initialize_history(
        generation_id=11,
        deck_order=first_deck,
        num_players=2,
        source_id="first",
    )
    second = builder.initialize_history(
        generation_id=11,
        deck_order=second_deck,
        num_players=2,
        source_id="second",
    )
    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True),
    )

    first_boundary = prepare_observer_boundary(first.archive, request)
    second_boundary = prepare_observer_boundary(second.archive, request)

    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, first_boundary, second_boundary)
    )


def test_prepared_boundary_excludes_unavailable_later_evidence() -> None:
    """Prepared inputs cannot change when history advances past evidence."""

    builder = ReplayScenarioBuilder()
    boundary_zero = builder.initialize_history(
        generation_id=12,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="boundary-zero",
    )
    later = builder.record_action(boundary_zero, action_id=13)
    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True),
    )

    prepared_at_zero = prepare_observer_boundary(boundary_zero.archive, request)
    prepared_after_later_action = prepare_observer_boundary(later.archive, request)

    assert jax.tree_util.tree_all(
        jax.tree.map(
            jnp.array_equal,
            prepared_at_zero,
            prepared_after_later_action,
        )
    )


def test_prepared_boundary_contains_historical_actor_relative_rows() -> None:
    """Historical actors receive the same observer-relative preparation."""

    builder = ReplayScenarioBuilder()
    history = builder.initialize_history(
        generation_id=15,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="historical-actor",
    )
    history = builder.record_action(history, action_id=10)
    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True),
    )

    prepared = prepare_observer_boundary(history.archive, request)

    assert prepared.actors.actor[:2].tolist() == [0, 1]
    assert prepared.actors.hand_card_ids[0].tolist() == [0, 1, 2, 3, 4]
    assert prepared.actors.candidate_identity_masks[0, 0] == jnp.uint32(
        (1 << 25) - 1
    )
    assert prepared.actors.candidate_identity_masks[1, 0] != jnp.uint32(0)


def test_prepared_boundary_ignores_downstream_convention_configuration() -> None:
    """Convention-derived MCVP configuration cannot alter prepared evidence."""

    history = ReplayScenarioBuilder().initialize_history(
        generation_id=13,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="convention-configuration",
    )
    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True),
        mcvp_enabled=False,
    )

    baseline = prepare_observer_boundary(history.archive, request)
    convention_configured = prepare_observer_boundary(
        history.archive,
        request.replace(mcvp_enabled=True),
    )

    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, baseline, convention_configured)
    )


@pytest.mark.parametrize(
    "unsupported_input",
    (
        "assumed_convention_compliance",
        "convention_derived_assumptions",
        "physical_truth_overlay",
    ),
)
def test_preparation_rejects_non_observer_evidence_inputs(
    unsupported_input: str,
) -> None:
    """Semantic assumptions and Physical Truth Overlay are outside the seam."""

    history = ReplayScenarioBuilder().initialize_history(
        generation_id=14,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="unsupported-preparation-input",
    )
    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True),
    )

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        prepare_observer_boundary(
            history.archive,
            request,
            **{unsupported_input: object()},
        )


def test_canonical_action_normalization_composes_with_jit() -> None:
    """The sole accepted-action normalizer is usable by compiled runtimes."""

    replay = ArchiveReplay()
    history = ReplayScenarioBuilder(replay).initialize_history(
        generation_id=31,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="lane",
    )

    archive = jax.jit(JAXMARLHSMAdapter(replay).record_action_archive)(
        history.archive,
        jnp.asarray(13, dtype=jnp.int32),
    )

    assert int(archive.transition_count) == 1
    assert int(archive.transition_action_id[0]) == 13
    assert int(archive.transition_action_kind[0]) == 2
    assert int(archive.transition_target_player[0]) == 1
    assert int(archive.transition_clue_value[0]) == 3


@pytest.mark.parametrize("action_id", (0, 5, 10, 15))
def test_canonical_action_normalization_matches_under_jit(action_id: int) -> None:
    """Eager and transformed calls expose identical canonical transition facts."""

    history = ReplayScenarioBuilder().initialize_history(
        generation_id=34,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="normalization-equivalence",
    )

    eager = canonical_transition_from_action_id(history.archive, action_id)
    transformed = jax.jit(canonical_transition_from_action_id)(
        history.archive,
        jnp.asarray(action_id, dtype=jnp.int32),
    )

    assert jax.tree_util.tree_all(jax.tree.map(jnp.array_equal, eager, transformed))


def test_four_player_replay_preserves_clue_and_stable_card_movement() -> None:
    """Clue chronology and Stable Card slots survive padded hand geometry."""

    replay = ArchiveReplay()
    builder = ReplayScenarioBuilder(replay)
    history = builder.initialize_history(
        generation_id=33,
        deck_order=_standard_deck(),
        num_players=4,
        source_id="four-player-replay",
    )
    history = builder.record_action(history, action_id=8)
    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(39, dtype=jnp.int8),
        noop_action_id=jnp.asarray(38, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[4].set(True),
    )
    prepared = prepare_observer_boundary(history.archive, request)
    assert prepared.literal_gotten.tolist() == [True, True, True, True, False]

    archive = jax.jit(JAXMARLHSMAdapter(replay).record_action_archive)(
        history.archive,
        jnp.asarray(5, dtype=jnp.int32),
    )
    for _ in range(3):
        archive = replay.record_transition(
            archive,
            canonical_transition_from_action_id(archive, 8),
        )
    next_actor_play = canonical_transition_from_action_id(archive, 4)
    assert int(next_actor_play.card_id) == 4
    assert int(next_actor_play.action_kind) == 1


def test_compiled_padding_never_becomes_a_canonical_transition() -> None:
    """A padded action-axis entry cannot advance a compiled archive."""

    replay = ArchiveReplay()
    history = ReplayScenarioBuilder(replay).initialize_history(
        generation_id=32,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="lane",
    )

    archive = jax.jit(JAXMARLHSMAdapter(replay).record_action_archive)(
        history.archive,
        jnp.asarray(27, dtype=jnp.int32),
    )

    assert int(archive.transition_count) == 0


def test_replay_admits_only_physically_consistent_grounded_repairs() -> None:
    """Grounded restrictions are generation-scoped and physically validated."""

    replay = ArchiveReplay()
    history = ReplayScenarioBuilder(replay).initialize_history(
        generation_id=6,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="authority",
    )
    identity = int(history.archive.card_identity[5])
    repair = GroundedRepair(
        generation_id=jnp.asarray(6, dtype=jnp.uint32),
        available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
        card_id=jnp.asarray(5, dtype=jnp.int8),
        allowed_identity_mask=jnp.asarray(1 << identity, dtype=jnp.uint32),
        excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
    )

    repaired = replay.admit_grounded_repair(history.archive, repair)

    assert bool(repaired.grounded_repair_valid[0, 5])
    with pytest.raises(ValueError, match="inconsistent empty domain"):
        replay.admit_grounded_repair(
            history.archive,
            repair.replace(
                allowed_identity_mask=jnp.asarray(
                    1 << ((identity + 1) % 25), dtype=jnp.uint32
                )
            ),
        )


def test_terminal_transition_is_retained_before_a_replacement_generation() -> None:
    """A terminal archive remains intact when the next generation initializes."""

    replay = ArchiveReplay()
    builder = ReplayScenarioBuilder(replay)
    completed = builder.initialize_history(
        generation_id=8,
        deck_order=_bomb_deck(),
        num_players=2,
        source_id="lane",
    )
    for _ in range(3):
        completed = builder.record_action(completed, action_id=5)
    replacement = builder.initialize_history(
        generation_id=9,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="lane",
    )

    assert int(completed.archive.transition_count) == 3
    assert bool(completed.archive.terminal[3])
    assert int(completed.archive.life_tokens[3]) == 0
    assert int(replacement.archive.generation_id) == 9
    assert int(replacement.archive.transition_count) == 0
