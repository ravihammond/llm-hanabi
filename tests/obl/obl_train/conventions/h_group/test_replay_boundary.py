"""Offline behavioral evidence for the durable replay boundary."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.replay.archive import ArchiveReplay
from obl.obl_train.conventions.h_group.replay.limits import MAX_ACTIONS
from obl.obl_train.conventions.h_group.replay.normalization import (
    boundary_zero_from_jaxmarl_state,
)
from obl.obl_train.conventions.h_group.replay.preparation import (
    PreparedReplayBoundary,
    prepare_observer_boundary,
)
from obl.obl_train.conventions.h_group.replay.projection import HSMEvaluationRequest
from obl.obl_train.conventions.h_group.replay.state import (
    CardZone,
    ReplayBoundaryRef,
)
from tests.obl.obl_train.conventions.h_group.replay_fixtures import (
    ReplayHistory,
    ReplayScenarioBuilder,
)


def _standard_deck() -> tuple[tuple[int, int], ...]:
    """Return one complete standard Deck Order in identity-major order."""

    return tuple(
        (color, rank)
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    )


def _history(generation_id: int) -> ReplayHistory:
    """Initialize one two-player archive through the durable replay owner."""

    return ReplayScenarioBuilder().initialize_history(
        generation_id=generation_id,
        deck_order=_standard_deck(),
        num_players=2,
    )


def _snapshot(history: ReplayHistory, boundary: int):
    """Read one generation-scoped Replay Boundary from the durable owner."""

    return ArchiveReplay().replay_boundary(
        history.archive,
        ReplayBoundaryRef(
            generation_id=history.archive.generation_id,
            boundary=jnp.asarray(boundary, dtype=jnp.int16),
        ),
    )


def _advance_compaction(history: ReplayHistory) -> ReplayHistory:
    """Record two discards separated by one literal clue."""

    builder = ReplayScenarioBuilder()
    for action_id in (0, 10, 0):
        history = builder.record_action(history, action_id=action_id)
    return history


def test_stable_card_registry_preserves_ids_across_slots_and_zones() -> None:
    """Stable Card IDs retain chronology while hands compact and cards leave."""

    history = _advance_compaction(_history(301))
    boundary_zero = _snapshot(history, 0)
    after_first_discard = _snapshot(history, 1)
    after_second_discard = _snapshot(history, 3)

    assert boundary_zero.hand_card_ids[0].tolist() == [0, 1, 2, 3, 4]
    assert after_first_discard.hand_card_ids[0].tolist() == [1, 2, 3, 4, 10]
    assert after_second_discard.hand_card_ids[0].tolist() == [2, 3, 4, 10, 11]
    assert int(after_first_discard.card_zone[0]) == int(CardZone.DISCARD)
    assert int(after_second_discard.card_zone[1]) == int(CardZone.DISCARD)
    assert int(after_second_discard.card_zone[2]) == int(CardZone.HAND)
    assert int(after_second_discard.card_slot[2]) == 0
    assert history.archive.transition_action_id[:3].tolist() == [0, 10, 0]
    assert history.archive.transition_card_id[:3].tolist() == [0, -1, 1]
    assert history.archive.drawn_card_id[:3].tolist() == [10, -1, 11]


def test_replay_lanes_remain_independent_when_interleaved() -> None:
    """One stateless replay owner cannot leak chronology between lane values."""

    builder = ReplayScenarioBuilder()
    first = _history(401)
    second = _history(402)
    isolated_second = builder.record_action(_history(402), action_id=5)

    first = builder.record_action(first, action_id=0)
    second = builder.record_action(second, action_id=5)
    first = builder.record_action(first, action_id=10)

    observed = _snapshot(second, 1)
    isolated = _snapshot(isolated_second, 1)
    assert jax.tree_util.tree_all(
        jax.tree_util.tree_map(jnp.array_equal, observed, isolated)
    )
    assert int(first.archive.generation_id) == 401
    assert int(first.archive.transition_count) == 2
    assert int(second.archive.generation_id) == 402
    assert int(second.archive.transition_count) == 1


def _authority_state(
    actor_identities: tuple[int, ...],
    visible_identities: tuple[int, ...],
    *,
    forbidden_value: int,
) -> SimpleNamespace:
    """Build one authority reset state with forbidden pre-preparation inputs."""

    requested = actor_identities + visible_identities
    deck = list(_standard_deck())
    identities = [color * 5 + rank for color, rank in deck]
    for destination, identity in enumerate(requested):
        source = identities.index(identity, destination)
        identities[destination], identities[source] = (
            identities[source],
            identities[destination],
        )
    cards = jnp.stack(
        [
            jnp.outer(
                jax.nn.one_hot(identity // 5, 5),
                jax.nn.one_hot(identity % 5, 5),
            )
            for identity in identities
        ]
    )
    return SimpleNamespace(
        player_hands=cards[:10].reshape((2, 5, 5, 5)),
        deck=jnp.zeros_like(cards).at[10:].set(cards[10:]),
        cur_player_idx=jnp.asarray((1, 0), dtype=jnp.int8),
        later_physical_evidence=forbidden_value,
        assumed_convention_compliance=bool(forbidden_value),
        convention_derived_assumption=forbidden_value,
        physical_truth_overlay=forbidden_value,
    )


def _prepare(state: SimpleNamespace) -> PreparedReplayBoundary:
    """Normalize authority state and prepare its observer-relative boundary."""

    archive = ArchiveReplay().initialize_archive(
        jnp.asarray(501, dtype=jnp.uint32),
        boundary_zero_from_jaxmarl_state(state),
    )
    return prepare_observer_boundary(archive, _boundary_zero_request())


def _boundary_zero_request() -> HSMEvaluationRequest:
    """Return one fixed observer request for the Boundary-zero clue control."""

    return HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[15].set(True),
        mcvp_enabled=False,
    )


def _prepared_equal(
    first: PreparedReplayBoundary,
    second: PreparedReplayBoundary,
) -> bool:
    """Return whether every prepared observer-relative input is identical."""

    return bool(
        jax.tree_util.tree_all(jax.tree_util.tree_map(jnp.array_equal, first, second))
    )


def test_forbidden_sources_injected_before_preparation_are_inert() -> None:
    """Hidden truth and semantic/overlay decoys cannot alter prepared inputs."""

    visible_hand = (1, 2, 5, 3, 4)
    baseline = _prepare(
        _authority_state((5, 6, 7, 8, 9), visible_hand, forbidden_value=0)
    )
    forbidden_variant = _prepare(
        _authority_state((10, 11, 12, 13, 14), visible_hand, forbidden_value=15)
    )
    visible_control = _prepare(
        _authority_state((5, 6, 7, 8, 9), (5, 5, 6, 7, 8), forbidden_value=0)
    )

    assert _prepared_equal(baseline, forbidden_variant)
    assert not _prepared_equal(baseline, visible_control)


def test_unavailable_later_transition_evidence_is_masked_before_preparation() -> None:
    """A later accepted clue cannot alter an earlier prepared boundary."""

    builder = ReplayScenarioBuilder()
    boundary_zero = _history(601)
    later_clue = builder.record_action(boundary_zero, action_id=10)

    before = prepare_observer_boundary(
        boundary_zero.archive,
        _boundary_zero_request(),
    )
    after = prepare_observer_boundary(
        later_clue.archive,
        _boundary_zero_request(),
    )

    assert _prepared_equal(before, after)
