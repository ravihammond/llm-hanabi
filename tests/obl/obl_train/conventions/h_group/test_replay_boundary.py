"""Offline behavioral evidence for the durable replay boundary."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.replay import (
    CanonicalReplay,
    GroundedRepair,
    HSMEvaluationRequest,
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


def _reference(history: ReplayHistory, boundary: int) -> ReplayBoundaryRef:
    """Read one generation-scoped Replay Boundary from the durable owner."""

    return ReplayBoundaryRef(
        generation_id=history.archive.generation_id,
        boundary=jnp.asarray(boundary, dtype=jnp.int16),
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
    replay = CanonicalReplay()

    assert replay.hand(history.archive, _reference(history, 0), player=0) == (
        0,
        1,
        2,
        3,
        4,
    )
    assert replay.hand(history.archive, _reference(history, 1), player=0) == (
        1,
        2,
        3,
        4,
        10,
    )
    assert replay.hand(history.archive, _reference(history, 3), player=0) == (
        2,
        3,
        4,
        10,
        11,
    )
    assert (
        replay.card_location(history.archive, _reference(history, 1), card_id=0).zone
        == "discard"
    )
    second_location = replay.card_location(
        history.archive, _reference(history, 3), card_id=2
    )
    assert (second_location.zone, second_location.player, second_location.slot) == (
        "hand",
        0,
        0,
    )
    assert replay.accepted_action_ids(history.archive) == (0, 10, 0)


def test_replay_lanes_remain_independent_when_interleaved() -> None:
    """One stateless replay owner cannot leak chronology between lane values."""

    builder = ReplayScenarioBuilder()
    first = _history(401)
    second = _history(402)
    isolated_second = builder.record_action(_history(402), action_id=5)

    first = builder.record_action(first, action_id=0)
    second = builder.record_action(second, action_id=5)
    first = builder.record_action(first, action_id=10)

    replay = CanonicalReplay()
    observed = replay.boundary(second.archive, _reference(second, 1))
    isolated = replay.boundary(isolated_second.archive, _reference(isolated_second, 1))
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


def _prepare(state: SimpleNamespace):
    """Normalize authority state and prepare its observer-relative boundary."""

    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=jnp.asarray(501, dtype=jnp.uint32), authority_state=state
    )
    return replay.prepare(lane.archive, _boundary_zero_request())


def _boundary_zero_request() -> HSMEvaluationRequest:
    """Return one fixed observer request for the Boundary-zero clue control."""

    return HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((51,), dtype=jnp.bool_).at[15].set(True),
        mcvp_enabled=False,
    )


def _prepared_equal(first, second) -> bool:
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

    replay = CanonicalReplay()
    before = replay.prepare(boundary_zero.archive, _boundary_zero_request())
    after = replay.prepare(later_clue.archive, _boundary_zero_request())

    assert _prepared_equal(before, after)


def _repair(
    history: ReplayHistory,
    *,
    boundary: int,
    card_id: int,
    allowed: int,
    excluded: int = 0,
    generation_id: int | None = None,
) -> GroundedRepair:
    """Build one generation- and boundary-scoped Grounded Repair."""

    return GroundedRepair(
        generation_id=jnp.asarray(
            (
                int(history.archive.generation_id)
                if generation_id is None
                else generation_id
            ),
            dtype=jnp.uint32,
        ),
        available_from_boundary=jnp.asarray(boundary, dtype=jnp.int16),
        card_id=jnp.asarray(card_id, dtype=jnp.int8),
        allowed_identity_mask=jnp.asarray(allowed, dtype=jnp.uint32),
        excluded_identity_mask=jnp.asarray(excluded, dtype=jnp.uint32),
    )


def test_grounded_repair_is_admitted_only_from_its_declared_boundary() -> None:
    """A valid repair restricts later Grounded Facts without rewriting history."""

    builder = ReplayScenarioBuilder()
    history = builder.record_action(_history(701), action_id=10)
    replay = CanonicalReplay()
    repaired = replay.admit_grounded_repair(
        history.archive,
        _repair(history, boundary=1, card_id=5, allowed=(1 << 2) | (1 << 3)),
    )

    assert (
        replay.grounded_identity_domain(repaired, _reference(history, 0), card_id=5)
        == (1 << 25) - 1
    )
    assert replay.grounded_identity_domain(
        repaired, _reference(history, 1), card_id=5
    ) == (1 << 2) | (1 << 3)


def test_grounded_repair_rejects_wrong_generation_boundary_and_truth() -> None:
    """Invalid scope and physically inconsistent repairs leave no ambiguity."""

    history = ReplayScenarioBuilder().record_action(_history(702), action_id=10)
    replay = CanonicalReplay()

    for repair in (
        _repair(history, boundary=1, card_id=5, allowed=1 << 2, generation_id=703),
        _repair(history, boundary=2, card_id=5, allowed=1 << 2),
        _repair(history, boundary=1, card_id=5, allowed=1 << 3),
    ):
        try:
            replay.admit_grounded_repair(history.archive, repair)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid Grounded Repair was admitted")


def test_grounded_repair_changes_only_the_eligible_observer_domain() -> None:
    """Prepared Grounded Facts affect their card only at an eligible boundary."""

    builder = ReplayScenarioBuilder()
    history = builder.record_action(_history(704), action_id=10)
    replay = CanonicalReplay()
    request = _boundary_zero_request().replace(
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
    )
    baseline = replay.observer_identity_domain(history.archive, request, card_id=5)
    repaired = replay.admit_grounded_repair(
        history.archive,
        _repair(history, boundary=1, card_id=5, allowed=(1 << 2) | (1 << 3)),
    )

    assert replay.observer_identity_domain(repaired, request, card_id=5) == (
        (1 << 2) | (1 << 3)
    )
    assert replay.observer_identity_domain(repaired, request, card_id=6) == (
        replay.observer_identity_domain(history.archive, request, card_id=6)
    )
    assert baseline != replay.observer_identity_domain(repaired, request, card_id=5)
