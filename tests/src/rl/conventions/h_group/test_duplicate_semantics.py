# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check independent identity, usefulness, and play permission projections."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import card_notes
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_relationships
from rl.conventions.h_group import play_semantics
from rl.conventions.h_group import profiler_evidence
from rl.conventions.h_group import route_projection
from rl.conventions.h_group import trash_semantics
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases
from tests.src.rl.conventions.h_group import test_finesse_resolution
from tests.src.rl.conventions.h_group.finesse_connection_test_support import complete_deck


def _project_card(*, grounded, supported, positive, public_trash, possible, absence):
    """Project one established Play through the ordinary card-note boundary.

    Args:
        grounded: Literal diagnostic identities.
        supported: Identities established by retained convention evidence.
        positive: Positive Good Touch and Play identities.
        public_trash: Identities permanently unavailable on the public board.
        possible: Target-omission physical possibilities.
        absence: Identities admitting an explanation without another useful copy.

    Returns:
        The ordinary card-note projection for one occupied card.
    """
    # Keep the literal diagnostic wider than the retained convention identity.
    shape = (1, 1, 1, 1)
    reasons = jnp.zeros(shape + (hsm_types.NUM_CARD_NOTES,), jnp.uint32)
    reasons = reasons.at[..., int(hsm_types.CardNoteKind.GOOD_TOUCH)].set(positive)
    reasons = reasons.at[..., int(hsm_types.CardNoteKind.PLAY)].set(positive)
    ready = jnp.full(shape, positive, jnp.uint32)
    raw = SimpleNamespace(reason_masks=reasons, play_ready_masks=ready)
    empty = jnp.zeros(shape + (3,), jnp.uint32)
    routes = route_projection.RouteProjection(empty, empty, jnp.zeros((1, 1, 1)))
    return card_notes.condition_card_notes(
        raw, grounded_masks=jnp.full(shape, grounded, jnp.uint32),
        semantic_identity_masks=jnp.full(shape, supported, jnp.uint32),
        trash_identity_masks=jnp.full(shape[:-1], public_trash, jnp.uint32),
        active=jnp.ones(shape[:-1], bool), routes=routes,
        redundancy_masks=(jnp.full(shape, possible, jnp.uint32),
                          jnp.full(shape, absence, jnp.uint32)),
    )


@pytest.mark.jax
def test_duplicate_keeps_play_identity_separate_from_diagnostic_trash():
    """Keep Cathy's supported R3 while literal R2 remains diagnostic Trash."""
    # R2/R3/R4/R5 are literal possibilities; the accepted Play establishes R3.
    projection = _project_card(
        grounded=30, supported=4, positive=4, public_trash=2,
        possible=30, absence=24,
    )
    notes = projection.masks[0, 0, 0, 0]
    assert int(notes[int(hsm_types.CardNoteKind.TRASH)]) == 2
    assert int(notes[int(hsm_types.CardNoteKind.DUPLICATED)]) == 4
    assert int(notes[int(hsm_types.CardNoteKind.GOOD_TOUCH)]) == 0
    assert int(notes[int(hsm_types.CardNoteKind.PLAY)]) == 4
    assert int(projection.ready_masks[0, 0, 0, 0, 0]) == 4
    view = SimpleNamespace(
        semantic_identity_masks=jnp.full((1, 1, 1, 1), 4, jnp.uint32),
        hand_card_ids=jnp.zeros((1, 1, 1, 1), jnp.int8), card_notes=projection,
    )
    assert bool(trash_semantics.known_trash_by_slot(view)[0, 0, 0, 0])


@pytest.mark.jax
def test_playable_good_touch_ignores_unplayable_duplicated_alternative():
    """Permit useful B2 without pretending the hidden R2/B2 is certainly B2."""
    # R2 remains an unplayable duplicate while the blue stack needs B2 now.
    blue_two = 1 << 21
    supported = 2 | blue_two
    projection = _project_card(
        grounded=supported, supported=supported, positive=supported,
        public_trash=0, possible=supported, absence=blue_two,
    )
    view = SimpleNamespace(
        hand_card_ids=jnp.asarray([[[0]]], jnp.int8),
        semantic_identity_masks=jnp.asarray([[[supported]]], jnp.uint32),
        card_notes=projection.replace(
            lanes=tuple(lane[:, 0] for lane in projection.lanes),
            ready_masks=projection.ready_masks[:, 0],
        ),
        public_fireworks=jnp.asarray([[0, 0, 0, 0, 1]], jnp.int8),
        public_discards=jnp.zeros((1, 25), jnp.int8),
    )
    reasons = play_semantics.play_reasons(view, jnp.asarray([[0]], jnp.int8))
    assert bool(reasons.good_touch_playable[0, 0])
    assert bool(reasons.known_playable[0, 0])
    assert int(view.semantic_identity_masks[0, 0, 0]) == supported


@pytest.mark.jax
def test_independently_known_duplicate_remains_playable_without_good_touch():
    """Keep strict known playability when every retained identity is duplicated."""
    # An exactly identified R3 can be played on R2 despite its spare copy.
    projection = _project_card(
        grounded=30, supported=4, positive=4, public_trash=2,
        possible=30, absence=24,
    )
    view = SimpleNamespace(
        hand_card_ids=jnp.asarray([[[0]]], jnp.int8),
        semantic_identity_masks=jnp.asarray([[[4]]], jnp.uint32),
        card_notes=projection.replace(
            lanes=tuple(lane[:, 0] for lane in projection.lanes),
            ready_masks=projection.ready_masks[:, 0],
        ),
        public_fireworks=jnp.asarray([[2, 0, 0, 0, 0]], jnp.int8),
        public_discards=jnp.zeros((1, 25), jnp.int8),
    )
    reasons = play_semantics.play_reasons(view, jnp.asarray([[0]], jnp.int8))
    assert bool(reasons.known_playable[0, 0])
    assert not bool(reasons.good_touch_playable[0, 0])
    assert bool(reasons.direct[0, 0])


@pytest.mark.jax
def test_good_touch_requires_positive_and_useful_evidence_in_same_interpretation():
    """Keep unrelated positive and useful explanations from creating Good Touch."""
    first = _project_card(
        grounded=6, supported=4, positive=4, public_trash=2,
        possible=6, absence=0,
    )
    second = _project_card(
        grounded=6, supported=6, positive=0, public_trash=2,
        possible=6, absence=4,
    )
    # Positive R3 exists only in the first variant, where it was duplicated.
    projection = jax.tree.map(lambda left, right: jnp.concatenate(
        (left, right), axis=1
    ), first, second)
    view = SimpleNamespace(
        variant_active=jnp.asarray([[True, True]]),
        outer_observer=jnp.asarray([[0, 0]]), subject_player=jnp.asarray([[0, 0]]),
        literal_grounded_masks=jnp.full((1, 2, 1, 1), 6, jnp.uint32),
        literal_trash_masks=jnp.full((1, 2, 1, 1), 2, jnp.uint32),
        semantic_identity_masks=jnp.asarray([[[[4]], [[6]]]], jnp.uint32),
        card_notes=projection,
    )
    notes, _ = profiler_evidence.profile_card_notes(view)
    assert int(notes[0, 0, 0, hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    assert int(notes[0, 0, 0, hsm_types.CardNoteKind.DUPLICATED]) == 0
    identities = profiler_evidence.profile_note_identities(
        view, notes, jnp.zeros((1, 1, 1), jnp.uint32),
        literal_clued=jnp.ones((1, 1, 1), bool),
    )
    assert int(identities[0, 0, 0]) == 0
    # The other observer's absence cannot clear this observer's duplicate fact.
    view.outer_observer = jnp.asarray([[0, 1]])
    notes, _ = profiler_evidence.profile_card_notes(view)
    assert int(notes[0, 0, 0, hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    assert int(notes[0, 0, 0, hsm_types.CardNoteKind.DUPLICATED]) == 4
    identities = profiler_evidence.profile_note_identities(
        view, notes, jnp.zeros((1, 1, 1), jnp.uint32),
        literal_clued=jnp.ones((1, 1, 1), bool),
    )
    assert int(identities[0, 0, 0]) == 4


@pytest.mark.jax
@pytest.mark.parametrize("supported,expected", [(6 | (1 << 21), 1 << 21), (6, 4)])
def test_compact_note_prefers_supported_good_touch_then_duplicate(supported, expected):
    """Choose the preferred category when other supported categories compete.

    Args:
        supported: Retained R2/R3 possibilities, optionally including useful B2.
        expected: B2 Good Touch when available, otherwise the R3 duplicate.
    """
    # R2 is public Trash and R3 is duplicated. Both remain supported even when
    # useful B2 wins the note, so diagnostic-only exclusions cannot explain it.
    all_identities = 6 | (1 << 21)
    projection = _project_card(
        grounded=all_identities, supported=supported, positive=supported,
        public_trash=2, possible=all_identities, absence=1 << 21,
    )
    view = SimpleNamespace(
        variant_active=jnp.asarray([[True]]),
        outer_observer=jnp.asarray([[0]]), subject_player=jnp.asarray([[0]]),
        literal_grounded_masks=jnp.full((1, 1, 1, 1), all_identities, jnp.uint32),
        literal_trash_masks=jnp.full((1, 1, 1, 1), 2, jnp.uint32),
        semantic_identity_masks=jnp.full((1, 1, 1, 1), supported, jnp.uint32),
        card_notes=projection,
    )
    notes, _ = profiler_evidence.profile_card_notes(view)
    assert int(notes[0, 0, 0, hsm_types.CardNoteKind.TRASH]) == 2
    assert int(notes[0, 0, 0, hsm_types.CardNoteKind.DUPLICATED]) == 4
    identities = profiler_evidence.profile_note_identities(
        view, notes, jnp.zeros((1, 1, 1), jnp.uint32),
        literal_clued=jnp.ones((1, 1, 1), bool),
    )
    assert int(identities[0, 0, 0]) == expected


@pytest.mark.jax
def test_duplicate_filtered_good_touch_does_not_confirm_a_tentative_finesse():
    """Preserve competing clue explanations when useful R2 independently permits play."""
    machine, authority, state = test_finesse_resolution._independent_connection_boundary(
        hsm_types.RouteKind.PLAY
    )
    blue_two = 1 << 21
    # Alice's separate known B2 makes B2 redundant on her R2/B2 response card.
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 3].set(
            ((jnp.arange(25) == 1) | (jnp.arange(25) == 21)).astype(jnp.float32)
        ),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 3, 1].set(1),
    )
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 2:].set(0),
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(jnp.asarray([3, 2], jnp.int8)),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(
            jnp.asarray([2 | blue_two, blue_two], jnp.uint32)
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(31),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, :2].set(
            int(hsm_types.EvidenceKind.WEAK_POSITIVE)
        ),
    )
    before, _ = cases.project_views(
        state, authority, jnp.asarray([[7]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    notes, _ = cases.observer_card_notes(before, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)
    assert int(notes[0, 3, hsm_types.CardNoteKind.GOOD_TOUCH]) == 2
    after, update = cases.selected_turn(state, authority, 7, num_players=5)
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    views, _ = cases.project_views(
        update.next_state, after, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    notes, _ = cases.observer_card_notes(views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)


def _duplicate_ones_boundary():
    """Build two independently identified R1 copies before Alice removes hers.

    Returns:
        Machine, authority, and shared weak positive identity records.
    """
    # Weak positive identity evidence permits both copies without two useful charges.
    hands = {0: (0, 6, 11, 16, 21), 1: (0, 7, 12, 17, 22),
             2: (5, 8, 13, 18, 23)}
    authority = cases.authority_boundary(3, hands, fireworks=(0, 0, 0, 0, 0))
    authority = complete_deck(authority, hands)
    authority = authority.replace(info_tokens=authority.info_tokens.at[:, -1].set(0))
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(
            state.hand_card_ids[0, :2, 0]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(1),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(7),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, :2].set(
            int(hsm_types.EvidenceKind.WEAK_POSITIVE)
        ),
    )
    return machine, authority, state


@pytest.mark.jax
def test_retained_identity_marks_both_known_copies_duplicated():
    """Recognize both known copies after one loses its positive convention role."""
    # Alice still knows her R1 when its old positive role is retired.
    machine, authority, state = _duplicate_ones_boundary()
    state = state.replace(
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, 0].set(
            int(hsm_types.EvidenceKind.IDENTITY_ONLY)
        ),
    )
    views, _ = cases.project_views(
        state, authority, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )

    # Each owner can identify the other copy without using the target's meaning.
    for observer in range(3):
        notes, _ = cases.observer_card_notes(views, observer)
        for owner in (0, 1):
            assert int(notes[owner, 0, hsm_types.CardNoteKind.DUPLICATED]) == 1
            assert int(notes[owner, 0, hsm_types.CardNoteKind.GOOD_TOUCH]) == 0


@pytest.mark.jax
def test_literal_identity_marks_both_cross_hand_copies_duplicated():
    """Recognize public literal identities even outside the observer's joint frame."""
    # Both owners know R1 from literal clues; the unrelated Y2 keeps conventions active.
    machine, authority, state = _duplicate_ones_boundary()
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, :2, 0].set(
            jax.nn.one_hot(0, 25, dtype=jnp.float32)
        ),
    )
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(
            state.hand_card_ids[0, 0, 1]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(1 << 6),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 1].set(0),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, 0].set(
            int(hsm_types.EvidenceKind.IDENTITY_ONLY)
        ),
    )
    views, _ = cases.project_views(
        state, authority, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )

    # Changing the inspecting observer cannot hide an independently known copy.
    for observer in range(3):
        notes, _ = cases.observer_card_notes(views, observer)
        assert notes[:2, 0, hsm_types.CardNoteKind.DUPLICATED].tolist() == [1, 1]


@pytest.mark.jax
def test_target_visible_copy_cannot_certify_an_independent_duplicate():
    """Keep a donor uncertain when its identity depends on seeing the target."""
    # Alice can eliminate R2 only by seeing Bob's target and Cathy's other R2.
    hands = {0: (0, 6, 11, 16, 21), 1: (1, 7, 12, 17, 22),
             2: (1, 8, 13, 18, 23)}
    authority = cases.authority_boundary(3, hands, fireworks=(0, 0, 0, 0, 0))
    authority = complete_deck(authority, hands)
    red_options = (jnp.arange(25) < 2).astype(jnp.float32)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, :2, 0].set(red_options),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(
            state.hand_card_ids[0, 0, 1]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(1 << 6),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(7),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, 0].set(
            int(hsm_types.EvidenceKind.IDENTITY_ONLY)
        ),
    )
    views, _ = cases.project_views(
        state, authority, jnp.asarray([[0]]),
        machine.topology, all_outer=True,
        variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )

    # If Bob's target were R1, Alice could instead hold the remaining R2.
    notes, _ = cases.observer_card_notes(views, 0)
    assert int(notes[1, 0, hsm_types.CardNoteKind.GROUNDED]) == 3
    assert not int(notes[1, 0, hsm_types.CardNoteKind.DUPLICATED]) & 1


@pytest.mark.jax
def test_owner_count_knowledge_marks_both_copies_for_other_observers():
    """Keep Bob's own independent count knowledge when Alice inspects his cards."""
    # Bob's two red cards cannot be R1 because all R1 copies are publicly gone.
    hands = {0: (5, 6, 11, 16, 21), 1: (1, 1, 12, 17, 22),
             2: (10, 8, 13, 18, 23)}
    authority = cases.authority_boundary(3, hands, fireworks=(1, 0, 0, 0, 0))
    authority = authority.replace(
        discard_pile=authority.discard_pile.at[0, 0, 0, 0].set(2),
        card_knowledge=authority.card_knowledge.at[0, 1, :2].set(
            (jnp.arange(25) < 2).astype(jnp.float32)
        ),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(state.hand_card_ids[0, 0, 1]),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(1 << 6),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(7),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, 0].set(
            int(hsm_types.EvidenceKind.IDENTITY_ONLY)
        ),
    )
    views, _ = cases.project_views(
        state, authority, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )

    # Every inspecting observer preserves the same safe, owner-relative conclusion.
    for observer in range(3):
        notes, _ = cases.observer_card_notes(views, observer)
        assert notes[1, :2, hsm_types.CardNoteKind.GROUNDED].tolist() == [2, 2]
        assert notes[1, :2, hsm_types.CardNoteKind.DUPLICATED].tolist() == [2, 2]


@pytest.mark.jax
@pytest.mark.parametrize("established_role", [True, False], ids=["live-role", "identity-only"])
def test_retained_dead_alternative_preserves_only_an_established_live_supplier(established_role):
    """Keep the established R2 supplier without inventing a role from identity facts.

    Args:
        established_role: Whether Alice retains a strong positive convention role.
    """
    # Alice's old R1 possibility remains valid identity knowledge after R1 is played.
    hands = {0: (1, 6, 11, 16, 21), 1: (1, 7, 12, 17, 22),
             2: (5, 8, 13, 18, 23)}
    authority = cases.authority_boundary(3, hands, fireworks=(1, 0, 0, 0, 0))
    authority = complete_deck(authority, hands)
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    role = (hsm_types.EvidenceKind.STRONG_POSITIVE if established_role
            else hsm_types.EvidenceKind.IDENTITY_ONLY)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(
            state.hand_card_ids[0, :2, 0]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(
            jnp.asarray([3, 2], jnp.uint32)
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(7),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, :2].set(
            jnp.asarray([role, hsm_types.EvidenceKind.WEAK_POSITIVE], jnp.int8)
        ),
    )
    views, _ = cases.project_views(
        state, authority, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )

    # Only the established role guarantees R2; ordinary retained ambiguity does not.
    notes, _ = cases.observer_card_notes(views, 0)
    assert bool(int(notes[1, 0, hsm_types.CardNoteKind.DUPLICATED]) & 2) == established_role
    active = views.variant_active[0] & (views.outer_observer[0] == 0)
    assert bool(jnp.all(~active | (views.semantic_identity_masks[0, :, 0, 0] == 3)))


@pytest.mark.jax
def test_retired_route_alternative_does_not_guarantee_a_live_supplier():
    """Keep a folded retired explanation from certifying a duplicate elsewhere."""
    # Alice may retain dead R1 or a live R2 role in the same completed clue group.
    hands = {0: (1, 6, 11, 16, 21), 1: (1, 7, 12, 17, 22),
             2: (5, 8, 13, 18, 23)}
    authority = cases.authority_boundary(3, hands, fireworks=(1, 0, 0, 0, 0))
    authority = complete_deck(authority, hands)
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    state = state.replace(
        route_focus_card_id=state.route_focus_card_id.at[0, :2].set(
            state.hand_card_ids[0, 0, 0]
        ),
        route_identity_mask=state.route_identity_mask.at[0, :2].set(
            jnp.asarray([2, 1], jnp.uint32)
        ),
        route_final_kind=state.route_final_kind.at[0, :2].set(jnp.asarray([
            hsm_types.RouteKind.PLAY,
            int(hsm_types.RouteKind.PLAY) | hsm_types.ROUTE_IDENTITY_ONLY_FLAG,
        ], jnp.int8)),
        route_group_id=state.route_group_id.at[0, :2].set(0),
        route_variant_bits=state.route_variant_bits.at[0, :2].set(7),
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(
            state.hand_card_ids[0, 1, 0]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(2),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(7),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, 0].set(
            int(hsm_types.EvidenceKind.WEAK_POSITIVE)
        ),
    )
    views, _ = cases.project_views(
        state, authority, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )

    # Bob's R2 is useful when Alice follows the retained R1 explanation.
    notes, _ = cases.observer_card_notes(views, 0)
    assert int(notes[1, 0, hsm_types.CardNoteKind.DUPLICATED]) == 0
    active = views.variant_active[0] & (views.outer_observer[0] == 0)
    assert bool(jnp.all(~active | (views.semantic_identity_masks[0, :, 0, 0] == 3)))


@pytest.mark.jax
@pytest.mark.parametrize("identity,discarded", [(2, 1), (4, 0)], ids=["last-r3", "only-r5"])
def test_live_supplier_does_not_duplicate_the_last_remaining_physical_copy(identity, discarded):
    """Keep a possible last copy distinct from the donor's conditional live role.

    Args:
        identity: Red identity whose public remaining count is one.
        discarded: Copies publicly discarded before this boundary.
    """
    # Alice's source may still be dead R1 when her other card holds the last copy.
    hands = {0: (identity, 6, 11, 16, 21), 1: (5, 7, 12, 17, 22),
             2: (0, 8, 13, 18, 23)}
    authority = cases.authority_boundary(3, hands, fireworks=(1, 0, 0, 0, 0))
    authority = authority.replace(
        discard_pile=authority.discard_pile.at[0, 0, 0, identity].set(discarded),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(state.hand_card_ids[0, 0, 0]),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(1 | (1 << identity)),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(7),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, 0].set(
            int(hsm_types.EvidenceKind.STRONG_POSITIVE)
        ),
    )
    views, _ = cases.project_views(
        state, authority, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )

    # The source's useful meaning survives, but two physical copies cannot coexist.
    notes, _ = cases.observer_card_notes(views, 0)
    assert int(notes[0, 0, hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << identity
    assert int(notes[0, 1, hsm_types.CardNoteKind.GROUNDED]) & (1 << identity)
    assert not int(notes[0, 1, hsm_types.CardNoteKind.DUPLICATED]) & (1 << identity)


@pytest.mark.jax
def test_live_supplier_respects_a_retained_limit_on_shared_copies():
    """Preserve an absence witness when the donor and target cannot both be R3."""
    # Both R3 copies remain, but Alice learned that these slots share at most one.
    hands = {0: (2, 6, 11, 16, 21), 1: (5, 7, 12, 17, 22),
             2: (0, 8, 13, 18, 23)}
    authority = cases.authority_boundary(3, hands, fireworks=(1, 0, 0, 0, 0))
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(state.hand_card_ids[0, 0, 0]),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(5),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(7),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, 0].set(
            int(hsm_types.EvidenceKind.STRONG_POSITIVE)
        ),
    )
    state = identity_relationships.insert_count_limit(
        state, jnp.asarray([20]), jnp.asarray([1]), jnp.asarray([4], jnp.uint32),
        jnp.zeros((1, 3, 5), bool).at[0, 0, :2].set(True),
        jnp.ones((1, 3), jnp.int32), jnp.asarray([[True, False, False]]),
    )
    assert not bool(state.capacity_overflow[0])
    views, _ = cases.project_views(
        state, authority, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )

    # Giving the target R3 makes the source dead R1, so this is no duplication proof.
    notes, _ = cases.observer_card_notes(views, 0)
    assert int(notes[0, 0, hsm_types.CardNoteKind.GOOD_TOUCH]) == 4
    assert int(notes[0, 1, hsm_types.CardNoteKind.GROUNDED]) & 4
    assert not int(notes[0, 1, hsm_types.CardNoteKind.DUPLICATED]) & 4


@pytest.mark.jax
def test_live_supplier_respects_other_cards_joint_physical_copy_needs():
    """Keep a target useful when other uncertain cards need the remaining copy."""
    # Two R3 copies remain, but the last two uncertain slots already need one.
    hands = {0: (2, 5, 2, 4, 6), 1: (5, 7, 12, 17, 22),
             2: (0, 8, 13, 18, 23)}
    authority = cases.authority_boundary(3, hands, fireworks=(1, 0, 0, 0, 0))
    masks = jnp.asarray([5, 36, 20, 20, 64], jnp.uint32)
    knowledge = ((masks[:, None] & hsm_types.IDENTITY_BITS) != 0).astype(jnp.float32)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0].set(knowledge),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(state.hand_card_ids[0, 0, 0]),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(5),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(7),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, 0].set(
            int(hsm_types.EvidenceKind.STRONG_POSITIVE)
        ),
    )
    views, _ = cases.project_views(
        state, authority, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )

    # The target can be R3 only with the source at dead R1, not alongside live R3.
    notes, _ = cases.observer_card_notes(views, 0)
    assert int(notes[0, 0, hsm_types.CardNoteKind.GOOD_TOUCH]) == 4
    assert int(notes[0, 1, hsm_types.CardNoteKind.GROUNDED]) == 36
    assert not int(notes[0, 1, hsm_types.CardNoteKind.DUPLICATED]) & 4


@pytest.mark.jax
@pytest.mark.parametrize("action", [0, 5], ids=["discard", "successful_play"])
def test_other_copy_removal_restores_usefulness_or_makes_public_trash(action):
    """Recover GT after a discard, but permanently retire it after successful play.

    Args:
        action: Alice's actual discard or play of the independently supported R1.
    """
    machine, authority, state = _duplicate_ones_boundary()
    before, _ = cases.project_views(
        state, authority, jnp.asarray([[action]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    notes, _ = cases.observer_card_notes(before, 1)
    assert int(notes[1, 0, hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    assert int(notes[1, 0, hsm_types.CardNoteKind.DUPLICATED]) == 1
    # The physical transition removes exactly the source, preserving Bob's stable ID.
    bob_card = state.hand_card_ids[0, 1, 0]
    after, update = cases.selected_turn(state, authority, action, num_players=3)
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    assert int(update.next_state.hand_card_ids[0, 1, 0]) == int(bob_card)
    views, _ = cases.project_views(
        update.next_state, after, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    notes, _ = cases.observer_card_notes(views, 1)
    assert int(notes[1, 0, hsm_types.CardNoteKind.DUPLICATED]) == 0
    assert int(notes[1, 0, hsm_types.CardNoteKind.GOOD_TOUCH]) == (1 if action == 0 else 0)
    assert bool(int(notes[1, 0, hsm_types.CardNoteKind.TRASH]) & 1) == (action == 5)
    active = views.variant_active[0] & (views.outer_observer[0] == 1)
    assert bool(jnp.all(~active | (views.semantic_identity_masks[0, :, 1, 0] == 1)))
