# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check the identities learned from safe, ordered Prompt responses."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler.runtime import BoundaryRuntime
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.hsm_profiler import profiler_test_support


@pytest.mark.jax
def test_seed_two_yellow_clue_does_not_invent_a_higher_prompt():
    """Keep Emily's supported Y3 connection without adding an unsupported Y4."""
    # Replay the earliest approved boundary where the established yellow
    # connection must not be extended using an unrelated positive possibility.
    config = dataclasses.replace(
        profiler_test_support.boundary_config(num_players=5), seed=2
    )
    runtime = BoundaryRuntime(config, measure=False)
    for action_id in (9, 4, 13, 14):
        runtime.advance(action_id)
    report = runtime.inspect()
    assert report.snapshot["observer_seat"] == 4

    # Use the display label only to locate the clue; its meaning and route
    # assertions come directly from the canonical semantic snapshot.
    action_id = next(
        row["action_id"] for row in report.actions
        if row["description"] == "Clue Yellow to Bob"
    )
    clue = next(
        row for row in report.snapshot["actions"] if row["action_id"] == action_id
    )
    assert action_id == 14
    assert clue["legal"] is True
    assert clue["meaning_identities"]["delayed_play"] == ["Y3"]
    assert clue["prompt_route"] is False
    assert not report.existing_capacity_overflow


@pytest.mark.jax
def test_seed_two_prompt_identifies_bobs_yellow_cards():
    """Identify Bob's current Y3 prompt and the remaining protected Y5."""
    # Replay the real clue and the two intervening actions before Bob responds.
    config = dataclasses.replace(
        profiler_test_support.boundary_config(num_players=5), seed=2
    )
    runtime = BoundaryRuntime(config, measure=False)
    prefix = (9, 4, 13, 14, 7, 26, 7, 37, 26, 5, 4, 26, 6, 9, 1, 5)
    for action_id in prefix:
        runtime.advance(action_id)

    # The leftmost eligible yellow must play safely before Emily's yellow four.
    report = runtime.inspect()
    assert report.snapshot["observer_seat"] == 1
    cards = next(hand["cards"] for hand in report.snapshot["hands"] if hand["seat"] == 1)
    assert cards[2]["meanings"]["good_touch"] == ["Y3"]
    assert cards[1]["meanings"]["good_touch"] == ["Y5"]
    assert cards[2]["ready"]["prompt"] == ["Y3"]
    assert not report.existing_capacity_overflow


@pytest.mark.jax
def test_giver_cannot_skip_an_unsafe_yellow_prompt_candidate():
    """Reject a Y4 clue when the supplier would try a yellow five first."""
    # Bob knows only yellow, so Alice cannot silently skip his leftmost Y5.
    authority = semantic_test_fixtures.authority_boundary(
        3,
        {0: (0, 10, 15, 20, 11), 1: (7, 9, 1, 12, 16),
         2: (8, 2, 13, 17, 21)},
        fireworks=(0, 2, 0, 0, 0),
    )
    authority = semantic_test_fixtures.after_clue(
        authority, target=1, color=1, next_player=0
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)

    # Alice's yellow clue to Emily has no safe connector and no Save meaning.
    result = jax.jit(machine.evaluate_actions)(
        state, authority, jnp.asarray([[16]]), jnp.asarray([[True]])
    )
    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[True]]
    assert result.capacity_overflow.tolist() == [[False]]


def _split_positive_prompt_boundary(source):
    """Arrange a clued W2/B2 whose positive evidence supplies a new Prompt.

    Args:
        source: Whether the earlier evidence is a Save or a weak Good Touch.

    Returns:
        The HSM, authority, and retained state before Alice's white clue.
    """
    # Only white has reached one, so Cathy's two is not yet known playable.
    authority = semantic_test_fixtures.authority_boundary(
        3, {0: (0, 5, 10, 15, 20), 1: (17, 3, 8, 13, 23),
            2: (4, 16, 9, 14, 24)},
        fireworks=(0, 0, 0, 1, 0),
    )
    authority = semantic_test_fixtures.after_clue(
        authority, target=2, rank=1, next_player=0,
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    supplier = state.hand_card_ids[0, 2, 1]
    pair = (1 << 16) | (1 << 21)

    # Store exactly one positive source; the Save case has no Good Touch record
    # and the weak-touch case has no Route or distinct useful-copy commitment.
    if source == "save":
        state = state.replace(
            route_variant_bits=state.route_variant_bits.at[0, 0].set(7),
            route_group_id=state.route_group_id.at[0, 0].set(0),
            route_focus_card_id=state.route_focus_card_id.at[0, 0].set(supplier),
            route_identity_mask=state.route_identity_mask.at[0, 0].set(pair),
            route_final_kind=state.route_final_kind.at[0, 0].set(
                int(hsm_types.RouteKind.SAVE) | hsm_types.SAVE_TWO_FLAG
            ),
        )
    else:
        state = state.replace(
            good_touch_card_id=state.good_touch_card_id.at[0, 0].set(supplier),
            good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(pair),
            good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(7),
            good_touch_evidence_kind=(
                state.good_touch_evidence_kind.at[0, 0].set(int(hsm_types.EvidenceKind.WEAK_POSITIVE))
            ),
        )
    return machine, authority, state


def _persist_supplier_identity_split(state):
    """Store Cathy's W2 and B2 alternatives as separate observer rows.

    Args:
        state: Three-player fixture with one original interpretation per seat.

    Returns:
        The same evidence shared by two guarded Cathy interpretations.
    """
    # Copy the owner's full original hand restriction before narrowing only
    # the supplier. Other observers and inactive evidence remain unchanged.
    guards = state.variant_guard_masks.at[0, 3].set(state.variant_guard_masks[0, 2])
    guards = guards.at[0, 2, 1].set(1 << 16).at[0, 3, 1].set(1 << 21)
    touch_membership = state.good_touch_variant_bits
    route_membership = state.route_variant_bits
    return state.replace(
        variant_outer=state.variant_outer.at[0, 3].set(2),
        variant_guard_masks=guards,
        good_touch_variant_bits=touch_membership | jnp.where(
            (touch_membership & 4) != 0, jnp.uint32(8), jnp.uint32(0)
        ),
        route_variant_bits=route_membership | jnp.where(
            (route_membership & 4) != 0, jnp.uint32(8), jnp.uint32(0)
        ),
    )


def _assert_stored_supplier_alternatives(machine, state, owner_view):
    """Check that both stored supplier interpretations survive projection.

    Args:
        machine: Three-player HSM sharing the fixture's hand layout.
        state: Retained W2 and B2 supplier interpretations.
        owner_view: Authority boundary with the supplier's owner acting.
    """
    # Project the original stored rows before the new clue can narrow them.
    views, _ = semantic_test_fixtures.project_views(
        state, owner_view, jnp.asarray([[6]]), machine.topology,
        all_outer=True, variant_limit=4,
    )
    assert views.variant_active[0, 2:4].tolist() == [True, True]
    assert views.semantic_identity_masks[0, 2:4, 2, 1].tolist() == [1 << 16, 1 << 21]
    assert not bool(jnp.any(views.capacity_overflow))


@pytest.mark.jax
@pytest.mark.parametrize("source", ("save", "weak_good_touch"))
@pytest.mark.parametrize("persisted", (False, True), ids=("joint", "stored-split"))
def test_split_positive_clued_connector_receives_prompt_before_finesse(source, persisted):
    """Use the clued W2 possibility before inventing a blind W2 response.

    Args:
        source: The supplier's sole retained positive evidence kind.
        persisted: Whether W2 and B2 already occupy separate stored variants.
    """
    machine, authority, state = _split_positive_prompt_boundary(source)
    if persisted:
        state = _persist_supplier_identity_split(state)
    profile = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )
    # From Cathy's own view, B2 remains possible and prevents established Play.
    owner_view = authority.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
    if persisted:
        _assert_stored_supplier_alternatives(machine, state, owner_view)
    before = profile(
        state, owner_view, jnp.asarray([[6]]), jnp.asarray([[True]]), machine.topology,
    )
    original = before.evidence.card_note_masks[0, 2, 1]
    save, touch = hsm_types.CardNoteKind.TWO_SAVE, hsm_types.CardNoteKind.GOOD_TOUCH
    expected = (1 << 16) | (1 << 21)
    assert int(original[save if source == "save" else touch]) == expected
    assert int(original[touch if source == "save" else save]) == 0
    assert int(original[hsm_types.CardNoteKind.PLAY]) == 0
    assert before.result.follows.tolist() == [[False]]
    assert before.result.capacity_overflow.tolist() == [[False]]

    # Alice sees the real W2 and can prove the connection. The owner's B2
    # alternative cannot replace that clued supplier with an unclued finesse.
    classification = profile(
        state, authority, jnp.asarray([[13]]), jnp.asarray([[True]]), machine.topology,
    )
    assert classification.result.follows.tolist() == [[True]]
    assert classification.evidence.prompt_route.tolist() == [[True]]
    assert classification.evidence.finesse_route.tolist() == [[False]]
    after, update = semantic_test_fixtures.selected_turn(
        state, authority, 13, num_players=3,
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    owner_view = after.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
    retained = profile(
        update.next_state, owner_view, jnp.asarray([[6]]), jnp.asarray([[True]]),
        machine.topology,
    )
    notes = retained.evidence.card_note_masks[0]
    assert int(notes[1, 0, hsm_types.CardNoteKind.PLAY]) & (1 << 17)
    assert int(notes[2, 1, hsm_types.CardNoteKind.PROMPT]) & (1 << 16)
    assert not bool(jnp.any(notes[2, :, hsm_types.CardNoteKind.FINESSE] & (1 << 16)))
    assert not bool(jnp.any(retained.evidence.ready_masks[0, 2, :, 2] & (1 << 16)))
    assert retained.result.capacity_overflow.tolist() == [[False]]


def _duplicate_positive_prompt_boundary():
    """Add a second weakly supported W2 before evaluating the connection.

    Returns:
        The HSM, authority, and two weak positive records on clued cards.
    """
    # Alice's exact positive W2 makes Cathy's W2 possibility Duplicated,
    # while Cathy's B2 alternative remains independently useful.
    authority = semantic_test_fixtures.authority_boundary(
        3, {0: (0, 5, 10, 16, 20), 1: (17, 3, 8, 13, 23),
            2: (4, 16, 9, 14, 24)},
        fireworks=(0, 0, 0, 1, 0),
    )
    authority = semantic_test_fixtures.after_clue(
        authority, target=2, rank=1, next_player=0,
    )
    authority = semantic_test_fixtures.after_clue(
        authority, target=0, rank=1, next_player=0,
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    cards = jnp.stack((state.hand_card_ids[0, 2, 1], state.hand_card_ids[0, 0, 3]))
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(cards),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(
            jnp.asarray([(1 << 16) | (1 << 21), 1 << 16], jnp.uint32)
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(7),
        good_touch_evidence_kind=(
            state.good_touch_evidence_kind.at[0, :2].set(int(hsm_types.EvidenceKind.WEAK_POSITIVE))
        ),
    )
    return machine, authority, state


@pytest.mark.jax
def test_duplicated_identity_keeps_positive_connector_before_blind_fallback():
    """Retain clued W2 evidence despite duplication without inventing a finesse."""
    machine, authority, state = _duplicate_positive_prompt_boundary()
    profile = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )
    owner_view = authority.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
    before = profile(
        state, owner_view, jnp.asarray([[6]]), jnp.asarray([[True]]), machine.topology,
    )
    original = before.evidence.card_note_masks[0, 2, 1]
    assert int(original[hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 21
    assert int(original[hsm_types.CardNoteKind.DUPLICATED]) == 1 << 16
    assert int(original[hsm_types.CardNoteKind.TRASH]) == 0
    assert before.result.capacity_overflow.tolist() == [[False]]

    # More than one eligible clued owner can prevent a unique giver proof.
    # That ambiguity still cannot authorize an otherwise unsupported blind W2.
    classification = profile(
        state, authority, jnp.asarray([[13]]), jnp.asarray([[True]]), machine.topology,
    )
    assert classification.evidence.finesse_route.tolist() == [[False]]
    after, update = semantic_test_fixtures.selected_turn(
        state, authority, 13, num_players=3,
    )
    assert update.follows.tolist() == classification.result.follows[:, 0].tolist()
    assert update.violations.tolist() == classification.result.violations[:, 0].tolist()
    assert update.capacity_overflow.tolist() == [False]
    owner_view = after.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
    retained = profile(
        update.next_state, owner_view, jnp.asarray([[6]]), jnp.asarray([[True]]),
        machine.topology,
    )
    notes = retained.evidence.card_note_masks[0]
    assert int(notes[2, 1, hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 21
    assert int(notes[2, 1, hsm_types.CardNoteKind.DUPLICATED]) == 1 << 16
    assert int(notes[2, 1, hsm_types.CardNoteKind.TRASH]) == 0
    assert not bool(jnp.any(notes[:, :, hsm_types.CardNoteKind.FINESSE] & (1 << 16)))
    assert not bool(jnp.any(retained.evidence.ready_masks[0, :, :, 2] & (1 << 16)))
    assert retained.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize("crossed_colours", (False, True))
def test_prompt_prefix_plays_enable_later_colour_prerequisites(crossed_colours):
    """Accept a later prefix only when the earlier one advances its colour.

    Args:
        crossed_colours: Whether G3 incorrectly depends on the earlier B2 play.
    """
    # Bob's rank clues leave both colours possible at each prerequisite rank.
    machine, authority, state = _multistage_prompt_boundary(1, False)
    if crossed_colours:
        authority = authority.replace(
            player_hands=authority.player_hands.at[0, 1, 1].set(
                semantic_test_fixtures.card(12)
            )
        )

    # The first prompt also plays B2, making B3 safe before the later R3.
    result = jax.jit(machine.evaluate_actions)(
        state, authority, jnp.asarray([[15]]), jnp.asarray([[True]])
    )
    assert result.follows.tolist() == [[not crossed_colours]]
    assert result.violations.tolist() == [[crossed_colours]]
    assert result.capacity_overflow.tolist() == [[False]]


def _multistage_prompt_boundary(green_height, extra_prefix):
    """Arrange saved rank clues before a two-stage red connection.

    Args:
        green_height: Green's public stack, controlling the prefix's ambiguity.
        extra_prefix: Whether a second incidental rank-two card precedes R2.

    Returns:
        The HSM, authority boundary, and earlier clues' broad Good Touch facts.
    """
    # Alice can see the safe sequence, while Bob initially knows only ranks.
    authority = semantic_test_fixtures.authority_boundary(
        3,
        {0: (5, 10, 15, 20, 11), 1: (2, 22, 1, 21, 11 if extra_prefix else 8),
         2: (6, 12, 16, 23, 3)},
        fireworks=(1, 0, green_height, 0, 1),
    )
    for rank in (1, 2):
        authority = semantic_test_fixtures.after_clue(
            authority, target=1, rank=rank, next_player=0
        )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    # Initialization has no clue history; retain the earlier clues' broad promises.
    count = 5 if extra_prefix else 4
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, :count].set(
            state.hand_card_ids[0, 1, :count]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :count].set(
            hsm_types.FULL_IDENTITY_MASK
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :count].set(7),
    )
    return machine, authority, state


@pytest.mark.jax
@pytest.mark.parametrize("green_height,extra_prefix", ((0, False), (1, False), (1, True)))
def test_supplier_keeps_safe_multistage_prompt_alternatives(green_height, extra_prefix):
    """Keep safe prefix alternatives when another colour can also advance.

    Args:
        green_height: Green's public stack, controlling the prefix's ambiguity.
        extra_prefix: Whether two prefix cards jointly establish both colours.
    """
    # Complete the actual red clue before inspecting its prompted supplier.
    machine, authority, state = _multistage_prompt_boundary(green_height, extra_prefix)
    after, update = semantic_test_fixtures.selected_turn(
        state, authority, 15, num_players=3
    )
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    assert int(jnp.argmax(after.cur_player_idx[0])) == 1

    # Bob's own view must retain the complete blue-prefix interpretation.
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        update.next_state, after, jnp.asarray([[8]]), jnp.asarray([[True]]),
        topology=machine.topology,
    )
    good_touch = int(hsm_types.CardNoteKind.GOOD_TOUCH)
    notes = profiled.evidence.card_note_masks[0, 1, :, good_touch]
    assert not bool(jnp.any(profiled.result.capacity_overflow))
    assert int(notes[3]) & (1 << 21)
    assert int(notes[1]) & (1 << 22)


def _clue_conditioned_supplier_boundary(color, giver, compatible):
    """Arrange an old rank-two candidate beside a new color-three focus.

    Args:
        color: Color shared by the new clue and its blind connector.
        giver: Physical giver seat; the other two roles follow cyclically.
        compatible: Whether the old rank-two card receives the new color clue.

    Returns:
        The authority boundary and recipient seat before the color clue.
    """
    # The recipient's old two initially allows every color. Its new negative
    # information must remove it before choosing between Prompt and Finesse.
    hands = (
        (5, 10, 15, 20, 8),
        (7, 11, 16, 21, 1),
        (1 if compatible else 11, 8, 17, 23, 2),
    )
    before = semantic_test_fixtures.authority_boundary(
        3,
        {
            (giver + role) % 3: tuple(
                ((identity // 5 + color) % 5) * 5 + identity % 5
                for identity in hand
            )
            for role, hand in enumerate(hands)
        },
        fireworks=tuple(int(index == color) for index in range(5)),
    )
    recipient = (giver + 2) % 3
    return semantic_test_fixtures.after_clue(
        before, target=recipient, rank=1, next_player=giver
    ), recipient


@pytest.fixture(scope="module")
def supplier_clue_operations():
    """Share compiled public operations across color and seat rotations.

    Returns:
        The initializer and profiled classifier for the three-player cases.
    """
    # Share the same compiled shapes while the cases rotate colours and seats.
    topology = game_topology.Topology.standard(3)
    machine = h_group.HSM(topology)
    return jax.jit(machine.initialize), jax.jit(
        lambda state, boundary, actions: semantic_model.evaluate_actions_profiled(
            state, boundary, actions, jnp.ones_like(actions, dtype=jnp.bool_),
            topology,
        )
    )


@pytest.mark.jax
@pytest.mark.parametrize("color,giver", ((0, 0), (3, 1)))
@pytest.mark.parametrize("compatible", (False, True))
def test_new_clue_conditions_supplier_before_prompt_precedence(
    supplier_clue_operations, color, giver, compatible,
):
    """Exclude an untouched supplier while retaining a compatible Prompt.

    Args:
        supplier_clue_operations: Shared compiled public HSM operations.
        color: Rotated clue color.
        giver: Rotated giver seat.
        compatible: Whether the old candidate still matches the new clue.
    """
    initialize, profile = supplier_clue_operations
    before, recipient = _clue_conditioned_supplier_boundary(color, giver, compatible)
    state = initialize(before)
    clue = 15 + color
    classification = profile(state, before, jnp.asarray([[clue]]))
    assert classification.result.follows.tolist() == [[True]]
    assert classification.evidence.prompt_route.tolist() == [[compatible]]
    assert classification.evidence.finesse_route.tolist() == [[not compatible]]

    # Apply the real clue, then inspect the recipient's own modeled knowledge.
    after, update = semantic_test_fixtures.selected_turn(
        state, before, clue, num_players=3
    )
    assert update.follows.tolist() == [True]
    assert not bool(jnp.any(update.capacity_overflow))
    own_view = after.replace(
        cur_player_idx=jnp.zeros_like(after.cur_player_idx).at[0, recipient].set(1)
    )
    observed = profile(update.next_state, own_view, jnp.asarray([[9]]))
    notes = observed.evidence.card_note_masks[0, recipient]
    assert not bool(jnp.any(observed.result.capacity_overflow))
    assert int(notes[4, hsm_types.CardNoteKind.GOOD_TOUCH]) & (1 << (color * 5 + 2))
    assert int(notes[4, hsm_types.CardNoteKind.PLAY]) & (1 << (color * 5 + 2))
    prompted_two = int(notes[0, hsm_types.CardNoteKind.PROMPT]) & (1 << (color * 5 + 1))
    assert bool(prompted_two) == compatible
