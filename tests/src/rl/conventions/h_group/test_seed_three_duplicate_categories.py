# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep the agreed duplicate meanings in the complete seed-three example."""

import pytest
import jax
import jax.numpy as jnp

from hanabi_live.profiler_notes import format_card_note
from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import configuration
from rl.hsm_profiler import runtime as runtime_lib
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases


PREFIX = (43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13, 7, 7)
_profile = jax.jit(semantic_model.evaluate_actions_profiled, static_argnames=("topology",))


def _boundary_eighteen():
    """Replay the exact accepted prefix from the motivating game.

    Returns:
        The production runtime immediately before Donald's rank-three clue.
    """
    # Actual selected updates establish every earlier meaning and stable card.
    runtime = runtime_lib.BoundaryRuntime(configuration.parse_args(
        ["--inspect-boundary", "--num-players", "5", "--seed", "3"]
    ), measure=False)
    for action in PREFIX:
        runtime.advance(action)
    return runtime


@pytest.mark.jax
def test_rank_three_clue_keeps_duplicate_identity_and_cathys_compact_note():
    """Separate duplicate R3 from public Trash without erasing Cathy's Play."""
    runtime = _boundary_eighteen()
    # The clue touches both Bob's side cards while his W3 is the focus.
    assert runtime.advance(40) == {"follows": True, "violations": False}
    snapshot = runtime.snapshot()
    assert snapshot["board"]["fireworks"] == {"R": 2, "Y": 0, "G": 1, "W": 1, "B": 1}
    bob = snapshot["hands"][1]["cards"]
    assert [bob[slot]["physical_identity"] for slot in (0, 1, 3)] == ["W3", "B3", "R3"]
    for slot in (1, 3):
        card = bob[slot]
        assert card["grounded"] == ["R3", "G3", "W3", "B3"]
        assert card["meanings"]["good_touch"] == ["G3", "W3", "B3"]
        assert card["meanings"]["duplicated"] == ["R3"]

    # Cathy's independent R3 inference controls her permission and compact note;
    # her broader grounded R2 diagnostic cannot enter the note's identity set.
    cathy = snapshot["hands"][2]["cards"][2]
    assert cathy["physical_identity"] == "R3"
    assert cathy["grounded"] == ["R2", "R3", "R4", "R5"]
    assert {name: cathy["meanings"][name] for name in (
        "good_touch", "play", "duplicated", "trash"
    )} == {"good_touch": [], "play": ["R3"], "duplicated": ["R3"], "trash": ["R2"]}
    assert cathy["ready"]["play"] == ["R3"]
    assert cathy["known_trash"]
    assert cathy["note_identities"] == ["R3"]
    assert format_card_note(cathy) == "[trash][r3]"


@pytest.mark.jax
def test_rank_three_focus_keeps_established_white_play_and_blue_save():
    """Keep Emily's independent playable alternatives and the two focus meanings."""
    runtime = _boundary_eighteen()
    snapshot = runtime.snapshot()
    # Both Emily identities are already playable; the clue reuses her established
    # play rather than inventing a Prompt to identify which color she holds.
    emily = snapshot["hands"][4]["cards"][1]
    assert emily["physical_identity"] == "W2"
    assert emily["meanings"]["good_touch"] == ["W2", "B2"]
    cathy = snapshot["hands"][2]["cards"]
    assert [cathy[slot]["physical_identity"] for slot in (1, 0)] == ["Y2", "G2"]
    clue = snapshot["actions"][40]
    assert clue["follows"] and not clue["violations"]
    assert not clue["prompt_route"] and not clue["finesse_route"]
    assert clue["meaning_identities"] == {"delayed_play": ["W3"], "critical_save": ["B3"]}


@pytest.mark.jax
@pytest.mark.parametrize("yellow_height", (0, 1), ids=("missing-yellow-one", "yellow-one-played"))
def test_yellow_three_requires_its_missing_one_before_the_known_two(yellow_height):
    """Reject a delayed three when its known two lacks the earlier prerequisite.

    Args:
        yellow_height: Whether the public stack already supplies the missing Y1.
    """
    # Only Cathy's known Y2 can connect Bob's Y3; no hand contains a hidden Y1.
    authority = cases.authority_boundary(
        3, {0: (0, 10, 15, 20, 3), 1: (7, 2, 12, 17, 22),
            2: (6, 4, 9, 14, 19)}, fireworks=(0, yellow_height, 0, 0, 0),
    )
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 2, 0].set(jax.nn.one_hot(6, 25)),
        ranks_revealed=authority.ranks_revealed.at[0, 2, 0, 1].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    result = _profile(machine.initialize(authority), authority,
                      jnp.asarray([[11]]), jnp.asarray([[True]]), machine.topology)
    assert result.result.capacity_overflow.tolist() == [[False]]
    assert result.result.follows.tolist() == [[bool(yellow_height)]]
    assert result.result.violations.tolist() == [[not bool(yellow_height)]]
    assert int(result.evidence.meaning_identities.delayed_play[0, 0]) == (
        1 << 7 if yellow_height else 0
    )


@pytest.mark.jax
@pytest.mark.parametrize("green_first", (False, True), ids=("unsafe-yellow-first", "green-first"))
def test_green_three_prompt_respects_the_earlier_rank_two_candidate(green_first):
    """Allow the green connection only when no unsafe yellow attempt precedes it.

    Args:
        green_first: Whether G2 occupies the earlier Prompt attempt position.
    """
    # The two cards retain identical rank-two knowledge; only their order changes.
    pair = (6, 11) if green_first else (11, 6)
    authority = cases.authority_boundary(
        3, {0: (0, 10, 15, 20, 3), 1: (12, 2, 7, 17, 22),
            2: (*pair, 4, 9, 19)}, fireworks=(0, 0, 1, 0, 0),
    )
    authority = cases.after_clue(authority, target=2, rank=1, next_player=0)
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(state.hand_card_ids[0, 2, :2]),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set((1 << 6) | (1 << 11)),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(7),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, :2].set(
            int(hsm_types.EvidenceKind.WEAK_POSITIVE)
        ),
    )
    result = _profile(state, authority, jnp.asarray([[12]]),
                      jnp.asarray([[True]]), machine.topology)
    assert result.result.capacity_overflow.tolist() == [[False]]
    assert result.result.follows.tolist() == [[green_first]]
    assert result.result.violations.tolist() == [[not green_first]]
    assert result.evidence.prompt_route.tolist() == [[green_first]]
    assert int(result.evidence.meaning_identities.delayed_play[0, 0]) == (
        1 << 12 if green_first else 0
    )


def _duplicate_giver_boundary(certain, strong_role=False):
    """Place an uncertain hidden two beside an independently supported red copy.

    Args:
        certain: Whether Alice independently knows her card is B2.
        strong_role: Whether Alice has an established strong positive role.

    Returns:
        Machine, authority, and independent positive evidence for both cards.
    """
    # Red has not started, while blue two is playable. Cathy's R2 establishes
    # duplication without revealing the identity of Alice's own R2/B2 card.
    authority = cases.authority_boundary(
        3, {0: (21, 0, 10, 15, 3), 1: (22, 2, 7, 12, 17),
            2: (1, 4, 9, 14, 19)}, fireworks=(0, 0, 0, 0, 1),
    )
    pair = 1 << 21 if certain else (1 << 1) | (1 << 21)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
            ((jnp.uint32(pair) >> jnp.arange(25, dtype=jnp.uint32)) & 1).astype(jnp.float32)
        ).at[0, 2, 0].set(jax.nn.one_hot(1, 25)),
        ranks_revealed=authority.ranks_revealed.at[0, (0, 2), 0, 1].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(
            state.hand_card_ids[0, jnp.asarray([0, 2]), 0]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(
            jnp.asarray([pair, 1 << 1], jnp.uint32)
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(7),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, :2].set(
            int(hsm_types.EvidenceKind.WEAK_POSITIVE)
        ),
    )
    # Even a strong role must retain R2 when that duplicated identity is live.
    if strong_role:
        state = state.replace(good_touch_evidence_kind=state.good_touch_evidence_kind.at[
            0, 0
        ].set(int(hsm_types.EvidenceKind.STRONG_POSITIVE)))
    return machine, authority, state


@pytest.mark.jax
@pytest.mark.parametrize(
    "certain,strong_role", ((False, False), (False, True), (True, False)),
    ids=("ambiguous-duplicate", "strong-ambiguous-duplicate", "independent-blue-two"),
)
def test_playable_good_touch_does_not_supply_a_hidden_connector_guarantee(
    certain, strong_role,
):
    """Permit Alice's Good Touch play without pretending she guarantees blue two.

    Args:
        certain: Whether an independent identity restriction establishes B2.
        strong_role: Whether the ambiguous card has a strong positive role.
    """
    machine, authority, state = _duplicate_giver_boundary(certain, strong_role)
    result = _profile(state, authority, jnp.asarray([[5, 14]]),
                      jnp.asarray([[True, True]]), machine.topology)
    assert result.result.capacity_overflow.tolist() == [[False, False]]
    # The same production classification permits the play in either case, but
    # a blue-three clue needs the stronger independently known connector.
    notes = result.evidence.card_note_masks[0, 0, 0]
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 21
    assert int(notes[hsm_types.CardNoteKind.DUPLICATED]) == (0 if certain else 1 << 1)
    assert result.result.follows.tolist() == [[True, certain]]
    assert result.result.violations.tolist() == [[False, not certain]]
    assert result.evidence.good_touch_playable.tolist() == [[True, False]]
    assert int(result.evidence.meaning_identities.delayed_play[0, 1]) == (
        1 << 22 if certain else 0
    )


def _mixed_discard_boundary(duplicate_slot, finesse):
    """Arrange known duplicate and public-trash cards with an optional obligation.

    Args:
        duplicate_slot: Position of R2 beside an already played R1.
        finesse: Whether a required B2 response overrides ordinary actions.

    Returns:
        Machine, authority, and independently supported duplicate state.
    """
    # Reverse the two expendable cards without changing the reason either can
    # be discarded. Blue two supplies a separate ready finesse when requested.
    first = (1, 0) if duplicate_slot == 0 else (0, 1)
    authority = cases.authority_boundary(
        3, {0: (*first, 21, 10, 15), 1: (22, 2, 7, 12, 17),
            2: (1, 4, 9, 14, 19)}, fireworks=(1, 0, 0, 0, 1),
    )
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, :3].set(
            jax.nn.one_hot(jnp.asarray([*first, 21]), 25)
        ).at[0, 2, 0].set(jax.nn.one_hot(1, 25)),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(jnp.asarray([
            state.hand_card_ids[0, 0, duplicate_slot], state.hand_card_ids[0, 2, 0]
        ])),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(2),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(7),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, :2].set(
            int(hsm_types.EvidenceKind.WEAK_POSITIVE)
        ),
    )
    if finesse:
        state = _require_blue_two(state)
    return machine, authority, state


def _require_blue_two(state):
    """Add a ready blue-two response through the original route representation.

    Args:
        state: Three-player state with B2 in Alice's slot two and Bob's B3 focus.

    Returns:
        The same state carrying that independent required Finesse.
    """
    # One complete route prescribes the visible focus's original blue supplier.
    return candidate_storage.update(state,
        route_variant_bits=state.route_variant_bits.at[0, 0].set(7),
        route_group_id=state.route_group_id.at[0, 0].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(state.hand_card_ids[0, 1, 0]),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 22),
        route_final_kind=state.route_final_kind.at[0, 0].set(hsm_types.RouteKind.PLAY),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(1),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 0, 0, 0].set(
            state.hand_card_ids[0, 0, 2]
        ),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[0, 0, 0].set(1 << 21),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(hsm_types.RouteKind.FINESSE),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 0, 0].set(0),
    )


@pytest.mark.jax
@pytest.mark.parametrize("duplicate_slot,finesse", ((0, False), (1, False), (0, True)))
def test_duplicate_and_trash_are_independent_below_required_finesse(duplicate_slot, finesse):
    """Allow either discard independently while preserving required Finesse.

    Args:
        duplicate_slot: Whether the duplicate or public-trash card comes first.
        finesse: Whether Alice must answer the independent B2 Finesse instead.
    """
    machine, authority, state = _mixed_discard_boundary(duplicate_slot, finesse)
    result = _profile(state, authority, jnp.asarray([[0, 1, 5 + duplicate_slot, 7]]),
                      jnp.asarray([[True] * 4]), machine.topology)
    assert result.result.capacity_overflow.tolist() == [[False] * 4]
    # Known discardability remains factual even when the response obligation
    # prevents its use. The retained R2 can otherwise also be played safely.
    assert result.evidence.known_trash.tolist() == [[True, True, False, False]]
    assert result.result.follows.tolist() == [[not finesse, not finesse, not finesse, True]]
    notes = result.evidence.card_note_masks[0, 0]
    assert int(notes[duplicate_slot, hsm_types.CardNoteKind.DUPLICATED]) == 2
    assert int(notes[1 - duplicate_slot, hsm_types.CardNoteKind.TRASH]) == 1


@pytest.mark.jax
def test_save_exception_allows_a_foreseeable_duplicate_side_card_misplay():
    """Preserve a necessary Save even when its duplicate side touch may misplay."""
    machine, authority, _ = cases.double_chop_twos()
    # Cathy's side card has negative information leaving R2/B2. Alice sees its
    # actual R2 beside Bob's known R2, while only B2 will be usefully playable.
    authority = authority.replace(
        fireworks=authority.fireworks.at[0, 2:, 0].set(1),
        card_knowledge=authority.card_knowledge.at[0, 2, 1].set(
            ((jnp.arange(25) == 1) | (jnp.arange(25) == 21)).astype(jnp.float32)
        ),
    )
    state = machine.initialize(authority)
    # Initialization knows Bob's literal R2 but has no earlier clue history.
    # Retain that clue's independent positive evidence explicitly in the fixture.
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(state.hand_card_ids[0, 1, 1]),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(2),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(7),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, 0].set(
            int(hsm_types.EvidenceKind.WEAK_POSITIVE)
        ),
    )
    clue = _profile(state, authority, jnp.asarray([[26]]),
                    jnp.asarray([[True]]), machine.topology)
    assert clue.result.capacity_overflow.tolist() == [[False]]
    assert clue.result.follows.tolist() == [[True]]
    assert clue.result.violations.tolist() == [[False]]
    assert clue.evidence.good_touch.tolist() == [[False]]
    assert clue.evidence.save_principle.tolist() == [[True]]
    assert clue.evidence.necessary_save_exception.tolist() == [[True]]
    assert int(clue.evidence.card_note_masks[0, 2, 1, hsm_types.CardNoteKind.DUPLICATED]) == 2

    # The accepted protective clue retains the ambiguous side identity. Read
    # Cathy's own projected decision without supplying Alice's visible R2 truth.
    after, update = cases.selected_turn(state, authority, 26, num_players=3)
    assert update.follows.tolist() == [True]
    own_turn = after.replace(cur_player_idx=jax.nn.one_hot(2, 3)[None])
    response = _profile(update.next_state, own_turn, jnp.asarray([[6]]),
                        jnp.asarray([[True]]), machine.topology)
    notes = response.evidence.card_note_masks[0, 2, 1]
    assert int(notes[hsm_types.CardNoteKind.DUPLICATED]) == 2
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 21
    assert response.evidence.good_touch_playable.tolist() == [[True]]
    assert response.result.follows.tolist() == [[True]]
    assert response.result.capacity_overflow.tolist() == [[False]]
    assert int(jnp.argmax(own_turn.player_hands[0, 2, 1])) == 1
    assert int(own_turn.fireworks[0, 0].sum()) == 0
