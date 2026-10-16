"""Keep conditional live suppliers separate from a target's possible last copy."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types, provenance, records, scope_records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import matching_oracle, scenario_support


def _original_visible_supplier_frame(visible):
    """Declare the original shared supplier clause in Bob's literal SELF frame.

    Args:
        visible: Alpha's visible R1/R2 original, or zero after its public discard.

    Returns:
        Native original records and the correctly masked two-player inputs.
    """
    # This component keeps the necessary R1 supplier relation, not a claim that
    # a public clue admitted a full R3 connection. Bob conceals only his own hand.
    bank = records.empty(1, Topology.standard(2))
    original = bank.play_routes
    routes = records.make_play_routes(
        original.identities.at[0, :, 0, 0].set(2),
        original.alive.at[0, :, 0, 0].set(True),
        original.stage_identity_masks.at[0, :, 0, 0, 0].set(1),
        original.stage_roles.at[0, :, 0, 0, 0].set(1),
        original.candidate_ids.at[0, :, 0, 0, 0, :2].set(
            jnp.asarray((0, 5), jnp.int32)), original.conditional)
    bank = bank.replace(
        count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(0),
        target=bank.target.at[0, 0].set(1),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(6),
        accepted=bank.accepted.at[0, :, 0].set(True), play_routes=routes)
    cards = jnp.asarray((5, 6, 7, 8, 9, 0, 1, 2, 3, 4), jnp.int32)
    cards = cards.at[5].set(-1 if visible == 0 else 0)
    shown = (visible, 4, 8, 1 << 19, 32)
    words = jnp.asarray((3, 4, 8, 16, 32) + shown, jnp.uint32)
    counts = [3, 2, 2, 2, 1] * 5
    for word in shown:
        if word:
            counts[word.bit_length() - 1] -= 1
    # The absent original was publicly discarded, never replaced in its old
    # membership. Its known R1 still consumes a public physical copy.
    counts[0] -= int(visible == 0)
    revealed = jnp.full(50, -1, jnp.int32).at[0].set(0 if visible == 0 else -1)
    hidden = jnp.arange(10) < 5
    scope = scope_records.ScopeInputs(
        cards=cards, revealed=revealed, raw=words,
        ground=words, positive=jnp.zeros(10, jnp.uint32).at[1].set(4),
        strong=jnp.zeros(10, jnp.bool_).at[1].set(True),
        original_dependencies=jnp.zeros((10, 2), jnp.uint32),
        hidden=hidden, owned=hidden, capacity=jnp.asarray(counts, jnp.int32),
        dead=jnp.uint32(0), playable=jnp.uint32(1 | 32 | 1024 | 32768 | 1048576),
        bits=provenance.card_bits(cards))
    return bank, scope


@pytest.mark.jax
@pytest.mark.parametrize("visible, expected", ((1, 3), (2, 1), (0, 1)),
                         ids=("visible-r1", "wrong-visible-r2", "original-absent"))
def test_original_visible_supplier_controls_the_remaining_hidden_candidate(visible, expected):
    """Use only the original visible supplier when deciding the hidden claim.

    Args:
        visible: Visible original R1/R2 word, or an actually absent original.
        expected: Retained hidden source word after the original shared clause.
    """
    # The shared clause becomes one current original Play stage.
    # Its unrelated duplicated R5 placeholder is replaced by visible W5 so
    # actual physical capacities remain standard; neither source ID changes.
    bank, scope = _original_visible_supplier_frame(visible)
    routes = bank.play_routes
    assert routes.stage_identity_masks[0, 1, 0, 0, 0].item() == 1
    assert routes.candidate_ids[0, 1, 0, 0, 0, :2].tolist() == [0, 5]
    assert scope.cards[:5].tolist() == [5, 6, 7, 8, 9]
    assert scope.raw[:5].tolist() == [3, 4, 8, 16, 32]
    assert scope.ground[5].item() == visible
    assert scope.hidden[:5].tolist() == [True] * 5
    assert scope.hidden[5:].tolist() == [False] * 5
    assert int(scope.cards[5]) == (-1 if visible == 0 else 0)
    assert int(scope.revealed[0]) == (0 if visible == 0 else -1)
    oracle = matching_oracle.support(
        (3, 4, 8, 16, 32), (True,) * 5, tuple(scope.capacity.tolist()))
    assert oracle.feasible and oracle.masks == (3, 4, 8, 16, 32)

    # Ordinary copies keep both hidden choices in every control. Only a real
    # original visible R1 discharges the shared current-card clause on its own.
    words, proof, sources = scope_records.advance(
        scope.raw & scope.ground, scope.original_dependencies,
        bank, jnp.int32(0), jnp.int32(1), scope)
    assert words[:5].tolist() == [expected, 4, 8, 16, 32]
    assert int(sources.masks[0]) == (0 if visible == 1 else 1)
    assert bool(sources.established[0]) == (visible != 1)
    assert scope.raw[:5].tolist() == [3, 4, 8, 16, 32]


def _conditional_last_r3_source():
    """Admit one mixed R1/R3 source before a public R1 Play retires its duty.

    Returns:
        An Alice boundary with one conditional source and a fresh hidden target.
    """
    # The genuine spare R3 discard makes the remaining copy critical. Bob's
    # later R1 departure and Cathy's replacement restore the original palette.
    scenario = scenario_support.Scenario(
        3, {0: (2, 6, 11, 16, 21), 1: (0, 7, 12, 17, 22),
            2: (0, 8, 13, 18, 2)}, draws=(23, 24, 5))
    tokens = (7, 6, 7, 6, 5, 4, 5, 5, 4)
    history = []
    for turn, action in enumerate((28, 23, 4, 22, 23, 10, 4, 5, 27)):
        assert int(scenario.authority.cur_player_idx[0].argmax()) == turn % 3
        if turn == 5:
            # Only original source0 receives Red. The untouched Chop can mean
            # immediate R1 Play or Critical R3 Save, without a second supplier.
            assert scenario.state.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
            assert not bool(scenario.state.literal_positive[0, 0])
            assert int(scenario.authority.discard_pile[0, :, 0, 2].sum()) == 1
            assert int(scenario.state.revealed_identities[0, 14]) == 2
            verdict = scenario.evaluate((action,))
            assert verdict.follows.tolist() == [[True]]
            assert verdict.violations.tolist() == [[False]]
        if turn in (6, 7):
            # These actual departures create target16 and publicly play R1.
            # Setup actions reveal truth even if they violate convention priority.
            owner, slot, card = ((0, 4, 4), (1, 0, 5))[turn - 6]
            assert int(scenario.state.hand_card_ids[0, owner, slot]) == card
        update = scenario.advance(action)
        history.append((turn, action, update.follows.tolist(), update.violations.tolist()))
        assert update.capacity_overflow.tolist() == [False], history
        assert update.unresolved.tolist() == [False], history
        assert scenario.state.unresolved.tolist() == [False], history
        assert int(scenario.authority.info_tokens[0].sum()) == tokens[turn], history
        if turn == 5:
            assert update.follows.tolist() == [True], history
            assert update.violations.tolist() == [False], history
            assert scenario.state.ready.support_masks[0, :, 0, 0].tolist() == [5] * 3
    return scenario


@pytest.mark.jax
def test_conditional_last_r3_source_keeps_a_live_target_possibility():
    """Retain dead R1 beside the source's live R3 Save without duplicating R3."""
    # , last-remaining-copy [last-r3].
    # One real Red clue supplies Play R1/Critical Save R3. A later public R1
    # Play retires that duty while a fresh target keeps its full literal domain.
    scenario = _conditional_last_r3_source()
    state = scenario.state
    full = hsm_types.FULL_IDENTITY_MASK
    assert state.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 16]
    assert state.hand_card_ids[0, 1].tolist() == [6, 7, 8, 9, 17]
    assert state.hand_card_ids[0, 2].tolist() == [10, 11, 12, 13, 15]
    assert int(scenario.authority.fireworks[0, 0].sum()) == 1
    assert int(scenario.authority.discard_pile[0, :, 0, 2].sum()) == 1
    assert [int(state.revealed_identities[0, card]) for card in (14, 4, 5)] == [2, 21, 0]
    assert int(state.literal_masks[0, 0]) == 31
    assert int(state.literal_masks[0, 16]) == full
    assert not bool(state.literal_positive[0, 16])

    # The admitted original keeps both identities after its R1 role retires.
    # A live Save guarantees useful R3 conditionally; it never proves R3 identity.
    assert state.clues.focus_card_ids[0, :, 4].tolist() == [0] * 3
    assert state.clues.touched_card_ids[0, 4].tolist() == [0, -1, -1, -1, -1]
    assert state.clues.accepted[0, :, 4].tolist() == [True] * 3
    assert state.clues.focus_masks[0, :, 4].tolist() == [5] * 3
    assert state.clues.active_focus_masks[0, :, 4].tolist() == [4] * 3
    assert state.ready.support_masks[0, :, 0, 0].tolist() == [5] * 3
    assert [int(word) & 5 for word in state.ready.grounded_masks[0, :, 0, 0]] == [5] * 3
    assert state.ready.good_touch_masks[0, :, 0, 0].tolist() == [4] * 3
    assert state.ready.role_masks[0, :, 0, 0, 5].tolist() == [4] * 3
    assert state.ready.ready_masks[0, :, 0, 0].tolist() == [[0] * 3] * 3

    # Every observer can still assign source R1 and target the remaining R3.
    # Keeping target semantic FULL prevents a trivial negative after pruning R3.
    assert state.ready.grounded_masks[0, :, 0, 4].tolist() == [full] * 3
    assert state.ready.support_masks[0, :, 0, 4].tolist() == [full] * 3
    assert state.ready.good_touch_masks[0, :, 0, 4].tolist() == [0] * 3
    assert state.ready.role_masks[0, :, 0, 4].tolist() == [[0] * 6] * 3
    assert [int(word) & 4 for word in state.ready.duplicated_masks[0, :, 0, 4]] == [0] * 3
    assert state.capacity_overflow.tolist() == state.unresolved.tolist() == [False]
    notes = scenario.inspect_cards().card_note_masks[0, 0]
    assert int(notes[0, hsm_types.CardNoteKind.GOOD_TOUCH]) == 4
    assert int(notes[4, hsm_types.CardNoteKind.GROUNDED]) == full
    assert not int(notes[4, hsm_types.CardNoteKind.DUPLICATED]) & 4
