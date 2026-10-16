"""Recalculate declared weak R3 sources through real hand shifts and reveals."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import discard_rules, knowledge, provenance
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import scenario_support


@jax.jit
def _prepare_original_sources(state, authority):
    """Derive current card facts from the declared original weak records.

    Args:
        state: Current literal inputs and independently supplied weak touches.
        authority: Copy-consistent real boundary after the public Red plays.

    Returns:
        Canonical shared preparation, without injecting expected card facts.
    """
    # The production preparation decides duplication and useful identities.
    return knowledge.prepare_ready(state, authority, Topology.standard(2))


def _shifted_red_three_boundary(survivor):
    """Arrange the original weak-source lifecycle premises on a real Red board.

    Args:
        survivor: Original owner whose R3 will survive the next two removals.

    Returns:
        Actual authority, native component records and the two original R3 IDs.
    """
    # Genuine R1/R2 plays account for every public and undealt physical copy.
    # The archived component supplies weak R3 knowledge, rather than testing
    # its clue admission; retain those explicit input records in the new model.
    game = scenario_support.Scenario(
        2, {0: (0, 6, 2, 11, 16), 1: (1, 7, 2, 12, 17)},
        draws=(21, 22, 5, 10))
    for action in (5, 5):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[2, 0, 0, 0, 0]]
    originals = game.state.hand_card_ids[0, :, 1]
    assert originals.tolist() == [2, 7]
    bank = game.state.clues
    bank = bank.replace(
        count=bank.count.at[0].set(2), accepted=bank.accepted.at[0, :, :2].set(True),
        touched_card_ids=bank.touched_card_ids.at[0, :2, 0].set(originals),
        touch_masks=bank.touch_masks.at[0, :, :2, 0].set(4),
        touch_strength=bank.touch_strength.at[0, :, :2, 0].set(1),
        touch_dependencies=bank.touch_dependencies.at[0, :, :2, 0].set(
            provenance.card_bits(originals)))
    state = game.state.replace(clues=bank, early_game=jnp.zeros((1, 2), jnp.bool_),
        literal_masks=game.state.literal_masks.at[0, originals].set(4),
        literal_positive=game.state.literal_positive.at[0, originals].set(True))

    # As in the original component, the actor and spent clue tokens are input
    # premises. Subsequent movement, reveal and replacement use real operations.
    authority = game.authority
    game.authority = authority.replace(
        cur_player_idx=jax.nn.one_hot(jnp.asarray((survivor,)), 2).astype(
            authority.cur_player_idx.dtype),
        info_tokens=jnp.asarray(((1, 1, 1, 1, 1, 0, 0, 0),), authority.info_tokens.dtype),
        card_knowledge=authority.card_knowledge.at[0, :, 1].set(
            jax.nn.one_hot(2, 25, dtype=authority.card_knowledge.dtype)))
    prepared = _prepare_original_sources(state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game, originals


@pytest.mark.jax
@pytest.mark.parametrize("survivor", (0, 1), ids=("alice-survives", "bob-survives"))
@pytest.mark.parametrize("played", (False, True), ids=("discard", "play"))
def test_both_original_red_three_survivors_recalculate_after_a_real_shift(survivor, played):
    """Restore useful R3 after discard, or retain public Trash after its play.

    Args:
        survivor: Owner whose original R3 moves from slot one to slot zero.
        played: Remove the other original through a successful R3 play if true.
    """
    # Source weak_positive_lifecycle96 retains both owners and both outcomes.
    # Native supplied weak records do not claim a newly admitted public clue.
    game, originals = _shifted_red_three_boundary(survivor)
    survivor_id, departed_id = int(originals[survivor]), int(originals[1 - survivor])
    before = game.inspect_cards().card_note_masks
    assert before[0, :, 1, CardNoteKind.GOOD_TOUCH].tolist() == [0, 0]
    assert before[0, :, 1, CardNoteKind.DUPLICATED].tolist() == [4, 4]

    # Removing the preceding filler moves only the surviving original's slot.
    moved = game.advance(0)
    assert moved.capacity_overflow.tolist() == moved.unresolved.tolist() == [False]
    assert int(game.state.hand_card_ids[0, survivor, 0]) == survivor_id
    assert game.state.ready.duplicated_masks[0, :, survivor, 0].tolist() == [4, 4]
    removed = game.advance(6 if played else 1)
    assert removed.capacity_overflow.tolist() == removed.unresolved.tolist() == [False]
    assert not bool((game.state.hand_card_ids == departed_id).any())
    assert int(game.state.revealed_identities[0, departed_id]) == 2
    assert int(game.state.hand_card_ids[0, survivor, 0]) == survivor_id
    facts = game.state.ready
    assert facts.grounded_masks[0, :, survivor, 0].tolist() == [4, 4]
    assert facts.support_masks[0, :, survivor, 0].tolist() == [4, 4]
    assert facts.duplicated_masks[0, :, survivor, 0].tolist() == [0, 0]
    assert facts.good_touch_masks[0, :, survivor, 0].tolist() == [0 if played else 4] * 2
    notes = game.inspect_cards().card_note_masks
    assert int(notes[0, survivor, 0, CardNoteKind.TRASH]) == (4 if played else 0)
    assert int(game.authority.fireworks[0, 0].sum()) == (3 if played else 2)

    # Each fresh draw has a new ID and none of the original weak membership.
    for owner in (0, 1):
        drawn = int(game.state.hand_card_ids[0, owner, -1])
        assert drawn not in (survivor_id, departed_id)
        assert not bool(game.state.literal_positive[0, drawn])
        assert int(game.state.literal_masks[0, drawn]) == (1 << 25) - 1
        assert not bool(facts.good_touch_masks[0, :, owner, -1].any())
        assert not bool(facts.role_masks[0, :, owner, -1].any())


def _original_red_one_donor(mixed):
    """Declare the archived donor and exact-or-ambiguous target input records.

    Args:
        mixed: Retain Blue1 beside Red1 on the second original when true.

    Returns:
        Real physical scenario with production-derived facts from native premises.
    """
    # Source authority_projection977 originally supplies its independent R1
    # promise. This component preserves that premise and tests its lifecycle;
    # it does not claim that an actual public clue admitted these touch rows.
    game = scenario_support.Scenario(
        2, {0: (0, 0, 6, 11, 16), 1: (5, 7, 12, 17, 22)}, draws=(24,))
    word = 1 | (1 << 20) if mixed else 1
    bank = game.state.clues
    originals = jnp.asarray((0, 1), jnp.int32)
    words = jnp.asarray((1, word), jnp.uint32)
    bank = bank.replace(
        count=bank.count.at[0].set(2), accepted=bank.accepted.at[0, :, :2].set(True),
        touched_card_ids=bank.touched_card_ids.at[0, :2, 0].set(originals),
        touch_masks=bank.touch_masks.at[0, :, :2, 0].set(words),
        touch_strength=bank.touch_strength.at[0, :, :2, 0].set(jnp.asarray((2, 1), jnp.uint8)),
        touch_dependencies=bank.touch_dependencies.at[0, :, :2, 0].set(
            provenance.card_bits(originals)))
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(25, dtype=jnp.uint32))
    game.authority = game.authority.replace(
        info_tokens=jnp.asarray(((1, 1, 1, 1, 1, 0, 0, 0),), game.authority.info_tokens.dtype),
        card_knowledge=game.authority.card_knowledge.at[0, 0, 1].set(
            ((word & bits) != 0).astype(game.authority.card_knowledge.dtype)))
    state = game.state.replace(clues=bank, early_game=jnp.zeros((1, 2), jnp.bool_),
        literal_masks=game.state.literal_masks.at[0, 1].set(word),
        literal_positive=game.state.literal_positive.at[0, 1].set(True))
    prepared = _prepare_original_sources(state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game, word


@pytest.mark.jax
@pytest.mark.parametrize("mixed", (False, True), ids=("exact-r1", "r1-or-b1"))
def test_original_donor_departure_and_retraction_restore_both_target_controls(mixed):
    """Withdraw only independent R1 duplication after its original source leaves.

    Args:
        mixed: Keep the original target's additional useful Blue1 alternative.
    """
    # This fixture retains both exact/ambiguous controls and qualification removal.
    # Early Game transition tests separately exercise the actual discard verdict.
    game, word = _original_red_one_donor(mixed)
    assert game.state.ready.support_masks[0, :, 0, 1].tolist() == [word, word]
    assert game.state.ready.duplicated_masks[0, :, 0, 1].tolist() == [1, 1]
    original = game.state

    # Retracting only the donor's acceptance cannot reuse its former promise.
    removed = original.replace(clues=original.clues.replace(
        accepted=original.clues.accepted.at[0, :, 0].set(False)))
    retracted = _prepare_original_sources(removed, game.authority)
    assert retracted.unresolved.tolist() == [False]
    assert retracted.ready.duplicated_masks[0, :, 0, 1].tolist() == [0, 0]
    assert retracted.ready.support_masks[0, :, 0, 1].tolist() == [word, word]
    assert original.clues.accepted[0, :, 0].tolist() == [True, True]

    # The real donor discard shifts original1 into slot0 and adds a fresh B5
    # at the end, with no inherited positive evidence or obligations.
    update = game.advance(0)
    assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert int(game.state.hand_card_ids[0, 0, 0]) == 1
    assert int(game.state.revealed_identities[0, 0]) == 0
    assert game.state.ready.support_masks[0, :, 0, 0].tolist() == [word, word]
    assert game.state.ready.duplicated_masks[0, :, 0, 0].tolist() == [0, 0]
    assert game.state.ready.good_touch_masks[0, :, 0, 0].tolist() == [word, word]
    drawn = int(game.state.hand_card_ids[0, 0, -1])
    assert drawn == 10 and not bool(game.state.literal_positive[0, drawn])
    assert not bool(game.state.ready.role_masks[0, :, 0, -1].any())


@pytest.mark.jax
@pytest.mark.parametrize("mixed", (False, True), ids=("exact-r1", "r1-or-b1"))
def test_original_duplicate_target_verdict_keeps_each_observers_chop_phase(mixed):
    """Retain both original target verdicts under the current observer phase rule.

    Args:
        mixed: Keep a live B1 alternative beside independently duplicated R1.
    """
    # The donor is positively Rank1-clued; its target is unmarked Chop.
    # Keep the existing native records and restore that literal geometry
    # coherently before production prepares the actual duplicate and play facts.
    game, word = _original_red_one_donor(mixed)
    ones = sum(1 << identity for identity in range(0, 25, 5))
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, 0, 0].set(
            ((bits & ones) != 0).astype(game.authority.card_knowledge.dtype)),
        ranks_revealed=game.authority.ranks_revealed.at[0, 0, 0, 0].set(1)
            .at[0, 0, 1].set(0))
    state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, 0].set(ones),
        literal_positive=game.state.literal_positive.at[0, 0].set(True).at[0, 1].set(False),
        early_game=jnp.ones((1, 2), jnp.bool_))
    prepared = _prepare_original_sources(state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    facts = discard_rules.actor_facts(game.state, game.authority)
    assert facts.chop.tolist() == [[False, True, False, False, False]]
    assert bool(facts.known[0, 0, 1]) is (not mixed)
    assert game.state.ready.support_masks[0, :, 0, 1].tolist() == [word, word]
    assert game.evaluate((5,)).follows.tolist() == [[True]]
    preview = game.evaluate((1,))
    assert preview.follows.tolist() == [[not mixed]]
    assert preview.violations.tolist() == [[mixed]]
    selected = game.advance(1)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]

    # An independently expendable Chop keeps each observer early. Removing a
    # nonexpendable mixed Chop ends the phase even when its verdict violates.
    assert game.state.early_game.tolist() == [[not mixed, not mixed]]
    assert state.early_game.tolist() == [[True, True]]
    assert int(game.state.revealed_identities[0, 1]) == 0
    assert game.state.hand_card_ids[0, 0].tolist() == [0, 2, 3, 4, 10]
    assert not bool(game.state.literal_positive[0, 10])
