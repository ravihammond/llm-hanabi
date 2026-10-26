"""Keep duplicate facts independent of public Trash and later action priorities."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import card_rules, hsm_types, knowledge, provenance, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import catalogue_for


_PREPARE = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(3)))


def _original_weak_red_twos(state, target):
    """Declare the original target and independent Cathy's weak R2 knowledge.

    Args:
        state: Returned tracker after the genuine public R1/B1 plays.
        target: Alice's original R2 stable ID, in slot zero or one.

    Returns:
        Current records carrying the two weak original identity claims.
    """
    # Both original copies are known without requiring distinct useful copies.
    # Each input keeps its own stable-card dependency for the actual producer.
    bank = state.clues
    for card in (target, 10):
        group = int(bank.count[0])
        bank = bank.replace(count=bank.count.at[0].add(1),
            accepted=bank.accepted.at[0, :, group].set(True),
            touched_card_ids=bank.touched_card_ids.at[0, group, 0].set(card),
            touch_masks=bank.touch_masks.at[0, :, group, 0].set(2),
            touch_strength=bank.touch_strength.at[0, :, group, 0].set(1),
            touch_dependencies=bank.touch_dependencies.at[0, :, group, 0].set(
                provenance.card_bits(jnp.int32(card))))
    return state.replace(clues=bank)


def _original_blue_two_finesse(state):
    """Declare the independent original B2 response before Bob's original B3.

    Args:
        state: Original mixed R2 duplicate/R1 Trash component premises.

    Returns:
        Current accepted native Finesse on Alice's stable original2.
    """
    # Original5 still holds Bob's B3 after his earlier R1 play. This supplied
    # relation tests factual duties, without claiming new clue admission.
    bank, old = state.clues, records.empty_play_routes((1, 3))
    group = int(bank.count[0])
    routes = records.make_play_routes(
        old.identities.at[..., 0].set(22), old.alive.at[..., 0].set(True),
        old.stage_identity_masks.at[..., 0, 0].set(1 << 21),
        old.stage_roles.at[..., 0, 0].set(3),
        old.candidate_ids.at[..., 0, 0, 0].set(2), old.conditional)
    stored = jax.tree.map(
        lambda table, value: table.at[:, :, group].set(value), bank.play_routes, routes)
    bank = bank.replace(count=bank.count.at[0].add(1),
        accepted=bank.accepted.at[0, :, group].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(5), play_routes=stored)
    return state.replace(clues=bank)


def _original_mixed_fact_boundary(duplicate_slot, finesse):
    """Produce the public board, then declare the original unary/weak premises.

    Args:
        duplicate_slot: Put the known duplicate R2 before or after public Trash R1.
        finesse: Supply the separate original ready B2 Finesse when true.

    Returns:
        Genuine public boundary with facts prepared from current native inputs.
    """
    # A real Rank1 identifies Bob's R1; he plays it, and Cathy publicly plays
    # B1. Their replacements stay in the deck order, rather than copying stacks.
    first = (1, 0) if duplicate_slot == 0 else (0, 1)
    game = scenario_support.Scenario(3, {
        0: (*first, 21, 10, 15), 1: (22, 0, 7, 12, 17),
        2: (1, 20, 9, 14, 19)}, draws=(2, 7))
    for action in (20, 6, 6):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]

    # The archived fixture supplied exact first-three knowledge and weak R2
    # clues. Declare matching literal inputs after the real board, not ready facts.
    identities = jnp.asarray((*first, 21), jnp.int32)
    literal_words = jnp.asarray(tuple(1 << identity for identity in (*first, 21)), jnp.uint32)
    authority = game.authority
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, :3].set(jax.nn.one_hot(identities, 25))
            .at[0, 2, 0].set(jax.nn.one_hot(1, 25)),
        ranks_revealed=authority.ranks_revealed.at[0, 0, duplicate_slot, 1].set(1)
            .at[0, 2, 0, 1].set(1))
    state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, :3].set(literal_words)
            .at[0, 10].set(2),
        literal_positive=game.state.literal_positive.at[0, (duplicate_slot, 10)].set(True))
    state = _original_weak_red_twos(state, duplicate_slot)
    if finesse:
        state = _original_blue_two_finesse(state)
    prepared = _PREPARE(state, authority)
    game.authority = authority
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game


@pytest.mark.jax
@pytest.mark.parametrize("duplicate_slot,finesse", ((0, False), (1, False), (0, True)))
def test_original_duplicate_and_public_trash_facts_survive_the_independent_finesse(
        duplicate_slot, finesse):
    """Keep all original factual controls before testing later discard priorities.

    Args:
        duplicate_slot: Original R2-before-R1 or R1-before-R2 control.
        finesse: Whether an independent B2 response remains required.
    """
    # Keep duplicate R2 and public Trash R1 distinct in all three arrangements.
    # Discard-priority tests separately check which action consumes those facts.
    game = _original_mixed_fact_boundary(duplicate_slot, finesse)
    facts = game.state.ready
    trash_slot = 1 - duplicate_slot
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 0, 0, 0, 1]]
    assert game.state.unresolved.tolist() == [False]
    assert int(facts.support_masks[0, 0, 0, duplicate_slot]) == 2
    assert int(facts.duplicated_masks[0, 0, 0, duplicate_slot]) == 2
    assert int(facts.good_touch_masks[0, 0, 0, duplicate_slot]) == 0
    assert int(facts.support_masks[0, 0, 0, trash_slot]) == 1
    assert int(facts.duplicated_masks[0, 0, 0, trash_slot]) == 0
    assert int(card_rules.dead_mask(game.authority)[0]) & 1
    assert int(facts.role_masks[0, 0, 0, 2, 2]) == (1 << 21 if finesse else 0)
    assert int(facts.ready_masks[0, 0, 0, 2, 2]) == (1 << 21 if finesse else 0)
    report = game.inspect_cards()
    assert bool(report.complete.card_notes.all())
    notes = report.card_note_masks[0, 0]
    assert int(notes[duplicate_slot, hsm_types.CardNoteKind.DUPLICATED]) == 2
    assert int(notes[trash_slot, hsm_types.CardNoteKind.TRASH]) == 1


@pytest.mark.jax
def test_original_protective_save_keeps_receiver_blue_two_beside_duplicate_red_two():
    """Retain the receiver's R2/B2 uncertainty after the actual protective clue."""
    # The original R2/B2 is an initial unary premise. Rank4 setup clues
    # preserve it; no already observed negative Blue clue is ever reopened.
    game = clue_rule_test_support.double_chop_boundary(
        preparation_clues=(23, 23), initial_side_word=2097154)
    assert int(game.state.literal_masks[0, 11]) == 2097154
    assert int(game.state.ready.support_masks[0, 0, 1, 1]) == 2
    assert int(game.authority.player_hands[0, 2, 1].argmax()) == 1
    selected = game.advance(26)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]

    # The factual recipient projection keeps both physical identities. Only B2
    # remains Good Touch beside Bob's independent R2; later play verdicts wait.
    facts = game.state.ready
    assert int(game.state.literal_masks[0, 11]) == 2097154
    assert int(facts.grounded_masks[0, 2, 2, 1]) == 2097154
    assert int(facts.support_masks[0, 2, 2, 1]) == 2097154
    assert int(facts.duplicated_masks[0, 2, 2, 1]) == 2
    assert int(facts.good_touch_masks[0, 2, 2, 1]) == 1 << 21
    assert int(facts.support_masks[0, 2, 1, 1]) == 2
    assert int(game.authority.player_hands[0, 2, 1].argmax()) == 1


def _original_requested_mixed_card_report(game, actions):
    """Inspect only the original four legal card actions through public reporting.

    Args:
        game: Genuine boundary with its native producer-derived current facts.
        actions: Original discard/discard/Red2-play/Blue2-play requests.

    Returns:
        Canonical report with unrelated card and clue requests disabled.
    """
    # The real environment supplies legality. Disabling unrelated requests does
    # not substitute any note, known-Trash reason, rule result or action verdict.
    _, _, actual = scenario_support._actor_inputs(game.authority, game.environment)
    enabled = jnp.zeros_like(actual, dtype=jnp.bool_)
    enabled = enabled.at[jnp.asarray(actions, jnp.int32)].set(True)
    legal = actual.astype(jnp.bool_) & enabled
    return catalogue_for(3)(game.state, game.authority, legal[None])


@pytest.mark.jax
@pytest.mark.parametrize("duplicate_slot,finesse", ((0, False), (1, False), (0, True)))
def test_original_duplicate_and_trash_discards_yield_to_the_independent_finesse(
        duplicate_slot, finesse):
    """Preserve every original four-action priority result beside its facts.

    Args:
        duplicate_slot: Original R2-before-R1 or R1-before-R2 control.
        finesse: Whether the independent Blue2 response takes priority.
    """
    # DupR2 and publicTrashR1 are independently expendable in either order.
    # The separate required B2 vetoes both discards and the otherwise safe R2.
    game = _original_mixed_fact_boundary(duplicate_slot, finesse)
    actions = (0, 1, 5 + duplicate_slot, 7)
    expected = [not finesse, not finesse, not finesse, True]
    result = game.evaluate(actions)
    assert result.follows.tolist() == [expected]
    assert result.violations.tolist() == [[not value for value in expected]]
    assert result.capacity_overflow.tolist() == result.unresolved.tolist() == [[False] * 4]
    profile = _original_requested_mixed_card_report(game, actions)
    indices = jnp.asarray(actions, jnp.int32)
    assert profile.result.follows[:, indices].tolist() == [expected]
    assert profile.result.violations[:, indices].tolist() == [[not value for value in expected]]
    assert profile.evidence.known_trash[:, indices].tolist() == [[True, True, False, False]]
    assert profile.result.capacity_overflow[:, indices].tolist() == [[False] * 4]
    assert profile.result.unresolved[:, indices].tolist() == [[False] * 4]
