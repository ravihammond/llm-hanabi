"""Keep independent original prefix sources after target evidence is excluded."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import provenance, records
from tests.src.rl.conventions.h_group import record_support
from tests.src.rl.conventions.h_group.original_duplicate_cohort_test_support import (
    project_original_groups, read_original_source_scope,
)


def _original_fixed_prefix_sources():
    """Declare fixed original R2/Y2 suppliers beside unrelated visible G3.

    Returns:
        Native original component records and their correctly concealed scope.
    """
    # Sources retained_prompt_prefix200/238 supply their prior records. Keep
    # original4 R2 and original9 Y2; the independent color-outcome products and
    # incidental-prefix completeness are outside these source contracts.
    state = record_support.prepared_state(3)
    cards = jnp.asarray((0, 4, 5, 9, 10, 11, 14), jnp.int32)
    hands = jnp.full_like(state.hand_card_ids, -1)
    hands = hands.at[0, 0, (0, 4)].set(jnp.asarray((0, 4)))
    hands = hands.at[0, 1, (0, 4)].set(jnp.asarray((5, 9)))
    hands = hands.at[0, 2, (0, 1, 4)].set(jnp.asarray((10, 11, 14)))
    words = jnp.asarray((2164802, 2, 2164802, 64, 4, 128, 4096), jnp.uint32)
    state = state.replace(hand_card_ids=hands,
        literal_masks=state.literal_masks.at[0, cards].set(words),
        revealed_identities=state.revealed_identities.at[0, 45:50].set(
            jnp.arange(5, dtype=jnp.int32) * 5))
    bank, old = state.clues, state.clues.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, :, 0, 0].set(7).at[0, :, 1, 0].set(2),
        old.alive.at[0, :, :2, 0].set(True),
        old.stage_identity_masks.at[0, :, 0, 0, 0].set(64).at[0, :, 1, 0, 0].set(2),
        old.stage_roles.at[0, :, :2, 0, 0].set(2),
        old.candidate_ids.at[0, :, 0, 0, 0, 0].set(9).at[0, :, 1, 0, 0, 0].set(4),
        old.conditional)
    bank = bank.replace(count=bank.count.at[0].set(5),
        accepted=bank.accepted.at[0, :, :5].set(True), play_routes=routes,
        focus_card_ids=bank.focus_card_ids.at[0, :, :2].set(jnp.asarray((11, 10))))
    for group, card, word in ((2, 9, 64), (3, 4, 2), (4, 14, 4096)):
        bank = bank.replace(
            touched_card_ids=bank.touched_card_ids.at[0, group, 0].set(card),
            touch_masks=bank.touch_masks.at[0, :, group, 0].set(word),
            touch_strength=bank.touch_strength.at[0, :, group, 0].set(2),
            touch_dependencies=bank.touch_dependencies.at[0, :, group, 0].set(
                provenance.card_bits(jnp.int32(card))))
    state = state.replace(clues=bank)
    counts = jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32)
    counts = counts.at[jnp.asarray((0, 5, 10, 15, 20, 2, 7, 12))].add(-1)
    scope = read_original_source_scope(state, cards, cards, counts,
        ((1 << 25) - 1) ^ 1082401, (True,) * 4 + (False,) * 3)
    return state, scope._replace(owned=jnp.asarray((False, False, True, True, False, False, False)),
                                playable=jnp.uint32(2164802))


@pytest.mark.jax
def test_nonfocus_green_three_keeps_both_independent_original_supplier_packets():
    """Keep original R2/Y2 while the positive G3 target lies outside both groups."""
    # The G3 target does not belong to either original supplier window.
    # Its own positive evidence must not erase the other originals' packets.
    state, scope = _original_fixed_prefix_sources()
    result = project_original_groups(state, scope)
    assert scope.cards.tolist() == [0, 4, 5, 9, 10, 11, 14]
    assert scope.raw.tolist() == result.support.tolist() == [2164802, 2, 2164802, 64, 4, 128, 4096]
    assert int(scope.positive[6]) == 4096 and bool(scope.strong[6])
    assert not bool(scope.hidden[6])
    assert state.clues.play_routes.candidate_ids[0, 0, :2, 0, 0, 0].tolist() == [9, 4]
    assert result.sources.masks[jnp.asarray((1, 3))].tolist() == [2, 64]
    assert int(result.cohort.mask) == 66
    assert result.cohort.dependencies[1].tolist() == [16, 0]
    assert result.cohort.dependencies[6].tolist() == [512, 0]
    assert not bool(provenance.intersects(result.cohort.dependencies, scope.bits[6]).any())
    assert result.duplicate.tolist() == [66, 0, 66, 0, 0, 0, 0]


@pytest.mark.jax
def test_excluded_red_prompt_charge_keeps_literal_red_and_earlier_yellow_sources():
    """Exclude one original claim without dropping either independent identity."""
    # The exclusion is an explicit changed component premise. Retract
    # only R2's target-dependent Prompt and useful record; no old omitted solve,
    # reconstructed minimum or claimed public lifecycle history is introduced.
    state, scope = _original_fixed_prefix_sources()
    before = project_original_groups(state, scope)
    bank = state.clues.replace(accepted=state.clues.accepted.at[0, :, (1, 3)].set(False))
    changed = state.replace(clues=bank)
    after_scope = read_original_source_scope(changed, scope.cards, scope.cards,
        scope.capacity, ((1 << 25) - 1) ^ 1082401, scope.hidden)
    after_scope = after_scope._replace(owned=scope.owned, playable=scope.playable)
    after = project_original_groups(changed, after_scope)

    # The literal R2 source still supplies an outside duplicate. The earlier
    # Y2 retains its native Prompt and useful minimum; neither donates to itself.
    assert scope.strong[jnp.asarray((1, 3))].tolist() == [True, True]
    assert after_scope.strong[jnp.asarray((1, 3))].tolist() == [False, True]
    assert after_scope.positive[jnp.asarray((1, 3))].tolist() == [0, 64]
    assert int(before.roles[1, 1]) == 2 and int(after.roles[1, 1]) == 0
    assert int(before.roles[3, 1]) == int(after.roles[3, 1]) == 64
    assert after.sources.masks[jnp.asarray((1, 3))].tolist() == [0, 64]
    assert int(before.cohort.mask) == 66 and int(after.cohort.mask) == 64
    assert after.cohort.dependencies[6].tolist() == [512, 0]
    assert after_scope.raw.tolist() == scope.raw.tolist() == after.support.tolist()
    assert before.duplicate.tolist() == after.duplicate.tolist() == [66, 0, 66, 0, 0, 0, 0]
    assert int(changed.literal_masks[0, 4]) == 2
    assert state.clues.accepted[0, 0, (0, 1, 2, 3)].tolist() == [True] * 4
    for original, retained in zip(jax.tree.leaves(state.clues.play_routes),
                                  jax.tree.leaves(changed.clues.play_routes), strict=True):
        assert bool(jnp.array_equal(original, retained))
