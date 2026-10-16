"""Preserve original identity and supplier evidence when later meanings change."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import (
    lifecycle, provenance, records, role_projection, support_lanes,
)
from tests.src.rl.conventions.h_group import (
    assertion_support, clue_rule_test_support, recipient_meaning_test_support,
    record_support, retained_clue_test_support,
)


@pytest.mark.jax
def test_literal_blue_refutes_only_the_old_weak_white_supplier_dependency():
    """Keep immediate focus colors while its disproved White2 link disappears."""
    # The source's weak positive W2/B2 input is distinct from literal AllTwos.
    game = retained_clue_test_support.weak_rank_two_supplier()
    assertion_support.assert_card_facts(
        game.state, 1, 8, literal=2164802, good_touch=2162688)
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 22)
    assert int(diagnostic.meaning_identities[0, 1]) & 131072
    selected = game.advance(22)
    assert selected.follows.tolist() == preview.follows.tolist() == [True]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assertion_support.assert_card_facts(
        game.state, 1, 8, good_touch=2162688, prompt=0)
    categories, _ = recipient_meaning_test_support.recipient_categories(
        game.state, game.authority)
    assert int(categories[0, 1, 1, 0]) == 2162688
    assert int(game.state.ready.role_masks[0, 1, 1, 0, 0]) & 131072
    assert game.evaluate((6,)).follows.tolist() == [[True]]

    # Bob's unrelated real Five reaches Cathy. Her Blue clue changes only the
    # old supplier's color; the literal focus itself still allows White3.
    filler = game.advance(24)
    assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
    reclue = game.advance(19)
    assert reclue.capacity_overflow.tolist() == reclue.unresolved.tolist() == [False]
    assert int(game.state.literal_masks[0, 7]) & 131072
    focus = int(game.state.ready.role_masks[0, 1, 1, 0, 0])
    assert focus & 131072 == 0
    assert focus & 4224 == 4224
    assertion_support.assert_card_facts(game.state, 1, 8, good_touch=2097152, prompt=0)
    assert not bool((game.state.ready.role_masks[0, 1, :, :, 2] & 65536).any())


@pytest.mark.jax
def test_public_blue_response_cannot_erase_an_independent_white_finesse():
    """Keep Cathy's original White2 duty after Bob reveals the protected Blue2."""
    # The prior B2 role is a current component premise. Its W2 literal sibling
    # has no protection and therefore cannot supply the unrelated White clue.
    game = retained_clue_test_support.protected_blue_before_independent_white()
    assertion_support.assert_card_facts(
        game.state, 1, 5, literal=2162688, support=2097152, finesse=2097152)
    preview, _ = clue_rule_test_support.inspect_clue(game, 21)
    first = game.advance(21)
    assert first.follows.tolist() == preview.follows.tolist() == [True]
    assert first.capacity_overflow.tolist() == first.unresolved.tolist() == [False]
    assertion_support.assert_card_facts(
        game.state, 1, 11, finesse=65536, ready_finesse=65536)

    # Both authority and returned tracker advance through the genuine original
    # B2 play. Its removal leaves Cathy's independent original duty intact.
    expected = game.evaluate((4,))
    response = game.advance(4)
    assert response.follows.tolist() == expected.follows[:, 0].tolist() == [True]
    assert response.capacity_overflow.tolist() == response.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[0, 0, 0, 1, 2]]
    assert int(game.state.revealed_identities[0, 5]) == 21
    assert not bool((game.state.hand_card_ids[0] == 5).any())
    assertion_support.assert_card_facts(
        game.state, 1, 11, finesse=65536, ready_finesse=65536)


@pytest.mark.jax
def test_refocusing_one_original_prompt_preserves_its_other_candidate():
    """Replace only Alice1's Prompt while Alice0 keeps its original Red1 role."""
    # No old row splitting is required. Current component records preserve the
    # same ordered original candidates before the actual public Rank1 re-clue.
    game, group, original = retained_clue_test_support.refocus_two_original_prompts()
    for card in (0, 1):
        assertion_support.assert_card_facts(game.state, 0, card, prompt=1)
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 15)
    assert diagnostic.focus_card_ids.tolist() == [[1]]
    selected = game.advance(15)
    assert selected.follows.tolist() == preview.follows.tolist() == [True]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assertion_support.assert_card_facts(game.state, 0, 0, prompt=1)
    assertion_support.assert_card_facts(game.state, 0, 1, prompt=0, play=1025)
    assertion_support.assert_card_facts(game.state, 0, 5, play=2)
    assert game.evaluate((6,)).follows.tolist() == [[True]]
    np.testing.assert_array_equal(game.state.clues.play_routes.candidate_ids[0, :, group], original)
    assert game.state.clues.play_routes.candidate_ids[0, :, group, 0, 0, :2].tolist() == [[1, 0]] * 2


@pytest.mark.jax
@pytest.mark.parametrize("original_supplier", (False, True), ids=("external-red-two", "original-red-two"))
def test_prior_safe_prefix_identity_survives_both_genuine_red_two_reveals(original_supplier):
    """Keep the prior safe identity after original or independent completion.

    Args:
        original_supplier: Original Red2 reveal exhausts its remaining copy.
    """
    # The archive injects an already established safe prefix. This port supplies
    # that PRIOR identity as nonpositive retired records, not new capture output.
    # Only the later reveal, removal, public copies and retirement are events.
    game, group = retained_clue_test_support.retired_safe_prefix_boundary(original_supplier)
    expected = 2048 if original_supplier else 2050
    assertion_support.assert_card_facts(
        game.state, 0, 2, literal=2099202, support=expected,
        good_touch=0, play=0, prompt=0, finesse=0, ready_prompt=0)
    routes = game.state.clues.play_routes
    assert routes.candidate_ids[0, :, group, 0, 0, :2].tolist() == [[2, 3]] * 2
    assert routes.done[0, :, group, 0, 0].tolist() == [True] * 2
    assert routes.stage_retired[0, :, group, 0, 0].tolist() == [True] * 2
    assert routes.fulfilled_by[0, :, group, 0, 0].tolist() == [3 if original_supplier else 5] * 2


def _ordinary_identity_histories():
    """Declare one exact Red1 history and one still-live Red1/Red2 history.

    Returns:
        Current component input with two ordinary original focus groups.
    """
    # These are the original component's prior identity records. Replacing its
    # possible-role shadow payload with current ordinary lanes changes no law.
    state = record_support.prepared_state(2)
    for focus, identities in ((0, (0,)), (1, (0, 1))):
        old = records.empty_play_routes((1, 2))
        count = len(identities)
        routes = records.make_play_routes(
            old.identities.at[..., :count].set(jnp.asarray(identities, jnp.int8)),
            old.alive.at[..., :count].set(True), old.stage_identity_masks,
            old.stage_roles, old.candidate_ids, old.conditional)
        state, _ = retained_clue_test_support.append_original_group(
            state, routes, records.empty_save_routes((1, 2)), focus, 1, 0, observer=0)
    return state


@pytest.mark.jax
def test_dead_identity_retires_its_duty_while_the_mixed_live_play_remains():
    """Keep Red1 identity history and the separate still-live Red2 possibility."""
    # This fixture itself calls a public-role component. No fabricated authority or
    # hidden actual reveal is needed to exercise that same current reducer.
    state = _ordinary_identity_histories()
    original = state.clues.play_routes
    retired = lifecycle._retire_focus_roles(
        original, jnp.zeros((1, 2, 64), jnp.bool_),
        jnp.asarray((-1,), jnp.int32), jnp.asarray((1,), jnp.uint32))
    state = state.replace(clues=state.clues.replace(play_routes=retired))
    base, support, roles, ready = retained_clue_test_support.component_facts(
        state, jnp.uint32(1), jnp.uint32(1082402))
    assert support[:2].tolist() == [1, 3]
    assert base.positive[0, 0, :2].tolist() == [0, 2]
    assert roles[0].tolist() == [0] * 6
    assert ready[0].tolist() == [0] * 3
    assert int(roles[1, 0]) == int(ready[1, 0]) == 2
    assert retired.retired[0, 0, 0, 0].item()
    assert retired.retired[0, 0, 1, :2].tolist() == [True, False]
    np.testing.assert_array_equal(retired.alive, original.alive)
    np.testing.assert_array_equal(retired.candidate_ids, original.candidate_ids)


def _original_strength_and_candidate_records():
    """Declare original Prompt, Fin, retired identity and weak/strong inputs.

    Returns:
        Current component state accepted only by observer zero.
    """
    # This fixture supplied its original effects. Keep their current input records
    # without translating obsolete unresolved-role bitfields into new outputs.
    state = record_support.prepared_state(2)
    old = records.empty_play_routes((1, 2))
    routes = records.make_play_routes(
        old.identities.at[..., :2].set(jnp.asarray((1, 6), jnp.int8)),
        old.alive.at[..., :2].set(True), old.stage_identity_masks.at[..., :2, 0].set(1),
        old.stage_roles.at[..., :2, 0].set(jnp.asarray((2, 3), jnp.uint8)),
        old.candidate_ids.at[..., :2, 0, 0].set(jnp.asarray((0, 1), jnp.int32)),
        old.conditional)
    saves = records.empty_save_routes((1, 2))
    saves = records.make_save_routes(
        saves.identities.at[..., 0].set(6), saves.kinds.at[..., 0].set(4),
        saves.alive.at[..., 0].set(True))
    state, _ = retained_clue_test_support.append_original_group(
        state, routes, saves, 2, 1, 0, observer=0)
    retired = records.make_play_routes(
        old.identities.at[..., 0].set(5), old.alive.at[..., 0].set(True),
        old.stage_identity_masks.at[..., 0, 0].set(1), old.stage_roles.at[..., 0, 0].set(2),
        old.candidate_ids.at[..., 0, 0, 0].set(4), old.conditional)
    retired = retired.replace(retired=retired.retired.at[..., 0].set(True),
                              stage_retired=retired.stage_retired.at[..., 0, 0].set(True))
    state, _ = retained_clue_test_support.append_original_group(
        state, retired, records.empty_save_routes((1, 2)), 3, 1, 0, observer=0)
    bank = state.clues
    bank = bank.replace(
        count=bank.count.at[0].add(1), target=bank.target.at[0, 2].set(1),
        touched_card_ids=bank.touched_card_ids.at[0, 2, :2].set(jnp.asarray((5, 6), jnp.int32)),
        accepted=bank.accepted.at[0, 0, 2].set(True),
        touch_masks=bank.touch_masks.at[0, 0, 2, :2].set(jnp.asarray((1, 32), jnp.uint32)),
        touch_strength=bank.touch_strength.at[0, 0, 2, :2].set(jnp.asarray((1, 2), jnp.uint8)),
        touch_dependencies=bank.touch_dependencies.at[0, 0, 2, :2].set(
            provenance.card_bits(jnp.asarray((5, 6), jnp.int32))))
    return state.replace(clues=bank)


@pytest.mark.jax
def test_original_provenance_keeps_retired_identity_and_touch_strength_separate():
    """Retain original candidate kinds without promoting retired or foreign facts."""
    # The same native projection reads retired original identities, live
    # optional response kinds and separately qualified weak/strong touch inputs.
    state = _original_strength_and_candidate_records()
    base, support, roles, ready = retained_clue_test_support.component_facts(
        state, jnp.uint32(0), jnp.uint32(1082401), diagnostics=True)
    assert int(roles[0, 1]) == 1
    assert int(roles[1, 2]) == 1
    assert support[3:5].tolist() == [32, 1]
    assert base.positive[0, 0, 3:5].tolist() == [0, 0]
    assert base.strong[0, 0, 3:5].tolist() == [False, False]
    assert roles[3:5].tolist() == [[0] * 6] * 2
    assert ready[3:5].tolist() == [[0] * 3] * 2
    assert base.positive[0, 0, 5:7].tolist() == [1, 32]
    assert base.strong[0, 0, 5:7].tolist() == [False, True]
    assert not bool(base.positive[0, 1].any())
    assert not bool(base.strong[0, 1].any())
    assert int(base.raw[0, 1, 3]) == (1 << 25) - 1
    bank = state.clues
    assert bank.play_routes.stage_roles[0, 0, 0, :2, 0].tolist() == [2, 3]
    assert bank.play_routes.candidate_ids[0, 0, 0, :2, 0, 0].tolist() == [0, 1]
    assert int(bank.focus_masks[0, 0, 0]) == 66
    assert int(bank.save_routes.masks[0, 0, 0]) == 64


def _paired_retired_prefixes():
    """Declare the original bounded Red-first and harmless-Blue-first plans.

    Returns:
        Native routes preserving both earlier identity and later response order.
    """
    # The old first prefix can be R2 or safe incidental B2. Expiry removes its
    # useful role, while that stored local explanation still determines whether
    # a later B3 could be harmless before the required R3.
    old = records.empty_play_routes(())
    masks = old.stage_identity_masks.at[0, :2].set(jnp.asarray((2, 4), jnp.uint32))
    masks = masks.at[1, :3].set(jnp.asarray((2097152, 2, 4), jnp.uint32))
    kinds = old.stage_roles.at[0, :2].set(jnp.asarray((1, 2), jnp.uint8))
    kinds = kinds.at[1, :3].set(jnp.asarray((1, 1, 2), jnp.uint8))
    ids = old.candidate_ids.at[0, 0, 0].set(0).at[0, 1, :2].set(jnp.asarray((2, 3)))
    ids = ids.at[1, :2, 0].set(jnp.asarray((0, 1)))
    ids = ids.at[1, 2, :2].set(jnp.asarray((2, 3)))
    routes = records.make_play_routes(
        old.identities.at[:2].set(3), old.alive.at[:2].set(True),
        masks, kinds, ids, old.conditional)
    return routes.replace(
        stage_retired=routes.stage_retired.at[0, 0].set(True).at[1, :2].set(True),
        done=routes.done.at[0, 0].set(True).at[1, 1].set(True),
        fulfilled_by=routes.fulfilled_by.at[0, 0].set(18).at[1, 1].set(18))


@pytest.mark.jax
def test_retired_local_prefix_keeps_its_original_later_stage_pairing():
    """Use the old first-B2 premise locally without combining independent groups."""
    # This is the retained local explanation. Its obsolete exact joint
    # support across a new independent group is deliberately outside this seam.
    routes = _paired_retired_prefixes()
    cards = jnp.arange(5, dtype=jnp.int32)
    raw = jnp.asarray((2097152, 2097154, 4198404, 4, 8), jnp.uint32)
    revealed = jnp.full(50, -1, jnp.int32).at[18].set(1)
    playable = jnp.uint32(2097152 | 4 | 32 | 1024 | 32768)
    views = support_lanes.group_views(
        routes, records.empty_save_routes(()), 4, cards, revealed, raw,
        jnp.zeros((5, 2), jnp.uint32), jnp.zeros(5, jnp.bool_),
        jnp.ones(5, jnp.bool_), jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32).at[1].set(1),
        jnp.uint32(3), playable)
    assert views.possible[:2].tolist() == [False, True]
    support = provenance.union(jnp.where(views.possible[:, None], views.domains, 0), 0)
    assert int(support[2]) == 4194308
    assert int(support[2]) & 4096 == 0
    windows = jnp.broadcast_to(raw, views.domains.shape)
    roles, ready = role_projection.group_laws(
        routes, records.empty_save_routes(()), 4, cards, support,
        views.domains, views.possible, windows, playable)
    assert roles[:2].tolist() == [[0] * 6] * 2
    assert ready[:2].tolist() == [[0] * 3] * 2
    assert routes.candidate_ids[1, :3, :2].tolist() == [[0, -1], [1, -1], [2, 3]]
