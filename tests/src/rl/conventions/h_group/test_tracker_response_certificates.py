"""Keep original response alternatives separate from unconditional evidence."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, records, scope_records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    matching_oracle, record_support, scenario_support,
)


_context = jax.jit(partial(knowledge.prepare_context, topology=Topology.standard(2)))
_project = jax.jit(partial(knowledge.project_ready, topology=Topology.standard(2)))
_group_laws = jax.jit(partial(scope_records.project_clues, include_guarantees=True))


def _original_optional_source_group(keep_retired):
    """Declare a pending R1 source beside an optional retired focus meaning.

    Args:
        keep_retired: Keep the original stage-free Y2 identity alternative.

    Returns:
        Current typed clue records with unchanged original source0 and focus2.
    """
    # The two identical Y2 rows belonged to the removed compiler. As in
    # the approved port, distinguish retiredY2 from activeR2 and keep both
    # literal possibilities. This avoids an artificial literal contradiction.
    bank = records.empty(1, Topology.standard(2))
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, :, 0, :2].set(jnp.asarray((1, 6), jnp.int8)),
        old.alive.at[0, :, 0, 0].set(True).at[0, :, 0, 1].set(keep_retired),
        old.stage_identity_masks.at[0, :, 0, 0, 0].set(1),
        old.stage_roles.at[0, :, 0, 0, 0].set(3),
        old.candidate_ids.at[0, :, 0, 0, 0, 0].set(0),
        old.conditional.at[0, :, 0, 0, 0].set(True))
    routes = routes.replace(retired=routes.retired.at[0, :, 0, 1].set(True))
    return bank.replace(
        count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(1),
        target=bank.target.at[0, 0].set(0),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(2),
        accepted=bank.accepted.at[0, :, 0].set(True), play_routes=routes)


def _original_optional_source_charge_boundary(keep_retired):
    """Prepare two physical R1 copies with only one independent useful promise.

    Args:
        keep_retired: Keep the same-clue alternative that avoids the source duty.

    Returns:
        Real physical deal with explicit component premises and prepared context.
    """
    # These are original supplied records, not a public admission claim. Both
    # R1 copies physically exist; only the selected pending lane asks source0
    # for a second useful R1 beside independently promised original1.
    game = scenario_support.Scenario(
        2, {0: (0, 0, 6, 10, 15), 1: (1, 7, 11, 16, 21)})
    words = jnp.asarray((1, 1, 66, 1024, 32768, 2, 128, 2048, 65536, 2097152),
                        jnp.uint32)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    membership = ((words[:, None] & bits) != 0).reshape((1, 2, 5, 25))
    game.authority = game.authority.replace(
        card_knowledge=membership.astype(game.authority.card_knowledge.dtype))
    state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, :10].set(words),
        clues=_original_optional_source_group(keep_retired))
    masks, strength = (0, 1, 0, 0, 0), (0, 2, 0, 0, 0)
    plan = record_support.touch_only_plan(state, (masks,) * 2, (strength,) * 2)
    game.state = records.insert(state, plan, plan.classification.follows)
    return game, _context(game.state, game.authority)


@pytest.mark.jax
@pytest.mark.parametrize("keep_retired", (True, False), ids=("optional-source", "mandatory-source"))
def test_optional_original_source_does_not_charge_every_focus_alternative(keep_retired):
    """Keep an optional response distinct from an independent useful promise.

    Args:
        keep_retired: The original stage-free identity can avoid the R1 duty.
    """
    # The old generic infeasibility answer promoted a pending source into a
    # second strong useful promise. Current duties can remain duplicated: a
    # pending Fin is not independently positive evidence for its own usefulness.
    game, context = _original_optional_source_charge_boundary(keep_retired)
    scope = knowledge.select_inputs(context.inputs, (0, 0, 0))
    physical = matching_oracle.support(
        (1, 1, 66, 1024, 32768), (True,) * 5, tuple(scope.capacity.tolist()))
    assert physical.feasible and physical.masks[:3] == (1, 1, 66)
    assert game.state.literal_masks[0, :3].tolist() == [1, 1, 66]
    assert context.base.positive[0, 0, :2].tolist() == [0, 1]
    assert context.base.strong[0, 0, :2].tolist() == [False, True]
    routes, saves, focus, accepted = scope_records.group_at(game.state.clues, 0, 0, 0)
    assert bool(accepted) and int(focus) == 2
    assert routes.candidate_ids[0, 0].tolist() == [0, -1, -1, -1, -1]
    assert bool(routes.conditional[0, 0])
    local = scope_records.views(routes, saves, focus, scope.raw,
                                scope.original_dependencies, scope)

    # Both lanes remain locally compatible. Only the mandatory case can issue
    # the shared R1 duty; its duplication never silently releases that duty.
    assert local.possible[:2].tolist() == [True, keep_retired]
    assert bool(context.feasible[0, 0, 0])
    sources = knowledge.select_inputs(context.sources, (0, 0, 0))
    law = _group_laws(context.support[0, 0, 0], context.dependencies[0, 0, 0],
                      sources, game.state.clues, jnp.int32(0), jnp.int32(0), scope)
    facts = _project(context, game.state.clues).ready
    assert int(law[3]) == (0 if keep_retired else 3)
    assert int(facts.support_masks[0, 0, 0, 0]) == 1
    assert int(facts.role_masks[0, 0, 0, 0, 2]) == (0 if keep_retired else 1)
    assert int(facts.ready_masks[0, 0, 0, 0, 2]) == (0 if keep_retired else 1)
    assert int(facts.good_touch_masks[0, 0, 0, 0]) == 0
    assert int(facts.duplicated_masks[0, 0, 0, 0]) == 1


def _original_response_groups(groups):
    """Supply one or two original groups explaining the same R1 response.

    Args:
        groups: Number of independent original focus groups, one or two.

    Returns:
        Current records retaining an R2 Finesse and a direct Y2 sibling per group.
    """
    # These are the declared explanation premises, not an admission
    # claim. Every group keeps its own focus while sharing original responder0.
    bank = records.empty(1, Topology.standard(2))
    play = bank.play_routes
    for group in range(groups):
        bank = bank.replace(
            giver=bank.giver.at[0, group].set(0),
            target=bank.target.at[0, group].set(1),
            kind=bank.kind.at[0, group].set(1),
            value=bank.value.at[0, group].set(1),
            accepted=bank.accepted.at[0, :, group].set(True),
            focus_card_ids=bank.focus_card_ids.at[0, :, group].set(5 + group))
        play = play.replace(
            identities=play.identities.at[0, :, group, :2].set(jnp.asarray((1, 6), jnp.int8)),
            alive=play.alive.at[0, :, group, :2].set(True),
            stage_identity_masks=play.stage_identity_masks.at[0, :, group, 0, 0].set(1),
            stage_roles=play.stage_roles.at[0, :, group, 0, 0].set(3),
            candidate_ids=play.candidate_ids.at[0, :, group, 0, 0, 0].set(0))
    play = records.make_play_routes(
        play.identities, play.alive, play.stage_identity_masks, play.stage_roles,
        play.candidate_ids, play.conditional)
    return bank.replace(count=bank.count.at[0].set(groups), play_routes=play)


def _original_response_certificate_boundary(groups):
    """Prepare a real response beside independently supplied original groups.

    Args:
        groups: One sufficient explanation or two alternative explaining groups.

    Returns:
        Genuine physical game whose response facts come from current knowledge.
    """
    # Public Y1 makes direct Y2 a genuine sibling. One Y2 and one R2 in the
    # two-group case preserve R1/R2 uncertainty on the concealed responder.
    bob = (1, 7, 12, 18, 23) if groups == 1 else (6, 1, 12, 18, 23)
    game = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: bob}, draws=(4,))
    for action in (6, 19):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(axis=-1).tolist() == [[0, 1, 0, 0, 0]]
    assert game.state.hand_card_ids[0, 0].tolist() == [0, 2, 3, 4, 10]
    assert int(game.authority.cur_player_idx[0].argmax()) == 0

    # The original source has no independent touch or literal play proof. Only
    # current typed clue records can justify its eventual explanatory response.
    bob_words = (66, 128, 4096, 262144, 8388608)
    if groups == 2:
        bob_words = (66, 66, 4096, 262144, 8388608)
    words = jnp.asarray((3, 1024, 32768, 1048576, 16) + bob_words, jnp.uint32)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    membership = ((words[:, None] & bits) != 0).reshape((1, 2, 5, 25))
    game.authority = game.authority.replace(
        card_knowledge=membership.astype(game.authority.card_knowledge.dtype))
    ids = game.state.hand_card_ids.reshape(-1)
    state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, ids].set(words),
        clues=_original_response_groups(groups))
    result = _project(_context(state, game.authority), state.clues)
    assert result.unresolved.tolist() == [False]
    game.state = state.replace(ready=result.ready, unresolved=result.unresolved)
    return game


def _assert_original_response_progress(game, groups, narrowed):
    """Check physical completion separately from trusted explanation learning.

    Args:
        game: Returned boundary after the real successful R1 play.
        groups: Number of original explaining groups.
        narrowed: Whether one complete explanation can select its own R2 focus.
    """
    # Revealing the original responder always completes its public stage. A
    # replacement receives no old obligation, even if explanation trust failed.
    assert int(game.state.revealed_identities[0, 0]) == 0
    assert game.state.hand_card_ids[0, 0].tolist() == [2, 3, 4, 10, 11]
    assert int(game.state.literal_masks[0, 11]) == (1 << 25) - 1
    assert not bool(game.state.literal_positive[0, 11])
    bank = game.state.clues
    assert bank.focus_card_ids[0, 1, :groups].tolist() == list(range(5, 5 + groups))
    assert bank.play_routes.candidate_ids[0, 1, :groups, 0, 0, 0].tolist() == [0] * groups
    assert bank.play_routes.done[0, 1, :groups, 0, 0].tolist() == [True] * groups
    assert bank.play_routes.fulfilled_by[0, 1, :groups, 0, 0].tolist() == [0] * groups
    assert bank.play_routes.alive[0, 1, :groups, :2].tolist() == [[True, not narrowed]] * groups
    expected = [2 if narrowed else 66] * groups
    assert game.state.ready.support_masks[0, 1, 1, :groups].tolist() == expected


@pytest.mark.jax
@pytest.mark.parametrize("groups", (1, 2), ids=("one-reason", "two-reasons"))
@pytest.mark.parametrize("incomplete", (False, True), ids=("complete", "incomplete"))
def test_response_learning_requires_complete_and_unique_original_explanation(groups, incomplete):
    """Keep the complete-status and overlapping-explanation controls.

    Args:
        groups: One original explaining focus or two independently sufficient ones.
        incomplete: Supply the original failed proof-status component control.
    """
    # The old first-witness search and Truth layout are retired. Current native
    # knowledge produces permission; the real response tests what it may teach.
    game = _original_response_certificate_boundary(groups)
    assert int(game.state.ready.grounded_masks[0, 1, 0, 0]) == 3
    assert int(game.state.ready.support_masks[0, 1, 0, 0]) == 3
    assert int(game.state.ready.good_touch_masks[0, 1, 0, 0]) == 0
    assert game.state.ready.support_masks[0, 1, 1, :groups].tolist() == [66] * groups
    assert not bool(game.state.literal_positive[0, 0])
    complete_preview = game.evaluate((5,))
    assert complete_preview.follows.tolist() == [[True]]
    assert complete_preview.violations.tolist() == [[False]]

    # Incomplete calculation is an explicit original consumer premise, not a
    # claim that this otherwise sound public deal generates a failure itself.
    game.state = game.state.replace(unresolved=jnp.asarray([incomplete]))
    preview = game.evaluate((5,))
    update = game.advance(5)
    assert update.follows.tolist() == [not incomplete]
    assert update.violations.tolist() == [False]
    assert update.unresolved.tolist() == [incomplete]
    assert update.capacity_overflow.tolist() == [False]
    for name in ("follows", "violations", "unresolved", "capacity_overflow"):
        assert getattr(preview, name)[:, 0].tolist() == getattr(update, name).tolist()
    _assert_original_response_progress(game, groups, groups == 1 and not incomplete)


@pytest.mark.jax
def test_positive_touch_still_learns_when_hidden_cards_cannot_exhaust_unsafe_copies():
    """Retain necessary response learning when ordinary play remains unsafe."""
    # Alice's old weak touch allows R1 or R2. Only R1 is playable, and Bob
    # has just one possible R2 slot while both physical R2 copies remain.
    # His concealed hand therefore cannot make Alice's touch safely playable.
    game = _original_response_certificate_boundary(1)
    masks, strength = (3, 0, 0, 0, 0), (1, 0, 0, 0, 0)
    plan = record_support.touch_only_plan(game.state, (masks,) * 2, (strength,) * 2)
    state = records.insert(game.state, plan, plan.classification.follows)
    prepared = _project(_context(state, game.authority), state.clues)
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    assert int(game.state.ready.good_touch_masks[0, 1, 0, 0]) == 3
    assert int(game.state.ready.support_masks[0, 1, 1, 0]) == 66

    # The actual original R1 response must still identify Bob's R2 focus.
    # Preview and selected execution agree, and the replacement has no duty.
    preview = game.evaluate((5,))
    update = game.advance(5)
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert preview.follows[:, 0].tolist() == update.follows.tolist()
    _assert_original_response_progress(game, 1, True)


def _pooled_original_response_boundary():
    """Prepare a later original Play supplier beside a competing Finesse.

    Returns:
        Actual Alice turn with two supplied original groups and derived facts.
    """
    # The real Y1 setup preserves Alice's original0 and Bob's original7, both
    # physical R1 copies. Bob's two focus cards remain distinct Y2 and R2.
    game = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: (6, 1, 0, 18, 23)}, draws=(4,))
    for action in (6, 19):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert int(game.authority.cur_player_idx[0].argmax()) == 0

    # These are explicit original-record and literal component premises. The
    # responding card remains R1/R2, so ordinary safety cannot explain its play.
    words = jnp.asarray(
        (3, 1024, 32768, 1048576, 16, 66, 66, 1, 262144, 8388608),
        jnp.uint32)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    membership = ((words[:, None] & bits) != 0).reshape((1, 2, 5, 25))
    game.authority = game.authority.replace(
        card_knowledge=membership.astype(game.authority.card_knowledge.dtype))
    bank = _original_response_groups(2)
    routes = bank.play_routes
    routes = routes.replace(
        stage_roles=routes.stage_roles.at[0, :, 0, 0, 0].set(1),
        candidate_ids=routes.candidate_ids.at[0, :, 0, 0, 0, :2].set(
            jnp.asarray((7, 0), routes.candidate_ids.dtype)),
        candidate_enabled=routes.candidate_enabled.at[0, :, 0, 0, 0].set(3))
    ids = game.state.hand_card_ids.reshape(-1)
    state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, ids].set(words),
        clues=bank.replace(play_routes=routes))
    prepared = _project(_context(state, game.authority), state.clues)
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(
        ready=prepared.ready, unresolved=prepared.unresolved)
    return game


@pytest.mark.jax
def test_later_original_play_supplier_preserves_competing_finesse_meanings():
    """Keep both focus meanings when another original Play explains the reply."""
    # The first Play candidate is Bob's original7. Alice instead plays its
    # second original0, which is also the newer group's sole Finesse candidate.
    game = _pooled_original_response_boundary()
    bank = game.state.clues
    assert game.state.hand_card_ids[0, 1, 2].item() == 7
    assert bank.play_routes.candidate_ids[0, 1, 0, 0, 0].tolist() == [
        7, 0, -1, -1, -1]
    assert bank.play_routes.stage_roles[0, 1, :2, 0, 0].tolist() == [1, 3]
    assert game.state.ready.grounded_masks[0, 1, 0, 0].item() == 3
    assert game.state.ready.good_touch_masks[0, 1, 0, 0].item() == 0
    assert game.state.ready.support_masks[0, 1, 1, :2].tolist() == [66, 66]
    preview = game.evaluate((5,))
    selected = game.advance(5)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == (
            getattr(preview, name)[:, 0].tolist())

    # Either original can finish the old Play. Neither explanation may claim
    # that this response uniquely selects the newer focus's Red interpretation.
    after = game.state.clues.play_routes
    assert game.state.revealed_identities[0, 0].item() == 0
    assert after.done[0, 1, :2, 0, 0].tolist() == [True, True]
    assert after.fulfilled_by[0, 1, :2, 0, 0].tolist() == [0, 0]
    assert after.candidate_ids[0, 1, 0, 0, 0].tolist() == [7, 0, -1, -1, -1]
    assert after.alive[0, 1, 1, :2].tolist() == [True, True]
    assert game.state.ready.support_masks[0, 1, 1, 1].item() == 66
