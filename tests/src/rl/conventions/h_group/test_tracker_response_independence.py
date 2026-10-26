"""Learn only from original responses that have an independent local explanation."""

import copy
from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, provenance, records, role_projection, scope_records
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.rule_hierarchy import RuleKind
from tests.src.rl.conventions.h_group import clue_rule_test_support
from tests.src.rl.conventions.h_group.response_learning_test_support import (
    _prepare_current_response_records, original_response_authority,
    original_response_records)
from tests.src.rl.conventions.h_group.scenario_support import Scenario


_prepare_three = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(3)))


@pytest.fixture(scope="module")
def known_original_red_one():
    """Earn Bob's actual original Red1 without supplying its resulting readiness.

    Returns:
        Actual Bob boundary after Alice's real accepted Rank1 clue.
    """
    # This fixture supplies the old future relationship. Its prerequisite is now
    # known through an actual clue; both possible future originals remain hidden.
    game = Scenario(3, {0: (3, 8, 13, 18, 23),
                        1: (0, 1, 21, 6, 11), 2: (2, 4, 9, 14, 19)})
    preview = game.evaluate((20,))
    assert preview.follows.tolist() == [[True]]
    update = game.advance(20)
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert int(game.state.hand_card_ids[0, 1, 0]) == 5
    assert bool(game.state.literal_positive[0, 5])
    return game


def _future_red_two_group(game, competing):
    """Supply the original same-owner future window beside real Rank1.

    Args:
        game: Copy of the genuine Bob turn, before his known original R1 plays.
        competing: Retain the second original7 in the same Bob future window.

    Returns:
        Scenario and group index, with only production-derived current facts.
    """
    # The historical fixture supplies the prerequisite/future relationship.
    # We retain those input records, never the expected learned R2 or permission.
    bank = game.state.clues
    group = int(bank.count[0])
    empty = records.empty_play_routes((1, 3))
    routes = records.make_play_routes(
        empty.identities.at[..., 0].set(2), empty.alive.at[..., 0].set(True),
        empty.stage_identity_masks.at[..., 0, :2].set(jnp.asarray((1, 2), jnp.uint32)),
        empty.stage_roles.at[..., 0, :2].set(jnp.asarray((1, 3), jnp.uint8)),
        empty.candidate_ids.at[..., 0, 0, 0].set(5)
            .at[..., 0, 1, 0].set(6).at[..., 0, 1, 1].set(7 if competing else -1),
        empty.conditional.at[..., 0, 1].set(True))
    bank = bank.replace(count=bank.count.at[0].add(1),
        giver=bank.giver.at[0, group].set(0), target=bank.target.at[0, group].set(2),
        kind=bank.kind.at[0, group].set(1), value=bank.value.at[0, group].set(2),
        touched_card_ids=bank.touched_card_ids.at[0, group, 0].set(10),
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(10),
        accepted=bank.accepted.at[0, :, group].set(True),
        play_routes=jax.tree.map(lambda old, new: old.at[:, :, group].set(new),
                                 bank.play_routes, routes))
    state = game.state.replace(clues=bank)
    prepared = _prepare_three(state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game, group


@pytest.mark.jax
@pytest.mark.parametrize("competing", (False, True), ids=("sole-original", "two-originals"))
def test_actual_same_owner_response_never_guesses_between_original_future_suppliers(
        known_original_red_one, competing):
    """Keep the positive original and hidden competitor controls.

    Args:
        known_original_red_one: Shared actual accepted Rank1 boundary.
        competing: Whether both original future cards can still supply Red2.
    """
    # Original5 really plays R1; it cannot prove which of originals6/7 is R2.
    # Both original candidates belong to that SAME responding Bob hand.
    game, group = _future_red_two_group(copy.copy(known_original_red_one), competing)
    assert game.state.hand_card_ids[0, 1, :3].tolist() == [5, 6, 7]
    routes = game.state.clues.play_routes
    assert routes.candidate_ids[0, 1, group, 0, 1, :2].tolist() == [6, 7 if competing else -1]
    assert routes.conditional[0, 1, group, 0, :2].tolist() == [False, True]
    preview = game.evaluate((5,))
    assert preview.follows.tolist() == [[True]]
    update = game.advance(5)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(update, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 5]) == 0
    assert int(game.authority.fireworks[0, 0].sum()) == 1
    assert game.state.hand_card_ids[0, 1, :2].tolist() == [6, 7]
    routes = game.state.clues.play_routes
    assert bool(routes.done[0, 1, group, 0, 0])
    assert int(routes.fulfilled_by[0, 1, group, 0, 0]) == 5
    assert int(game.state.ready.role_masks[0, 1, 1, 0, 2]) == (0 if competing else 2)
    assert int(game.state.ready.ready_masks[0, 1, 1, 0, 2]) == (0 if competing else 2)
    if competing:
        assert game.state.ready.role_masks[0, 1, 1, :2, 2].tolist() == [0, 0]
        assert game.state.ready.ready_masks[0, 1, 1, :2, 2].tolist() == [0, 0]
        assert int(routes.candidate_enabled[0, 1, group, 0, 1]) == 3
        assert bool(game.state.ready.condition_flags[0, 1, 1, 1])


@pytest.fixture(scope="module")
def original_optional_response_authority():
    """Share the real public setup beneath both supplied optional-group cases.

    Returns:
        Actual Alice authority retaining Cathy's original G4/G3/R3 cards.
    """
    # Both cases differ only in their declared original dependency edge. Share
    # the public history while later scenario holders receive immutable copies.
    return original_response_authority("none", older_green=True)


def _two_optional_red_groups(authority, dependent):
    """Reuse genuine stacks beside the source's two optional original groups.

    Args:
        authority: Shared genuine public setup, never mutated by these cases.
        dependent: Point the older R3 stage to the very newer focus being inferred.

    Returns:
        Real authority with current supplied groups and production-derived facts.
    """
    # Sources401/428 inject these original relationships. The shared history
    # supplies every physical card and public prerequisite without a fake World.
    # Cathy's actual G3/R3 pair stays the this fixture pair. Its older focus is
    # the Green sibling from428; the dependency assertion reads Cathy SELF,
    # where that older original still has both R4/G4 meanings.
    game = copy.copy(authority)
    bank = original_response_records(game, "older-play", newer_role=3, older_role=3)
    if dependent:
        routes = bank.play_routes
        bank = bank.replace(play_routes=routes.replace(
            candidate_ids=routes.candidate_ids.at[0, :, 6, 0, 1, 0].set(10)))
    return _prepare_current_response_records(game, bank)


@jax.jit
def _older_group_with_a_white_newer_focus(state, authority):
    """Ask only whether the original older group survives a local White3 input.

    Args:
        state: Original supplied records and current derived observer facts.
        authority: Genuine public stacks and stable original membership.

    Returns:
        Older local alternatives and their Red2 Finesse on original3.
    """
    # This explicit local component restriction is not a new public clue or a
    # rewritten ReadyFacts output. It tests exactly the original dependency edge.
    context = knowledge.prepare_context(state, authority, Topology.standard(5),
                                         jnp.asarray([[2]], jnp.int32))
    scope = jax.tree.map(lambda value: value[0, 0, 2], context.inputs)
    white = scope.cards == 10
    raw = jnp.where(white, jnp.uint32(1 << 17), scope.raw)
    ground = jnp.where(white, jnp.uint32(1 << 17), scope.ground)
    scope = scope._replace(raw=raw, ground=ground)
    routes, saves, focus, _ = scope_records.group_at(state.clues, 0, 2, 6)
    local = scope_records.views(routes, saves, focus, raw & ground,
                                scope.original_dependencies, scope)
    support = provenance.union(jnp.where(local.possible[:, None], local.domains, 0), 0)
    roles, _ = role_projection.group_laws(routes, saves, focus, scope.cards,
        support, local.domains, local.possible, jnp.broadcast_to(raw, local.domains.shape),
        scope.playable)
    position = jnp.argmax(scope.cards == 3)
    return local.possible[:2], roles[position, 2]


@pytest.mark.jax
def test_dependent_older_group_cannot_independently_explain_the_newer_red_response(
        original_optional_response_authority):
    """Keep the dependency law without its complete cross-group collapse.

    Args:
        original_optional_response_authority: Shared real public count/literal history.
    """
    # Older R4 itself requires newer original10 as R3. When that original is
    # locally W3, the older Red branch cannot independently explain an R2 play.
    game = _two_optional_red_groups(original_optional_response_authority, True)
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == 131076
    assert int(game.state.clues.play_routes.candidate_ids[0, 2, 6, 0, 1, 0]) == 10
    possible, finesse = _older_group_with_a_white_newer_focus(game.state, game.authority)
    assert possible.tolist() == [False, True]
    assert int(finesse) == 0
    preview = game.evaluate((6,))
    selected = game.advance(6)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 3]) == 1
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) & 4
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) & ~131076 == 0


@pytest.mark.jax
def test_two_optional_original_groups_do_not_create_an_independent_required_finesse():
    """Keep the non-circularity and individually justified pass progress."""
    # Alice must really see the duty-free White3/Green4 siblings. Seeing actual
    # R3 would give her an independent R2 duty despite Cathy's own uncertainty.
    # Both hidden-owner meanings remain; only the real White sibling is arranged.
    # Reserve the final fillers too: sorted draws would expose both R3 copies
    # to Cathy and legitimately eliminate her older Red alternative in advance.
    # Donald first clues Emily's threes, leaving her original Five on Chop for
    # Alice's genuine protective clue instead of repeating an earlier Five clue.
    authority = original_response_authority(
        "none", older_green=True, newer_focus_identity=17, response_draw=6,
        initial_emily_clue=30)
    game = _two_optional_red_groups(authority, False)
    assert int(game.authority.player_hands[0, 2, 2].argmax()) == 17
    assert not bool(game.state.literal_positive[0, 16])
    assert int(game.state.ready.role_masks[0, 0, 0, 2, 2]) == 0
    assert int(game.state.ready.ready_masks[0, 0, 0, 2, 2]) == 0
    # Cathy owns the hidden alternatives in the original scenario. Another
    # observer's foreign-hand deductions do not establish her own ambiguity.
    assert int(game.state.ready.role_masks[0, 2, 2, 0, 0]) == 8200
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == 131076
    assert int(game.state.ready.role_masks[0, 2, 0, 2, 2]) == 0
    assert int(game.state.ready.ready_masks[0, 2, 0, 2, 2]) == 0
    assert game.state.clues.play_routes.alive[0, 2, 6, :2].tolist() == [True, True]
    assert game.state.clues.play_routes.alive[0, 2, 8, :2].tolist() == [True, True]
    assert game.state.hand_card_ids[0, 2, :3].tolist() == [8, 9, 10]
    assert game.state.clues.focus_card_ids[0, 2, jnp.asarray([6, 8])].tolist() == [8, 10]
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 47)
    assert preview.follows.tolist() == [True], (
        preview.violations.tolist(), preview.capacity_overflow.tolist(),
        preview.unresolved.tolist(), diagnostic.rule_violations.tolist())
    assert preview.violations.tolist() == [False]
    assert diagnostic.rule_violations[..., RuleKind.FINESSE_RESPONSE].tolist() == [False]
    assert diagnostic.rule_follows[..., RuleKind.SAVE_PRINCIPLE].tolist() == [True]
    selected = game.advance(47)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    # The pass retires each local Red response, while both original focus cards
    # and the original Alice supplier remain attached to their own records.
    assert game.state.clues.play_routes.alive[0, 2, 6, :2].tolist() == [False, True]
    assert game.state.clues.play_routes.alive[0, 2, 8, :2].tolist() == [False, True]
    assert game.state.hand_card_ids[0, 2, :3].tolist() == [8, 9, 10]
    assert game.state.clues.focus_card_ids[0, 2, jnp.asarray([6, 8])].tolist() == [8, 10]
    assert game.state.clues.play_routes.candidate_ids[0, 2, 8, 0, 0, 0].tolist() == 3


def _public_duplicate_response_geometry():
    """Keep Alice's original B2 while actually building the Red/White/Blue stacks.

    Returns:
        Actual Alice turn with originals2 B2,3 R2 and Cathy10 R3 still held.
    """
    # The short public history never removes Alice's independent B2. Bob and
    # Cathy supply actual R1/B1, then Bob supplies W1/W2. Unrelated discards
    # return Alice's real turn without forcing the source's old R2 response.
    game = Scenario(5, {
        0: (4, 6, 21, 1), 1: (0, 10, 15, 16),
        2: (20, 7, 2, 17), 3: (8, 13, 23, 18), 4: (5, 11, 12, 24),
    }, draws=(7, 10, 5, 22, 8, 3, 13))
    history = (28, 4, 4, 28, 29, 29, 5, 31, 28, 29, 29, 5, 0, 0, 0)
    tokens = (7, 7, 7, 6, 5, 4, 4, 3, 2, 1, 0, 0, 1, 2, 3)
    for action, remaining in zip(history, tokens, strict=True):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
        assert int(game.authority.info_tokens.sum()) == remaining
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 0, 0, 2, 1]]
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    assert game.state.hand_card_ids[0, 0, 2:].tolist() == [2, 3]
    assert int(game.state.hand_card_ids[0, 2, 0]) == 10
    assert game.state.revealed_identities[0, jnp.asarray([4, 8, 6, 7])].tolist() == [0, 20, 15, 16]
    return game


def _duplicate_response_literals(game):
    """Declare only the original unary clue premises on the real cards.

    Args:
        game: Genuine public boundary with the independently retained B2 copy.
    """
    # The archive supplies these exact unary domains. They remain physically
    # true here: original2 is B2, original3 is R2 and original10 is R3.
    authority = game.authority
    knowledge_words = authority.card_knowledge
    ranks, colors = authority.ranks_revealed, authority.colors_revealed
    literals, positive = game.state.literal_masks, game.state.literal_positive
    for owner, slot, card, word, rank in (
            (0, 2, 2, 1 << 21, 1), (0, 3, 3, 2 | (1 << 21), 1),
            (2, 0, 10, 131076, 2)):
        domain = ((jnp.uint32(word) >> jnp.arange(25, dtype=jnp.uint32)) & 1)
        knowledge_words = knowledge_words.at[0, owner, slot].set(
            domain.astype(knowledge_words.dtype))
        ranks = ranks.at[0, owner, slot, rank].set(1)
        literals = literals.at[0, card].set(jnp.uint32(word))
        positive = positive.at[0, card].set(True)
    colors = colors.at[0, 0, 2, 4].set(1)
    game.authority = authority.replace(card_knowledge=knowledge_words,
                                       ranks_revealed=ranks, colors_revealed=colors)
    game.state = game.state.replace(literal_masks=literals, literal_positive=positive)


def _duplicate_response_records(game):
    """Supply the source's tentative group and two independent weak touch inputs.

    Args:
        game: Real arranged boundary carrying the source's explicit unary clues.

    Returns:
        Scenario with current producer-derived support, duplication and permissions.
    """
    # As in this fixture, these three original records are component premises.
    # All other card knowledge remains ordinary; no expected GoodTouch, Duplicate
    # or response field is supplied as an input to production.
    bank = records.empty(1, Topology.standard(5))
    empty = bank.play_routes
    routes = records.make_play_routes(
        empty.identities.at[0, :, 0, :2].set(jnp.asarray((2, 17), jnp.int8)),
        empty.alive.at[0, :, 0, :2].set(True),
        empty.stage_identity_masks.at[0, :, 0, 0, 0].set(2),
        empty.stage_roles.at[0, :, 0, 0, 0].set(3),
        empty.candidate_ids.at[0, :, 0, 0, 0, 0].set(3), empty.conditional)
    bank = bank.replace(count=bank.count.at[0].set(3),
        giver=bank.giver.at[0, :3].set(jnp.asarray((1, 4, 4))),
        target=bank.target.at[0, :3].set(jnp.asarray((2, 0, 0))),
        kind=bank.kind.at[0, :3].set(jnp.asarray((1, 1, 0), jnp.int8)),
        value=bank.value.at[0, :3].set(jnp.asarray((2, 1, 4), jnp.int8)),
        touched_card_ids=bank.touched_card_ids.at[0, 0, 0].set(10)
            .at[0, 1, 3].set(3).at[0, 2, 2].set(2),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(10),
        accepted=bank.accepted.at[0, :, :3].set(True), play_routes=routes,
        touch_masks=bank.touch_masks.at[0, :, 1, 3].set(2 | (1 << 21))
            .at[0, :, 2, 2].set(1 << 21),
        touch_strength=bank.touch_strength.at[0, :, 1, 3].set(1)
            .at[0, :, 2, 2].set(1),
        touch_dependencies=bank.touch_dependencies.at[0, :, 1, 3].set(
            provenance.card_bits(jnp.int32(3)))
            .at[0, :, 2, 2].set(provenance.card_bits(jnp.int32(2))))
    return _prepare_current_response_records(game, bank)


@pytest.mark.jax
def test_duplicate_filtered_independent_touch_cannot_choose_the_tentative_focus():
    """Keep the useful R2, independent B2 and both focus explanations."""
    # Original2 is genuinely held B2, and original3 really is the R2 response.
    # Their old weak notes are input premises, while production must derive why
    # B2 is redundant on3 and only R2 remains useful there.
    game = _public_duplicate_response_geometry()
    _duplicate_response_literals(game)
    game = _duplicate_response_records(game)
    assert int(game.state.literal_masks[0, 2]) == 1 << 21
    assert int(game.state.literal_masks[0, 3]) == 2 | (1 << 21)
    assert int(game.state.ready.grounded_masks[0, 0, 0, 3]) == 2 | (1 << 21)
    assert int(game.state.ready.good_touch_masks[0, 0, 0, 3]) == 2
    assert int(game.state.ready.duplicated_masks[0, 0, 0, 3]) == 1 << 21
    assert int(game.state.ready.role_masks[0, 2, 2, 0, 0]) == 131076
    assert int(game.state.clues.touch_strength[0, 2, 1, 3]) == 1
    assert int(game.state.clues.touch_strength[0, 2, 2, 2]) == 1
    preview = game.evaluate((7,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    selected = game.advance(7)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 3]) == 1
    assert int(game.authority.fireworks[0, 0].sum()) == 2
    assert int(game.state.hand_card_ids[0, 0, 2]) == 2
    assert int(game.state.hand_card_ids[0, 2, 0]) == 10
    assert int(game.state.ready.role_masks[0, 2, 2, 0, 0]) == 131076
