"""Keep each proposed local meaning beside its own original supplier charge."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import (
    authority, clue_rules, connection_rules, knowledge, prospective,
    provenance, records, support_lanes,
)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


def _rank_two_context(game):
    """Prepare actual original observer facts for Alice's Rank2 Cathy request.

    Args:
        game: Genuine returned authority and tracker after the source history.

    Returns:
        Shared prepared context, public Rank2 clue and native connection inputs.
    """
    # The candidate gets actual environment legality and current public touches.
    # All original source and useful-count facts still come from production.
    topology = Topology.standard(3)
    _, _, legal = scenario_support._actor_inputs(game.authority, game.environment)
    actions = jnp.asarray((26,), jnp.int32)
    active = legal[actions].astype(jnp.bool_)
    shared = prospective.prepare(game.state, game.authority, active, topology)
    clue = authority.decode_clue(shared.state, game.authority, actions, active, topology)
    context = clue_rules._context(
        shared.state, game.authority, clue, topology, shared.prepared, shared.original_ready)
    state = shared.state.replace(ready=context.ready)
    touch = clue_rules._touch_values(state, context)
    immediate, future = clue_rules._direct_masks(state, game.authority, context)
    inputs = clue_rules._connection_inputs(
        state, game.authority, context, immediate | future, touch.known_side,
        shared.prepared)
    return shared.prepared, clue, inputs


def _known_red_supplier_candidate(known=True):
    """Prepare the original independently known Red1 and its no-source control.

    Args:
        known: Use genuine Rank1/Red source clues, or unrelated control clues.

    Returns:
        Genuine game, native original context, public clue and connection inputs.
    """
    # Alice actually plays Y1, enabling direct Y2. The positive history learns
    # her surviving R1; the control leaves it unknown through unrelated clues.
    # Neither history positively marks Bob's original R1.
    game = scenario_support.Scenario(3, {
        0: (5, 0, 12, 18, 24), 1: (7, 11, 16, 21, 0),
        2: (1, 8, 13, 17, 22),
    }, draws=(6,))
    history = (5, 25, 10) if known else (5, 12, 14)
    for action in history:
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]
    context, clue, inputs = _rank_two_context(game)
    return game, context, clue, inputs


def _known_yellow_supplier_candidate():
    """Produce the color-swapped old Yellow1 through actual Rank1/Yellow clues.

    Returns:
        Genuine game, native original context, public clue and connection inputs.
    """
    # Swapping every Red/Yellow identity preserves physical copy counts. Alice
    # plays R1; the remaining two players identify her surviving original Y1.
    # Bob's newest Y1 remains an unmarked separate copy in the actual deal.
    game = scenario_support.Scenario(3, {
        0: (0, 5, 12, 18, 24), 1: (2, 11, 16, 21, 5),
        2: (6, 3, 13, 17, 22),
    }, draws=(1,))
    for action in (5, 25, 11):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]
    context, clue, inputs = _rank_two_context(game)
    return game, context, clue, inputs


def _rank_two_lane(identity, supplier_word=0):
    """Declare one candidate with its own direct or new-supplier commitment.

    Args:
        identity: Proposed R2 or Y2 focus identity index.
        supplier_word: Required original Bob9 identity, or zero for direct play.

    Returns:
        Current Lane containing precisely that original local prescription.
    """
    # This is a candidate premise, rather than an assertion that grammar chose
    # a second supplier over the old one. Its safety is tested independently.
    needs_supplier = supplier_word != 0
    masks = jnp.zeros(4, jnp.uint32).at[0].set(supplier_word)
    roles = jnp.zeros(4, jnp.uint8).at[0].set(3 * int(needs_supplier))
    candidates = jnp.full((4, 5), -1, jnp.int32)
    candidates = candidates.at[0, 0].set(9 if needs_supplier else -1)
    return connection_rules.Lane(
        jnp.int8(identity), jnp.bool_(True), jnp.bool_(True),
        masks, roles, candidates, jnp.zeros(4, jnp.bool_))


def _candidate_reader_views(game, context, clue, proposals, safe):
    """Read the surviving candidate records in Bob and Cathy's hidden frame.

    Args:
        game: Genuine source history and returned tracker.
        context: Production's shared original observer preparation.
        clue: Actual candidate Rank2 literal geometry.
        proposals: Original current Lane prescriptions, in R2 then Y2 order.
        safe: Actual per-lane admission safety, in R2 then Y2 order.

    Returns:
        Current candidate routes and native per-alternative reader projection.
    """
    # Production discards unsafe candidates before retention. Only the two
    # explicit prescriptions are supplied; no source strength or domain is set.
    scope = knowledge.select_inputs(context.inputs, (0, 1, 2))
    ledger = authority.condition_literals(game.state, clue)
    support = ledger[0, scope.cards] & scope.ground
    routes = records.empty_play_routes(())
    # Use the same compact original IDs as the retained route bank.
    candidates = jnp.stack([lane.candidates for lane in proposals])
    routes = records.make_play_routes(
        routes.identities.at[:2].set(jnp.stack([lane.identity for lane in proposals])),
        routes.alive.at[:2].set(safe),
        routes.stage_identity_masks.at[:2].set(jnp.stack([lane.masks for lane in proposals])),
        routes.stage_roles.at[:2].set(jnp.stack([lane.roles for lane in proposals])),
        routes.candidate_ids.at[:2].set(candidates.astype(routes.candidate_ids.dtype)),
        routes.conditional.at[:2].set(jnp.stack([lane.conditional for lane in proposals])))
    local = support_lanes.group_views(
        routes, records.empty_save_routes(()), jnp.int32(10), scope.cards,
        scope.revealed, support, scope.original_dependencies,
        scope.strong, scope.hidden, scope.capacity, scope.dead, scope.playable)
    return routes, local


def _assert_old_supplier_reuse(game, context, clue, facts, identity, word):
    """Keep natural old-source reuse safe beside the direct focus alternative.

    Args:
        game: Genuine source history and returned tracker.
        context: Native current observer preparation.
        clue: Actual candidate Rank2 clue.
        facts: Actual native giver's connection input.
        identity: Focus identity requiring the already known lower-rank source.
        word: Exact independently known original supplier identity.
    """
    # A real existing Play stage uses the old card rather than making another
    # useful promise. Check the producer's complete local safety contract.
    proposals = tuple(connection_rules._lane(facts, jnp.int32(value), jnp.uint32(0))
                      for value in (1, 6))
    natural = proposals[(identity == 6)]
    assert bool(natural.valid)
    assert natural.roles.tolist() == [1, 0, 0, 0]
    assert natural.masks.tolist() == [word, 0, 0, 0]
    assert natural.candidates[0].tolist() == [1, -1, -1, -1, -1]
    outside = provenance.union(facts.wait_sources, 0)
    safe = jnp.asarray([lane.valid & connection_rules._stage_safe(
        facts, lane, jnp.bool_(False)) & connection_rules._prefix_safe(facts, lane, outside)[0]
        for lane in proposals])
    assert safe.tolist() == [True, True]

    # Both original readers inherit the same public side facts. Neither may
    # acquire the hypothetical extra-supplier pin from the rejected proposal.
    routes, local = _candidate_reader_views(game, context, clue, proposals, safe)
    assert local.possible[:2].tolist() == [True, True]
    assert local.domains[:2, 10].tolist() == [2, 64]
    assert int(routes.masks) == 66
    shared = provenance.union(jnp.where(local.possible[:, None], local.domains, 0), 0)
    assert int(shared[10]) == 66
    assert int(shared[9]) != word


@pytest.mark.jax
def test_old_useful_red_one_rejects_only_the_extra_original_supplier_lane():
    """Reject the proposed extra R1 while preserving direct Y2 and old-R1 reuse."""
    # Sources bounded_clue_queries43/incoming_premises60 supplied Rank2 focus
    # alternatives beside an impossible literal R1 side touch. Preserve their
    # local charge law with a real old donor and explicit supplier prescriptions.
    # These candidate prescriptions do not claim actual grammar admission.
    game, context, clue, inputs = _known_red_supplier_candidate()
    facts = jax.tree.map(lambda value: value[0, 0], inputs)
    assert game.authority.fireworks.sum(-1).tolist() == [[0, 1, 0, 0, 0]]
    assert game.state.hand_card_ids[0, 0, 0].item() == 1
    assert game.state.literal_masks[0, 1].item() == 1
    assert game.state.ready.good_touch_masks[0, 0, 0, 0].item() == 1
    assert bool(context.base.strong[0, 0, 0])
    assert int(facts.counts[0]) == 1
    assert facts.cards[9].item() == 9
    assert not bool(game.state.literal_positive[0, 9])
    raw = np.asarray(context.inputs.raw).copy()

    # R2's proposed new Bob9 Finesse cannot borrow direct Y2's absent R1
    # charge. The existing producer rejects that lane before records are read.
    proposals = (_rank_two_lane(1, 1), _rank_two_lane(6))
    safe = jnp.asarray([connection_rules._stage_safe(
        facts, lane, jnp.bool_(False)) for lane in proposals])
    assert safe.tolist() == [False, True]
    routes, local = _candidate_reader_views(game, context, clue, proposals, safe)
    assert local.possible[:2].tolist() == [False, True]
    admitted = jnp.where(local.possible[:2], local.domains[:2, 10], 0)
    assert admitted.tolist() == [0, 64]
    assert int(routes.masks) == 64

    # Ordinary grammar can reuse the genuinely known older supplier instead.
    # Rejecting one extra-copy proposal must never reject every R2 explanation.
    _assert_old_supplier_reuse(game, context, clue, facts, identity=1, word=1)
    np.testing.assert_array_equal(context.inputs.raw, raw)


@pytest.mark.jax
def test_focus_copy_counts_restrict_only_its_original_supplier_alternative():
    """Keep a supplier's ordinary B2 possibility outside the conditioned G2 lane."""
    # Source route_implications312 supplies this local relation explicitly.
    # Choosing focus1=G2 spends its last copy: original0 becomes B2, and that
    # copy beside original3B2 leaves only W2 on original2 within this one lane.
    green, yellow, blue, white = 1 << 11, 1 << 6, 1 << 21, 1 << 16
    raw = jnp.asarray((green | blue, green | yellow, blue | white, blue), jnp.uint32)
    empty = records.empty_play_routes(())
    routes = records.make_play_routes(
        empty.identities.at[:2].set(jnp.asarray((11, 6), jnp.int8)),
        empty.alive.at[:2].set(True),
        empty.stage_identity_masks.at[0, 0].set(blue),
        empty.stage_roles.at[0, 0].set(1),
        empty.candidate_ids.at[0, 0, :2].set(jnp.asarray((2, 3), jnp.int32)),
        empty.conditional)
    capacities = jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32).at[11].set(1)
    local = support_lanes.group_views(routes, records.empty_save_routes(()), 1,
        jnp.arange(4), jnp.full(50, -1, jnp.int32), raw,
        jnp.zeros((4, 2), jnp.uint32), jnp.zeros(4, jnp.bool_),
        jnp.ones(4, jnp.bool_), capacities, jnp.uint32(1082401),
        jnp.uint32(2164802))
    assert local.possible.tolist() == [True, True] + [False] * 8
    assert int(local.domains[0, 0]) == blue
    assert int(local.domains[0, 2]) == white

    # Choosing Y2 does not consume G2 or force that second B2. Joining just
    # these two meanings retains the supplier's ordinary uncertainty and the
    # immutable original reader words; no complete-world choices are combined.
    assert int(local.domains[1, 2]) == blue | white
    shared = provenance.union(jnp.where(local.possible[:, None], local.domains, 0), 0)
    assert int(shared[2]) == blue | white
    assert raw.tolist() == [green | blue, green | yellow, blue | white, blue]


@pytest.mark.jax
def test_known_original_play_cannot_manufacture_a_prompt_on_the_other_copy():
    """Reuse the earned R1 without inventing a new Prompt on its unmarked copy."""
    # Source conditional_rules369 artificially prescribed Prompt on a known R1.
    # Current grammar reads that certainty as an existing Play. Test its actual
    # producer rather than applying the blind-Finesse safety check to role2.
    game, context, clue, inputs = _known_red_supplier_candidate()
    facts = jax.tree.map(lambda value: value[0, 0], inputs)
    assert int(facts.counts[0]) == 1
    assert int(facts.sources[0]) == int(facts.sources[9]) == 1
    assert facts.gotten[jnp.asarray((0, 9))].tolist() == [True, False]
    assert int(game.authority.player_hands[0, 1, 4].argmax()) == 0
    assert int(game.state.literal_masks[0, 1]) == 1

    # Two physical R1s can coexist. Only the already protected original may
    # supply this Prompt/Play lookup, and its known play permission determines
    # the role. The untouched second copy is absent from every candidate slot.
    supplier = connection_rules._clued_supplier(
        facts, jnp.int32(0), connection_rules._established(facts))
    assert int(supplier.role) == 1
    assert supplier.candidates.tolist() == [1, -1, -1, -1, -1]
    assert bool(supplier.independent) and bool(supplier.giver_valid)
    assert not bool(supplier.conditional)
    lane = connection_rules._lane(facts, jnp.int32(1), jnp.uint32(0))
    assert bool(lane.valid)
    assert lane.roles.tolist() == [1, 0, 0, 0]
    assert not bool(jnp.any(lane.roles == 2))
    assert not bool(jnp.any(lane.candidates == 9))
    _assert_old_supplier_reuse(game, context, clue, facts, identity=1, word=1)


@pytest.mark.jax
def test_one_local_supplier_pin_cannot_restrict_its_direct_yellow_sibling():
    """Keep both focus meanings without transferring one lane's R1 restriction."""
    # Source incoming_premises92 retains local side correlation without the
    # illegal Rank2/R1 literal-touch recipe. A native original supplier stage
    # now owns the R2-only restriction; direct Y2 has no such commitment.
    game, context, clue, inputs = _known_red_supplier_candidate(known=False)
    facts = jax.tree.map(lambda value: value[0, 0], inputs)
    assert game.authority.fireworks.sum(-1).tolist() == [[0, 1, 0, 0, 0]]
    assert not bool(context.base.strong[0, 0, 0])
    assert int(facts.counts[0]) == 0
    assert not bool(game.state.literal_positive[0, 9])
    raw = np.asarray(context.inputs.raw).copy()
    assert int(raw[0, 1, 2, 9]) == (1 << 25) - 1

    # With no independent old R1 promise, neither candidate overcharges the
    # useful copy. Both local meanings must survive their own native readers.
    proposals = (_rank_two_lane(1, 1), _rank_two_lane(6))
    safe = jnp.asarray([connection_rules._stage_safe(
        facts, lane, jnp.bool_(False)) for lane in proposals])
    assert safe.tolist() == [True, True]
    routes, local = _candidate_reader_views(game, context, clue, proposals, safe)
    assert local.possible[:2].tolist() == [True, True]
    assert local.domains[:2, 10].tolist() == [2, 64]
    assert int(routes.masks) == 66
    assert local.domains[:2, 9].tolist() == [1, 16777151]

    # R2 can identify its original supplier only conditionally. Joining this
    # clue's compatible alternatives preserves the Y2 reader's wider word.
    shared = provenance.union(jnp.where(local.possible[:, None], local.domains, 0), 0)
    assert int(shared[9]) == 16777151
    assert int(shared[9]) != 1
    np.testing.assert_array_equal(context.inputs.raw, raw)


@pytest.mark.jax
def test_old_useful_yellow_one_rejects_only_the_second_supplier_alternative():
    """Keep the weaker first alternative when the second overcharges Yellow1."""
    # Source prospective_touch_strength124 selects either local alternative.
    # Swap genuine Red/Yellow public evidence, rather than assigning conflicting
    # literal-touch strengths to one card by hand. Useful role commitments are
    # local to their current original supplier stage.
    game, context, clue, inputs = _known_yellow_supplier_candidate()
    facts = jax.tree.map(lambda value: value[0, 0], inputs)
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 0, 0, 0, 0]]
    assert game.state.hand_card_ids[0, 0, 0].item() == 1
    assert game.state.literal_masks[0, 1].item() == 32
    assert game.state.ready.good_touch_masks[0, 0, 0, 0].item() == 32
    assert int(facts.counts[5]) == 1
    assert facts.cards[9].item() == 9
    assert not bool(game.state.literal_positive[0, 9])
    raw = np.asarray(context.inputs.raw).copy()

    # Direct R2 is the first weaker meaning. The separate Y2 proposal asks for
    # an additional useful Y1 and cannot borrow the direct sibling's exemption.
    proposals = (_rank_two_lane(1), _rank_two_lane(6, 32))
    safe = jnp.asarray([connection_rules._stage_safe(
        facts, lane, jnp.bool_(False)) for lane in proposals])
    assert safe.tolist() == [True, False]
    routes, local = _candidate_reader_views(game, context, clue, proposals, safe)
    assert local.possible[:2].tolist() == [True, False]
    admitted = jnp.where(local.possible[:2], local.domains[:2, 10], 0)
    assert admitted.tolist() == [2, 0]
    assert int(routes.masks) == 2
    _assert_old_supplier_reuse(game, context, clue, facts, identity=6, word=32)
    np.testing.assert_array_equal(context.inputs.raw, raw)
