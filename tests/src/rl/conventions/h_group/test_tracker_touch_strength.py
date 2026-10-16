"""Preserve positive identity evidence separately from useful-copy strength."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import knowledge, prospective, provenance, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.conventions.h_group.record_support import touch_only_plan


@jax.jit
def _project_strength(state, boundary):
    """Read supplied record strength through the unchanged shared preparation.

    Args:
        state: Declared inserted component records on a genuine original-card map.
        boundary: Matching real physical authority with standard masked hands.

    Returns:
        Positive domains, strong flags, named roles, readiness and failure status.
    """
    # Preparation reads actual records in their original order. Its projection
    # then decides useful card facts without borrowing a supplied role Boolean.
    topology = Topology.standard(state.hand_card_ids.shape[1])
    context = knowledge.prepare_context(state, boundary, topology)
    result = knowledge.project_ready(context, state.clues, topology)
    return (context.base.raw[:, :, :2], context.base.positive[:, :, :2],
            context.base.strong[:, :, :2], result.ready.good_touch_masks[:, :, 0, :2],
            result.ready.role_masks[:, :, 0, :2],
            result.ready.ready_masks[:, :, 0, :2], result.unresolved)


@jax.jit
def _owner_relative_facts(state, boundary):
    """Read the supplied original source through every actual owner context.

    Args:
        state: Typed original touch records with their own evidence dependencies.
        boundary: Genuine physically consistent deal on the same stable IDs.

    Returns:
        Current complete card facts and explicit shared preparation status.
    """
    # Each owner conceals a different hand. Reading the same source through
    # those real contexts must not transfer an observer's visible identity.
    return knowledge.prepare_ready(state, boundary, Topology.standard(3))


@pytest.mark.jax
def test_positive_information_does_not_require_a_useful_copy():
    """Retain the same word3 under weak, strong and weak observer guarantees."""
    # Source good_touch_strength40 originally injects these component premises.
    # They do not claim that one actual clue admits every supplied strength.
    scenario = scenario_support.Scenario(
        3, {0: (0, 6, 12, 17, 22), 1: (2, 8, 13, 18, 23),
            2: (3, 9, 14, 19, 24)})
    masks = ((3, 0, 0, 0, 0),) * 3
    strength = ((1, 0, 0, 0, 0), (2, 0, 0, 0, 0), (1, 0, 0, 0, 0))
    plan = touch_only_plan(scenario.state, masks, strength)
    inserted = records.insert(scenario.state, plan, plan.classification.follows)
    raw, positive, strong, useful, roles, ready, unresolved = _project_strength(
        inserted, scenario.authority)

    # Every observer keeps the same original identity evidence. Only the
    # middle observer reserves a useful copy, and no named Play is invented.
    assert inserted.clues.touch_masks[0, :, 0, 0].tolist() == [3, 3, 3]
    assert inserted.clues.touch_strength[0, :, 0, 0].tolist() == [1, 2, 1]
    assert raw[0, :, 0].tolist() == [3, 3, 3]
    assert positive[0, :, 0].tolist() == [3, 3, 3]
    assert strong[0, :, 0].tolist() == [False, True, False]
    assert useful[0, :, 0].tolist() == [3, 3, 3]
    assert roles[0, :, 0].tolist() == [[0] * 6] * 3
    assert ready[0, :, 0].tolist() == [[0] * 3] * 3
    assert unresolved.tolist() == [False]
    assert inserted.hand_card_ids.tolist() == scenario.state.hand_card_ids.tolist()


@jax.jit
def _prospective_strength(state, boundary):
    """Read the same original guarantees in production's prospective context.

    Args:
        state: Typed inserted records declared as this component's premises.
        boundary: Matching genuine masked physical authority.

    Returns:
        Original hand identity words, positive words and useful-copy guarantees.
    """
    # The replacement has no separate incoming proof compiler. Candidate clues
    # borrow this shared context after passing any original response window.
    topology = Topology.standard(state.hand_card_ids.shape[1])
    shared = prospective.prepare(state, boundary, jnp.asarray([True]), topology)
    base = shared.prepared.base
    return base.raw[:, :, :5], base.positive[:, :, :5], base.strong[:, :, :5]


@pytest.mark.jax
def test_prospective_and_committed_touches_keep_the_same_guarantees():
    """Preserve both original word3 touches and their weak/strong distinction."""
    # Source good_touch_strength153 originally supplies touch-only incoming
    # premises. Current declared plans, record insertion and shared prospective
    # preparation retain that law without recreating the removed proof compiler.
    scenario = scenario_support.Scenario(
        3, {0: (0, 1, 12, 17, 22), 1: (2, 8, 13, 18, 23),
            2: (3, 9, 14, 19, 24)})
    masks = ((3, 3, 0, 0, 0),) * 3
    strength = ((1, 2, 0, 0, 0),) * 3
    plan = touch_only_plan(scenario.state, masks, strength)
    assert plan.touch_masks[0].tolist() == list(map(list, masks))
    assert (plan.touch_strength[0] == 2).tolist() == [[False, True, False, False, False]] * 3
    inserted = records.insert(scenario.state, plan, plan.classification.follows)
    raw, positive, strong, useful, roles, ready, unresolved = _project_strength(
        inserted, scenario.authority)
    temporary_raw, temporary_positive, temporary_strong = _prospective_strength(
        inserted, scenario.authority)

    # Every native consumer sees the same identities. A strong positive source
    # does not invent a named obligation or permit a mixed current/future play.
    for actual in (raw, positive, useful, temporary_raw[:, :, :2],
                   temporary_positive[:, :, :2]):
        assert actual[0].tolist() == [[3, 3]] * 3
    assert strong[0].tolist() == [[False, True]] * 3
    assert temporary_strong[0].tolist() == [[False, True, False, False, False]] * 3
    assert roles[0].tolist() == [[[0] * 6] * 2] * 3
    assert ready[0].tolist() == [[[0] * 3] * 2] * 3
    assert unresolved.tolist() == [False]
    assert not bool(scenario.state.clues.accepted.any())


@pytest.mark.jax
def test_group_insertion_preserves_positive_masks_and_observer_strengths():
    """Keep direct focus evidence separate from the two supplied side strengths."""
    # Source clue_strength_insertion112 originally supplies an R3 focus and
    # equal word3 side facts. This is the equivalent native record component,
    # not a claim that an opening public clue admits a stage-free future R3.
    scenario = scenario_support.Scenario(
        2, {0: (2, 0, 12, 17, 22), 1: (1, 8, 13, 18, 23)})
    plan = touch_only_plan(scenario.state, ((4, 3, 0, 0, 0),) * 2,
                           ((1, 1, 0, 0, 0), (1, 2, 0, 0, 0)))
    routes = records.empty_play_routes((1, 2))
    routes = records.make_play_routes(
        routes.identities.at[:, :, 0].set(2), routes.alive.at[:, :, 0].set(True),
        routes.stage_identity_masks, routes.stage_roles, routes.candidate_ids,
        routes.conditional)
    plan = plan.replace(focus_card_ids=jnp.zeros((1, 2), jnp.int32), play_routes=routes)
    inserted = records.insert(scenario.state, plan, plan.classification.follows)
    raw, positive, strong, useful, roles, ready, unresolved = _project_strength(
        inserted, scenario.authority)

    # The independent focus prescription reserves its own useful R3 in both
    # scopes. It never upgrades the weak side to a useful-copy commitment.
    assert raw[0].tolist() == positive[0].tolist() == useful[0].tolist() == [[4, 3]] * 2
    assert strong[0].tolist() == [[True, False], [True, True]]
    assert roles[0].tolist() == [[[4, 0, 0, 0, 0, 0], [0] * 6]] * 2
    assert ready[0].tolist() == [[[4, 0, 0], [0] * 3]] * 2
    assert inserted.clues.accepted[0, :, 0].tolist() == [True, True]
    assert inserted.clues.touch_strength[0, :, 0, :2].tolist() == [[1, 1], [1, 2]]
    assert unresolved.tolist() == [False]

    # Neither future R3 nor mixed R1/R2 becomes playable on the real empty
    # stacks merely because the supplied records have a positive identity note.
    public = scenario.operations.evaluate(
        inserted, scenario.authority, jnp.asarray([[5, 6]], jnp.int32),
        jnp.asarray([[True, True]]))
    assert public.follows.tolist() == [[False, False]]
    assert public.violations.tolist() == [[True, True]]
    assert public.capacity_overflow.tolist() == public.unresolved.tolist() == [[False, False]]


@jax.jit
def _dependent_strength(state, boundary):
    """Keep ordinary count readers beside the original weak supplier certificate.

    Args:
        state: Original typed mixed-strength component premises.
        boundary: Real three-player authority with the two visible R2 copies.

    Returns:
        Requested raw/positive/strength words, source proof and target consequences.
    """
    # SELF may identify R1 by using Bob's R2. The foreign duplicate consumer
    # must carry that original reader rather than letting Bob certify himself.
    topology = Topology.standard(3)
    context = knowledge.prepare_context(state, boundary, topology)
    result = knowledge.project_ready(context, state.clues, topology)
    ready = result.ready
    return (context.base.raw[0, :, :2], context.base.positive[0, :, :2],
            context.base.strong[0, :, :2], context.sources.dependencies[0, 0, 1, 0],
            ready.support_masks[0, 0, 0, 0], ready.duplicated_masks[0, 0, 0, 0],
            ready.grounded_masks[0, 0, 1, 0], ready.support_masks[0, 0, 1, 0],
            ready.duplicated_masks[0, 0, 1, 0], result.unresolved)


@pytest.mark.jax
def test_mixed_strength_projection_keeps_target_reader_independence():
    """Retain original mixed records without donating a target-dependent R1."""
    # Source strength_lifecycle83 retains immutable projection and evidence
    # independence. The old target-omitted solver/sentinel protocol is removed.
    scenario = scenario_support.Scenario(
        3, {0: (0, 2, 12, 17, 22), 1: (1, 7, 13, 18, 23),
            2: (1, 8, 14, 19, 24)})
    # The original source supplies these mixed records. An extra accepted Red
    # clue would narrow3/12 to its own focus meanings and introduce independent
    # strong R1 evidence, destroying this weak target-dependent premise.
    plan = touch_only_plan(scenario.state, ((3, 12, 0, 0, 0),) * 3,
                           ((1, 2, 0, 0, 0),) * 3)
    inserted = records.insert(scenario.state, plan, plan.classification.follows)
    assert inserted.clues.touch_masks[0, :, 0, :2].tolist() == [[3, 12]] * 3
    assert inserted.clues.touch_strength[0, :, 0, :2].tolist() == [[1, 2]] * 3
    original = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(inserted)]
    first = _dependent_strength(inserted, scenario.authority)
    repeated = _dependent_strength(inserted, scenario.authority)

    # Raw words stay3/12, and only the second card reserves usefulness. R1
    # becomes certain in SELF because Bob5 and Cathy10 consume the R2 copies.
    assert first[0].tolist() == first[1].tolist() == [[3, 12]] * 3
    assert first[2].tolist() == [[False, True]] * 3
    assert int(first[3][0]) & (1 << 5)
    assert int(first[3][0]) & (1 << 10)
    assert int(first[4]) == 1
    assert not int(first[5]) & 1

    # Bob still can be R1 in both ordinary and semantic foreign knowledge.
    # Excluding duplication is therefore substantive, not an impossible target.
    assert int(first[6]) & 1
    assert int(first[7]) & 1
    assert not int(first[8]) & 1
    assert first[9].tolist() == [False]
    for before, after in zip(jax.tree.leaves(first), jax.tree.leaves(repeated), strict=True):
        np.testing.assert_array_equal(before, after)
    for before, after in zip(original, jax.tree.leaves(inserted), strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.jax
def test_live_rank_one_donation_remains_relative_to_each_modeled_owner():
    """Duplicate Bob's possible R1 without lending Cathy's private identity."""
    # Source semantic_examples277 explicitly supplies Cathy's first two literal
    # Rank1 masks and only her first useful promise. The real original deal has
    # all three R1 copies; no physical truth is inserted into a hidden scope.
    scenario = scenario_support.Scenario(
        3, {0: (1, 6, 11, 16, 21), 1: (0, 2, 7, 12, 17),
            2: (0, 0, 3, 8, 13)})
    ones = sum(1 << identity for identity in range(0, 25, 5))
    original = scenario.state.replace(
        literal_masks=scenario.state.literal_masks.at[0, 10:12].set(ones),
        literal_positive=scenario.state.literal_positive.at[0, 10:12].set(True))
    masks = ((ones, 0, 0, 0, 0),) * 3
    plan = touch_only_plan(original, masks, ((2, 0, 0, 0, 0),) * 3)
    touched = jnp.asarray(((10, -1, -1, -1, -1),), jnp.int32)
    dependencies = jnp.broadcast_to(
        provenance.card_bits(touched)[:, None], (1, 3, 5, 2))
    plan = plan.replace(target=jnp.asarray([2]), touched_card_ids=touched,
                        touch_dependencies=dependencies)
    inserted = records.insert(original, plan, plan.classification.follows)
    actual = _owner_relative_facts(inserted, scenario.authority)
    assert actual.unresolved.tolist() == [False]
    assert inserted.clues.touched_card_ids[0, 0].tolist() == [10, -1, -1, -1, -1]
    assert inserted.clues.touch_masks[0, :, 0, 0].tolist() == [ones] * 3

    # Alice sees Cathy's original R1 when reasoning about Bob. Cathy's own
    # modeled hand still allows other colors, so that same source cannot prove
    # a second unknown Cathy card duplicated. Both target R1 possibilities stay.
    facts = actual.ready
    assert int(facts.grounded_masks[0, 0, 1, 0]) & 1
    assert int(facts.support_masks[0, 0, 1, 0]) & 1
    assert int(facts.duplicated_masks[0, 0, 1, 0]) & 1
    assert int(facts.grounded_masks[0, 0, 2, 2]) & 1
    assert int(facts.support_masks[0, 0, 2, 2]) & 1
    assert not int(facts.duplicated_masks[0, 0, 2, 2]) & 1
