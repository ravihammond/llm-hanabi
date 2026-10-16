"""Publish current duplicate notes from independently declared unary evidence."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types, knowledge, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


def _declared_route_free_yellow_context():
    """Keep two original strong touches beside a genuinely played Yellow1.

    Returns:
        Actual scenario, current typed touch context and standard topology.
    """
    # Cathy's original Yellow1 leaves through an actual play. Its replacement
    # restores the parent's Yellow4 palette without moving Alpha0 or Bob5.
    scenario = scenario_support.Scenario(
        3, {0: (7, 0, 10, 15, 20), 1: (6, 1, 11, 16, 21),
            2: (5, 2, 12, 17, 22)}, draws=(8,))
    for turn, action in enumerate((27, 22, 5)):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False], (turn, action)
        assert update.unresolved.tolist() == [False], (turn, action)
        assert scenario.state.unresolved.tolist() == [False], (turn, action)
    topology = Topology.standard(3)
    bank = records.empty(1, topology)

    # The parent injected accepted Good Touch without any retained route.
    # Native typed groups retain those original stable IDs and their own proof.
    bank = bank.replace(
        count=bank.count.at[0].set(2),
        giver=bank.giver.at[0, :2].set(jnp.asarray((2, 0), jnp.int32)),
        target=bank.target.at[0, :2].set(jnp.asarray((0, 1), jnp.int32)),
        accepted=bank.accepted.at[0, :, :2].set(True),
        touched_card_ids=bank.touched_card_ids.at[0, :2, 0].set(
            jnp.asarray((0, 5), jnp.int32)),
        touch_masks=bank.touch_masks.at[0, :, :2, 0].set(192),
        touch_strength=bank.touch_strength.at[0, :, :2, 0].set(2),
        touch_dependencies=bank.touch_dependencies.at[0, :, :2, 0, 0].set(
            jnp.asarray((1, 1 << 5), jnp.uint32)))
    scenario.state = scenario.state.replace(clues=bank)
    context = knowledge.prepare_context(scenario.state, scenario.authority, topology)
    return scenario, context, topology


def _declared_last_copy_context(identity, discarded):
    """Prepare a real public board before declaring one current unary source.

    Args:
        identity: Original live Red identity whose remaining physical count is one.
        discarded: Original public discard count for that identity.

    Returns:
        Genuine scenario, declared current projection context and native topology.
    """
    # Actual moves supply Red1 and the exact visible palette. The R3 spare is
    # publicly discarded; R5 instead uses a harmless G1 to retain its sole copy.
    spare = identity if discarded else 10
    scenario = scenario_support.Scenario(
        3, {0: (identity, 6, 11, 16, 21), 1: (0, 7, 12, 17, 22),
            2: (0, 8, 13, 18, spare)}, draws=(5, 23))
    for turn, action in enumerate((28, 5, 4)):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False], (turn, action)
        assert update.unresolved.tolist() == [False], (turn, action)
        assert scenario.state.unresolved.tolist() == [False], (turn, action)
    assert scenario.state.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
    assert scenario.state.hand_card_ids[0, 1].tolist() == [6, 7, 8, 9, 15]
    assert scenario.state.hand_card_ids[0, 2].tolist() == [10, 11, 12, 13, 16]
    assert [int(scenario.state.revealed_identities[0, card])
            for card in (5, 14)] == [0, spare]
    assert scenario.state.literal_masks[0, :2].tolist() == [
        hsm_types.FULL_IDENTITY_MASK] * 2
    topology = Topology.standard(3)
    context = knowledge.prepare_context(scenario.state, scenario.authority, topology)

    # The parent source declares accepted unary evidence, not clue admission.
    # Keep native reader masks/capacities and source-only original evidence.
    word = 1 | (1 << identity)
    membership = context.inputs.bits[..., 0, :]
    inputs = context.inputs._replace(
        raw=context.inputs.raw.at[..., 0].set(word),
        positive=context.inputs.positive.at[..., 0].set(word),
        strong=context.inputs.strong.at[..., 0].set(True),
        original_dependencies=context.inputs.original_dependencies.at[..., 0, :].set(
            membership))
    base = context.base._replace(
        raw=context.base.raw.at[..., 0].set(word),
        positive=context.base.positive.at[..., 0].set(word),
        strong=context.base.strong.at[..., 0].set(True),
        dependencies=context.base.dependencies.at[..., 0, :].set(
            membership[:, :, 0]))
    context = context._replace(
        base=base, inputs=inputs,
        support=context.support.at[..., 0].set(word & inputs.ground[..., 0]),
        dependencies=context.dependencies.at[..., 0, :].set(membership))
    return scenario, context, topology


@pytest.mark.jax
@pytest.mark.parametrize("identity, discarded", [(2, 1), (4, 0)],
                         ids=("last-r3", "only-r5"))
def test_declared_conditional_supplier_publishes_only_its_live_good_touch(
    identity, discarded,
):
    """Publish the source's useful identity while preserving a possible last copy.

    Args:
        identity: Original live R3 or R5 identity.
        discarded: Original public removal count for that identity.
    """
    # , original last-copy projection law.
    # Its parent explicitly declares a strong positive unary source. Genuine
    # public moves establish the board; this component does not claim admission.
    scenario, context, topology = _declared_last_copy_context(identity, discarded)
    full = hsm_types.FULL_IDENTITY_MASK
    source_word, live_word = 1 | (1 << identity), 1 << identity
    assert int(scenario.authority.fireworks[0, 0].sum()) == 1
    assert int(scenario.authority.discard_pile[0, :, 0, identity].sum()) == discarded
    assert context.inputs.capacity[0, 0, 0, [0, identity]].tolist() == [1, 1]
    assert context.inputs.raw[0, :, 0, 0].tolist() == [source_word] * 3
    assert context.inputs.positive[0, :, 0, 0].tolist() == [source_word] * 3
    assert context.inputs.strong[0, :, 0, 0].tolist() == [True] * 3
    assert context.support[0, :, 0, 0].tolist() == [source_word] * 3
    assert context.support[0, :, 0, 1].tolist() == [full] * 3

    # The actual producer combines the declared original premises. We inspect
    # returned facts, rather than recomputing Good Touch from the input masks.
    result = knowledge.project_ready(context, scenario.state.clues, topology)
    ready = result.ready
    assert ready.grounded_masks[0, :, 0, 0].tolist() == [full] * 3
    assert ready.grounded_masks[0, :, 0, 1].tolist() == [full] * 3
    assert ready.support_masks[0, :, 0, 0].tolist() == [source_word] * 3
    assert ready.support_masks[0, :, 0, 1].tolist() == [full] * 3
    assert ready.good_touch_masks[0, :, 0, 0].tolist() == [live_word] * 3
    assert ready.good_touch_masks[0, :, 0, 1].tolist() == [0] * 3
    assert [int(word) & live_word for word in ready.duplicated_masks[0, :, 0, 1]] == [0] * 3
    assert ready.role_masks[0, :, 0, 0].tolist() == [[0] * 6] * 3
    assert ready.required_masks[0, :, 0].tolist() == [0] * 3
    assert result.unresolved.tolist() == [False]


@pytest.mark.jax
def test_original_good_touch_transfers_yellow_knowledge_without_a_retained_route():
    """Keep the original observer's useful deduction separate from duplication."""
    # This fixture supplied two strong Yellow2/Yellow3 touches directly. Typed
    # current records state those premises; real moves supply public Yellow1.
    scenario, context, topology = _declared_route_free_yellow_context()
    bank = scenario.state.clues
    assert int(scenario.authority.fireworks[0, 1].sum()) == 1
    assert scenario.state.hand_card_ids[0, :2, 0].tolist() == [0, 5]
    assert int(scenario.state.revealed_identities[0, 10]) == 5
    assert context.base.raw[0][:, [0, 5]].tolist() == [[192, 192]] * 3
    assert context.base.positive[0][:, [0, 5]].tolist() == [[192, 192]] * 3
    assert context.base.strong[0][:, [0, 5]].tolist() == [[True, True]] * 3
    assert not bank.play_routes.alive.any()
    assert not bank.save_routes.alive.any()

    # Alice sees Bob's Yellow2 and learns her own Yellow3. That count reader
    # cannot make Bob independently duplicated in Yellow3 through his own card.
    result = knowledge.project_ready(context, bank, topology)
    ready = result.ready
    assert ready.grounded_masks[0, 0, :2, 0].tolist() == [
        hsm_types.FULL_IDENTITY_MASK] * 2
    assert ready.support_masks[0, 0, :2, 0].tolist() == [128, 64]
    assert ready.good_touch_masks[0, 0, :2, 0].tolist() == [128, 64]
    assert int(ready.duplicated_masks[0, 0, 1, 0]) & 128 == 0
    assert ready.role_masks[0, 0, :2, 0].tolist() == [[0] * 6] * 2
    assert ready.ready_masks[0, 0, :2, 0].tolist() == [[0] * 3] * 2
    assert result.unresolved.tolist() == [False]
