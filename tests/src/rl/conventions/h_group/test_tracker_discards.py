"""Keep public discard permissions separate from a card's clue and identity."""

from functools import lru_cache

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import discard_rules, hsm_types
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import record_support, scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import catalogue_for


@lru_cache
def _public_dead_board():
    """Reach the original four dead ones without positively marking Alice's hand.

    Returns:
        Real tracker and authority states after the copy-consistent public history.
    """
    # The first four physical plays build the four public stacks. Alice's two
    # untouched originals and two actual draws leave the source's five-one hand.
    scenario = scenario_support.Scenario(
        2, {0: (0, 10, 0, 5, 10), 1: (5, 15, 1, 6, 11)},
        draws=(15, 8, 20, 13))
    for action in (5, 5, 5, 5, 11, 9):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[1, 1, 1, 1, 0]]
    assert scenario.authority.player_hands[0, 0].reshape(5, 25).argmax(-1).tolist() == [0, 5, 10, 15, 20]
    cards = scenario.state.hand_card_ids[0, 0]
    assert not bool(scenario.state.literal_positive[0, cards].any())
    assert int(scenario.authority.info_tokens.sum()) == 7
    return scenario.state, scenario.authority


def _declared_trash_boundary(known_slots):
    """Supply exact local owner facts over a publicly produced dead-card board.

    Args:
        known_slots: Original source positions with explicitly known dead ones.

    Returns:
        Typed component premises and the genuine original public authority.
    """
    # This test supplies knowledge rather than claiming the untouched owner
    # inferred it. The card identities remain compatible with the real hand.
    public, authority = _public_dead_board()
    state = record_support.prepared_state(2).replace(
        hand_card_ids=public.hand_card_ids,
        early_game=jnp.zeros((1, 2), jnp.bool_))
    words = jnp.full((5,), hsm_types.FULL_IDENTITY_MASK, jnp.uint32)
    for slot in known_slots:
        words = words.at[slot].set(jnp.uint32(1 << (5 * slot)))
    support = state.ready.support_masks.at[0, :, 0].set(words)
    state = state.replace(ready=state.ready.replace(support_masks=support))
    return state, authority


@pytest.mark.jax
def test_rank_one_chop_clue_permits_play_and_blocks_its_discard():
    """Give an original Chop a real playable clue and preserve its response.

    The genuine selected clue creates the evidence. The next player may play
    that original card, while discarding it violates the positive-clue rule.
    """
    # Sources: test_semantic_examples.py::test_playable_chop_clue_licenses_play_and_blocks_discard
    # and ::test_projection_exposes_grounded_good_touch_and_play_notes.
    # Alice has no visible ones. Bob's single one therefore keeps all five
    # rank-one possibilities in his own literal and useful convention view.
    scenario = scenario_support.Scenario(
        2, {0: (3, 8, 13, 18, 23), 1: (0, 24, 23, 22, 21)})
    focus = int(scenario.state.hand_card_ids[0, 1, 0])
    assert focus == 5
    assert not bool(scenario.state.literal_positive[0, focus])
    clue = scenario.advance(15)
    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    assert clue.capacity_overflow.tolist() == [False]
    assert clue.unresolved.tolist() == [False]

    # Positive literal evidence moves Chop to slot one without making the
    # newly protected slot expendable. Identity, usefulness and readiness agree.
    rank_ones = 1_082_401
    facts = discard_rules.actor_facts(scenario.state, scenario.authority)
    assert facts.chop.tolist() == [[False, True, False, False, False]]
    boundary = scenario.inspect_cards()
    notes = boundary.card_note_masks[0, 1, 0]
    for kind in (hsm_types.CardNoteKind.GROUNDED, hsm_types.CardNoteKind.GOOD_TOUCH,
                 hsm_types.CardNoteKind.PLAY):
        assert int(notes[kind]) == rank_ones
    assert int(notes[hsm_types.CardNoteKind.TRASH]) == 0
    assert int(notes[hsm_types.CardNoteKind.DUPLICATED]) == 0
    assert boundary.ready_masks[0, 1, 0].tolist() == [rank_ones, 0, 0]
    verdict = scenario.evaluate((0, 5))
    assert verdict.follows.tolist() == [[False, True]]
    assert verdict.violations.tolist() == [[True, False]]
    assert verdict.capacity_overflow.tolist() == [[False, False]]
    assert verdict.unresolved.tolist() == [[False, False]]


@pytest.mark.jax
@pytest.mark.parametrize(
    ("known_slots", "expected_slot"),
    (((), 0), ((0,), 0), ((1,), 1), ((0, 1), 0),
     ((0, 1, 2, 3), 0), ((2, 3), 2), ((1, 2, 3), 1)))
def test_declared_trash_facts_preserve_every_original_discard_priority(
        known_slots, expected_slot):
    """Choose the first definite Trash while preserving every factual Trash flag.

    Args:
        known_slots: Original source positions with declared exact dead identities.
        expected_slot: Sole ordinary discard allowed in the original control.
    """

    # The real board and unmarked hand are produced publicly. Exact owner support
    # is then explicitly supplied to this local priority contract, not learned.
    state, authority = _declared_trash_boundary(known_slots)
    facts = discard_rules.actor_facts(state, authority)
    expected = [[slot == expected_slot for slot in range(5)]]
    assert facts.chop.tolist() == [[True, False, False, False, False]]
    assert facts.known[0, 0].tolist() == [slot in known_slots for slot in range(5)]
    assert facts.priority[0, 0].tolist() == expected[0]
    actions = jnp.arange(5, dtype=jnp.int32)[None]
    result = discard_rules.classify_discards(
        state, authority, actions, jnp.ones_like(actions, jnp.bool_),
        jnp.asarray([False]), jnp.asarray([False]), Topology.standard(2))
    assert result.follows.tolist() == expected
    assert result.violations.tolist() == [[not value for value in expected[0]]]
    assert result.capacity_overflow.tolist() == [[False] * 5]
    assert result.unresolved.tolist() == [[False] * 5]


@pytest.mark.jax
@pytest.mark.parametrize(
    "actions,expected",
    (((1, 2), (True, False)), ((2,), (False,)),
     ((3, 2, 1, 1), (False, False, True, True))),
    ids=("ordinary-order", "preferred-slot-omitted", "reversed-and-repeated"),
)
def test_original_trash_priority_agrees_across_each_public_action_path(actions, expected):
    """Keep the same preferred Trash despite query order, width or repetition.

    Args:
        actions: The original ordered discard requests.
        expected: Independently specified permission for each requested position.
    """
    # The existing component supplies definite dead identities at slots1/2/3
    # over a real four-stack board. The priority consumer must still choose1.
    state, before = _declared_trash_boundary((1, 2, 3))
    operations = scenario_support._operations(2)
    _, _, legal = scenario_support._actor_inputs(before, scenario_support.environment(2))
    ids = jnp.asarray([actions], jnp.int32)
    assert legal[ids[0]].astype(jnp.bool_).tolist() == [True] * len(actions)
    candidate = operations.evaluate(state, before, ids, legal[ids[0]][None].astype(jnp.bool_))
    profile = catalogue_for(2)(state, before, legal[None].astype(jnp.bool_))
    assert candidate.follows.tolist() == [list(expected)]
    assert candidate.violations.tolist() == [[not follows for follows in expected]]
    assert candidate.capacity_overflow.tolist() == candidate.unresolved.tolist() == [
        [False] * len(actions)]
    assert profile.evidence.known_trash[0, ids[0]].tolist() == [True] * len(actions)
    for wanted, observed in zip(jax.tree.leaves(candidate), jax.tree.leaves(profile.result), strict=True):
        assert jnp.array_equal(wanted, observed[:, ids[0]])

    # Every actual discard starts from the same original authority and facts.
    # The selected verdict is frozen before its public removal changes the hand.
    for column, action in enumerate(actions):
        after, _ = scenario_support.advance_authority(before, action, jax.random.PRNGKey(7))
        selected = operations.selected(state, before, after, jnp.asarray([action], jnp.int32),
            jnp.asarray([True]), jnp.asarray([False]))
        for name in ("follows", "violations", "capacity_overflow", "unresolved"):
            assert getattr(selected, name).tolist() == getattr(candidate, name)[:, column].tolist()


@pytest.mark.jax
def test_trash_possibilities_in_different_original_slots_do_not_replace_chop():
    """Keep uncertain public Trash separate from a definite discard priority."""
    # The old variant rows become explicit local owner-support premises.
    # Each word includes its real dead Y1/G1 face and a still-useful B1; neither
    # position is certainly Trash. The real board supplies all public dead bits.
    state, authority = _declared_trash_boundary(())
    words = jnp.asarray((1 << 5 | 1 << 20, 1 << 10 | 1 << 20), jnp.uint32)
    state = state.replace(ready=state.ready.replace(
        support_masks=state.ready.support_masks.at[0, :, 0, 1:3].set(words)))
    facts = discard_rules.actor_facts(state, authority)
    assert facts.known[0, 0].tolist() == [False] * 5
    assert facts.chop.tolist() == [[True, False, False, False, False]]
    assert facts.priority[0, 0].tolist() == [True, False, False, False, False]
    operations = scenario_support._operations(2)
    _, _, legal = scenario_support._actor_inputs(authority, scenario_support.environment(2))
    actions = jnp.arange(5, dtype=jnp.int32)[None]
    candidate = operations.evaluate(state, authority, actions, legal[:5][None].astype(jnp.bool_))
    profile = catalogue_for(2)(state, authority, legal[None].astype(jnp.bool_))
    assert candidate.follows.tolist() == [[True, False, False, False, False]]
    assert candidate.violations.tolist() == [[False, True, True, True, True]]
    assert candidate.capacity_overflow.tolist() == candidate.unresolved.tolist() == [[False] * 5]
    assert profile.evidence.known_trash[0, :5].tolist() == [False] * 5
    assert profile.evidence.chop[0, :5].tolist() == [True, False, False, False, False]
    for wanted, observed in zip(jax.tree.leaves(candidate), jax.tree.leaves(profile.result), strict=True):
        assert jnp.array_equal(wanted, observed[:, :5])


@pytest.mark.jax
def test_genuine_play_response_moves_originals_and_leaves_its_draw_unpromised():
    """Keep both observers' accepted response while a same-identity draw stays new."""

    # The original rank-one clue is the same verified public producer. Its
    # response really removes that original; the nonempty deck supplies a draw.
    scenario = scenario_support.Scenario(
        2, {0: (3, 8, 13, 18, 23), 1: (0, 24, 23, 22, 21)}, draws=(0,))
    clue = scenario.advance(15)
    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    original = scenario.state.hand_card_ids[0, 1].tolist()
    assert original == [5, 6, 7, 8, 9]
    assert scenario.state.ready.ready_masks[0, :, 1, 0, 0].tolist() == [1_082_401] * 2
    preview = scenario.evaluate((5,))
    selected = scenario.advance(5)
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]

    # Public revelation belongs to card5. Equal physical R1 on fresh card10
    # has no inherited clue membership, meaning, readiness or positive touch.
    assert scenario.state.hand_card_ids[0, 1].tolist() == original[1:] + [10]
    assert not bool(jnp.any(scenario.state.hand_card_ids == 5))
    assert int(scenario.state.revealed_identities[0, 5]) == 0
    assert int(scenario.authority.fireworks[0, 0].sum()) == 1
    assert int(scenario.authority.player_hands[0, 1, 4].reshape(25).argmax()) == 0
    assert int(scenario.state.literal_masks[0, 10]) == hsm_types.FULL_IDENTITY_MASK
    assert not bool(scenario.state.literal_positive[0, 10])
    assert scenario.state.ready.role_masks[0, :, 1, 4].tolist() == [[0] * 6] * 2
    assert scenario.state.ready.ready_masks[0, :, 1, 4].tolist() == [[0] * 3] * 2
    assert scenario.state.ready.good_touch_masks[0, :, 1, 4].tolist() == [0] * 2
