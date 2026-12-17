"""Inspect one genuine clue through the shared current convention producer."""

from functools import lru_cache

import jax
import jax.numpy as jnp

from rl.conventions.h_group import authority, clue_rules, prospective, save_rules
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


@lru_cache
def _inspect_operation(players):
    """Reuse one narrow inspection operation for each standard player count.

    Args:
        players: Actual standard number of physical players in the scenario.

    Returns:
        A compiled clue inspector accepting runtime records, cards and actions.
    """
    # This binds only structural dimensions, never a deal or recorded answer.
    topology = Topology.standard(players)

    @jax.jit
    def inspect(state, authority, actions, legal):
        """Read the same prospective facts used by production clue questions.

        Args:
            state: Actual returned tracker boundary before the proposed clue.
            authority: Matching batched normalized physical authority.
            actions: One requested clue per game.
            legal: Genuine environment legality for each requested clue.

        Returns:
            Narrow classification and canonical requested clue diagnostics.
        """
        # Passing old responses is prospective and does not edit original state.
        shared = prospective.prepare_actor(
            state, authority, legal & ~authority.terminal, topology)
        verdict, _, diagnostic = clue_rules.inspect_prepared(
            shared.state, authority, actions, legal, topology,
            shared.prepared, shared.original_ready)
        return verdict, diagnostic

    return inspect


def _clue_request(scenario, action):
    """Read actual legality and dimensions shared by narrow clue consumers.

    Args:
        scenario: Genuine authority and returned tracker state carried together.
        action: Actual environment clue action ID to inspect without advancing.

    Returns:
        Standard player count, one requested action and its genuine legality.

    Raises:
        ValueError: The requested action is not a clue in this game topology.
    """
    # Reuse the same legality reader as Scenario.evaluate and Scenario.advance.
    players = scenario.state.hand_card_ids.shape[1]
    if action < 2 * scenario.state.hand_card_ids.shape[-1]:
        raise ValueError("clue inspection requires a clue action")
    _, _, masks = scenario_support._actor_inputs(scenario.authority, scenario.environment)
    actions = jnp.asarray([action], jnp.int32)
    legal = masks[actions].astype(jnp.bool_)
    return players, actions, legal


def inspect_clue(scenario, action):
    """Inspect one original clue and verify its actual public classification.

    Args:
        scenario: Genuine authority and returned tracker state carried together.
        action: Actual environment clue action ID to inspect without advancing.

    Returns:
        Classification with one game axis and canonical current clue diagnostics.
    """
    # All consumers read the same original authority request and legality.
    players, actions, legal = _clue_request(scenario, action)
    verdict, diagnostic = _inspect_operation(players)(
        scenario.state, scenario.authority, actions, legal)

    # A local explanation cannot quietly disagree with the public game result.
    public = scenario.evaluate((action,))
    for actual, expected in zip(jax.tree.leaves(verdict),
                                jax.tree.leaves(public), strict=True):
        assert jnp.array_equal(actual[:, None], expected)
    return verdict, diagnostic


@lru_cache
def _two_save_blocker_operation(players):
    """Expose one requested blocker predicate from actual current producer inputs.

    Args:
        players: Standard number of physical seats in the genuine boundary.

    Returns:
        Compiled component probe returning only the requested identity's blocker.
    """
    # This component reads the exact prospective source reader used by Save.
    # Its result is independent of later raw Bad Touch and final verdict gates.
    topology = Topology.standard(players)

    @jax.jit
    def blocked(state, boundary, actions, legal, identity):
        """Read the direct Two Save blocker without constructing another verdict.

        Args:
            state: Genuine returned tracker before the requested clue.
            boundary: Matching actual normalized authority.
            actions: One requested rank-two clue per game.
            legal: Actual environment legality for that request.
            identity: The independently tested rank-two identity index.

        Returns:
            Boolean blocker proof for exactly the supplied identity.
        """
        # Preparation and masking come from current production helpers, rather
        # than supplied physical identities or copied blocker logic in the test.
        shared = prospective.prepare_actor(
            state, boundary, legal & ~boundary.terminal, topology)
        clue = authority.decode_clue(shared.state, boundary, actions, legal, topology)
        context = clue_rules._context(shared.state, boundary, clue, topology,
                                      shared.prepared, shared.original_ready)
        candidate = shared.state.replace(ready=context.ready)
        touch = clue_rules._touch_values(candidate, context)
        immediate, future = clue_rules._direct_masks(candidate, boundary, context)
        inputs = clue_rules._connection_inputs(
            candidate, boundary, context, immediate | future, touch.known_side,
            shared.prepared)
        masks = save_rules._two_blockers(
            inputs, context.original_ready, clue_rules._all_chop_slots(candidate))
        return (masks & (jnp.uint32(1) << identity)) != 0

    return blocked


def two_save_blocked(scenario, action, identity):
    """Inspect the independent blocker for one original Two Save identity.

    Args:
        scenario: Actual authority and returned tracker state.
        action: Genuine rank-two clue directed at its original recipient.
        identity: Identity whose off-Chop copy or ready predecessor is tested.

    Returns:
        Singleton game/actor Boolean blocker proof from the current Save inputs.
    """
    # This proves a specific admission mechanism, not just a final rejection
    # that might also result from an unrelated Bad Touch reason.
    players, actions, legal = _clue_request(scenario, action)
    return _two_save_blocker_operation(players)(
        scenario.state, scenario.authority, actions, legal, jnp.asarray(identity, jnp.uint32))


def recipient_boundary(case, recipient):
    """Prepare reviewed recipient controls through genuine public events.

    Args:
        case: Reviewed clue control identifying its necessary public setup.
        recipient: Original recipient identities in original hand-slot order.

    Returns:
        Genuine scenario before the new focus clue, with both Chops untouched.
    """
    # Ordinary cases spend tokens on side clues. The played-card controls
    # establish their red stack through a successful actual R1 play.
    giver = (3, 8, 13, 17, 22)
    history = (11, 14)
    if case in ("useful-side-bad-focus", "trash-only"):
        giver, history = (0, 8, 13, 17, 22), (5, 14)
    if case == "critical-save":
        # Protect an off-Chop R3 before its real discard makes R3 critical.
        # The original unprotected Chops and their Early Game remain untouched.
        giver, history = (8, 2, 13, 17, 22), (11, 10, 1, 14)
    scenario = scenario_support.Scenario(2, {0: giver, 1: recipient})
    for action in history:
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    return scenario


def double_chop_boundary(draws=(), *, preparation_clues=(14, 14), initial_side_word=None):
    """Produce known Bob R2 beside two original unclued Y2 Chops.

    Args:
        draws: Optional physically reserved unrelated replacements for later moves.
        preparation_clues: Two genuine Bob-to-Cathy setup clues in their original turns.
        initial_side_word: Optional initial unary knowledge for Cathy's original11.

    Returns:
        Genuine Alice boundary shared by Save and touch-strength histories.
    """
    # Real Red clues identify Alice's R1 and Bob's two Red cards. The later R3
    # clue genuinely establishes Bob's connecting R2 without touching either Y2.
    scenario = scenario_support.Scenario(
        3, {0: (0, 5, 10, 15, 20), 1: (6, 1, 2, 13, 19),
            2: (6, 1, 12, 18, 24)}, draws=draws)
    # An opt-in original component premise enters before every real move.
    # The later history can narrow it, but never reopens a public negative clue.
    if initial_side_word is not None:
        allowed = (jnp.uint32(initial_side_word) & (jnp.uint32(1) << jnp.arange(25))) != 0
        scenario.authority = scenario.authority.replace(card_knowledge=
            scenario.authority.card_knowledge.at[0, 2, 1].set(
                allowed.astype(scenario.authority.card_knowledge.dtype)))
        scenario.state = scenario.operations.initialize(scenario.authority)
    for action in (10, preparation_clues[0], 10, 22, preparation_clues[1], 29):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
        if action == 22:
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]
    assert int(scenario.state.ready.support_masks[0, 0, 0, 0]) == 1
    assert int(scenario.state.ready.support_masks[0, 0, 1, 1]) == 2
    assert bool(scenario.state.literal_positive[0, 6])
    assert not bool(scenario.state.literal_positive[0, 5])
    assert not bool(scenario.state.literal_positive[0, 10])
    return scenario
