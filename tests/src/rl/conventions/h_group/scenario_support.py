"""Build copy-consistent convention scenarios with the real Hanabi authority."""

from collections import Counter
from functools import lru_cache, partial
from itertools import islice
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jaxmarl

from rl.game.authority_state import normalize_authority


@lru_cache
def environment(players):
    """Share one environment per standard player count.

    Args:
        players: Number of physical seats, from two through five.

    Returns:
        The genuine environment with seats kept in their specified order.
    """
    # Fixed seat order makes arranged examples readable without changing rules.
    return jaxmarl.make("hanabi", num_agents=players, shuffle_player_order=False)


def _complete_deck(players, hands, draws=()):
    """Place every supplied hand before the exact unused physical copies.

    Args:
        players: Number of standard seats in the arranged game.
        hands: Optional seat-to-identity tuples in original hand-slot order.
        draws: Ordered identities reserved for the first replacement draws.

    Returns:
        Fifty identity indices in original deal and draw order.

    Raises:
        ValueError: Seats, hand widths, draw length or copy counts are invalid.
    """
    # Reserve every requested hand before any other seat receives filler cards.
    hand_size = 5 if players < 4 else 4
    if not set(hands).issubset(range(players)):
        raise ValueError("arranged hands must name actual physical seats")
    if any(len(hand) != hand_size for hand in hands.values()):
        raise ValueError("arranged hands must have the standard hand size")
    if len(draws) > 50 - players * hand_size:
        raise ValueError("arranged draws exceed the undealt deck length")
    remaining = Counter({identity: (3, 2, 2, 2, 1)[identity % 5]
                         for identity in range(25)})
    remaining.subtract(identity for hand in hands.values() for identity in hand)
    remaining.subtract(draws)
    if any(count < 0 for count in remaining.values()):
        raise ValueError("arranged hands or draws exceed the standard copies")

    # Filler hands and the draw order consume the same unused physical supply.
    unused = iter(identity for identity in range(25)
                  for _ in range(remaining[identity]))
    prefix = []
    for seat in range(players):
        prefix.extend(hands[seat] if seat in hands else islice(unused, hand_size))
    return tuple(prefix) + tuple(draws) + tuple(unused)


def arranged_authority(players, hands, *, draws=(), roster_by_seat=None):
    """Deal specified cards through JAXMARL and normalize authority scalars.

    Args:
        players: Number of standard physical seats.
        hands: Optional seat-to-identity tuples in hand-slot order.
        draws: Ordered identities reserved for the first replacement draws.
        roster_by_seat: Optional complete initial physical-seat roster permutation.

    Returns:
        An unbatched fresh authority with a consistent standard deck.

    Raises:
        ValueError: The supplied initial roster is not a complete seat permutation.
    """
    # Public environment initialization owns the deal and its cleared deck rows.
    identities = _complete_deck(players, hands, draws)
    if roster_by_seat is None:
        pairs = jnp.asarray([divmod(identity, 5) for identity in identities], jnp.int32)
        _, authority = environment(players).reset_from_deck_of_pairs(pairs)
    else:
        # Deal directly through the same public environment initializer when an
        # arranged example must preserve a real seeded roster permutation.
        if sorted(roster_by_seat) != list(range(players)):
            raise ValueError("initial roster must be a complete seat permutation")
        deck = jax.nn.one_hot(jnp.asarray(identities), 25).reshape(50, 5, 5)
        authority = environment(players).get_first_state(
            deck, jnp.asarray(roster_by_seat, jnp.int32))

    # Strong scalar dtypes keep reset and later turns on the same compilation ABI.
    return normalize_authority(authority)


class Operations(NamedTuple):
    """Reuse the same genuine operations across arranged public histories."""

    initialize: object
    evaluate: object
    inspect_cards: object
    selected: object
    authority_step: object


@lru_cache
def _operations(players):
    """Prepare public operations once for each standard game topology.

    Args:
        players: Number of standard physical seats.

    Returns:
        Shared JIT wrappers whose cards and actions remain runtime inputs.
    """
    from rl.conventions.h_group import HSM
    from rl.conventions.h_group import inspection_boundary
    from rl.conventions.h_group.game_topology import Topology

    # The fixture calls the canonical production path, with no reference solver.
    topology = Topology.standard(players)
    machine = HSM(topology)
    return Operations(jax.jit(machine.initialize), jax.jit(machine.evaluate_actions),
                      jax.jit(partial(inspection_boundary.collect_boundary,
                                      topology=topology)),
                      jax.jit(machine.step_selected),
                      jax.jit(environment(players).step_env))


def _batch(authority):
    """Add the singleton game axis required by the public tracker.

    Args:
        authority: One real normalized authority state.

    Returns:
        The same public arrays with one leading game dimension.
    """
    # This changes array geometry only; it computes no card knowledge.
    return jax.tree.map(lambda value: value[None], authority)


def _actor_inputs(authority, game):
    """Read the actual acting roster player and their environment legality.

    Args:
        authority: One batched genuine authority boundary.
        game: Environment that owns the physical action rules.

    Returns:
        Unbatched authority, acting roster index and its legal action mask.
    """
    # Both inspection and advancement use the same physical seat-to-roster map.
    raw = jax.tree.map(lambda value: value[0], authority)
    actor = int(jnp.argmax(raw.cur_player_idx))
    roster = int(raw.seat_order[actor])
    masks = game.get_legal_moves(raw)
    return raw, roster, masks[game.agents[roster]]


def advance_authority(before, action, key):
    """Apply one genuine public move without running convention calculations.

    Args:
        before: Normalized singleton-batch JAXMARL authority before the move.
        action: Canonical action ID for the actual acting roster player.
        key: Current fixture random key, unchanged if the move is rejected.

    Returns:
        Normalized batched next authority and the next fixture random key.

    Raises:
        ValueError: The action is illegal or the physical game is terminal.
    """
    # Both arranged scenarios and selected-operation tests use this one adapter.
    # The authority's seat map, rather than the environment's reset policy,
    # determines which roster player actually acts.
    players = before.player_hands.shape[1]
    game = environment(players)
    raw, roster, legal = _actor_inputs(before, game)
    valid_id = 0 <= action < game.num_moves
    if bool(raw.terminal) or not valid_id or not bool(legal[action]):
        raise ValueError(f"Illegal scenario action {action}")
    actions = {agent: jnp.asarray(
        action if player == roster else game.num_moves - 1, jnp.int32)
        for player, agent in enumerate(game.agents)}
    next_key, step_key = jax.random.split(key)
    _, after, _, _, _ = _operations(players).authority_step(step_key, raw, actions)
    return _batch(normalize_authority(after)), next_key


class Scenario:
    """Carry returned tracker state alongside genuine public game transitions."""

    def __init__(self, players, hands, *, draws=(), roster_by_seat=None):
        """Initialize an arranged game and its canonical convention tracker.

        Args:
            players: Number of standard physical seats.
            hands: Optional arranged hand tuples indexed by physical seat.
            draws: Ordered identities reserved for the first replacement draws.
            roster_by_seat: Optional complete initial physical-seat roster permutation.
        """
        # One environment owns physical state; the tracker retains only its return.
        self.environment = environment(players)
        self.operations = _operations(players)
        self.authority = _batch(arranged_authority(
            players, hands, draws=draws, roster_by_seat=roster_by_seat))
        self.state = self.operations.initialize(self.authority)
        self.key = jax.random.PRNGKey(7)

    def evaluate(self, actions):
        """Judge requested original actions without advancing or editing state.

        Args:
            actions: Canonical action IDs in the desired request order.

        Returns:
            Narrow public verdicts using the actual environment's legality.
        """
        # The same compiled public operation serves every arranged runtime deal.
        _, _, legal = _actor_inputs(self.authority, self.environment)
        ids = jnp.asarray([actions], jnp.int32)
        return self.operations.evaluate(
            self.state, self.authority, ids, legal[ids[0]][None].astype(jnp.bool_))

    def inspect_cards(self):
        """Read genuine current card diagnostics without an action catalogue.

        Returns:
            Canonical original-boundary card categories and calculation status.
        """
        # This production projection reads the returned ledger without learning.
        return self.operations.inspect_cards(self.state, self.authority)

    def advance(self, action):
        """Apply one legal action and keep the actual selected-update result.

        Args:
            action: Canonical action ID for the actual acting roster player.

        Returns:
            The canonical update containing the frozen original verdict.

        Raises:
            ValueError: The action is illegal or the physical game is terminal.
        """
        # Legality belongs to JAXMARL, even when a legal move violates conventions.
        before = self.authority
        after, next_key = advance_authority(before, action, self.key)

        # Judge before learning, then carry exactly the returned next boundary.
        update = self.operations.selected(
            self.state, before, after, jnp.asarray([action], jnp.int32),
            jnp.asarray([True]), jnp.asarray([False]))
        self.state, self.authority, self.key = update.next_state, after, next_key
        return update
