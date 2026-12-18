"""Prepare shared literal hand-pair knowledge without concealed-card access."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import matching, workers


class LiteralSupport(NamedTuple):
    """Return owner-hand possibilities and feasibility for each literal pair."""

    grounded_masks: jax.Array
    feasible: jax.Array
    capacities: jax.Array
    observer_masks: jax.Array


def remaining_copies(authority, hidden):
    """Count copies outside public piles and explicitly visible hands.

    Args:
        authority: Batched physical hands, discard pile and public fireworks.
        hidden: Concealed-seat flags shaped [batch, frames, players].

    Returns:
        Available physical copies shaped [batch, frames, identities].
    """
    # Mask concealed seats before counting. The same counts serve ordinary
    # matching and an observer asking what another player could have seen.
    physical = authority.player_hands.reshape(
        authority.player_hands.shape[:3] + (25,))
    visible_counts = jnp.einsum(
        "bqp,bphi->bqi", (~hidden).astype(jnp.int32), physical.astype(jnp.int32))
    discarded = authority.discard_pile.sum(axis=1).reshape((-1, 25))
    played = authority.fireworks.reshape((-1, 25))
    public = jnp.asarray([3, 2, 2, 2, 1] * 5, jnp.int32)
    public = public - discarded.astype(jnp.int32) - played.astype(jnp.int32)

    return public[:, None, :] - visible_counts


def _pair_geometry(players):
    """Describe each unordered hidden-hand pair exactly once.

    Args:
        players: Static supported player count for the compiled topology.

    Returns:
        Pair seats and the symmetric lookup from observer/owner to pair index.
    """
    # Only the public seat geometry is enumerated; no possible hands are built.
    pairs = [
        (first, second)
        for first in range(players)
        for second in range(first, players)
    ]
    lookup = [[0] * players for _ in range(players)]
    for index, (first, second) in enumerate(pairs):
        lookup[first][second] = index
        lookup[second][first] = index
    return jnp.asarray(pairs, jnp.int32), jnp.asarray(lookup, jnp.int32)


def _frame_inputs(authority, hand_card_ids, literal_masks, pairs):
    """Build only public counts and the two concealed hands' literal domains.

    Args:
        authority: Batched JAXMARL state, used only for public or visible cards.
        hand_card_ids: Int32 stable-card map shaped [batch, players, hand].
        literal_masks: Shared public clue words shaped [batch, 50].
        pairs: Hidden-hand seats [pairs, 2] or [batch, pairs, 2].

    Returns:
        Packed domains, occupied flags and copy capacities for every pair.
    """
    # SELF frames use one hand; the second half remains ordinary invalid padding.
    pairs = jnp.broadcast_to(pairs, (hand_card_ids.shape[0],) + pairs.shape[-2:])
    games = jnp.arange(hand_card_ids.shape[0])[:, None]
    first = hand_card_ids[games, pairs[..., 0]]
    second = hand_card_ids[games, pairs[..., 1]]
    second = jnp.where((pairs[..., 0] != pairs[..., 1])[..., None], second, -1)
    cards = jnp.concatenate((first, second), axis=-1)
    valid = cards >= 0
    games = jnp.arange(hand_card_ids.shape[0])[:, None, None]
    domains = literal_masks[games, jnp.maximum(cards, 0)]
    domains = jnp.where(valid, domains, jnp.uint32(0))

    # Neither concealed hand contributes its actual identities to these counts.
    players = hand_card_ids.shape[1]
    visible = jnp.arange(players)[None, None, :] != pairs[..., :1]
    visible &= jnp.arange(players)[None, None, :] != pairs[..., 1:]
    return domains, valid, remaining_copies(authority, ~visible)


def _solve_frames(domains, valid, capacity):
    """Run parallel matching tiles over games and pair indices together.

    Args:
        domains: Packed identity words shaped [batch, pairs, cards].
        valid: Occupied-slot flags with the same leading frame dimensions.
        capacity: Available copies shaped [batch, pairs, 25].

    Returns:
        Supported frame words and feasibility in their original batch layout.
    """
    # Tiles bound temporary matching workspace without serializing whole games.
    batch, pairs, cards = domains.shape
    jobs = batch * pairs
    inputs = [array.reshape((jobs, array.shape[-1]))
              for array in (domains, valid, capacity)]
    result = workers.map_jobs(matching.support, *inputs)
    words, feasible = result
    return words.reshape((batch, pairs, cards)), feasible.reshape((batch, pairs))


def prepare(authority, hand_card_ids, literal_masks, *, prior=None, previous=None):
    """Prepare exact Grounded identities for all observer/owner hand pairs.

    Args:
        authority: Batched current JAXMARL authority state.
        hand_card_ids: Stable-card IDs, or minus one, shaped [batch, players, hand].
        literal_masks: Uint32 public clue words shaped [batch, 50].
        prior: Committed Grounded hands and failure flags for a clue preview.
        previous: Stable positions and domains from before the current transition.

    Returns:
        Grounded words shaped [batch, observer, owner, hand] and feasibility
        shaped [batch, pairs]. Five players share 15 physical pair calculations.
    """
    # Symmetric physical frames share answers; convention scopes remain separate.
    _, players, hand_size = hand_card_ids.shape
    if ((previous is not None or prior is not None) and (players, hand_size) == (5, 4)
            and workers.parallel_tiles()):
        from . import literal_kernel
        return literal_kernel.prepare(authority, hand_card_ids, literal_masks, previous, prior)
    pairs, lookup = _pair_geometry(players)
    inputs = _frame_inputs(authority, hand_card_ids, literal_masks, pairs)

    def solve():
        """Recover every pair and retain the exact individual failure flags."""
        # Read each modeled owner's hand from its half of the unordered pair.
        supported, feasible = _solve_frames(*inputs)
        first = supported[:, :, :hand_size]
        second = supported[:, :, hand_size:]
        observer = jnp.arange(players)[:, None]
        owner = jnp.arange(players)[None, :]
        masks = jnp.where(
            (owner <= observer)[None, :, :, None],
            first[:, lookup, :],
            second[:, lookup, :],
        )
        return masks, feasible

    if prior is None:
        masks, feasible = solve()
    else:
        # Passing a response changes no public cards. A prior failure only
        # stores one combined flag, so recover all pair flags in that case.
        ground, failed = prior
        valid = jnp.ones(inputs[2].shape[:2], bool)
        masks, feasible = jax.lax.cond(jnp.any(failed), solve, lambda: (ground, valid))
    return LiteralSupport(masks, feasible, inputs[2][:, lookup, :], masks.swapaxes(1, 2))


def prepare_observers(authority, hand_card_ids, literal_masks, observer_ids):
    """Prepare only the hand pairs read by the requested observer seats.

    Args:
        authority: Batched physical authority, masked before copy counting.
        hand_card_ids: Original current cards [B, P, H].
        literal_masks: Public clue ledger [B, 50].
        observer_ids: Actual observer seats [B, R], normally one acting seat.

    Returns:
        Both concealed hand halves for each requested observer/owner frame.
    """
    # An actor-only reader needs P pairs. Keeping both halves avoids borrowing
    # a transposed answer from an observer scope that was never prepared.
    batch, players, hand = hand_card_ids.shape
    observers = observer_ids.shape[1]
    owners = jnp.broadcast_to(jnp.arange(players), (batch, observers, players))
    outer = jnp.broadcast_to(observer_ids[..., None], owners.shape)
    pairs = jnp.stack((owners, outer), axis=-1).reshape((batch, -1, 2))
    inputs = _frame_inputs(authority, hand_card_ids, literal_masks, pairs)
    supported, feasible = _solve_frames(*inputs)
    first = supported[..., :hand].reshape((batch, observers, players, hand))
    second = supported[..., hand:].reshape(first.shape)
    observer_words = jnp.where((owners == outer)[..., None], first, second)
    capacity = inputs[2].reshape((batch, observers, players, 25))
    return LiteralSupport(first, feasible, capacity, observer_words)
