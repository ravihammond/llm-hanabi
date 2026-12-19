# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Reuse prior physical support across a single legal Hanabi transition."""

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu
import jax.numpy as jnp

from . import pallas_backend
from . import card_rules, literal, matching


def _capacity(public, held, game, first, second):
    """Charge the visible seats while keeping both hidden hands private.

    Args:
        public: Undiscarded and unplayed copies by game and identity.
        held: Number of copies held by each physical player.
        game: Physical game row.
        first: First concealed seat.
        second: Other concealed seat, possibly equal to the first.

    Returns:
        Padded twenty-five identity capacities.
    """
    # A SELF frame conceals only its one hand. Each outside seat contributes
    # once even when both observer coordinates name that same hand.
    lanes = jnp.arange(32)
    identity = jnp.minimum(lanes, 24)
    copies = public[game, identity]
    for seat in range(5):
        visible = (seat != first) & (seat != second)
        copies -= jnp.where(visible, held[game, seat, identity], 0)
    return jnp.where(lanes < 25, copies, 0)


def _prior(previous, game, reader, owner, slot, cards, valid, words):
    """Intersect surviving cards with their previous literal support.

    Args:
        previous: Original card positions, masks and valid transitions.
        game: Current numerical row.
        reader: Opposite observer for each of the two half hands.
        owner: Four physical card positions per owner.
        slot: Current slot within a hand.
        cards: Stable IDs occupying these slots.
        valid: Occupied positions, excluding SELF padding.
        words: Literal domains after this public event.

    Returns:
        Safe upper bounds and whether a clue left the entire pair unchanged.
    """
    # A legal clue only adds constraints. Reversing a card move drops the
    # draw and puts back the revealed identity, recovering a valid previous
    # assignment. No surviving card can gain a new grounded possibility.
    ids, masks, eligible, clue = previous
    unchanged = ids[game, owner, slot] == cards
    prior_slot = jnp.where(unchanged, slot, jnp.minimum(slot + 1, 3))
    survived = valid & (ids[game, owner, prior_slot] == cards)
    old = masks[game, reader, owner, prior_slot]
    reusable = eligible[game]
    bounded = jnp.where(reusable & survived, words & old, words)

    # A clue changes no physical stock. If none of the previously supported
    # edges was removed, every old witness remains a witness for the new hand.
    changed = valid & (~survived | (bounded != old))
    stable = reusable & clue[game] & (jnp.max(changed.astype(jnp.int32)) == 0)
    return bounded, stable


def _solve(context, ids, literals, game, pair, first, second, copies):
    """Repair only physical pairs whose previous witness became invalid.

    Args:
        context: Prior move, pre-clue pass, or recipient-only restriction.
        ids: Current stable hand IDs.
        literals: Current positive and negative public restrictions.
        game: Original physical row.
        pair: One of the fifteen unordered pairs.
        first: Earlier physical seat.
        second: Later physical seat, possibly equal to the first.
        copies: Concealed inventory in register order.

    Returns:
        Pair assignment, slot coordinates and valid write mask.
    """
    # One concealed half names each direction of the same physical pair.
    previous, preview, condition = context
    offset = jnp.arange(8)
    owner = jnp.where(offset < 4, first, second)
    reader = jnp.where(offset < 4, second, first)
    slot = offset % 4
    cards = ids[game, owner, slot]
    used = (offset < 4) | (first != second)
    valid = used & (cards >= 0)
    domains = jnp.where(valid, literals[game, jnp.maximum(cards, 0)], 0)
    if previous is None and preview is None and condition is None:
        # No prior certificate is available. Solve the physical pair exactly
        # once, retaining all pair failure flags for the subsequent questions.
        result = matching.support(domains, valid, copies, inline=True)
        destination = jnp.where(first == second, offset, slot)
        return result, (game, reader, owner, destination), used
    if previous is not None:
        allowed, stable = _prior(previous, game, reader, owner, slot, cards, valid, domains)
        saved = allowed
    elif preview is not None:
        # A response pass can only change the convention ledger.
        masks, failed = preview
        saved = masks[game, reader, owner, slot]
        allowed, stable = domains, ~failed[game]
    else:
        # Conditioning affects the five pairs containing the clue recipient.
        masks, flags, _, target = condition
        untouched = (target[game] != first) & (target[game] != second)
        old = masks[game, reader, owner, slot]
        missing = jnp.max((valid & (old == 0)).astype(jnp.int32)) != 0
        allowed = jnp.where(missing, domains, domains & old)
        changed = jnp.max((valid & (old != allowed)).astype(jnp.int32)) != 0
        stable = untouched | (~missing & ~changed)
        feasible = ~untouched | flags[game, pair]
        saved = old
    feasible = stable if condition is None else feasible
    result = jax.lax.cond(
        stable, lambda: matching.SupportResult(saved, feasible),
        lambda: matching.support(allowed, valid, copies, inline=True))
    # SELF reads one hand twice. Its four masked writes must not alias
    # the four live destinations in the Pallas interpreter.
    destination = jnp.where(first == second, offset, slot)
    return result, (game, reader, owner, destination), used


def _kernel(public, held, ids, literals, pairs, context, masks, feasible, *inventories):
    """Produce both orientations of one physical match with one warp.

    Args:
        public: Remaining physical copies before accounting for visible cards.
        held: Per-player identity occupancies.
        ids: Stable card IDs in physical hand order.
        literals: Public clue restrictions by stable card ID.
        pairs: Fifteen unordered concealed pairs.
        context: Prior support, passed response, or recipient-only restriction.
        masks: Grounded hand words in observer and owner order.
        feasible: Feasibility of each unordered pair.
        *inventories: Optional limits in both observer orientations.
    """
    # Both orientations consume one stock of remaining physical copies.
    pair, game = pl.program_id(0), pl.program_id(1)
    first, second = pairs[pair, 0], pairs[pair, 1]
    lanes = jnp.arange(32)
    if inventories:
        copies = _capacity(public, held, game, first, second)
        pl.store(inventories[0], (game, first, second, lanes), copies, mask=lanes < 25)
        pl.store(inventories[0], (game, second, first, lanes), copies,
                 mask=(lanes < 25) & (first != second))
    else:
        existing = context[2][2]
        copies = jnp.where(lanes < 25, existing[game, first, second, jnp.minimum(lanes, 24)], 0)
    result, key, used = _solve(context, ids, literals, game, pair, first, second, copies)
    pl.store(masks, key, result.masks, mask=used)
    feasible[game, pair] = result.feasible.astype(jnp.uint32)


def prepare(authority, ids, literals, previous=None, preview=None, condition=None):
    """Construct all physical hand pairs directly in the two consumer orders.

    Args:
        authority: Physical board and visible hands at this public event.
        ids: Stable physical hand IDs.
        literals: Exact clue constraints for each original card.
        previous: Optional earlier positions and support for this event.
        preview: Optional prior hands and failure flags from this physical state.
        condition: Optional physical pair inventory and clue recipient.

    Returns:
        Grounded masks and inventories in canonical observer order.
    """
    # The masked physical counts are reused by both the clue and role rules.
    batch = ids.shape[0]
    pairs, _ = literal._pair_geometry(5)
    outputs = (jax.ShapeDtypeStruct((batch, 5, 5, 4), jnp.uint32),
               jax.ShapeDtypeStruct((batch, 15), jnp.uint32))
    public = held = None
    if condition is None:
        public = card_rules.remaining_copies(authority)
        hands = authority.player_hands.reshape((batch, 5, 4, 25))
        held = jnp.sum(hands.astype(jnp.int32), axis=2)
        outputs += (jax.ShapeDtypeStruct((batch, 5, 5, 25), jnp.int32),)
    call = pallas_backend.call(
        _kernel, out_shape=outputs, grid=(15, batch), name="hsm_literal_pairs",
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    context = previous, preview, condition
    masks, valid, *result = call(public, held, ids, literals, pairs, context)
    capacities = condition[2] if condition is not None else result[0]
    return literal.LiteralSupport(masks, valid != 0, capacities, masks.swapaxes(1, 2))
