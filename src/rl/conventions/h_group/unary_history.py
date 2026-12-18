# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Apply just the original clues affecting each current card in order."""

import jax
import jax.numpy as jnp

from . import hsm_types, scope_records


def _touch_slots(cards, touched):
    """Index the original touch of each held card independently of observers.

    Args:
        cards: Current stable card IDs in physical hand order.
        touched: Original positive touch IDs per physical clue.

    Returns:
        Touch slot for each game, card and clue, or minus one for no touch.
    """
    # A clue touches a physical card at most once. Keep that original slot
    # even when intervening draws have moved the card within the hand.
    same = cards[:, :, None, None] == touched[:, None]
    slots = jnp.arange(touched.shape[-1], dtype=jnp.int8)
    return jnp.max(jnp.where(same & (touched[:, None] >= 0), slots, -1), -1)


def _update(current, bits, meanings, active, clues, key, slot):
    """Apply one accepted focus restriction before testing its touch.

    Args:
        current: One card's literal and accepted facts so far.
        bits: The current card's stable ID words.
        meanings: Surviving focus meanings for this card, zero on a side.
        active: Focus meanings that still promise a useful copy.
        clues: Immutable original clue records.
        key: Game, observer and group of this accepted clue.
        slot: Original positive touch slot or minus one if absent.

    Returns:
        This card's facts after the clue, including original witnesses.
    """
    # A rejected touch still supplies its independent receiver belief. It
    # cannot narrow an earlier accepted restriction or its own focus meaning.
    index = (*key, jnp.maximum(slot, 0))
    belief = jnp.where(slot >= 0, clues.touch_belief_masks[index], 0)
    focused = meanings != 0
    allowed = current.raw & jnp.where(focused, meanings, hsm_types.FULL_IDENTITY_MASK)
    touch = clues.touch_masks[index]
    admitted = (slot >= 0) & ((allowed & touch) != 0)
    allowed &= jnp.where(admitted, touch, hsm_types.FULL_IDENTITY_MASK)
    strength = jnp.where(admitted, clues.touch_strength[index], 0)

    # Retirement changes a promise, while the original identity restriction
    # remains. Keep every admitted witness even if a later clue narrows it.
    useful = jnp.where(focused, active, 0)
    strong = (allowed != 0) & ((allowed & ~useful) == 0)
    proof = jnp.where(admitted, clues.touch_dependencies[index], 0)
    proof |= jnp.where(focused | admitted, bits, 0)
    return current._replace(
        raw=allowed,
        positive=current.positive | useful | jnp.where(strength != 0, touch, 0),
        belief=current.belief | belief,
        strong=current.strong | strong | (strength == 2),
        dependencies=current.dependencies | proof,
        retained=current.retained | focused | admitted,
    )


def apply(base, cards, bits, clues, observer_ids, geometry):
    """Walk all contributing clues independently for each observer and card.

    Args:
        base: Literal domains and retention from original supplier stages.
        cards: Current stable card IDs in physical hand order.
        bits: Original membership words in the same order.
        clues: Accepted and rejected records for every observer.
        observer_ids: Actual observer seats for each requested column.
        geometry: Prepared focus positions and compatible identity words.

    Returns:
        All original unary facts and the observer's combined retention flag.
    """
    # Touch coordinates are physical. Only the interpretation and admission
    # vary across the observers, so look up the original slot just once.
    slots = _touch_slots(cards, clues.touched_card_ids)
    active = clues.active_focus_masks
    count = jnp.max(clues.count)
    start = base._replace(retained=jnp.zeros_like(base.strong))

    def read(game, column, card):
        """Visit a held card's contributing clues in their original order."""
        # Other cards cannot change this card's unary input at any step.
        seat = observer_ids[game, column]
        touched = slots[game, card]
        focus = geometry.focus_position[game, column] == card
        eligible = clues.accepted[game, seat] & (focus | (touched >= 0))
        order = scope_records.group_order(count, eligible)
        initial = jax.tree.map(lambda field: field[game, column, card], start)

        def visit(group, current):
            """Read one selected group with its original observer evidence."""
            # A side may carry a useful touch without a focus restriction.
            key = game, seat, group
            mask = geometry.readings.possible[game, column, group]
            meanings = jnp.where(focus[group], mask, 0)
            return _update(current, bits[game, card], meanings, active[key],
                           clues, key, touched[group].astype(jnp.int32))

        return scope_records.visit_groups(count, order, visit, initial)

    # The longest contributing history determines how many steps run. A card
    # that finishes earlier holds all of its results until the others finish.
    mapped = jax.vmap(jax.vmap(jax.vmap(read)))
    facts = mapped(*jnp.indices(base.raw.shape))
    return facts._replace(retained=base.retained | jnp.any(facts.retained, axis=-1))
