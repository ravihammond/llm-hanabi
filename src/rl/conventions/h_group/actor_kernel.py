# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Judge the selected card and every alternate play while its hand is resident."""

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu
import jax.numpy as jnp

from . import pallas_backend
from . import card_rules, clue_hand_kernel, discard_rules, hsm_types, receiver_decisions
from .matching_kernel import union


def _role_words(facts, index, domain, overlay):
    """Combine only the response channels the acting player can use.

    Args:
        facts: Current permissions with their receiver readings.
        index: Game, actor, owner and the four physical slot IDs.
        domain: Surviving focus words.
        overlay: Original receiver readings at this hand.

    Returns:
        Named focus, Save and all protected role identities for each card.
    """
    # The original Play, Prompt and Finesse roles always survive. A focus
    # with remaining identities may replace only its own Save channels.
    slots = jnp.arange(4)
    key = (*index[:3], slots[:, None], jnp.minimum(slots[None, :], 2))
    before = union(facts.role_masks[key], 1)
    saved = union(facts.role_masks[(*key[:4], key[4] + 3)], 1)
    names = overlay.focus_roles & domain[:, None]
    focus = union(names, 1)
    saves = union(jnp.where(slots[None, :] > 0, names, 0), 1)
    return focus, saves, before | jnp.where(domain != 0, focus, saved)


def _play(facts, index, reading, playable, dead, active):
    """Apply the same independent play and response rules as inspection.

    Args:
        facts: Original permissions for every observer.
        index: Current physical acting hand.
        reading: Shared copy pressure, support and receiver interpretations.
        playable: Current publicly playable identities.
        dead: Public retirements.
        active: Occupied slots at a live boundary.

    Returns:
        Permission to play each occupied card before any action selection.
    """
    # Spent beliefs and independent duplicates cannot create Good Touch.
    _, support, domain, overlay, accounted, duplicate = reading
    focus, saves, roles = _role_words(facts, index, domain, overlay)
    prior = facts.good_touch_masks[index]
    positive = jnp.where(domain != 0, focus, prior)
    positive |= overlay.side_beliefs & ~accounted
    good = support & positive & ~(dead | duplicate)
    good &= ~overlay.side_exclusions | roles

    # Immediate focus responses and optional waiting alternatives are distinct.
    direct = facts.ready_masks[(*index, 0)]
    direct |= jnp.where(((domain & ~playable) == 0) & (saves == 0), focus, 0)
    prompt = facts.ready_masks[(*index, 1)]
    finesse = facts.ready_masks[(*index, 2)]
    factual = jax.tree.map(lambda field: field[index], facts.focus_plays)
    receiver = overlay.replace(
        focus_domains=domain, focus_plays=overlay.focus_plays.restrict(domain))
    alternative = receiver_decisions._focus_play_permission(factual, receiver, support, playable)
    available = card_rules.play_reasons(
        facts.support_masks[index], prior, support, good, direct, prompt, finesse,
        jnp.zeros_like(active), alternative, playable, dead, active)
    return available.permission


def _kernel(facts, cards, positive, phase, actors, dead, playable, remaining, terminal,
            tokens, action, legal, plays, discards, next_phase):
    """Read a single observer's hand and publish only its decision outputs.

    Args:
        facts: Every original ready permission and support word.
        cards: Stable hand positions.
        positive: Original clue positives by stable card ID.
        phase: Early Game at each observer.
        actors: Physical acting seats.
        dead: Retired identities by game.
        playable: Publicly playable identities by game.
        remaining: Unplayed and undiscarded physical counts.
        terminal: Finished games.
        tokens: Original clue tokens.
        action: Selected canonical action.
        legal: Authority legality for that action.
        plays: Occupancy, support and permission bits by physical slot.
        discards: Selected discard reasons in one word per game.
        next_phase: Updated observer phase flags.
    """
    # Each observer may have different Trash knowledge about a real discard.
    column, game = pl.program_id(0), pl.program_id(1)
    slots = jnp.arange(4)
    actor = actors[game]
    ids = cards[game, actor, slots]
    occupied = ids >= 0
    touched = positive[game, jnp.maximum(ids, 0)] & occupied
    index = game, column, actor, slots
    reading = clue_hand_kernel.hand_reading(facts, remaining, dead[game], index, touched)
    known = occupied & reading[0]
    support = reading[1]
    chop, priority = discard_rules.priorities(support, occupied, touched, known, dead[game])
    active = occupied & ~terminal[game]
    selected = active & legal[game] & (action[game] == slots) & (tokens[game] < 8)
    ending = jnp.max((selected & chop & ~known).astype(jnp.int32)) != 0
    previous = phase[game, column]
    next_phase[game, column] = (previous & ~ending).astype(jnp.uint32)

    @pl.when(column == actor)
    def choose():
        """Keep the selected discard and all possible alternate plays."""
        # The acting seat is the unique writer of action decisions.
        allowed = _play(facts, index, reading, playable[game], dead[game], active)
        flags = allowed.astype(jnp.uint32) | (active.astype(jnp.uint32) << 1)
        flags |= (support != 0).astype(jnp.uint32) << 2
        plays[game, slots] = flags
        reasons = (known, chop, priority, previous & chop & ~known, selected, support != 0)
        result = sum(value.astype(jnp.uint32) << bit for bit, value in enumerate(reasons))
        discards[game] = union(jnp.where(selected, result, 0), 0)


def selected(state, authority, action, legal):
    """Prepare the public selection and alternatives without materializing hands.

    Args:
        state: Tracker before revealing a selected card.
        authority: Original public board.
        action: One selected action per game.
        legal: Original legality for those actions.

    Returns:
        Every play verdict, updated observer phases and the selected discard.
    """
    # No player reads a decision from another observer. Only the historical
    # phase boundary updates for all observers on a real discard.
    batch = action.size
    outputs = tuple(jax.ShapeDtypeStruct(shape, jnp.uint32)
                    for shape in ((batch, 4), (batch,), (batch, 5)))
    compute = pallas_backend.call(
        _kernel, grid=(5, batch), out_shape=outputs, name="hsm_selected_cards",
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    plays, discards, phase = compute(
        state.ready, state.hand_card_ids, state.literal_positive, state.early_game,
        jnp.argmax(authority.cur_player_idx, -1), card_rules.dead_mask(authority),
        card_rules.playable_mask(authority), card_rules.remaining_copies(authority),
        authority.terminal, authority.info_tokens.sum(-1), action, legal)
    allowed, active, supported = ((plays & (1 << bit)) != 0 for bit in range(3))
    overflow = active & state.capacity_overflow[:, None]
    unresolved = active & (state.unresolved[:, None] | ~supported)
    resolved = active & ~overflow & ~unresolved
    verdict = hsm_types.HSMClassification(
        resolved & allowed, resolved & ~allowed, overflow, unresolved)
    flags = tuple((discards[:, None] & (1 << bit)) != 0 for bit in range(6))
    selected_facts = discard_rules.DiscardActionFacts(*flags, False)
    return verdict, phase != 0, selected_facts
