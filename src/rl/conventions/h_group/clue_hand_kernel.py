# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read all clue sources together and settle copy pressure only on the recipient."""

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu
import jax.numpy as jnp

from . import pallas_backend
from . import authority as public_authority
from . import duplicates, identity_witness, pending_kernel, receiver_decisions, touch_kernel
from . import card_rules, connection_rules, prompt_waits, provenance
from .matching_kernel import union


def hand_reading(facts, remaining, dead, index, clued):
    """Read the one receiver hand needed by the current decision.

    Args:
        facts: Original permission fields with any failed scopes withdrawn.
        remaining: Physical copy counts by game and identity.
        dead: Retired identities in this game.
        index: Game, observer column, recipient and four hand slots.
        clued: Earlier positive clues on these same cards.

    Returns:
        Trash flags and the same readings needed for an acting hand.
    """
    # Each exclusion or reservation is local to the hand containing it.
    game, _, _, slots = index
    identities = jnp.arange(32)
    capacity = jnp.where(identities < 25, remaining[game, jnp.minimum(identities, 24)], 8)
    good = facts.good_touch_masks[index]
    accounted = union(jnp.where(duplicates.singleton(good), good, 0), 0) & ~good
    roles = (*index[:3], slots[:, None], slots[None, :])
    overlay = jax.tree.map(
        lambda value: value[index if len(value.shape) == 4 else roles], facts.receiver)
    named = union(overlay.focus_roles, 1)
    domain, support, extra = receiver_decisions._resolve(
        facts.support_masks[index], overlay, named, dead, capacity, accounted, union)
    duplicated = facts.duplicated_masks[index] | extra
    trash = receiver_decisions._known_trash(support, dead, duplicated, accounted, clued)
    return trash, support, domain, overlay, accounted, duplicated


def _focus(clued, touched, gotten, slots):
    """Choose the original focus from already aligned recipient positions.

    Args:
        clued: Previously touched or empty recipient positions.
        touched: Recipient cards tagged by this clue.
        gotten: Prior literal or convention protection.
        slots: Original recipient slot numbers.

    Returns:
        The newest new touch, with the original multiple-touch Chop priority.
    """
    # If every touched card was protected, the original newest touch wins.
    chop = jnp.min(jnp.where(clued, 4, slots))
    fresh = touched & ~gotten
    selected = jnp.max(jnp.where(fresh, slots, -1))
    fallback = jnp.max(jnp.where(touched, slots, -1))
    multiple = jnp.sum(fresh.astype(jnp.int32)) >= 2
    chop_new = jnp.max((fresh & (chop == slots)).astype(jnp.int32)) != 0
    return jnp.where(multiple & chop_new, chop, jnp.where(selected >= 0, selected, fallback))


def _source(words, readers, key, giver, observer, visible, physical):
    """Read original or conditioned suppliers at identical hidden positions.

    Args:
        words: Current support by observer and physical owner.
        readers: Optional cross-observer source words by hidden reader.
        key: Game, observer column, owners and slots.
        giver: Physical giver of the candidate clue.
        observer: Current physical observer.
        visible: Cards visible to both reader and giver.
        physical: Visible actual identity words at these slots.

    Returns:
        Observer-safe candidate suppliers for each card.
    """
    # The giver always keeps its own support. Another concealed observer
    # may use only that giver's independent supplier certificates.
    support = words[key]
    if readers is not None:
        own = (key[2] == observer) & (observer != giver)
        if len(readers.shape) == 3:
            reading = readers[key[0], key[1], key[3]]
        else:
            reading = readers[key if len(readers.shape) == 4 else (*key, giver)]
        support = jnp.where(own, reading, support)
    return jnp.where(visible, support & physical, support)


def _waits(facts, key, seats, cards, witness, dead, history, output):
    """Publish independent Prompt evidence alongside the original hand reading.

    Args:
        facts: Ready permissions after any local recovery.
        key: Current game, observer column, owner and hand slot.
        seats: Physical observer, giver, recipient and selected focus slot.
        cards: Current stable card IDs.
        witness: Original independent identity witnesses.
        dead: Public retired identities.
        history: Owner proofs, concealed reader proofs and recovery flags.
        output: Original Prompt source identities and proof pairs.
    """
    # The actor never imports a foreign hidden hand. Other readers preserve
    # the same independent giver proof as the original permission stage.
    game, column, owner, slot = key
    observer, giver, recipient, focus = seats
    original, hidden, reset, playable = history
    lanes, halves = jnp.arange(32), jnp.arange(2)
    ids = cards[game, owner, slot]
    center = cards[game, recipient, jnp.maximum(focus, 0)]
    index = game, column, owner[:, None], slot[:, None], halves[None, :]
    footprint = original[index] | provenance.card_bits(ids)
    healthy = ~reset[game, column, owner]
    if hidden is not None:
        foreign = (owner == observer) & (owner != giver)
        proof = hidden[game, column, slot[:, None], halves[None, :]]
        footprint |= jnp.where(foreign[:, None], proof, 0)
        healthy &= ~(foreign & reset[game, column, giver])

    # Only old readiness can supply a wait. A hypothetical focus never
    # supports itself, even indirectly through the concealed reader.
    focus_bits = provenance.card_bits(center)
    involved = jnp.max(((footprint & focus_bits[None, :]) != 0).astype(jnp.int32), 1) != 0
    support = facts.support_masks[key]
    ordinary = connection_rules.ordinary_masks(
        support, facts.good_touch_masks[key], facts.ready_masks[(*key, 0)], playable[game], dead)
    established = connection_rules._contained(support, facts.role_masks[(*key, 0)])
    eligible = ((ordinary != 0) | established) & ~facts.condition_flags[key] & healthy
    eligible &= (lanes < 20) & ~involved & (ids >= 0) & (ids != center)
    masks = jnp.where(eligible, witness & ~dead, 0)
    masks = prompt_waits.covered_sources(masks, prompt_waits.played_mask(playable[game]), union)
    pl.store(output[0], (game, column, lanes), masks, mask=lanes < 20)
    proof = jnp.where((masks != 0)[:, None], footprint, 0)
    address = game, column, lanes[:, None], halves[None, :]
    pl.store(output[1], address, proof, mask=jnp.broadcast_to((lanes < 20)[:, None], proof.shape))


def _history(original, clue, conditioned, authority):
    """Select only the proof channels required for the current physical seats.

    Args:
        original: Pre-clue hand contexts and concealed giver evidence.
        clue: Actual or prospective clue.
        conditioned: New support and the associated local withdrawals.
        authority: The public board before the clue.

    Returns:
        Packed supplier inputs, or None for the ordinary noncompact profile.
    """
    from . import preview_history

    # One acting observer only uses its own proven identities.
    if original is None or original.concealed is None:
        return None
    hidden = None
    if original.observer_ids.shape[1] > 1:
        _, hidden = preview_history.giver_evidence(original, clue.giver)
    return original.dependencies, hidden, conditioned.simplified, card_rules.playable_mask(authority)


def _kernel(facts, physical, cards, positives, dead, remaining, readers, after,
            required, observers, giver, target, touched, identity, questions, history, *outputs):
    """Project one observer's complete clue context in one warp.

    Args:
        facts: Original observer decisions before considering this clue.
        physical: Actual card identities limited to visible suppliers.
        cards: Current physical card IDs.
        positives: Historical positive clues by stable card ID.
        dead: Unusable public identities.
        remaining: Remaining physical copies by game and identity.
        readers: Optional original supplier permissions.
        after: Conditioned support and optional supplier permissions.
        required: Guaranteed hidden cohorts by owner.
        observers: Physical observer seats for these columns.
        giver: Acting seats.
        target: Clue recipients.
        touched: Positive tags in this candidate.
        identity: Positive clue identity mask.
        questions: Optional original hand coordinates for retained Finesses.
        history: Existing owner evidence and permitted giver imports.
        *outputs: Source words, permissions, recipient focus and touch facts.
    """
    # One observer reads the same physical coordinates for both source views.
    column, game = pl.program_id(0), pl.program_id(1)
    observer, actor, recipient = observers[game, column], giver[game], target[game]
    lanes = jnp.arange(32)
    owner, slot = jnp.minimum(lanes // 4, 4), lanes % 4
    key = game, column, owner, slot
    visible = (owner != observer) & (owner != actor)
    actual = physical[0][game, owner, slot]
    prior = _source(facts.support_masks, readers, key, actor, observer, visible, actual)
    changed = _source(*after, key, actor, observer, visible, actual)
    witness = identity_witness.witnessed(
        prior, visible, dead[game], facts.useful_copy_guaranteed[key])

    # Every receiver focus was touched by its original clue. Its card is
    # already positive, so its overlay cannot change whether it was gotten.
    roles = jnp.minimum(jnp.arange(8), 5)
    named = facts.role_masks[game, column, owner[:, None], slot[:, None], roles[None, :]]
    ids = cards[game, owner, slot]
    positive = positives[game, jnp.maximum(ids, 0)]
    protected = (union(named, 1) & prior) != 0
    gotten = (lanes < 20) & (ids >= 0) & (positive | protected)
    independent = gotten & (owner != recipient)
    outside = union(jnp.where(independent, witness, 0), 0) | required[game, column, actor]

    # Only the recipient can lose Trash or become the focus of this clue.
    slots = jnp.arange(4)
    hand = game, column, recipient, slots
    recipient_ids = cards[game, recipient, slots]
    clued = positives[game, jnp.maximum(recipient_ids, 0)]
    trash = hand_reading(facts, remaining, dead[game], hand, clued)[0]
    same = (lanes[:, None] == (recipient * 4 + slots[None, :]))
    taken = jnp.max((same & gotten[:, None]).astype(jnp.int32), axis=0) != 0
    focus = _focus(clued | (recipient_ids < 0), touched[game, slots], taken, slots)
    # Only a hidden foreign observer needs its independent witness in place
    # of the original domain. Admission and touch judgement ask for presence.
    hidden = (owner == observer) & (owner != actor)
    promised = jnp.where(hidden, witness, prior)
    words, fresh, evidence, known, expendable, positions, guaranteed, existing = outputs[:8]
    existing[game, column] = union(jnp.where(gotten, promised, 0), 0)
    # Clamped owners are safe for loads. On CPU, masked stores can write
    # the prior value back, so padding must never alias the fifth hand.
    for output, result in zip((words, fresh, evidence, known),
                              (prior, changed, witness, gotten.astype(jnp.uint32))):
        pl.store(output, (game, column, lanes // 4, slot), result, mask=lanes < 20)
    expendable[game, column, slots] = trash.astype(jnp.uint32)
    positions[game, column] = focus
    guaranteed[game, column] = outside
    if history is not None:
        _waits(facts, key, (observer, actor, recipient, focus), cards, witness,
               dead[game], history, outputs[-2:])

    # While the original protection masks are still in registers, finish the
    # touch rules that depend only on this recipient and the giver.
    if questions is not None:
        resides = lanes[:, None] == (actor * 4 + slots[None, :])
        protected = jnp.max((resides & gotten[:, None]).astype(jnp.int32), 0) != 0
        sources = union(jnp.where(same, prior[:, None], 0), 0)
        evidence = taken, protected, trash, sources, focus, after[0], dead, remaining, outside
        source = observer, prior, gotten, physical[1]
        touch_kernel.publish(facts, evidence, (giver, target, identity, touched),
                             questions, source, outputs[8:17])


def prepare(state, authority, clue, conditioned, observers, dead, remaining, original=None):
    """Read the selected and original evidence together without full decisions.

    Args:
        state: Original tracker after any simplified scopes are removed.
        authority: Current physical board.
        clue: Decoded public clue.
        conditioned: Current clue candidate support.
        observers: Physical observer seats aligned with candidate columns.
        dead: Permanently retired identities.
        remaining: Physical stock by identity.
        original: Existing owner proofs and original clue coordinates.

    Returns:
        Sources before and after the clue, witnesses, protection flags,
        recipient Trash, focus positions, outside identities and prior promises.
    """
    # Four-card hands use one shared set of physical, prior and candidate rows.
    batch, columns = observers.shape
    physical = public_authority.pack_identities(authority.player_hands)
    legacy = public_authority.legacy_visible_source_masks(state.hand_card_ids, physical)
    physical = legacy, physical
    full = jax.ShapeDtypeStruct((batch, columns, 5, 4), jnp.uint32)
    hand = jax.ShapeDtypeStruct((batch, columns, 4), jnp.uint32)
    focus = jax.ShapeDtypeStruct((batch, columns), jnp.int32)
    outside = jax.ShapeDtypeStruct((batch, columns), jnp.uint32)
    geometry = None if original is None else original.geometry
    questions = pending_kernel.questions(state, observers, geometry)
    shapes = full, full, full, full, hand, focus, outside, outside
    if questions is not None:
        shapes += (hand,) * 3 + (outside,) * 5 + (full,)
    history = _history(original, clue, conditioned, authority)
    if history is not None:
        shapes += (jax.ShapeDtypeStruct((batch, columns, 20), jnp.uint32),
                   jax.ShapeDtypeStruct((batch, columns, 20, 2), jnp.uint32))
    compute = pallas_backend.call(
        _kernel, out_shape=shapes,
        grid=(columns, batch), name="hsm_clue_hands",
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    outputs = compute(
        state.ready, physical, state.hand_card_ids, state.literal_positive,
        dead, remaining, conditioned.original_supplier_readers,
        (conditioned.support_masks, conditioned.supplier_readers),
        conditioned.original_required_masks, observers, clue.giver, clue.target, clue.touched,
        clue.identity_mask, questions, history)
    touch = None if questions is None else touch_kernel.prepare(outputs[4], outputs[8:17])
    waits = None if history is None else outputs[-2:]
    return (*outputs[:8], touch, waits)
