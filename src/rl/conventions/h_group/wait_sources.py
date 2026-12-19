"""Freeze independent original suppliers for another colour's Prompt wait."""

import jax.numpy as jnp

from . import connection_rules, identity_witness, prompt_waits, provenance


def _owner_proof(values, hand):
    """Read each modeled owner's existing proof for their own hand.

    Args:
        values: Prepared evidence with game, observer, owner and card axes.
        hand: Number of slots in one hand.

    Returns:
        Existing two-word proofs for each modeled owner's hand.
    """
    # Current positions select evidence; the evidence itself names original IDs.
    owners = values.shape[2]
    positions = jnp.arange(owners)[:, None] * hand + jnp.arange(hand)
    return jnp.take_along_axis(
        values, positions[None, None, :, :, None], axis=-2)


def _giver_frame(values, giver):
    """Select the existing giver-modeled frame without projecting other frames.

    Args:
        values: Prepared arrays with game, observer and modeled-owner axes.
        giver: Original giver seat for each game.

    Returns:
        The existing giver frame for each game and observer.
    """
    # Select first so later proof operations touch only the needed reader.
    indices = giver.reshape((giver.shape[0], 1, 1) + (1,) * (values.ndim - 3))
    return jnp.take_along_axis(values, indices, axis=2)[:, :, 0]


def _source_proof(original, context, cards):
    """Keep permission and identity evidence in their original reader scopes.

    Args:
        original: Prepared pre-clue knowledge and its existing proof packets.
        context: Candidate geometry, used only to select the original readers.
        cards: Current stable card IDs with an observer axis.

    Returns:
        Original supplier footprints and whether each reader remains healthy.
    """
    # Owner permission reads the owner's hand. A concealed observer's identity
    # instead uses the same giver-modeled scope as the existing supplier reader.
    hand = cards.shape[-1]
    giver = context.clue.giver
    if original.concealed is not None and original.observer_ids.shape[1] == 1:
        # This single observer is always the giver. No other hidden reader
        # can supply identity evidence to the giver about its own hand.
        footprint = original.dependencies | provenance.card_bits(cards)
        return footprint, ~context.conditioned.simplified[..., None]
    if original.concealed is not None:
        from . import preview_history
        # Only the observer's four concealed slots can need this proof.
        owner_proof = original.dependencies
        _, hidden = preview_history.giver_evidence(original, giver)
        giver_proof = hidden[:, :, None]
    else:
        owner_proof = _owner_proof(original.dependencies, hand)
        sources, inputs = original.sources, original.inputs
        owned = _giver_frame(inputs.owned, giver)
        readers = _giver_frame(sources.readers, giver)
        concealed = provenance.union(
            jnp.where(owned[..., None], _giver_frame(inputs.bits, giver), 0), -2)
        pooled = _giver_frame(sources.established, giver)
        pooled &= ~provenance.intersects(readers, concealed[..., None, :])
        pooled &= _giver_frame(inputs.hidden, giver) & ~owned
        giver_proof = _giver_frame(original.dependencies, giver) | jnp.where(
            pooled[..., None], _giver_frame(sources.dependencies, giver) | readers, 0)
        giver_proof = giver_proof.reshape(cards.shape + (2,))
    owners = jnp.arange(cards.shape[-2])[None, None, :, None]
    observer = original.observer_ids[:, :, None, None]
    hidden_reader = (owners == observer) & (owners != giver[:, None, None, None])
    identity_proof = jnp.where(hidden_reader[..., None], giver_proof, 0)
    footprint = owner_proof | identity_proof | provenance.card_bits(cards)

    # Candidate recovery may withdraw a reader, but cannot establish a new one.
    simplified = context.conditioned.simplified
    giver_failed = jnp.take_along_axis(
        simplified, context.clue.giver[:, None, None], axis=2)[..., 0]
    healthy = ~simplified[..., None]
    healthy &= ~(hidden_reader & giver_failed[:, :, None, None])
    return footprint, healthy


def prepare(state, context, original, playable):
    """Select old ready or delayed Plays without borrowing the incoming focus.

    Args:
        state: Original stable-card registry.
        context: Candidate clue geometry and frozen original permissions.
        original: Already-prepared original knowledge and dependencies.
        playable: Already-computed public playable words by game and observer.

    Returns:
        Identity words and proof pairs for independently supported suppliers.
    """
    # Only old permission can promise an outside play. Identity conditioning
    # and a convenient incoming focus never create another source.
    facts = context.ready
    cards = jnp.broadcast_to(state.hand_card_ids[:, None], facts.support_masks.shape)
    playable = playable[:, :, None, None]
    dead = context.dead[:, None, None, None]
    ordinary = connection_rules.ordinary_masks(
        facts.support_masks, facts.good_touch_masks, facts.ready_masks[..., 0],
        playable, dead) != 0
    established = connection_rules._contained(
        facts.support_masks, facts.role_masks[..., 0])
    owners = jnp.arange(cards.shape[-2])[None, None, :, None]
    visible = owners != original.observer_ids[:, :, None, None]
    visible &= owners != context.clue.giver[:, None, None, None]
    identity = identity_witness.witnessed(
        context.sources, visible, dead, facts.useful_copy_guaranteed)
    footprint, healthy = _source_proof(original, context, cards)
    focus = jnp.take_along_axis(context.clue.recipient_card_ids[:, None],
        jnp.maximum(context.focus_slots, 0)[..., None], axis=-1)[..., 0]
    independent = ~provenance.intersects(
        footprint, provenance.card_bits(focus)[:, :, None, None])
    eligible = (ordinary | established) & ~facts.condition_flags & healthy
    eligible &= independent & (cards >= 0) & (cards != focus[:, :, None, None])
    masks = jnp.where(eligible, identity & ~dead, jnp.uint32(0))
    shape = masks.shape[:2] + (-1,)
    masks = prompt_waits.covered_sources(
        masks.reshape(shape), prompt_waits.played_mask(playable[..., 0, 0]))
    proof = jnp.where((masks != 0)[..., None], footprint.reshape(shape + (2,)), 0)
    return masks, proof


def attach_touch_proof(evidence, waits, routes, focus_slots):
    """Attach outside evidence only to consequences of the new focus meaning.

    Args:
        evidence: Existing factual touches and separate side reservations.
        waits: Shared original suppliers and per-attempt waiting requirements.
        routes: Final admitted Play routes and their evidence permissions.
        focus_slots: Current focused recipient slot in each observer's view.

    Returns:
        The same touch facts with complete dependent reader footprints.
    """
    # A clean side touch has its own justification. Only a named focus or a
    # reservation derived from its connection inherits the outside suppliers.
    active = routes.alive & routes.evidence_allowed
    needed = provenance.union(jnp.where(
        active[..., None, None], waits.required_masks, 0), (-3, -2, -1))
    used = (waits.source_masks & prompt_waits.completed_prefix(needed)[..., None]) != 0
    proof = provenance.union(jnp.where(used[..., None], waits.source_proof, 0), -2)
    focus = jnp.arange(evidence.masks.shape[-1]) == focus_slots[..., None]
    dependencies = evidence.dependencies | jnp.where(
        (focus & (evidence.masks != 0))[..., None], proof[..., None, :], 0)
    reserved = evidence.reserved_dependencies | jnp.where(
        (evidence.reserved_masks != 0)[..., None], proof[..., None, :], 0)
    return evidence._replace(dependencies=dependencies, reserved_dependencies=reserved)
