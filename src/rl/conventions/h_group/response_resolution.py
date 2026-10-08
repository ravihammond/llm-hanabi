# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Resolve clue explanations from original Prompt and Finesse responses."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import batching
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import play_semantics
from rl.conventions.h_group import response_partitions
from rl.conventions.h_group import response_queries
from rl.conventions.h_group import route_state


def _group_evidence(keys, evidence, observers):
    """Share a group's evidence across interpretations of the same observer.

    Args:
        keys: Original clue and focus keys shaped [B, R].
        evidence: Supported events shaped [B, V, R].
        observers: Physical observer seats shaped [B, V].

    Returns:
        Boolean group evidence shaped [B, V, R].
    """
    # Pack observer seats before combining variants, preserving hidden boundaries.
    bits = jnp.left_shift(jnp.uint32(1), jnp.maximum(observers, 0))
    witnesses = mask_reductions.union(
        jnp.where(evidence & (observers[..., None] >= 0), bits[..., None], 0),
        axis=1,
    )
    groups = route_state.group_masks(keys, witnesses)
    return (groups[:, None] & bits[..., None]) != 0


def _other_group_support(keys, supported):
    """Find independent prescriptions without comparing every pair of routes.

    Args:
        keys: Original clue and focus keys shaped [B, R].
        supported: Justifying prescriptions shaped [B, V, R].

    Returns:
        Flags showing another group supports the response for each route.
    """
    # Different minimum or maximum keys prove at least one other group exists.
    first = jnp.min(jnp.where(supported, keys[:, None], jnp.iinfo(jnp.int32).max),
                    axis=-1)
    last = jnp.max(jnp.where(supported, keys[:, None], -1), axis=-1)
    return (last[..., None] >= 0) & (
        (first[..., None] != keys[:, None]) | (last[..., None] != keys[:, None])
    )


def _independent_card_playable(state, views, card_id, playable):
    """Check card knowledge without using the questioned response's promises.

    Args:
        state: Stored useful-touch facts, separate from connecting Routes.
        views: Original observer-safe literal owner domains.
        card_id: Selected stable card IDs shaped [B].
        playable: Public playable identity masks shaped [B].

    Returns:
        Independently established card-playability flags shaped [B, V].
    """
    # The modeled owner's literal hand keeps both hidden hands out of evidence.
    selected = (views.hand_card_ids == card_id[:, None, None, None]) & (
        card_id[:, None, None, None] >= 0
    )
    masks = mask_reductions.union(
        mask_reductions.union(jnp.where(selected, views.grounded_masks, 0), axis=3),
        axis=2,
    )

    # A separate clue can establish the card through Good Touch alone. Read its
    # stored facts rather than the notes narrowed by this response's connection.
    facts = observer_state.variant_membership(
        state.good_touch_variant_bits, views.variant_active.shape[1]
    ) & (state.good_touch_card_id[:, None] == card_id[:, None, None])
    excluded = mask_reductions.union(jnp.where(
        facts, ~state.good_touch_identity_mask[:, None], jnp.uint32(0)
    ), axis=-1)
    masks &= ~excluded
    known = (masks != 0) & ((masks & ~playable[:, None]) == 0)
    positive = jnp.any(facts & (
        (state.good_touch_evidence_kind[:, None] == int(hsm_types.EvidenceKind.WEAK_POSITIVE))
        | (state.good_touch_evidence_kind[:, None] == int(hsm_types.EvidenceKind.STRONG_POSITIVE))
    ), axis=-1)
    # The existing target-omission comparison removes this card's meanings and
    # supplier groups, so its duplicate proof cannot borrow the questioned duty.
    duplicated = mask_reductions.union(mask_reductions.union(jnp.where(
        selected, views.card_notes.masks[..., int(hsm_types.CardNoteKind.DUPLICATED)], 0
    ), axis=3), axis=2)
    role = play_semantics.positive_role_playable(
        masks, views.public_fireworks[:, 0], views.public_discards[:, 0],
        duplicated=duplicated,
    )
    return known | (positive & role)


def _independent_duties(keys, required, candidates, hand):
    """Find other compulsory groups requesting the same original hand card.

    Args:
        keys: Original clue-group keys [B, R].
        required: Group prescriptions without a nonresponse alternative [B, V, R].
        candidates: Observer-supported current candidate IDs [B, V, R].
        hand: Acting player's stable card IDs in current hand order [B, H].

    Returns:
        Independent same-card obligations on original variant and route axes.
    """
    # A duty for another card can defer this response, but cannot establish it.
    def check(slot, independent):
        """Check one hand card without building a pairwise route matrix.

        Args:
            slot: Current actor hand slot being checked.
            independent: Established other-group duties accumulated so far.

        Returns:
            Independent duties including this original stable card.
        """
        # Group comparison is meaningful only among requests for this same card.
        same = (candidates == hand[:, slot, None, None]) & (candidates >= 0)
        other = _other_group_support(keys, required & same)
        return independent | (other & same)

    return jax.lax.fori_loop(0, hand.shape[-1], check, jnp.zeros_like(required))


def _supported_focuses(state, views, *, recipient=False):
    """Read focus support in the actor's or the recipient's existing frame.

    Args:
        state: Original focused-card IDs and their conventional identity masks.
        views: Original actor and modeled-owner support for this observer.
        recipient: Whether to read what each focus owner can infer instead.

    Returns:
        Focus-compatible explanation flags shaped [B, V, R].
    """
    # Required duties use the actor's information; a recipient's tentative
    # explanation must instead keep the recipient's own focus card hidden.
    focuses = state.route_focus_card_id[:, None]
    if recipient:
        supported = jnp.moveaxis(route_state.gather_card_values(
            state.hand_card_ids,
            jnp.moveaxis(views.semantic_identity_masks, 1, -1),
            state.route_focus_card_id,
        ), -1, 1)
    else:
        supported = jnp.take_along_axis(
            views.subject_identity_masks, jnp.maximum(focuses, 0), axis=2
        )
    return (focuses >= 0) & (
        (supported & state.route_identity_mask[:, None]) != 0
    )


def _ready_responses(state, views):
    """Read current response opportunities before any action changes the bank.

    Args:
        state: Original route and stable-card storage.
        views: Complete original observer cohort.

    Returns:
        Memberships, ready prescriptions, demonstration and missable opportunities,
        current routes, playable identities, and observer-supported candidates.
    """
    # Read current prerequisites while they still refer to the original supplier.
    routes = route_state.current_routes(
        state, jnp.zeros(state.hand_card_ids.shape[0], dtype=jnp.int32)
    )
    membership = observer_state.variant_membership(
        state.route_variant_bits, views.variant_active.shape[1]
    ) & views.variant_active[..., None]
    actor = views.subject_player[:, 0]
    playable = identity_masks.playable_mask(views.public_fireworks[:, 0])
    candidates = route_state.effective_candidate_cards(
        state, views.effective_route_indices
    )
    ready = (routes.identity_mask != 0) & (
        (routes.identity_mask & ~playable[:, None]) == 0
    ) & (routes.owner == actor[:, None])
    usable = membership & ready[:, None] & (candidates >= 0)
    opportunity = usable & _supported_focuses(state, views, recipient=True)
    is_finesse = routes.kind[:, None] == int(hsm_types.RouteKind.FINESSE)
    is_prompt = routes.kind[:, None] == int(hsm_types.RouteKind.PROMPT)
    # Answering either connection can explain a clue. Only a Finesse can be
    # contradicted by choosing another action instead of its required response.
    demonstration = opportunity & (is_prompt | is_finesse)
    missable = opportunity & is_finesse
    usable &= _supported_focuses(state, views)
    return membership, usable, demonstration, missable, routes, playable, candidates


def _response_evidence(state, views, action_kind, card_id, transition):
    """Match an observed play to its original ready response opportunity.

    Args:
        state: Original route and stable-card storage.
        views: Complete original observer cohort.
        action_kind: Canonical action kinds shaped [B].
        card_id: Selected stable card IDs shaped [B].
        transition: Accepted public event and revealed identity.

    Returns:
        Membership, missable opportunity, demonstrated response, answered
        opportunity, prescription support, and independent card playability.
    """
    # A successful play must reveal the identity on the original prescribed card.
    membership, usable, demonstration, missable, routes, playable, candidates = (
        _ready_responses(state, views)
    )
    selected, matches, successful = route_state.response_event(
        routes.identity_mask[:, None], candidates, action_kind, card_id, transition
    )
    supports = usable & selected & (
        routes.kind[:, None] >= int(hsm_types.RouteKind.PLAY)
    )
    answered = demonstration & selected & matches & successful
    # An observed answer is not a missed opportunity, even when the actor's
    # information does not establish it as evidence for that clue explanation.
    return (
        membership, missable, answered & usable, answered, supports,
        _independent_card_playable(state, views, card_id, playable),
    )


def passed_clue_state(state, views, response):
    """Retain the explanations that survive the actor giving another clue.

    Args:
        state: Original convention bank, before prospective clue insertion.
        views: Original complete observer evidence at this boundary.
        response: Obligations established from that complete observer cohort.

    Returns:
        Read-only hypothetical state with genuinely missed responses removed.
    """
    # Prospective and committed clues pass exactly the same current opportunity.
    membership, _, _, missable, _, _, _ = _ready_responses(state, views)
    missed = _missed_responses(
        state, views, response, route_state.group_keys(state), missable,
        jnp.zeros_like(missable),
    )
    complete = ~state.capacity_overflow[:, None] & ~views.capacity_overflow
    return observer_state.retain_route_groups(
        state, route_state.group_keys(state), membership,
        membership & ~(missed & complete[..., None]),
    )


def _missed_responses(state, views, response, keys, opportunity, answered):
    """Reject only tentative instructions that truly passed their opportunity.

    Args:
        state: Original route storage.
        views: Complete original observer cohort.
        response: Established response priority before filtering alternatives.
        keys: Original clue and focus keys shaped [B, R].
        opportunity: Ready ordinary finesse memberships shaped [B, V, R].
        answered: Successfully answered memberships with the same shape.

    Returns:
        Tentative missed-response flags shaped [B, V, R].
    """
    # Only an actor-supported sibling can make an established duty tentative.
    # The recipient's uncertainty cannot excuse a duty the actor already knows.
    membership = observer_state.variant_membership(
        state.route_variant_bits, views.variant_active.shape[1]
    ) & views.variant_active[..., None]
    alternatives = _group_evidence(
        keys,
        membership & _supported_focuses(state, views) & ~opportunity,
        views.outer_observer,
    )
    candidates = route_state.effective_candidate_cards(
        state, views.effective_route_indices
    )
    candidate = candidates[..., None]
    required = response.required_finesse_card_ids[:, :, None]
    established = jnp.any((candidate == required) & (required >= 0), axis=-1)
    _, slots = route_state.card_owner_and_slot(state.hand_card_ids)
    batch = jnp.arange(slots.shape[0])[:, None]
    current_slots = slots[batch[..., None], jnp.maximum(candidates, 0)]
    priority_slots = slots[batch, jnp.maximum(response.finesse_card_id, 0)]
    deferred = (response.finesse_card_id[..., None] >= 0) & (
        priority_slots[..., None] > current_slots
    )

    # An independent existing duty survives refusal, and another duty can defer it.
    hand = state.hand_card_ids[jnp.arange(slots.shape[0]), views.subject_player[:, 0]]
    independent = _independent_duties(
        keys, opportunity & ~alternatives, candidates, hand
    )
    tentative = (~established | alternatives) & ~independent & ~deferred
    return opportunity & tentative & ~answered


class ResponsePlan(NamedTuple):
    """Keep original response premises beside their enabled proof requests.

    Attributes:
        membership: Original route memberships on game and observer coordinates.
        keys: Original clue-group keys.
        supports: Prescriptions explaining the successful response.
        needs_proof: Original observers requiring complete response evidence.
        missed: Contradicted response prescriptions independent of new proofs.
        enabled: Accepted, non-overflowing games.
    """

    membership: jax.Array
    keys: jax.Array
    supports: jax.Array
    needs_proof: jax.Array
    missed: jax.Array
    enabled: jax.Array


def prepare_responses(state, views, response, action_kind, card_id, transition):
    """Prepare response requests before either proof changes observer rows.

    Args:
        state: Live interpretations before public route advancement.
        views: Original complete observer cohorts and literal domains.
        response: Original established response priorities.
        action_kind: Selected canonical action kinds [B].
        card_id: Selected original stable card IDs [B].
        transition: Accepted public event and successful reveals.

    Returns:
        Original response premises and the complete-query requests they require.
    """
    # Both response directions use the same original clue grouping and evidence.
    membership, missable, demonstrated, answered, supports, independent = (
        _response_evidence(state, views, action_kind, card_id, transition)
    )
    keys = route_state.group_keys(state)
    confirmed = _group_evidence(keys, demonstrated, views.outer_observer)
    enabled = transition.accepted & ~state.capacity_overflow
    needs_proof = jnp.any(confirmed, axis=-1) & ~independent
    needs_proof &= enabled[:, None] & views.variant_active
    missed = _missed_responses(state, views, response, keys, missable, answered)
    return ResponsePlan(membership, keys, supports, needs_proof, missed, enabled)


def apply_responses(state, views, plan, proof, *, conditional_identity=False):
    """Retain explanations consistent with the completed original response proof.

    Args:
        state: Live interpretations before public route advancement.
        views: Original complete observer cohorts.
        plan: Original response premises from prepare_responses.
        proof: Supported routes, explaining groups, and response-only overflow.
        conditional_identity: Observer flags whose proof became enabled only by
            exposing an unestablished conditional response's focus alternatives.
            False uses the original concrete-response scope; flags have [B, V].

    Returns:
        Retained state and original parent rows for correlation-preserving children.
    """
    # A newly exposed conditional possibility establishes its response clause,
    # not the stronger deductions of an already established Prompt or Finesse.
    # Concrete original responses retain their complete existing proof scope.
    supported, witnesses, overflow = proof
    preserve = jnp.asarray(conditional_identity)[..., None] & ~plan.supports
    compatible = (supported | preserve) & ~plan.missed
    possible = ~plan.needs_proof | jnp.any(witnesses, axis=-1)
    compatible &= possible[..., None]
    failed = jnp.any(overflow | views.capacity_overflow, axis=-1)
    complete = plan.enabled[:, None] & ~failed[:, None]
    keep = plan.membership & (~complete[..., None] | compatible)
    retained = observer_state.retain_route_groups(
        state, plan.keys, plan.membership, keep
    ).replace(capacity_overflow=state.capacity_overflow | failed)
    resolved, parents = response_partitions.preserve_correlations(
        retained, plan.supports, witnesses, plan.needs_proof & complete
    )
    failed |= resolved.capacity_overflow & ~state.capacity_overflow
    resolved = batching.select_lanes(~failed, resolved, state).replace(
        capacity_overflow=state.capacity_overflow | failed
    )
    original = jnp.broadcast_to(jnp.arange(parents.shape[1]), parents.shape)
    return resolved, jnp.where(failed[:, None], original, parents)


def resolve_responses(state, views, response, action_kind, card_id, transition):
    """Prepare, prove, and apply a standalone original response.

    Args:
        state: Live bank before public route advancement.
        views: Original matching witnesses and observer cohort.
        response: Original established response priorities.
        action_kind: Selected canonical action kinds [B].
        card_id: Selected original stable card IDs [B].
        transition: Accepted public event and successful reveals.

    Returns:
        Retained state and original parent rows for response children.
    """
    # Selected updates combine this proof with supplier requests before applying it.
    plan = prepare_responses(state, views, response, action_kind, card_id, transition)
    proof = response_queries.supported_explanations(state, views, plan.supports, plan.needs_proof)
    return apply_responses(state, views, plan, proof)
