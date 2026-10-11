# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check whether a clue touches useful cards under Good Touch.

Build good_touch_context once, find the cards touched by each clue, then call
project_good_touch to check them. The result separates recipient possibilities
from those visible to an outside observer. Shapes use T game/action/variant
rows, V adjacent variants per group, P players, H hand slots, and C=50 Stable
Card IDs. Extra clue-query axes may follow T. The Flax data objects are
immutable JAX pytrees.
"""

from __future__ import annotations

from collections.abc import Callable

from flax import struct
import jax
import jax.numpy as jnp

from rl.conventions.h_group import card_knowledge
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import conditional_finesse
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import identity_coverage
from rl.conventions.h_group import query_frames
from rl.conventions.h_group import route_state
from rl.conventions.h_group import semantic_queries
from rl.conventions.h_group import trash_semantics


@struct.dataclass
class GoodTouchProjection:
    """Store the Good Touch result and its supporting card identities.

    Record whether the clue follows or violates Good Touch and identify bad
    focus or side touches. Keep Known Trash flags and useful identities
    separately for the recipient and outside observer. Use this immutable Flax
    JAX pytree to pass the complete result.

    Attributes:
        follow: Good Touch acceptance shaped [T, ...].
        violation: Established Good Touch violation on the same clue
            coordinates.
        focus_good: Whether the existing focus passes Good Touch independently
            of side cards, shaped [T, ...]. Incomplete clues establish neither
            focus acceptance nor a bad focus.
        focus_bad: Whether the focus has a bad new touch, shaped [T, ...].
        side_bad_by_card: Bad new side touches shaped [T, ..., H].
        known_trash_by_card: Known Trash slots, including agreed redundant
            sides, shaped [T, ..., H]; these facts are not gated by final clue
            validity.
        useful_identity_masks: Useful masks shaped [T, ..., 2, H]; view zero is
            the recipient, view one is an outside observer.
        giver_accepted: Giver Good Touch acceptance before cross-observer trust,
            shaped [T, ...].
    """

    follow: jax.Array
    violation: jax.Array
    focus_good: jax.Array
    focus_bad: jax.Array
    side_bad_by_card: jax.Array
    known_trash_by_card: jax.Array
    useful_identity_masks: jax.Array
    giver_accepted: jax.Array


@struct.dataclass
class GoodTouchContext:
    """Store card and observer facts reused by Good Touch checks.

    Keep the actor's possible cards, identities required among clued cards,
    existing clue counts, and useful recipient possibilities. Reuse these values
    for several clues. Store variant_count as a fixed grouping value rather than
    an array leaf in this immutable Flax JAX pytree.

    Attributes:
        actor_identity_domains: Exact actor-hand masks shaped [T, H].
        base_feasible: Actor-first joint witness feasibility shaped [T].
        actor_required_identity_mask: Packed identities required across gotten
            actor cards, shaped [T].
        existing_gotten_counts: Per-card possible identity counts shaped [T,
            25]; these are support counts rather than one physical assignment.
        remaining_useful_mask: Useful identities not independently accounted
            for by public progress or guaranteed existing promises, shaped [T].
        receiver_useful_masks: Useful support compatible with recipient
            visibility, shaped [T, P, H], unioned over compatible observer
            alternatives.
        receiver_positive_masks: Owner-compatible positive support on the same
            hand axes, retaining duplicate identities but excluding public Trash.
        connector_eligibility_masks: Original owner-positive identities compatible
            with giver knowledge on the same hand axes. The giver's own hand
            requires an independently agreed identity guarantee.
        capacity_overflow: Incomplete necessary-identity proofs, shaped [T].
        unresolved_response_masks: Conditional identities unavailable as
            independent connectors, shaped [T, P, H].
        variant_count: Static grouping width V for contiguous flattened rows;
            excluded from the pytree leaves and defaulting to one.
        established_play_cards: Optional packed hand-position permissions [T]
            agreed across the supplier owner's compatible interpretations.
        actor_play_proof_masks: Optional shared giver guarantees [T, 3] for
            required identities, established plays, and independent plays.
    """

    actor_identity_domains: jax.Array
    base_feasible: jax.Array
    actor_required_identity_mask: jax.Array
    existing_gotten_counts: jax.Array
    remaining_useful_mask: jax.Array
    receiver_useful_masks: jax.Array
    receiver_positive_masks: jax.Array
    connector_eligibility_masks: jax.Array
    capacity_overflow: jax.Array
    unresolved_response_masks: jax.Array
    variant_count: int = struct.field(pytree_node=False, default=1)
    established_play_cards: jax.Array | None = None
    actor_play_proof_masks: jax.Array | None = None


@struct.dataclass
class _ActorGrounding:
    """Store a card assignment with the actor's hand first.

    Put the actor's card positions before the outer observer's positions and
    keep the matching identity assignment and copy counts in that order. Use
    these arrays to check whether clued cards must supply an identity. Keep them
    together in an immutable Flax JAX pytree.

    Attributes:
        card_ids: Acting-hand Stable Card IDs shaped [T, H].
        identity_domains: Joint masks shaped [T, 2H], actor hand first.
        card_valid: Present joint-card flags shaped [T, 2H].
        copy_capacities: Remaining physical-copy counts shaped [T, 25].
        promised: Joint useful-copy flags shaped [T, 2H].
        promise_capacities: Useful-copy upper bounds shaped [T, 25].
        promise_minimums: Useful-copy lower bounds shaped [T, 25].
        feasible: Active joint-witness feasibility shaped [T].
        matching: Joint assigned identities shaped [T, 2H], -1 if unmatched.
    """

    card_ids: jax.Array
    identity_domains: jax.Array
    card_valid: jax.Array
    copy_capacities: jax.Array
    promised: jax.Array
    promise_capacities: jax.Array
    promise_minimums: jax.Array
    feasible: jax.Array
    matching: jax.Array


def _gather_hand(
    hand_card_ids: jax.Array,
    owner: jax.Array,
) -> jax.Array:
    """Read one player's hand from each row.

    Clip the supplied player index to the available seat range, then select that
    player's hand in each row. Return the hand slots in their existing order
    without changing or filtering their card IDs.

    Args:
        hand_card_ids: Stable Card IDs shaped [T, P, H].
        owner: Seat indices shaped [T], clipped to the available player range.

    Returns:
        Selected hands shaped [T, H]. Clipped invalid seats are placeholders;
        callers decide whether those rows are active.
    """

    # Clip the supplied player index to the available seat range, then select that
    # player's hand in each row.
    batch = jnp.arange(hand_card_ids.shape[0], dtype=jnp.int32)
    safe_owner = jnp.clip(
        owner.astype(jnp.int32), 0, hand_card_ids.shape[1] - 1
    )
    return hand_card_ids[batch, safe_owner]


def _gather_stable_masks(masks: jax.Array, cards: jax.Array) -> jax.Array:
    """Read identity masks for the supplied Stable Card IDs.

    Use each row's card IDs to select entries from its mask array. Clip IDs to
    the stored card range before reading; this helper does not clear values for
    absent-card placeholders.

    Args:
        masks: Stable Card values shaped [T, C].
        cards: Hand Stable Card IDs shaped [T, H].

    Returns:
        Values shaped [T, H]. IDs are clipped to [0, C-1] without clearing
        absent slots, so callers must apply their present-card mask.
    """

    # Use each row's card IDs to select entries from its mask array.
    batch = jnp.arange(masks.shape[0], dtype=jnp.int32)[:, None]
    return masks[batch, jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)]


def _actor_frame(
    view: hsm_types.SafeProjection, pre: hsm_types.PreAction
) -> _ActorGrounding:
    """Put the actor's cards first in the joint card assignment.

    Read the actor's current hand. If the actor differs from the outer observer,
    swap the two hand-sized halves of the saved card arrays; otherwise keep
    their order. Return the reordered possibilities, matching, useful-card
    flags, copy counts, and feasibility flag.

    Args:
        view: SafeProjection with row shape [T] and subject joint grounding.
        pre: Matching PreAction whose actor and active fields are shaped [T].

    Returns:
        _ActorGrounding with the actor's hand in the first H joint positions.
        Distinct outer-observer cards occupy the second half; coincident-owner
        frames keep their existing order. Feasibility includes pre.active.
    """

    # Read the actor's current hand.
    grounding = view.grounding
    cards = _gather_hand(view.hand_card_ids, pre.actor)
    hand_size = cards.shape[-1]
    distinct = pre.actor != view.outer_observer

    def actor_first(value: jax.Array) -> jax.Array:
        """Move the actor's half of a card array to the front.

        Build an array with the two hand-sized halves swapped. Use it only for
        rows where the actor and outer observer differ, leaving the original
        array order in the other rows.

        Args:
            value: Joint card values shaped [T, 2H] in outer-observer-first
                order.

        Returns:
            Same-shaped values in actor-first order, unchanged for coincident
            owners.
        """

        # Build an array with the two hand-sized halves swapped.
        swapped = jnp.concatenate(
            (value[..., hand_size:], value[..., :hand_size]), axis=-1
        )
        return jnp.where(distinct[:, None], swapped, value)

    domains = actor_first(grounding.subject_domains)
    valid = actor_first(grounding.subject_valid)
    matching = actor_first(grounding.subject_matching)
    return _ActorGrounding(
        card_ids=cards,
        identity_domains=domains,
        card_valid=valid,
        copy_capacities=grounding.subject_capacities,
        promised=actor_first(grounding.subject_promised),
        promise_capacities=grounding.subject_promise_capacities,
        promise_minimums=grounding.subject_promise_minimums,
        feasible=pre.active & grounding.subject_feasible,
        matching=matching,
    )


def _existing_gotten_facts(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    grounding: _ActorGrounding,
) -> tuple[jax.Array, jax.Array]:
    """Read possible counts and visible guarantees among already clued cards.

    Use the actor's solved hand possibilities and the exact identities of other
    visible cards. Put those possibilities under their Stable Card IDs, keep
    only cards marked as clued, and count how many cards can supply each
    identity.

    Args:
        view: Safe facts with gotten flags [T, C] and hand IDs [T, P, H].
        pre: Matching flattened actions supplying actor seats [T].
        grounding: Actor-first joint witness for the same rows.

    Returns:
        Int8 possible counts [T, 25] and packed visible identity guarantees [T].
        Hidden possibilities can contribute to several counts; only visible
        singleton identities contribute to the separate guarantee mask.
    """
    cards = grounding.card_ids
    hand_size = cards.shape[-1]
    actor_domains = grounding.identity_domains[..., :hand_size]
    hidden_support = jnp.where(grounding.feasible[:, None], actor_domains, 0)
    batch = jnp.arange(view.early_game.shape[0], dtype=jnp.int32)[:, None]
    hidden_by_card = jnp.zeros(
        (view.early_game.shape[0], hsm_types.MAX_CARDS), dtype=jnp.uint32
    )
    hidden_by_card = hidden_by_card.at[
        batch, jnp.where(cards >= 0, cards, hsm_types.MAX_CARDS)
    ].set(hidden_support, mode="drop")
    actor = jnp.clip(
        pre.actor.astype(jnp.int32), 0, view.hand_card_ids.shape[1] - 1
    )
    exact_visible = (view.subject_identity_masks != 0) & (
        view.subject_identity_masks
        & (view.subject_identity_masks - jnp.uint32(1))
        == 0
    )
    card_owner, _ = route_state.card_owner_and_slot(view.hand_card_ids)
    visible_other = (
        (card_owner >= 0) & (card_owner != actor[:, None]) & exact_visible
    )
    visible_support = jnp.where(visible_other, view.subject_identity_masks, 0)
    support = jnp.where(view.gotten, hidden_by_card | visible_support, 0)
    # Count one identity at a time, retaining only the compact final counts.
    counts = jax.lax.map(
        lambda bit: jnp.sum((support & bit) != 0, axis=1, dtype=jnp.int8),
        hsm_types.IDENTITY_BITS,
    )
    visible = mask_reductions.union(jnp.where(view.gotten, visible_support, 0), axis=1)
    return counts.T, visible


def _duplicate_membership(
    domains: jax.Array,
    newly_touched: jax.Array,
    existing_counts: jax.Array,
) -> jax.Array:
    """Find card identities already covered by another clue touch.

    Count each newly touched card's possible identities and add the counts from
    already clued cards. Subtract the queried card's own contribution. An
    identity is a duplicate for that card when another counted card can also
    have it.

    Args:
        domains: Packed hand support shaped [T, ..., H].
        newly_touched: New useful touches on the same hand coordinates.
        existing_counts: Existing gotten-card support counts shaped [T, 25].

    Returns:
        Boolean identity membership shaped [T, ..., H, 25]. Each card's own new
        contribution is subtracted, so only another card can duplicate its
        identity.
    """

    # Count each newly touched card's possible identities and add the counts from already
    # clued cards.
    support = (domains[..., None] & hsm_types.IDENTITY_BITS) != 0
    lead_dims = domains.ndim - 2
    existing = existing_counts.reshape(
        (existing_counts.shape[0],)
        + (1,) * lead_dims
        + (hsm_types.NUM_IDENTITIES,)
    )
    new_support = newly_touched[..., None] & support
    new_counts = jnp.sum(new_support, axis=-2, dtype=jnp.int8)
    other_count = (
        existing[..., None, :] + new_counts[..., None, :] - new_support
    )
    return support & (other_count >= 1)


def _identity_exclusion_queries(grounding, actor_gotten):
    """Build one exclusion query for each distinct assigned gotten identity.

    Args:
        grounding: Original actor-first joint matching witness.
        actor_gotten: Gotten flags on actor-hand positions [N, H].

    Returns:
        Restricted domains [N, H, C], identity bits and query validity [N, H].
    """
    # Every necessary identity appears in this complete saved assignment.
    hand_size = actor_gotten.shape[-1]
    matching = grounding.matching[..., :hand_size]
    assigned = jnp.where(actor_gotten, matching, jnp.int8(-1))
    slots = jnp.arange(hand_size, dtype=jnp.int8)
    earlier = slots[None, None, :] < slots[None, :, None]
    repeated = jnp.any(
        earlier & (assigned[:, :, None] == assigned[:, None, :]), axis=-1
    )
    query_valid = (assigned >= 0) & ~repeated
    safe_query = jnp.clip(
        assigned.astype(jnp.int32), 0, hsm_types.NUM_IDENTITIES - 1
    )
    query_bits = jnp.left_shift(jnp.uint32(1), safe_query.astype(jnp.uint32))
    query_domains = jnp.broadcast_to(
        grounding.identity_domains[:, None],
        (grounding.identity_domains.shape[0], hand_size)
        + grounding.identity_domains.shape[1:],
    )
    sources = jnp.zeros_like(grounding.identity_domains).at[..., :hand_size].set(
        jnp.where(actor_gotten, hsm_types.FULL_IDENTITY_MASK, jnp.uint32(0))
    )
    query_domains = identity_coverage.exclusion_domains(
        query_domains, sources[:, None], jnp.where(query_valid, query_bits, 0)
    )

    return query_domains, query_bits, query_valid


def _established_actor_identities(grounding, actor_gotten, view, pre):
    """Read unique live suppliers from independently established actor roles.

    Args:
        grounding: Original actor-first supported domains and feasibility.
        actor_gotten: Protected actor-hand positions [rows, hand_size].
        view: Native projection carrying universally established live roles.
        pre: Matching action rows identifying the actor.

    Returns:
        Packed guaranteed live identities [rows], without narrowing card support.
    """
    # A role certificate permits removing public Trash, never live alternatives.
    roles = view.card_notes.established_live
    if roles is None:
        return jnp.zeros_like(grounding.feasible, dtype=jnp.uint32)
    rows = jnp.arange(actor_gotten.shape[0])
    actor_roles = roles[rows, pre.actor]
    public_trash = trash_semantics.unreachable_identity_mask(
        view.public_fireworks, view.public_discards
    )
    support = grounding.identity_domains[..., :actor_gotten.shape[-1]]
    supplied = card_knowledge.identity_witnesses(
        support, actor_roles, public_trash[:, None]
    ) & ~public_trash[:, None]
    enabled = actor_gotten & actor_roles & grounding.feasible[:, None]
    return mask_reductions.union(jnp.where(enabled, supplied, 0), axis=-1)


def _required_actor_identities(
    grounding: _ActorGrounding,
    actor_gotten: jax.Array,
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
) -> tuple[jax.Array, jax.Array]:
    """Find identities that must occur among the actor's clued cards.

    Take distinct identities from the current assignment to clued actor cards.
    For each identity, remove it from every clued actor card. An empty occupied
    domain already proves impossibility; otherwise try to repair the assignment
    under the same copy limits. Keep identities whose removal makes a previously
    feasible assignment impossible.

    Args:
        grounding: Feasible actor-first joint witness with masks [T, 2H].
        actor_gotten: Gotten flags for actor-hand positions shaped [T, H].
        view: Original canonical witnesses and shared query program.
        pre: Acting and outer-observer coordinates for the same rows.

    Returns:
        Required identity masks and query-overflow flags, each [T]. An identity
        is included only after a complete proof, when
        removing it from every gotten actor card makes the joint frame
        infeasible, or an independent live role uniquely supplies it. Invalid
        base frames contribute no required identities.
    """
    query_domains, query_bits, query_valid = _identity_exclusion_queries(
        grounding, actor_gotten
    )

    def expand(value: jax.Array) -> jax.Array:
        """Repeat a saved assignment array for each identity-removal check.

        Add the query axis used by the enclosing function and repeat the
        original values along it. The checks then share the same card-validity
        flags, copy limits, and starting assignment.

        Args:
            value: Witness field shaped [T, ...], or feasibility shaped [T].

        Returns:
            Values shaped [T, H, ...], with H matching the captured query width.
        """

        # Add the query axis used by the enclosing function and repeat the original values
        # along it.
        return jnp.broadcast_to(
            value[:, None], query_domains.shape[:2] + value.shape[1:]
        )

    # No complete explanation can restore an identity after its exclusion leaves
    # an occupied card empty. Reserve grounding work for the remaining questions.
    enabled = query_valid & grounding.feasible[:, None]
    impossible = jnp.any(
        expand(grounding.card_valid) & (query_domains == 0), axis=-1
    )
    needs_grounding = enabled & ~impossible
    problem = copy_grounding.GroundingProblem(
        query_domains, expand(grounding.card_valid), expand(grounding.copy_capacities),
        expand(grounding.promised), expand(grounding.promise_capacities),
        expand(grounding.promise_minimums), query_frames.publicly_useful_bits(
            view.grounding.program, view.grounding.query_coordinates
        )[:, None],
    )
    # Actor-first frames keep their semantic order while SELF questions shrink.
    repaired = copy_grounding.repair_hand_frames(
        problem, needs_grounding, expand(grounding.matching),
        self_frames=(pre.actor == view.outer_observer)[:, None],
    )
    feasible, overflow = semantic_queries.actor_exclusions(
        view.grounding, pre.actor, view.outer_observer,
        query_domains, needs_grounding, repaired,
    )
    # An incomplete search can never prove that an identity must be present.
    proven = enabled & (impossible | (~feasible & ~overflow))
    required = mask_reductions.union(
        jnp.where(proven, query_bits, jnp.uint32(0)), axis=-1
    )
    required |= _established_actor_identities(grounding, actor_gotten, view, pre)
    return required, jnp.any(overflow, axis=-1)


def _observer_variant_overlap(
    view: hsm_types.SafeProjection, variant_count: int
) -> jax.Array:
    """Check which observer-hand possibilities can overlap.

    Read each row's outer-observer hand and group the rows by variant_count.
    Compare every pair slot by slot. Require a shared identity only where both
    slots have nonempty possibilities, then return whether all those slot
    comparisons agree.

    Args:
        view: Flattened safe rows with semantic hands [T, P, H].
        variant_count: Static V dividing T; contiguous blocks belong to one
            query.

    Returns:
        Boolean pair compatibility shaped [T/V, V, V]. Disjoint occupied-slot
        support proves incompatibility; empty slots impose no restriction. The
        comparison may retain extra correlated alternatives and is conservative.
    """

    # Read each row's outer-observer hand and group the rows by variant_count.
    rows = jnp.arange(view.outer_observer.shape[0], dtype=jnp.int32)
    outer = jnp.clip(
        view.outer_observer.astype(jnp.int32),
        0,
        view.hand_card_ids.shape[1] - 1,
    )
    domains = view.semantic_identity_masks[rows, outer]
    domains = domains.reshape(-1, variant_count, domains.shape[-1])
    left, right = domains[:, :, None], domains[:, None, :]
    constrained = (left != 0) & (right != 0)
    return jnp.all(~constrained | ((left & right) != 0), axis=-1)


def _reduce_observer_variants(
    view: hsm_types.SafeProjection,
    values: jax.Array,
    variant_count: int,
    reduction: Callable,
    empty: int,
    *,
    recipients: jax.Array,
) -> jax.Array:
    """Combine values across the relevant variants of the same observer.

    Group adjacent variants and keep pairs that are active and belong to the
    same observer. For that observer's own recipient hand, include all such
    alternatives; for other recipients, require overlapping hand possibilities.
    Apply the supplied reduction and restore the original row shape.

    Args:
        view: Safe facts for T flattened rows, grouped contiguously by variant.
        values: Values shaped [T, ...] to reduce across compatible alternatives.
        variant_count: Static V dividing T, the alternatives per game/action
            group.
        reduction: Callable accepting an array and axis keyword.
        empty: Neutral value for reduction when an alternative is excluded.
        recipients: Seat indices broadcastable to values.shape.

    Returns:
        Reduced values with values.shape. Only active alternatives with the same
        outer observer participate. An observer receiving the clue retains all
        its alternatives because it cannot see its own hand; other recipients
        additionally require overlapping observer-hand support.
    """

    # Group adjacent variants and keep pairs that are active and belong to the same
    # observer.
    grouped = values.reshape((-1, variant_count) + values.shape[1:])
    outer = view.outer_observer.reshape(-1, variant_count)
    active = view.variant_active.reshape(outer.shape)
    receiver = jnp.broadcast_to(recipients, values.shape).reshape(grouped.shape)
    trailing = (1,) * (values.ndim - 1)
    own_receiver = receiver == outer.reshape(outer.shape + trailing)
    same_outer = outer[:, :, None] == outer[:, None, :]
    members = active[:, :, None] & active[:, None, :] & same_outer
    overlap = _observer_variant_overlap(view, variant_count)

    def reduce_destination(destination):
        """Combine source variants for one destination's visible hand facts.

        Args:
            destination: Variant index whose combined facts are requested.

        Returns:
            Reduced facts for this destination across each game/action group.
        """
        # Keep the same visibility rule while materializing only a few rows.
        visible = own_receiver[:, destination, None] | overlap[
            :, destination
        ].reshape(outer.shape + trailing)
        mask = members[:, destination].reshape(outer.shape + trailing) & visible
        return reduction(
            jnp.where(mask, grouped, jnp.asarray(empty, values.dtype)), axis=1
        )

    # Four destinations share a vectorized pass without a full pairwise payload.
    result = jax.lax.map(
        reduce_destination, jnp.arange(variant_count),
        batch_size=min(4, variant_count),
    )
    return jnp.moveaxis(result, 0, 1).reshape(values.shape)


def agreed_actor_proof_masks(view, pre, context, masks):
    """Keep only identity guarantees shared by relevant actor interpretations.

    Args:
        view: Current observer-relative facts with flattened variant rows.
        pre: Matching action facts identifying the actor and active queries.
        context: Existing feasibility, overflow, and variant grouping facts.
        masks: Packed identity proofs shaped [rows, proof_channels].

    Returns:
        Agreed identity masks with the input shape; incomplete or inactive
        queries cannot establish a guarantee.
    """
    # An incomplete interpretation must remove proof, not disappear from it.
    active = pre.active & view.variant_active
    complete = (
        active & context.base_feasible & ~context.capacity_overflow
        & ~view.capacity_overflow
    )
    masks = jnp.where(complete[:, None], masks, jnp.uint32(0))
    agreed = _reduce_observer_variants(
        view, masks, context.variant_count, jnp.bitwise_and.reduce,
        int(hsm_types.FULL_IDENTITY_MASK), recipients=pre.actor[:, None],
    )

    # An empty observer group must never expose the intersection's neutral mask.
    return jnp.where(active[:, None], agreed, jnp.uint32(0))


def _remaining_useful_mask(view, required, visible, unresolved):
    """Keep useful identities that still need an independent promise.

    Args:
        view: Public stack heights and discarded-copy counts.
        required: Identities guaranteed among the actor's protected cards.
        visible: Exact identities already protected outside the actor's hand.
        unresolved: Identity possibilities tied to unresolved response windows.

    Returns:
        Packed useful identities not accounted for before the new clue [T].
    """
    # Exhausted cards and ranks blocked above them need no future supplier.
    unavailable = trash_semantics.unreachable_identity_mask(
        view.public_fireworks, view.public_discards
    )
    available = identity_masks.pack_membership(
        view.public_discards < hsm_types.IDENTITY_COPY_COUNTS
    )
    # Possible earlier responses cannot independently justify a new completion.
    pending = mask_reductions.union(mask_reductions.union(unresolved, axis=-1), axis=-1)
    accounted = (required | visible) & ~pending
    return available & ~unavailable & ~accounted


def _receiver_support(view, variant_count):
    """Share owner-relative reduction for useful and positive card support.

    Args:
        view: Original safe semantic support on flattened hand coordinates.
        variant_count: Number of contiguous interpretations for each query.

    Returns:
        Useful and positive masks, each shaped [rows, players, hand_slots].
    """
    # Duplicate Trash affects usefulness without erasing connecting evidence.
    semantic = view.semantic_identity_masks
    useful = semantic & ~trash_semantics.expendable_by_slot(view)
    unreachable = trash_semantics.unreachable_identity_mask(
        view.public_fireworks, view.public_discards
    )
    positive = semantic & ~unreachable[:, None, None]
    channels = jnp.stack((useful, positive), axis=-1)
    supported = _reduce_observer_variants(
        view, channels, variant_count, mask_reductions.union, 0,
        recipients=jnp.arange(view.hand_card_ids.shape[1])[None, :, None, None],
    )
    return supported[..., 0], supported[..., 1]


def _connector_eligibility(view, pre, context):
    """Qualify original owner possibilities using the giver's safe knowledge.

    Args:
        view: Original safe boundary before any hypothetical clue assignments.
        pre: Matching action facts identifying the giver and active rows.
        context: Owner-positive support and complete actor identity guarantees.

    Returns:
        Eligible identity masks shaped [rows, players, hand_slots].
    """
    # An owner's uncertainty cannot hide an identity the giver already excludes.
    cards = view.hand_card_ids
    rows = jnp.arange(cards.shape[0])[:, None, None]
    safe_cards = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    possible = view.subject_identity_masks[rows, safe_cards]
    actor = jnp.arange(cards.shape[1])[None, :, None] == pre.actor[:, None, None]
    possible = jnp.where(actor, context.actor_identity_domains[:, None], possible)
    required = agreed_actor_proof_masks(
        view, pre, context, context.actor_required_identity_mask[:, None]
    )[:, 0]
    # A self-Prompt needs an independent identity guarantee, not a lucky branch.
    eligible = possible & context.receiver_positive_masks
    eligible &= jnp.where(actor, required[:, None, None], hsm_types.FULL_IDENTITY_MASK)
    # Protection and identity must coexist in one original explanation. A
    # protected B2 cannot borrow W2 from an unprotected sibling interpretation.
    protected = (cards >= 0) & view.gotten[rows, safe_cards]
    eligible = jnp.where(protected, eligible, jnp.uint32(0))
    # The owner cannot select its hidden B2 alternative to forget a compatible
    # W2 connector. Visible giver exclusions still hold in every compatible row.
    return _reduce_observer_variants(
        view, eligible, context.variant_count, mask_reductions.union, 0,
        recipients=jnp.arange(cards.shape[1])[None, :, None],
    )


def good_touch_context(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    *,
    variant_count: int = 1,
) -> GoodTouchContext:
    """Calculate the card facts reused by Good Touch and connections.

    Put the actor's hand first, find which of its cards count as clued, and
    check which identities those cards must supply. Count existing clues and
    combine useful and positive recipient possibilities across the relevant
    observer alternatives, then return these shared results.

    Args:
        view: SafeProjection for T flattened game/action/variant rows.
        pre: Matching PreAction, including current actors and row activity.
        variant_count: Static V dividing T; contiguous rows belong to one group.
            The default one treats every row as an independent alternative
            group.

    Returns:
        GoodTouchContext with actor masks, exact witness feasibility, necessary
        gotten identities, possible gotten counts, and recipient-compatible
        useful support. Reuse only while the captured state and grouping remain
        unchanged.
    """

    # Put the actor's hand first, find which of its cards count as clued, and check which
    # identities those cards must supply.
    grounding = _actor_frame(view, pre)
    hand_size = grounding.card_ids.shape[-1]
    actor_gotten = (
        _gather_stable_masks(view.gotten, grounding.card_ids)
        & grounding.card_valid[..., :hand_size]
    )
    required, overflow = _required_actor_identities(
        grounding, actor_gotten, view, pre
    )
    counts, visible = _existing_gotten_facts(view, pre, grounding)
    unresolved = conditional_finesse.unresolved_response_masks(
        view.conditional_finesses, view.hand_card_ids
    )
    useful, positive = _receiver_support(view, variant_count)
    context = GoodTouchContext(
        actor_identity_domains=grounding.identity_domains[..., :hand_size],
        base_feasible=grounding.feasible,
        actor_required_identity_mask=required,
        capacity_overflow=overflow,
        unresolved_response_masks=unresolved,
        existing_gotten_counts=counts,
        remaining_useful_mask=_remaining_useful_mask(view, required, visible, unresolved),
        receiver_useful_masks=useful,
        receiver_positive_masks=positive,
        connector_eligibility_masks=jnp.zeros_like(positive),
        variant_count=variant_count,
    )
    return context.replace(
        connector_eligibility_masks=_connector_eligibility(view, pre, context)
    )


def _agreed_focus(
    view: hsm_types.SafeProjection,
    geometry: hsm_types.GoodTouchClueGeometry,
    variant_count: int,
    supported: jax.Array,
) -> jax.Array:
    """Check whether the relevant observer variants name the same focus.

    Read each supported clue's focus card and use -1 when no supported focus
    exists. Find the smallest and largest focus IDs across the relevant
    variants. Agreement requires the same nonnegative ID at both ends.

    Args:
        view: Safe flattened observer rows for the clue geometry.
        geometry: Clue fields [T, ...] and recipient hand fields [T, ..., H].
        variant_count: Static number of contiguous alternatives per query group.
        supported: Boolean proof success on the geometry's clue coordinates.

    Returns:
        Boolean agreement shaped [T, ...], requiring every compatible active
        alternative to support the proof and identify the same valid Stable
        Card.
    """

    # Read each supported clue's focus card and use -1 when no supported focus exists.
    focused = jnp.take_along_axis(
        geometry.card_ids,
        jnp.maximum(geometry.focus_slot, 0)[..., None],
        axis=-1,
    )[..., 0]
    focused = jnp.where(supported & (geometry.focus_slot >= 0), focused, -1)
    minimum = _reduce_observer_variants(
        view,
        focused,
        variant_count,
        jnp.min,
        hsm_types.MAX_CARDS,
        recipients=geometry.target_player,
    )
    maximum = _reduce_observer_variants(
        view,
        focused,
        variant_count,
        jnp.max,
        -1,
        recipients=geometry.target_player,
    )
    return (minimum >= 0) & (minimum == maximum)


def _redundant_clue_sides(
    view: hsm_types.SafeProjection,
    geometry: hsm_types.GoodTouchClueGeometry,
    context: GoodTouchContext,
    focus: jax.Array,
    receiver_trash: jax.Array,
) -> jax.Array:
    """Find side touches made redundant by one agreed useful focus.

    Find the focus's useful identities across the relevant observer alternatives
    and require exactly one that remains possible in the current observer's
    original focus knowledge. Reserve that identity for the focus, then check
    whether every touched side card becomes wholly Trash. Keep the side flags
    only when the variants also agree on the focus.

    Args:
        view: Safe hand and observer facts for the flattened rows.
        geometry: Clue geometry with hand shape [T, ..., H].
        context: Compatible recipient-useful support and variant grouping.
        focus: Boolean focus-slot mask on the geometry's hand coordinates.
        receiver_trash: Existing packed Trash masks on the same hand
            coordinates.

    Returns:
        Boolean side-card flags shaped [T, ..., H]. A proof requires one useful
        focus identity, every touched side covered by resulting Trash, and
        agreed focus across compatible alternatives. The focus never makes
        itself Trash.
    """
    useful_union = route_state.gather_card_values(
        view.hand_card_ids, context.receiver_useful_masks, geometry.card_ids
    )
    focus_useful = (
        mask_reductions.union(
            jnp.where(focus, useful_union, jnp.uint32(0)), axis=-1
        )
        & geometry.clue_identity_mask
    )
    singleton = (focus_useful != 0) & (
        (focus_useful & (focus_useful - jnp.uint32(1))) == 0
    )
    # The receiver's hypothetical useful identity must remain possible in this
    # observer's knowledge. A visibly dead focus cannot promise that copy.
    focus_source = mask_reductions.union(
        jnp.where(focus, geometry.source_identity_masks, jnp.uint32(0)), axis=-1
    )
    # Only other cards lose capacity to this independently identified promise.
    reserved = jnp.where(focus, jnp.uint32(0), focus_useful[..., None])
    domains = geometry.recipient_identity_masks
    prospective_trash = trash_semantics.expendable_masks(
        domains, receiver_trash, domains, domains & ~reserved
    )
    side = geometry.touched & ~focus
    covered = trash_semantics.all_identities_are_trash(
        domains, prospective_trash
    )
    accepted = (
        geometry.valid
        & singleton
        & ((focus_source & focus_useful) != 0)
        & jnp.any(side, axis=-1)
        & jnp.all(~side | covered, axis=-1)
    )
    accepted = _agreed_focus(view, geometry, context.variant_count, accepted)
    return side & accepted[..., None]


def useful_card_masks(
    domains: jax.Array,
    newly_useful: jax.Array,
    existing_counts: jax.Array,
    trash_masks: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Separate useful identities from redundant or Trash promises.

    Args:
        domains: Packed proposed card identities shaped [rows, ..., cards].
        newly_useful: Cards introducing a new promise, shaped like domains.
        existing_counts: Pre-clue protected-card counts shaped [rows, 25].
        trash_masks: Known Trash identities broadcastable to domains.

    Returns:
        Bad identities and remaining useful identities, both shaped like domains.
    """
    # Count each new card once alongside the promises established before this clue.
    duplicates = identity_masks.pack_membership(
        _duplicate_membership(domains, newly_useful, existing_counts)
    )
    bad_masks = domains & (trash_masks | duplicates)
    return bad_masks, domains & ~bad_masks


def _good_touch_domains(
    geometry: hsm_types.GoodTouchClueGeometry,
    context: GoodTouchContext,
    trash: jax.Array,
    known_trash: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Separate bad touches from useful recipient and outside identities.

    Find identities duplicated by already clued cards or by the new touches.
    Mark source identities as bad when they are Trash or duplicates, and remove
    them from outside useful support. Remove existing duplicates from recipient
    support and clear useful promises for Known Trash cards.

    Args:
        geometry: Literal-conditioned clue domains shaped [T, ..., H].
        context: Existing gotten counts and current actor facts.
        trash: Packed known Trash identities on the geometry's hand coordinates.
        known_trash: Boolean known-Trash flags on the same coordinates.

    Returns:
        A tuple (bad, recipient_useful, outside_useful), each [T, ..., H]. Bad
        masks retain giver Trash/duplicate possibilities. Useful masks exclude
        established redundancy, and known-Trash cards contribute no useful
        promise.
    """

    # Find identities duplicated by already clued cards or by the new touches.
    existing_counts = context.existing_gotten_counts
    source_domains = geometry.source_identity_masks
    recipient_domains = geometry.recipient_identity_masks
    bad_masks, outside_useful = useful_card_masks(
        source_domains,
        geometry.newly_touched & ~known_trash,
        existing_counts,
        trash,
    )
    lead_dims = source_domains.ndim - 2
    existing = existing_counts.reshape(
        (existing_counts.shape[0],)
        + (1,) * lead_dims
        + (hsm_types.NUM_IDENTITIES,)
    )
    recipient_support = (
        recipient_domains[..., None] & hsm_types.IDENTITY_BITS
    ) != 0
    recipient_duplicates = identity_masks.pack_membership(
        recipient_support & (existing[..., None, :] >= 1)
    )
    trusted_outside = jnp.where(known_trash, jnp.uint32(0), outside_useful)
    trusted_recipient = jnp.where(
        known_trash,
        jnp.uint32(0),
        recipient_domains & ~trash & ~recipient_duplicates,
    )
    return bad_masks, trusted_recipient, trusted_outside


def _complete_clue_geometry(
    geometry: hsm_types.GoodTouchClueGeometry,
    complete: jax.Array,
    source_domains: jax.Array,
) -> jax.Array:
    """Check that the clue and every touched card have usable support.

    Repeat the shared feasibility flag over any extra clue-query axes. Require
    an otherwise valid clue and nonempty source possibilities for every touched
    card before allowing the Good Touch result to apply.

    Args:
        geometry: Clue validity [T, ...] and touched hand positions [T, ..., H].
        complete: Base giver-frame feasibility shaped [T].
        source_domains: Giver identity masks on the geometry's hand coordinates.

    Returns:
        Validity shaped [T, ...], false if any touched card has empty giver
        support.
    """

    # Repeat the shared feasibility flag over any extra clue-query axes.
    shared_complete = complete.reshape(
        (complete.shape[0],) + (1,) * (geometry.valid.ndim - 1)
    )
    touched_complete = jnp.all(
        ~geometry.touched | (source_domains != 0), axis=-1
    )
    valid = geometry.valid & shared_complete & touched_complete
    return valid


def project_good_touch(
    view: hsm_types.SafeProjection,
    geometry: hsm_types.GoodTouchClueGeometry,
    context: GoodTouchContext,
) -> GoodTouchProjection:
    """Check each new clue touch and return the Good Touch result.

    Read Known Trash and Trash notes, add agreed redundant side cards, and
    calculate bad and useful identity sets. Check new focus touches and new
    sides that are not Known Trash. A complete clue follows only when every
    checked card can be useful and none has a bad identity.

    Args:
        view: Safe facts with T flattened rows, hand fields [T, P, H], and the
            same variant grouping used by context.
        geometry: Clue facts [T, ...] and hand facts [T, ..., H]; optional query
            axes share their row's context.
        context: GoodTouchContext from the same current state and actor rows.

    Returns:
        GoodTouchProjection on the clue coordinates, including hand-level bad
        and known-Trash facts and useful identities [T, ..., 2, H]. Invalid or
        incomplete clues are neither following nor violating. Known-Trash facts
        remain useful evidence independent of final validity. No persistent
        state is changed.
    """
    source_domains = geometry.source_identity_masks
    complete = context.base_feasible
    known_trash = route_state.gather_card_values(
        view.hand_card_ids,
        trash_semantics.known_trash_by_slot(view),
        geometry.card_ids,
    )
    focus = jnp.arange(source_domains.shape[-1]) == geometry.focus_slot[..., None]
    trash = trash_semantics.expendable_identity_mask(view, geometry.card_ids)
    known_trash |= _redundant_clue_sides(view, geometry, context, focus, trash)
    bad_masks, trusted_recipient, outside_useful = _good_touch_domains(
        geometry, context, trash, known_trash
    )
    checked = geometry.newly_touched & (focus | (~focus & ~known_trash))
    bad_by_card = checked & (bad_masks != 0)
    focus_bad = jnp.any(bad_by_card & focus, axis=-1)
    side_bad = bad_by_card & ~focus
    violation = jnp.any(bad_by_card, axis=-1)
    useful_exists = (outside_useful != 0) | known_trash
    every_checked_useful = jnp.all(~checked | useful_exists, axis=-1)
    valid = _complete_clue_geometry(geometry, complete, source_domains)
    follow = valid & every_checked_useful & ~violation

    # Judge the focus using the same touch checks, independently of side cards.
    focus_good = valid & jnp.any(focus & geometry.touched, axis=-1) & jnp.all(
        ~(checked & focus) | ((bad_masks == 0) & useful_exists), axis=-1
    )
    view_axis = source_domains.ndim - 1
    useful = jnp.stack((trusted_recipient, outside_useful), axis=view_axis)
    return GoodTouchProjection(
        follow=follow,
        violation=valid & violation,
        focus_good=focus_good,
        focus_bad=valid & focus_bad,
        side_bad_by_card=valid[..., None] & side_bad,
        known_trash_by_card=known_trash,
        useful_identity_masks=useful,
        giver_accepted=follow,
    )
