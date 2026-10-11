# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Reuse complete owner queries within one unchanged literal action boundary.

This scratch cache never crosses engine turns. Shared literal frames, physical
hands and public copy limits must remain unchanged for its entire lifetime.
"""

from __future__ import annotations

from enum import Enum, IntEnum, auto
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import hsm_types


class OwnerQuestionKind(IntEnum):
    """Select the consumer of one question in a fixed owner-family schedule."""

    NOTES = 0
    OMITTED_TARGET = 1
    SELF_SUPPORT = 2


class QueryDemand(Enum):
    """Choose a fixed result family without mixing arbitrary output switches.

    Report requests retain certificate-sensitive capacity admission. A shared
    owner schedule constructs report notes only for its normal-note question.
    """

    SELF_SUPPORT = auto()
    OWNER_NOTES = auto()
    OMITTED_TARGET = auto()
    MEANINGS = auto()
    RESPONSE = auto()
    EXISTS = auto()
    REPORT = auto()
    OWNER_QUESTIONS = auto()
    REPORT_OWNER_QUESTIONS = auto()

    @property
    def keeps_notes(self):
        """Indicate whether the caller consumes Route evidence.

        Returns:
            A static Boolean controlling construction of optional notes.
        """
        # Meanings and responses keep Route support; intermediate proofs do not.
        return self in (self.OWNER_NOTES, self.MEANINGS, self.RESPONSE, self.REPORT,
                       self.OWNER_QUESTIONS, self.REPORT_OWNER_QUESTIONS)

    @property
    def only_route_evidence(self):
        """Identify consumers that need Routes without owner-card results.

        Returns:
            Whether card assignments, accumulated identities and owner notes
            have no consumer in this request.
        """
        # Both clue validation and response proof consume the same short evidence.
        return self in (self.MEANINGS, self.RESPONSE)

    @property
    def is_owner_family(self):
        """Identify a schedule sharing notes, target answers and SELF evidence.

        Returns:
            Whether the result keeps separate normal and omitted accumulators.
        """
        # The owner consumes exactly one result kind at each scheduled question.
        return self in (self.OWNER_QUESTIONS, self.REPORT_OWNER_QUESTIONS)

    @property
    def is_omitted(self):
        """Indicate whether the published answer contains just one target.

        Returns:
            A static Boolean selecting the compact omitted-card result.
        """
        # Shared owner families select their target consumer within the schedule.
        return self == self.OMITTED_TARGET

    @property
    def checks_certificates(self):
        """Retain the original report's restrictions on merging explanations.

        Returns:
            Whether prefix folding must preserve observer certificates.
        """
        # Narrowing the output must not silently change which complete plans fit.
        return self in (self.REPORT, self.REPORT_OWNER_QUESTIONS)


class OmittedSupport(NamedTuple):
    """Keep only one omitted card's comparison and completeness status.

    Attributes:
        possible: Identities possible after removing this card's own meanings.
        useful: Possible identities without another independently supported copy.
        overflow: Whether the complete original query exceeded its capacity.
    """

    possible: jax.Array
    useful: jax.Array
    overflow: jax.Array


class RouteSupport(NamedTuple):
    """Retain clue or response evidence without unused owner-card notes.

    Attributes:
        feasible: Whether at least one complete explanation supports the request.
        focus_masks: Supported original Route identities [R].
        deferred_candidates: Optional supplier bits [R] agreed across explanations.
        overflow: Whether the complete original query exceeded its capacity.
        complete: Whether every admitted explanation was considered.
    """

    feasible: jax.Array
    focus_masks: jax.Array
    deferred_candidates: jax.Array | None
    overflow: jax.Array
    complete: jax.Array


class GroupedSupport(NamedTuple):
    """Keep assignment support and the prescriptions that actually explain it.

    Attributes:
        grounding: Union of complete compatible matching results.
        focus_masks: Supported Route identities [R] for a scalar repair, or
            [B, V, R] retaining only each focus owner's result.
        candidate_bits: Original candidate support [R, K] for a scalar repair,
            or [B, V, R, K] retaining each candidate owner's result.
        overflow: Incomplete traversal flags on the matching frame coordinates.
        complete: Whether every requested explanation was considered. An early
            witness and an overflow are both incomplete, even when feasible.
        useful_masks: Additional useful-copy support in requested card order,
            or None when not requested. Union each complete choice's useful
            support separately; an identity useful in one choice remains useful.
        observation_masks: Optional observer-established finesse masks [P, H]
            for a scalar repair or [B, V, P, H] for the outer/self results.
        deferred_candidates: Optional original candidate bits [R] agreed across
            complete explanations of a same-owner prerequisite play.
        established_live: Optional strong live-role guarantees [H] for a scalar
            owner's hand, or [B, V, P, H] for retained owner results.
    """

    grounding: copy_grounding.GroundedDomains
    focus_masks: jax.Array | None
    candidate_bits: jax.Array | None
    overflow: jax.Array
    complete: jax.Array
    useful_masks: jax.Array | None = None
    observation_masks: jax.Array | None = None
    deferred_candidates: jax.Array | None = None
    established_live: jax.Array | None = None


class OwnerQuestionSupport(NamedTuple):
    """Keep different answer shapes behind one owner-question traversal.

    Attributes:
        normal: Complete owner notes or a prerequisite's identity/feasibility
            evidence. SELF prerequisites leave notes and matching unpopulated.
        omitted: Two target masks and overflow, updated only by an omission.
    """

    normal: GroupedSupport
    omitted: OmittedSupport


class GroupedQueryCache(NamedTuple):
    """Keep the previous boundary's exact owner results and their source state.

    Attributes:
        state: Retained meanings and observer constraints producing the results.
        support: Complete owner support with compact owner-relative Route notes.
        comparisons: Possible/useful omitted-target masks [B, V, P, H, 2].
        valid: Whether each game's cached projection is complete [B].
    """

    state: hsm_types.HSMState
    support: GroupedSupport
    comparisons: jax.Array
    valid: jax.Array


_ROW_FIELDS = frozenset((
    "variant_outer", "variant_guard_masks",
    "route_variant_bits", "good_touch_variant_bits",
))


def compatible_cache(cache, project_observer_finesses):
    """Keep a cache only when its optional evidence matches the requested shape.

    Args:
        cache: Previous complete queries, or None before the first projection.
        project_observer_finesses: Whether this projection retains observations.

    Returns:
        The unchanged cache, or None when the optional result shape differs.
    """
    # Normalize before constructing loops so every iteration has the same shape.
    if cache is None:
        return None
    retained = cache.support.observation_masks is not None
    return cache if retained == project_observer_finesses else None


def empty_support(
    literal, state, demand=QueryDemand.OWNER_NOTES, deferred_play=None, *, target_count=0,
):
    """Allocate empty accumulators for one complete frame traversal.

    Args:
        literal: One-frame matching witness with leading [1, 1, 1] axes.
        state: One-game Route bank supplying fixed record dimensions.
        demand: Static result family consumed by this traversal's caller.
        deferred_play: Optional same-owner prerequisite evidence request.
        target_count: Number of explicitly requested useful-card results.

    Returns:
        Empty support in the demand's result shape, with no claimed identities
        or meanings. Owner families keep distinct normal and omitted results.
    """
    # No partial choice may contribute before its whole matching succeeds.
    cards = literal.identity_masks.shape[-1]
    if demand.is_owner_family:
        normal_demand = (QueryDemand.REPORT if demand.checks_certificates
                         else QueryDemand.OWNER_NOTES)
        return OwnerQuestionSupport(
            empty_support(literal, state, normal_demand, target_count=target_count),
            OmittedSupport(jnp.uint32(0), jnp.uint32(0), jnp.asarray(False)),
        )
    if demand.is_omitted:
        return OmittedSupport(jnp.uint32(0), jnp.uint32(0), jnp.asarray(False))
    if demand.only_route_evidence:
        # Clue and response callers keep Route evidence without owner-card banks.
        return RouteSupport(
            jnp.asarray(False), jnp.zeros(state.route_identity_mask.shape[1:], jnp.uint32),
            None if deferred_play is None else jnp.zeros(state.route_identity_mask.shape[1:], jnp.uint8),
            jnp.asarray(False), jnp.asarray(False),
        )
    return GroupedSupport(
        copy_grounding.GroundedDomains(
            jnp.zeros((cards,), dtype=jnp.uint32),
            jnp.asarray(False),
            jnp.full((cards,), -1, dtype=jnp.int8),
        ),
        jnp.zeros(state.route_identity_mask.shape[1:], dtype=jnp.uint32)
        if demand.keeps_notes else None,
        jnp.zeros(state.route_candidate_counts.shape[1:], dtype=jnp.uint8)
        if demand.keeps_notes else None,
        jnp.asarray(False),
        jnp.asarray(False),
        jnp.zeros((target_count,), jnp.uint32) if target_count else None,
        jnp.zeros(state.hand_card_ids.shape[1:], jnp.uint32)
        if demand == QueryDemand.REPORT else None,
        jnp.zeros(state.route_identity_mask.shape[1:], jnp.uint8)
        if deferred_play is not None else None,
        established_live=jnp.zeros(state.hand_card_ids.shape[-1:], jnp.bool_)
        if demand.keeps_notes else None,
    )


def empty_cache(state):
    """Allocate an invalid scratch cache for one selected action's boundary.

    Args:
        state: Original state supplying fixed game, observer, hand and Route sizes.

    Returns:
        Empty owner results that cannot be reused until capture fills the cache.
    """
    # Match published owner support exactly without retaining scalar useful masks.
    games, players, hand_size = state.hand_card_ids.shape
    variants = state.variant_outer.shape[1]
    shape = (games, variants, players)
    cards = shape + (2 * hand_size,)
    grounding = copy_grounding.GroundedDomains(
        jnp.zeros(cards, jnp.uint32), jnp.zeros(shape, jnp.bool_),
        jnp.full(cards, -1, jnp.int8),
    )
    support = GroupedSupport(
        grounding,
        jnp.zeros(shape[:2] + state.route_identity_mask.shape[1:], jnp.uint32),
        jnp.zeros(shape[:2] + state.route_candidate_counts.shape[1:], jnp.uint8),
        jnp.zeros(shape, jnp.bool_),
        jnp.zeros(shape, jnp.bool_),
        established_live=jnp.zeros(shape + (hand_size,), jnp.bool_),
    )
    return GroupedQueryCache(
        state, support, jnp.zeros(shape + (hand_size, 2), jnp.uint32),
        jnp.zeros((games,), jnp.bool_),
    )


def capture(state, support, comparisons):
    """Associate completed owner results with the exact state that produced them.

    Args:
        state: Current retained meanings and observer constraints.
        support: Complete owner-query result, including failed or overflowed rows.
        comparisons: Exact possible/useful omitted-target masks.

    Returns:
        A valid scratch cache restricted to the current prepared literal boundary.
    """
    # Only a full owner result can populate this cache. A finished capacity failure
    # is reusable too, but an early witness cannot stand in for exhaustive support.
    if support.focus_masks is None or support.candidate_bits is None:
        raise ValueError("The owner cache requires complete owner-note results.")
    resolved = support.complete | support.overflow
    valid = jnp.all(resolved, axis=tuple(range(1, resolved.ndim)))
    return GroupedQueryCache(
        state, support, comparisons, valid,
    )


def _shared_state_matches(state, previous):
    """Require every non-row input to the scalar constraint bank to stay equal.

    Args:
        state: Current batched state.
        previous: State associated with the previous complete owner projection.

    Returns:
        Per-game equality covering all fields except normalized observer rows.
    """
    # New shared fields automatically invalidate reuse when their values change.
    matches = jnp.ones(state.variant_outer.shape[:1], jnp.bool_)
    for name in state.__dataclass_fields__:
        if name not in _ROW_FIELDS:
            current = getattr(state, name)
            matches &= jnp.all(
                current == getattr(previous, name), axis=tuple(range(1, current.ndim))
            )
    return matches


def _membership_matches(current, previous, bit, previous_bits):
    """Compare one current observer's applicable records with each previous row.

    Args:
        current: Current per-record membership bitsets [R].
        previous: Previous per-record membership bitsets [R].
        bit: Current observer's single membership bit.
        previous_bits: One bit for every cached observer row [V].

    Returns:
        Equality flags [V] without materializing two observer axes together.
    """
    # Physical row numbers may change while the applicable record set stays equal.
    selected = (current & bit) != 0
    earlier = (previous[None] & previous_bits[:, None]) != 0
    return jnp.all(selected[None] == earlier, axis=-1)


def _matching_row(state, cache, shared, game, variant):
    """Find an occupied cached observer with the same complete scalar bank.

    Args:
        state: Current retained meanings and observer rows.
        cache: Previous complete projection within the same literal boundary.
        shared: Per-game validity and equality of every shared state field.
        game: Game containing the current observer.
        variant: Current observer row to match.

    Returns:
        Previous observer row index, or -1 when any dependency differs.
    """
    # Only row coordinates, guards and membership bits vary within a shared bank.
    width = cache.support.grounding.feasible.shape[1]
    previous = cache.state
    outer = state.variant_outer[game, variant]
    matches = shared[game] & (outer >= 0)
    matches &= previous.variant_outer[game, :width] == outer
    matches &= jnp.all(
        previous.variant_guard_masks[game, :width]
        == state.variant_guard_masks[game, variant],
        axis=-1,
    )
    bit = jnp.left_shift(jnp.uint32(1), variant.astype(jnp.uint32))
    previous_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(width, dtype=jnp.uint32)
    )
    for name in ("route_variant_bits", "good_touch_variant_bits"):
        matches &= _membership_matches(
            getattr(state, name)[game], getattr(previous, name)[game],
            bit, previous_bits
        )
    return jnp.where(
        jnp.any(matches), jnp.argmax(matches).astype(jnp.int32), jnp.int32(-1)
    )


def matching_rows(state, cache, variant_limit=None):
    """Map current observer rows to exact previous results when reuse is proven.

    Args:
        state: Current state with unchanged literal and physical boundary facts.
        cache: Previous complete owner results from that same boundary.
        variant_limit: Optional leading observer width requested by this projection.

    Returns:
        Int32 previous-row indices [B, V], with -1 for every unproven row.
    """
    # The initial projection avoids even the row-comparison traversal.
    variants = state.variant_outer.shape[1] if variant_limit is None else variant_limit
    shape = (state.variant_outer.shape[0], variants)
    missing = jnp.full(shape, -1, jnp.int32)

    def compare():
        """Compare one current row at a time against the small previous bank.

        Returns:
            Proven previous-row indices on the requested current coordinates.
        """
        # At most one previous-row-by-record matrix exists in this bounded map.
        shared = cache.valid & _shared_state_matches(state, cache.state)
        indices = jnp.arange(shape[0] * shape[1], dtype=jnp.int32)
        rows = jax.lax.map(
            lambda index: _matching_row(
                state, cache, shared, index // variants, index % variants
            ), indices,
        )
        return rows.reshape(shape)

    return jax.lax.cond(jnp.any(cache.valid), compare, lambda: missing)


def owner_result(cache, game, variant, owner):
    """Read one cached owner's witness, aggregate Route notes and comparisons.

    Args:
        cache: Complete previous projection within the same literal boundary.
        game: Selected game index.
        variant: Proven matching previous observer row.
        owner: Modeled owner whose frame and omissions are requested.

    Returns:
        Scalar GroupedSupport and that owner's exact omitted-target comparisons.
    """
    # The caller's existing owner filter selects the correct aggregate Route bits.
    coordinates = (game, variant, owner)
    support = GroupedSupport(
        jax.tree.map(lambda value: value[coordinates], cache.support.grounding),
        cache.support.focus_masks[game, variant],
        cache.support.candidate_bits[game, variant],
        cache.support.overflow[coordinates],
        cache.support.complete[coordinates],
        observation_masks=None if cache.support.observation_masks is None else (
            cache.support.observation_masks[game, variant]
        ),
        established_live=(jnp.zeros(cache.comparisons.shape[-2:-1], jnp.bool_)
            if cache.support.established_live is None else
            cache.support.established_live[coordinates]),
    )
    return support, cache.comparisons[coordinates]
