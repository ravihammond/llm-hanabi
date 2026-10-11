"""Share bounded relationship propagation across all selected action kinds."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types, observer_state, promise_ledger
from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import relationship_propagation, route_constraints
from rl.conventions.h_group import route_propagation, route_state


class ObserverConstraints(NamedTuple):
    """Carry one observer's domains and immutable relationship inputs.

    Attributes:
        cards: Own Stable Card IDs [H].
        domains: Own literal and retained identity masks [H].
        observer: Absolute observing seat.
        words: Original compact relationship bank [R, 4].
        visible_cards: Other-player current IDs; own cards are absent.
        visible_masks: Corresponding physical identities.
        stable: Public and visible identities indexed by Stable Card ID.
        routes: Original alternative groups, without any choice expansion.
    """

    cards: object
    domains: object
    observer: object
    words: object
    visible_cards: object
    visible_masks: object
    stable: object
    routes: route_propagation.RouteConstraints


class SharedConstraints(NamedTuple):
    """Keep unchanged facts once while small observer tiles reuse them.

    Attributes:
        domains: Initial own-hand masks [B, V, H], also the output carry.
        public: Retained public identities [B, MAX_CARDS].
        route_keys: Original clue-group/focus keys [B, R].
        required: Instructed identity stages [B, R, K].
        eligible: Original eligible supplier positions [B, R, K, H].
    """

    domains: object
    public: object
    route_keys: object
    required: object
    eligible: object


def _propagate_observer(inputs):
    """Compose four simultaneous passes without changing retained records.

    Args:
        inputs: One observer's authority-safe domains and compact constraints.

    Returns:
        Supported own domains and proved relationship feasibility.
    """

    # Both operators read the same snapshot; their consequences meet afterward.
    def sweep(_, carry):
        """Combine a record pass and a connection pass from the same domains.

        Args:
            _: Fixed pass ordinal.
            carry: Prior own domains and relationship feasibility.

        Returns:
            Narrowed domains with all unresolved alternatives still represented.
        """
        domains, feasible = carry
        related, records_ok = relationship_propagation.propagate(
            inputs.words,
            inputs.cards,
            domains,
            inputs.observer,
            inputs.visible_cards,
            inputs.visible_masks,
            passes=1,
        )
        connected, routes_ok, _ = route_propagation.propagate(
            inputs.routes,
            inputs.cards,
            domains,
            inputs.stable,
        )
        # Routes also describe other owners' knowledge. Failure in this one
        # observer view cannot disprove those owners' retained explanations.
        result = related & jnp.where(routes_ok, connected, domains)
        valid = jnp.all((inputs.cards < 0) | (result != 0))
        return result, feasible & records_ok & valid

    initial = (inputs.domains, jnp.asarray(True))
    return jax.lax.fori_loop(0, relationship_propagation.PASSES, sweep, initial)


def _prepare_constraints(state, literal):
    """Prepare unchanged hand and Route facts once for all observer tiles.

    Args:
        state: Original retained rows after the real public transition.
        literal: Public owner-hand identity masks [B, P, H].

    Returns:
        Shared facts without an observer dimension on any original Route bank.
    """
    # Only the compact hand masks need all original observer coordinates now.
    batch = jnp.arange(state.hand_card_ids.shape[0])[:, None]
    owners = jnp.maximum(state.variant_outer, 0)
    variants = state.variant_outer.shape[1]
    touches = promise_ledger.prepare_good_touch(state, variants).local_masks
    domains = literal[batch, owners] & state.variant_guard_masks
    domains &= touches[batch, jnp.arange(variants)[None], owners]

    # Possible Play links do not instruct identities. Only existing certified
    # identity stages can contribute supplier deductions in this simple pass.
    kinds = state.route_prerequisite_kinds & hsm_types.ROUTE_KIND_MASK
    required = route_state.remaining_prerequisites(state)
    required &= kinds != int(hsm_types.RouteKind.CONDITIONAL_FINESSE)
    required &= route_constraints.established_identity_stages(state)
    eligible = route_state.retained_candidates(
        state.route_candidate_card_ids,
        state.route_candidate_indices,
        state.route_candidate_counts,
    ) & route_constraints.eligible(state)
    positions = jnp.arange(eligible.shape[-1])
    eligible &= (kinds != int(hsm_types.RouteKind.FINESSE))[..., None] | (
        positions == state.route_candidate_indices[..., None]
    )
    return SharedConstraints(
        domains,
        observer_state.retained_public_constants(state),
        route_state.group_keys(state),
        required,
        eligible,
    )


def _route_inputs(state, shared, positions):
    """Expand the shared Route facts for only the current observer tile.

    Args:
        state: Original retained Route bank with packed membership bits.
        shared: Unchanged prerequisite and candidate conditions.
        positions: Absolute original variant positions [T], including the offset.

    Returns:
        RouteConstraints shaped [B, T, ...], consumed within this tile.
    """
    # Keep full-bank expansion inside its last consumer's bounded tile.
    values = (
        shared.route_keys,
        state.route_focus_card_id,
        state.route_identity_mask,
        state.route_candidate_card_ids,
        state.route_prerequisite_identity_masks,
        shared.required,
        shared.eligible,
    )
    expanded = [
        jnp.broadcast_to(
            value[:, None], (value.shape[0], positions.size) + value.shape[1:]
        )
        for value in values
    ]
    bits = jnp.uint32(1) << positions.astype(jnp.uint32)
    membership = (state.route_variant_bits[:, None] & bits[None, :, None]) != 0
    return route_propagation.RouteConstraints(
        expanded[0], membership, *expanded[1:]
    )


def _visible_inputs(state, physical, observers, public):
    """Hide each tile observer's entire hand before using visible identities.

    Args:
        state: Shared current Stable Card IDs.
        physical: Actual hand identities [B, P, H], visible only to other seats.
        observers: This tile's absolute observing seats [B, T].
        public: Retained public identities [B, MAX_CARDS].

    Returns:
        Visible cards, their masks, and Stable Card identities for this tile.
    """
    # Absent observers use seat zero only for safe indexing; their results are idle.
    batch = jnp.arange(state.hand_card_ids.shape[0])[:, None]
    owners = jnp.maximum(observers, 0)
    visible = (
        jnp.arange(physical.shape[1])[None, None, :, None]
        != owners[..., None, None]
    )
    shape = observers.shape + (physical.shape[1] * physical.shape[2],)
    visible_cards = jnp.where(
        visible, state.hand_card_ids[:, None], -1
    ).reshape(shape)
    visible_masks = jnp.broadcast_to(
        physical[:, None], visible.shape[:-1] + (physical.shape[-1],)
    ).reshape(shape)
    stable = jnp.broadcast_to(
        public[:, None], observers.shape + (hsm_types.MAX_CARDS,)
    )
    rows = jnp.arange(observers.shape[1])[None, :, None]
    targets = jnp.where(visible_cards >= 0, visible_cards, hsm_types.MAX_CARDS)
    stable = stable.at[batch[..., None], rows, targets].set(
        visible_masks, mode="drop"
    )
    return visible_cards, visible_masks, stable


def _observer_inputs(state, physical, shared, start, width):
    """Build authority-safe constraints only for the selected observer tile.

    Args:
        state: Shared compact state after public card movement.
        physical: Actual hand identities, hidden before observer use.
        shared: Unchanged hand and Route facts prepared once.
        start: Original variant index of this tile's first row.
        width: Fixed within-game tile width, independent of game count.

    Returns:
        ObserverConstraints with leading [B, T] coordinates, local to this tile.
    """
    # Original positions select memberships, while local rows address scratch.
    observers = jax.lax.dynamic_slice_in_dim(
        state.variant_outer, start, width, axis=1
    )
    domains = jax.lax.dynamic_slice_in_dim(shared.domains, start, width, axis=1)
    batch = jnp.arange(state.hand_card_ids.shape[0])[:, None]
    cards = state.hand_card_ids[batch, jnp.maximum(observers, 0)]
    visible_cards, visible_masks, stable = _visible_inputs(
        state,
        physical,
        observers,
        shared.public,
    )
    words = jnp.broadcast_to(
        state.relation_words[:, None],
        observers.shape + state.relation_words.shape[1:],
    )
    routes = _route_inputs(state, shared, start + jnp.arange(width))
    return ObserverConstraints(
        cards,
        domains,
        observers,
        words,
        visible_cards,
        visible_masks,
        stable,
        routes,
    )


def advance(state, literal, physical):
    """Retain proved consequences after any accepted discard, play, or clue.

    Args:
        state: Post-public-transition convention records with stable card IDs.
        literal: Current public literal owner masks [B, P, H].
        physical: Current actual hand masks [B, P, H]. Each observer's own
            identities are hidden before any propagation calculation.

    Returns:
        State with narrowed own-hand guards and unchanged shared Route records.
        Records, original verdicts, and persistent storage geometry are unchanged.
        Existing overflow lanes are preserved without partial propagation.
    """
    # Games and observers remain parallel; only four within-game passes repeat.
    shared = _prepare_constraints(state, literal)
    enabled = (state.variant_outer >= 0) & ~state.capacity_overflow[:, None]
    domains, feasible = _propagate_tiles(state, physical, shared, enabled)
    domains = jnp.where(enabled[..., None], domains, state.variant_guard_masks)
    # An observer's current visibility cannot erase another owner's possible
    # meaning from this shared bank. Public lifecycle owns record retirement.
    result = state.replace(variant_guard_masks=domains)
    return observer_state.retain_variants(
        result, ~enabled | feasible, state.variant_outer.shape[1]
    )


def _propagate_tiles(state, physical, shared, enabled):
    """Bound observer scratch while keeping every game parallel.

    Args:
        state: Original shared compact state, never expanded across all variants.
        physical: Actual hand identities, hidden independently inside each tile.
        shared: Compact preparation reusable by every tile.
        enabled: Original live observer flags [B, V].

    Returns:
        Full-width domains and feasibility from fixed eight-row tiles.
    """
    # Pack only active tile positions. The numerical work depends on the visited
    # position, so it stays inside the existing dynamic row scheduler.
    width = min(8, enabled.shape[1])
    count = enabled.shape[1] // width
    initial = (shared.domains, jnp.ones_like(enabled))
    baseline = jax.tree.map(
        lambda value: jnp.moveaxis(
            value.reshape((value.shape[0], count, width) + value.shape[2:]),
            1,
            0,
        ),
        initial,
    )
    active = jnp.any(enabled.reshape(enabled.shape[0], count, width), axis=(0, 2))

    def calculate(index):
        """Prepare and solve the next active original tile in parallel games.

        Args:
            index: Original tile position selected by the shared row scheduler.

        Returns:
            Supported domains and feasibility on this tile's local coordinates.
        """
        # Expand shared banks only here; original offsets still select Route bits.
        selected = _observer_inputs(
            state, physical, shared, index * width, width
        )
        return jax.vmap(jax.vmap(_propagate_observer))(selected)

    result = grounding_batches.map_active_rows(calculate, active, baseline)
    # Restore the unchanged persistent layout after reusing the local workspace.
    return jax.tree.map(
        lambda values, original: jnp.moveaxis(values, 0, 1).reshape(original.shape),
        result,
        initial,
    )
