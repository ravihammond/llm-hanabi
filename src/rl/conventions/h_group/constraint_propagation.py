"""Share bounded relationship propagation across all selected action kinds."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types, observer_state, promise_ledger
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
            inputs.words, inputs.cards, domains, inputs.observer,
            inputs.visible_cards, inputs.visible_masks, passes=1,
        )
        connected, routes_ok, _ = route_propagation.propagate(
            inputs.routes, inputs.cards, domains, inputs.stable,
        )
        # Routes also describe other owners' knowledge. Failure in this one
        # observer view cannot disprove those owners' retained explanations.
        result = related & jnp.where(routes_ok, connected, domains)
        valid = jnp.all((inputs.cards < 0) | (result != 0))
        return result, feasible & records_ok & valid

    initial = (inputs.domains, jnp.asarray(True))
    return jax.lax.fori_loop(0, relationship_propagation.PASSES, sweep, initial)


def _route_inputs(state):
    """Prepare necessary Route conditions once for the entire game batch.

    Args:
        state: Original retained rows after the real public transition.

    Returns:
        RouteConstraints with leading game and observer axes.
    """
    # Possible Play links do not instruct identities. Only existing certified
    # identity stages can contribute supplier deductions in this simple pass.
    variants = state.variant_outer.shape[1]
    kinds = state.route_prerequisite_kinds & hsm_types.ROUTE_KIND_MASK
    required = route_state.remaining_prerequisites(state)
    required &= kinds != int(hsm_types.RouteKind.CONDITIONAL_FINESSE)
    required &= route_constraints.established_identity_stages(state)
    eligible = route_state.retained_candidates(
        state.route_candidate_card_ids, state.route_candidate_indices,
        state.route_candidate_counts,
    ) & route_constraints.eligible(state)
    positions = jnp.arange(eligible.shape[-1])
    eligible &= (kinds != int(hsm_types.RouteKind.FINESSE))[..., None] | (
        positions == state.route_candidate_indices[..., None]
    )
    values = (route_state.group_keys(state), state.route_focus_card_id,
              state.route_identity_mask, state.route_candidate_card_ids,
              state.route_prerequisite_identity_masks, required, eligible)
    expanded = [jnp.broadcast_to(value[:, None],
        (value.shape[0], variants) + value.shape[1:]) for value in values]
    bits = jnp.uint32(1) << jnp.arange(variants, dtype=jnp.uint32)
    membership = (state.route_variant_bits[:, None] & bits[None, :, None]) != 0
    return route_propagation.RouteConstraints(expanded[0], membership, *expanded[1:])


def _observer_inputs(state, literal, physical):
    """Hide every observer's complete hand before preparing its operators.

    Args:
        state: Shared compact state after public card movement.
        literal: Public owner-hand identity masks [B, P, H].
        physical: Actual hand identities [B, P, H], visible only to other seats.

    Returns:
        ObserverConstraints with leading [B, V] coordinates.
    """
    batch = jnp.arange(state.hand_card_ids.shape[0])[:, None]
    owners = jnp.maximum(state.variant_outer, 0)
    variants = state.variant_outer.shape[1]
    cards = state.hand_card_ids[batch, owners]
    touches = promise_ledger.prepare_good_touch(state, variants).local_masks
    domains = literal[batch, owners] & state.variant_guard_masks
    domains &= touches[batch, jnp.arange(variants)[None], owners]
    visible = jnp.arange(physical.shape[1])[None, None, :, None] != owners[..., None, None]
    shape = state.variant_outer.shape + (physical.shape[1] * physical.shape[2],)
    visible_cards = jnp.where(visible, state.hand_card_ids[:, None], -1).reshape(shape)
    visible_masks = jnp.broadcast_to(physical[:, None], visible.shape[:-1] + (physical.shape[-1],)).reshape(shape)
    stable = jnp.broadcast_to(observer_state.retained_public_constants(state)[:, None],
                              state.variant_outer.shape + (hsm_types.MAX_CARDS,))
    rows = jnp.arange(variants)[None, :, None]
    targets = jnp.where(visible_cards >= 0, visible_cards, hsm_types.MAX_CARDS)
    stable = stable.at[batch[..., None], rows, targets].set(visible_masks, mode="drop")
    words = jnp.broadcast_to(state.relation_words[:, None],
                            state.variant_outer.shape + state.relation_words.shape[1:])
    return ObserverConstraints(cards, domains, state.variant_outer, words,
                               visible_cards, visible_masks, stable, _route_inputs(state))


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
    inputs = _observer_inputs(state, literal, physical)
    enabled = (state.variant_outer >= 0) & ~state.capacity_overflow[:, None]
    domains, feasible = _propagate_tiles(inputs, enabled)
    domains = jnp.where(enabled[..., None], domains, state.variant_guard_masks)
    # An observer's current visibility cannot erase another owner's possible
    # meaning from this shared bank. Public lifecycle owns record retirement.
    result = state.replace(variant_guard_masks=domains)
    return observer_state.retain_variants(result, ~enabled | feasible, state.variant_outer.shape[1])


def _propagate_tiles(inputs, enabled):
    """Bound observer scratch while keeping every game parallel.

    Args:
        inputs: Authority-safe constraints shaped [B, V, ...].
        enabled: Original live observer flags [B, V].

    Returns:
        Full-width domains and feasibility from fixed eight-row tiles.
    """
    # Most boundaries use only their first tile; inactive tiles need no work.
    width = min(8, enabled.shape[1])
    initial = (inputs.domains, jnp.ones_like(enabled))

    def visit(index, carry):
        """Evaluate one original observer tile without serializing games.

        Args:
            index: Fixed tile ordinal.
            carry: Outputs on the original observer coordinates.

        Returns:
            Outputs with this tile's proved consequences retained.
        """
        start = index * width
        selected = jax.tree.map(lambda value: jax.lax.dynamic_slice_in_dim(
            value, start, width, axis=1), inputs)
        active = jax.lax.dynamic_slice_in_dim(enabled, start, width, axis=1)
        old = (selected.domains, jnp.ones_like(active))
        updated = jax.lax.cond(
            jnp.any(active), lambda: jax.vmap(jax.vmap(_propagate_observer))(selected),
            lambda: old,
        )
        return jax.tree.map(lambda all_rows, rows: jax.lax.dynamic_update_slice_in_dim(
            all_rows, rows, start, axis=1), carry, updated)

    return jax.lax.fori_loop(0, enabled.shape[1] // width, visit, initial)
