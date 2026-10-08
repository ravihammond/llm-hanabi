"""Propagate necessary Route conditions while keeping unresolved alternatives."""

from typing import NamedTuple

import jax.numpy as jnp

from rl.conventions.h_group import hsm_types, route_state


class RouteConstraints(NamedTuple):
    """Keep one observer's original alternative groups and supplier windows.

    Attributes:
        keys: Original clue-group/focus keys [R].
        membership: This observer's retained rows [R].
        focus_cards: Original Stable Card focus IDs [R].
        focus_masks: Retained focus identity alternatives [R].
        candidates: Original supplier IDs [R, K, H].
        required_masks: Identity requirements [R, K].
        required: Instructed or certified identity stages needing a supplier [R, K].
        eligible: Retained supplier positions [R, K, H].
    """

    keys: object
    membership: object
    focus_cards: object
    focus_masks: object
    candidates: object
    required_masks: object
    required: object
    eligible: object


def _group_union(keys, values):
    """Read existing bounded group unions for one observer.

    Args:
        keys: Original group coordinates.
        values: Packed per-row values.

    Returns:
        The union for each row's original group.
    """
    # Reuse the tiled group operation rather than constructing combinations.
    return route_state.group_masks(keys[None], values[None])[0]


def _unique_alternatives(keys, viable):
    """Find groups with exactly one remaining row using packed reductions.

    Args:
        keys: Original clue-group/focus keys.
        viable: Rows not disproved by current domains.

    Returns:
        Flags selecting sole surviving alternatives.
    """
    # OR and AND of distinct nonzero row labels agree only for a singleton.
    labels = jnp.arange(keys.size, dtype=jnp.uint32) + 1
    union = _group_union(keys, jnp.where(viable, labels, 0))
    intersection = ~_group_union(keys, jnp.where(viable, ~labels, 0))
    return viable & (union == intersection)


def _supplier_restrictions(routes, cards, possible, unique):
    """Restrict a sole supplier only for a sole remaining explanation.

    Args:
        routes: Original grouped Route constraints.
        cards: Observer Stable Card IDs.
        possible: Compatible original candidate positions [R, K, H].
        unique: Sole surviving Route alternatives [R].

    Returns:
        Necessary identity masks for the observer's hand slots.
    """
    # A surviving Save or another Play blocks this implication automatically.
    sole = jnp.sum(possible, axis=-1) == 1
    forced = possible & (unique[:, None] & routes.required & sole)[..., None]
    names_card = routes.candidates[..., None] == cards
    applies = jnp.any(forced[..., None] & names_card, axis=-2)
    allowed = jnp.where(applies, routes.required_masks[..., None], hsm_types.FULL_IDENTITY_MASK)
    return jnp.bitwise_and.reduce(jnp.bitwise_and.reduce(allowed, axis=0), axis=0)


def propagate(routes, cards, domains, visible):
    """Apply one simultaneous pass of necessary connection and focus rules.

    Args:
        routes: Original alternatives, including unsupported complex rows.
        cards: Observer's current Stable Card IDs.
        domains: Observer's current packed identity masks.
        visible: Public and other-player identity masks indexed by Stable ID.
            Own-hand entries are overwritten before they can be read.

    Returns:
        Necessary own-hand masks, local feasibility, and possible row flags
        for this temporary query. These flags cannot prune the shared bank:
        other owners can retain meanings this observer knows are not actual.
        True feasibility is not a claim of complete joint compatibility.
    """
    # Replace every hidden card together; never inspect its physical identity.
    if routes.keys.size == 0:
        return domains, jnp.asarray(True), routes.membership
    stable = visible.at[jnp.where(cards >= 0, cards, visible.size)].set(domains, mode="drop")
    safe = jnp.clip(routes.candidates, 0, visible.size - 1)
    possible = routes.eligible & (routes.candidates >= 0)
    possible &= (stable[safe] & routes.required_masks[..., None]) != 0
    supported = jnp.all(~routes.required | jnp.any(possible, axis=-1), axis=-1)
    focus = stable[jnp.clip(routes.focus_cards, 0, visible.size - 1)]
    viable = routes.membership & supported & ((focus & routes.focus_masks) != 0)
    group_masks = _group_union(routes.keys, jnp.where(viable, routes.focus_masks, 0))
    same_focus = (routes.focus_cards[:, None] == cards) & routes.membership[:, None]
    allowed = jnp.bitwise_and.reduce(jnp.where(
        same_focus, group_masks[:, None], hsm_types.FULL_IDENTITY_MASK), axis=0)
    suppliers = _supplier_restrictions(routes, cards, possible, _unique_alternatives(routes.keys, viable))
    result = domains & allowed & suppliers
    feasible = jnp.all(~routes.membership | (group_masks != 0))
    return result, feasible & jnp.all((cards < 0) | (result != 0)), viable
