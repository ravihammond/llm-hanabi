"""Project focus and supplier permissions from the same retained readings."""

import jax.numpy as jnp

from . import provenance, role_projection


def _positions(valid, positions, targets):
    """Locate the original suppliers on their current owner's hand.

    Args:
        valid: Candidate permission in original order for each stage.
        positions: Current physical slot of each original candidate.
        targets: Current physical slots of the four requested cards.

    Returns:
        One flag per stage and requested card.
    """
    # Each held card occupies a single bit. Aliases of that card all name
    # the same slot, while any replacement has already lost its permission.
    bits = jnp.uint32(1) << positions.astype(jnp.uint32)
    members = provenance.union(jnp.where(valid, bits, 0), -1)
    requested = jnp.uint32(1) << targets.astype(jnp.uint32)
    return (members[..., None] & requested) != 0


def _stages(routes, scope, local, windows, targets, geometry, focus):
    """Collect the role names and immediate replies from original candidates.

    Args:
        routes: Original Play alternatives with ordered stages.
        scope: Physical facts and current card IDs.
        local: Compatible domains after the original lane closure.
        windows: Original conditional readers for each alternative.
        targets: Requested owner positions.
        geometry: Prepared immutable group geometry.
        focus: Which requested cards occupy the focus.

    Returns:
        Role channels, named identities, replies, current stage and candidates.
    """
    # Only a compatible, qualified reading can prescribe a response. Retain
    # the full compatibility packet for conditions and independent guarantees.
    count = routes.identities.size
    _, valid, domains, candidates = role_projection._candidate_rows(
        routes, scope.cards, local.domains[:count], windows[:count], geometry, targets)
    active = (routes.stage_roles != 0) & ~routes.done & ~routes.stage_retired
    stages = jnp.arange(active.shape[-1])
    current = jnp.min(jnp.where(active, stages, stages.size), -1)
    slots = jnp.arange(valid.shape[-1])
    first = jnp.min(jnp.where(valid, slots, slots.size), -1)

    # A response belongs only to the first stage and its first opportunity.
    # The same positional mask also names later duties without granting play.
    required = routes.stage_identity_masks[..., None]
    reply = (slots == first[..., None]) & (stages == current[:, None])[..., None]
    reply &= (domains != 0) & ((domains & ~required) == 0)
    valid &= ((geometry.focus_position >= 0) & routes.evidence_allowed)[:, None, None]
    names = _positions(valid, candidates.positions, targets)
    replies = _positions(valid & reply, candidates.positions, targets)
    kind = jnp.where(focus, 0, routes.stage_roles[..., None] - 1)
    return (kind, jnp.where(names, required, 0),
            jnp.where(replies, required & scope.playable, 0), current, candidates)


def _roles(kind, names, focus, play_focus, saves, only, support):
    """Retain existential focus names and universal nonfocus permissions.

    Args:
        kind: Supplier role per original stage and owner card.
        names: Identities named by that stage at each owner card.
        focus: Requested positions matching the current focus.
        play_focus: Active Play identities on the focus.
        saves: Original Save alternatives and their retirement flags.
        only: Domains of surviving accepted alternatives, otherwise zero.
        support: Original owner domains if an accepted alternative survives.

    Returns:
        Six named role words per owner card.
    """
    # Save alternatives can veto any supplier duty. A nonfocus identity
    # absent from every reading still survives every channel's veto.
    split = play_focus.shape[0]
    play, saved = only[:split], only[split:]
    counter = provenance.union(saved, 0)
    absent = support & ~(counter | provenance.union(play, 0))
    channels = jnp.arange(3, 6)
    save_roles = jnp.where(saves.kinds[:, None] == channels, saves.identity_masks[:, None], 0)
    save_roles = jnp.where(saves.retired[:, None], 0, save_roles)
    named = provenance.union(saved[..., None] & save_roles[:, None], 0)

    # A supplier can name only Play, Prompt or Finesse. Reduce each channel
    # directly before introducing an output axis for those three words.
    roles = []
    for channel in range(3):
        local = provenance.union(jnp.where(kind == channel, names, 0), 1)
        if channel == 0:
            local |= play_focus
        positive = provenance.union(play & local, 0)
        common = support & ~(counter | provenance.union(play & ~local, 0))
        roles.append(jnp.where(focus, positive, common))
    saved = jnp.where(focus[:, None], named, absent[:, None])
    return jnp.concatenate((jnp.stack(roles, -1), saved), -1)


def _ready(kind, replies, immediate, possible, only, support):
    """Qualify a shared reply and preserve independent focus permissions.

    Args:
        kind: Supplier channels for every stage.
        replies: Playable first replies from the original ordered windows.
        immediate: Direct focus Plays with no remaining stage.
        possible: Accepted compatible Play and Save flags.
        only: Domains of surviving accepted alternatives, otherwise zero.
        support: Original owner domains if an accepted alternative survives.

    Returns:
        Unanimous readiness and original Play replies for receiver checks.
    """
    # A lane can have just one first stage, or a direct Play after all four
    # stages. Its single channel bit carries the entire readiness vote.
    split = immediate.shape[0]
    bits = jnp.uint32(1) << kind.astype(jnp.uint32)
    voted = provenance.union(jnp.where(replies != 0, bits, 0), 1)
    voted |= (immediate != 0).astype(jnp.uint32)
    local = immediate | provenance.union(replies, 1)
    veto = provenance.union(jnp.where(possible[:split, None], ~voted, 0), 0)
    common = jnp.where(possible[split:].any(), 0, ~veto)
    allowed = support & ~provenance.union(only[:split] & ~local, 0)
    channels = jnp.uint32(1) << jnp.arange(3, dtype=jnp.uint32)
    ready = jnp.where((common[:, None] & channels) != 0, allowed[:, None], 0)

    # A rejected interpretation still has an independent receiver. The
    # receiver reads only the Play channel before factual unanimity.
    play = jnp.where((voted & 1) != 0, local, 0)
    replies = jnp.concatenate((play, jnp.zeros_like(only[split:])), 0)
    return ready, replies[..., None]


def laws(routes, saves, focus_id, scope, support, local, possible, windows,
         targets, geometry):
    """Read a group's role and readiness words on the requested positions.

    Args:
        routes: Original Play alternatives.
        saves: Original Save alternatives.
        focus_id: Original stable focus ID.
        scope: Masked numerical premises for this owner.
        support: Current shared domains before the local lane restrictions.
        local: Independent lane views for the original readings.
        possible: Compatibility gated by the observer's factual acceptance.
        windows: Original conditional readers for each alternative.
        targets: Requested positions on this owner's hand, or all positions.
        geometry: Immutable prepared group geometry, when available.

    Returns:
        Roles, readiness, per-lane Play replies, candidate rows and stages.
    """
    # Component callers without a prepared hand still use the full-card laws.
    if geometry is None or targets is None or scope.cards.size > 32:
        rows = role_projection._group_rows(
            routes, saves, focus_id, scope.cards, local.domains, local.possible,
            windows, scope.playable, targets, geometry)
        slots = jnp.arange(scope.cards.size) if targets is None else targets
        roles, ready = role_projection._laws_from_rows(
            rows[:2], scope.cards[slots] == focus_id, support[slots],
            local.domains[:, slots], possible)
        return roles, ready, *rows[1:]

    # All original stage facts use the same four current hand positions.
    focus = scope.cards[targets] == focus_id
    kind, names, replies, current, candidates = _stages(
        routes, scope, local, windows, targets, geometry, focus)
    active = local.possible[:routes.identities.size] & ~routes.retired
    plays = jnp.where(active[:, None] & focus, routes.identity_masks[:, None], 0)
    immediate = jnp.where(current[:, None] == routes.stage_roles.shape[-1], plays, 0)
    only = jnp.where(possible[:, None], local.domains[:, targets], 0)
    words = jnp.where(possible.any(), support[targets], 0)
    roles = _roles(kind, names, focus, plays, saves, only, words)
    ready, original = _ready(kind, replies, immediate, possible, only, words)
    return roles, ready, original, candidates, current
