"""Carry original positions through a one-card shift of the acting hand."""

import jax.numpy as jnp


def locate(routes, state):
    """Attach the five original positions at admission to one physical deal.

    Args:
        routes: Newly packed routes, before any subsequent public draw.
        state: Actual hands and reveals at admission.

    Returns:
        The same routes with current positions or matching reveal markers.
    """
    # A five-player hand has twenty occupied addresses at most. Use zero
    # for gone, 1 through 20 for present and 31 for a matching public reveal.
    games = state.hand_card_ids.shape[0]
    cards = state.hand_card_ids.reshape(games, -1)
    rows = jnp.arange(games)[:, None]
    positions = jnp.zeros_like(state.revealed_identities, dtype=jnp.uint32)
    addresses = jnp.arange(cards.shape[-1], dtype=jnp.uint32) + 1
    indices = jnp.where(cards >= 0, cards, positions.shape[-1])
    positions = positions.at[rows, indices].set(addresses, mode="drop")
    reveals = (state.revealed_identities + 1).astype(jnp.uint32)
    entries = positions | (reveals << 5)

    # Keep positions for disabled slots too. A hypothetical window remains
    # able to read the original identity and its latest public disposition.
    labels = routes.candidate_ids
    games = jnp.arange(games).reshape((-1,) + (1,) * (labels.ndim - 1))
    entry = entries[games, jnp.maximum(labels, 0)]
    required = routes.stages[..., None] & 31
    matching = ((entry >> 5) == required) & (required != 0)
    fields = jnp.where(matching, jnp.uint32(31), entry & 31)
    shifts = jnp.arange(5, dtype=jnp.uint32) * 6
    return routes._replace(frame=jnp.sum(fields << shifts, axis=-1, dtype=jnp.uint32))


def move(routes, event):
    """Shift every occurrence of one hand's later slots without ID lookups.

    Args:
        routes: Packed originals with positions at the pre-move boundary.
        event: Actual public reveal, or a non-removing event.

    Returns:
        Updated positions with all stable IDs and response evidence intact.
    """
    # Five six-bit fields hold five-bit positions. Set the sixth bit before
    # subtraction so comparisons cannot borrow from a neighbouring position.
    slots = routes.frame
    if slots is None:
        return routes
    ones = jnp.uint32(0x1041041)
    high = ones << 5
    base = event.actor * 4 + 1
    first = (base + event.slot).astype(jnp.uint32)[:, None, None, None, None] * ones
    limit = (base + 4).astype(jnp.uint32)[:, None, None, None, None] * ones
    marked = slots | high
    same_or_later = marked - first
    later = same_or_later - ones
    beyond = marked - limit
    gone = ((same_or_later ^ later) & high) >> 5
    shifted = ((later ^ beyond) & high) >> 5

    # A draw never inherits an earlier position's response opportunities.
    # Only keep a reveal marker if it can later discharge this exact stage.
    identity = (event.identity + 1).astype(jnp.uint32)[:, None, None, None, None]
    same = (routes.stages & 31) == identity
    retired = gone * 31
    moved = ((slots - shifted) & ~retired) | jnp.where(same, retired, 0)
    return routes._replace(frame=jnp.where(event.active[:, None, None, None, None], moved, slots))
