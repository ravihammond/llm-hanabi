# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep an accepted connection's exact identity conditions as roles progress."""

import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import trash_semantics

FROZEN = jnp.uint32(1 << 31)


def frozen(state):
    """Identify Routes with a saved identity constraint.

    Args:
        state: Compact Route bank.

    Returns:
        Boolean flags on the game and Route coordinates.
    """
    # The marker shares a word with the immutable public availability bound.
    return (state.route_constraint_unavailable & FROZEN) != 0


def stages(state):
    """Find original established stages of each frozen identity constraint.

    Args:
        state: Compact Route bank.

    Returns:
        Boolean flags on original prerequisite coordinates.
    """
    # Four high bits accompany the four three-bit original window starts.
    positions = jnp.arange(hsm_types.MAX_PREREQUISITES, dtype=jnp.uint16)
    bits = jnp.uint16(1) << (positions + jnp.uint16(12))
    return frozen(state)[..., None] & (
        state.route_constraint_starts[..., None] & bits != 0
    )


def starts(state):
    """Read original constraint windows while preserving live response cursors.

    Args:
        state: Routes with separate action progress and identity constraints.

    Returns:
        Original starts for frozen stages and current starts for other stages.
    """
    # Historical queries revisit the accepted relation, even after its response.
    shifts = jnp.arange(hsm_types.MAX_PREREQUISITES, dtype=jnp.uint16) * 3
    original = (state.route_constraint_starts[..., None] >> shifts) & 7
    return jnp.where(stages(state), original, state.route_candidate_indices).astype(jnp.int8)


def prompt_stages(state):
    """Read the original Prompt role after its action prescription changes.

    Args:
        state: Current kinds and saved original Prompt stage bits.

    Returns:
        Boolean Prompt flags on prerequisite coordinates.
    """
    # A new Play clue can replace a role without deleting its old safe prefix.
    shifts = jnp.arange(hsm_types.MAX_PREREQUISITES, dtype=jnp.uint32) + 25
    original = (state.route_constraint_unavailable[..., None] >> shifts) & 1 != 0
    current = (state.route_prerequisite_kinds & hsm_types.ROUTE_KIND_MASK) == int(
        hsm_types.RouteKind.PROMPT
    )
    return jnp.where(stages(state), original, current)


def eligible(state):
    """Decode current supplier choices without erasing original prefix positions.

    Args:
        state: Route bank with five packed eligibility bits per stage.

    Returns:
        Boolean flags shaped like the original candidate card arrays.
    """
    # Eligibility restricts the selected supplier, never earlier prefix attempts.
    shifts = jnp.arange(hsm_types.MAX_PREREQUISITES, dtype=jnp.uint32) * 5
    masks = state.route_candidate_eligibility[..., None] >> shifts
    bits = jnp.uint32(1) << jnp.arange(state.hand_card_ids.shape[-1], dtype=jnp.uint32)
    return (masks[..., None] & bits) != 0


def established_identity_stages(state):
    """Distinguish instructed supplier identities from possible Play connections.

    Args:
        state: Original Route roles and certified stage metadata.

    Returns:
        Boolean stage flags for Prompt, Finesse, and already certified identity
        relations, including original responses whose live role later changed.
    """
    # An already playable card can connect a clue without that clue identifying
    # it. Its independent source record retains whatever identity was learned.
    kinds = state.route_prerequisite_kinds & hsm_types.ROUTE_KIND_MASK
    instructed = (kinds == int(hsm_types.RouteKind.PROMPT)) | (
        kinds == int(hsm_types.RouteKind.FINESSE)
    )
    return instructed | stages(state)


def freeze_before_transition(state, fireworks, discards, transition):
    """Save complete pre-event conditions before board or referenced cards change.

    Args:
        state: Current Route bank with original candidate positions intact.
        fireworks: Pre-event public completed ranks.
        discards: Pre-event public discarded-copy counts.
        transition: Accepted event with the resulting public board.

    Returns:
        State with compact constraint bounds and original windows retained.
    """
    # All stages share one original board. Later incidental plays remain paired
    # by the complete-choice traversal rather than merged into a marginal mask.
    before = trash_semantics.unreachable_identity_mask(fireworks, discards)
    positions = jnp.arange(hsm_types.MAX_PREREQUISITES)
    kinds = state.route_prerequisite_kinds & hsm_types.ROUTE_KIND_MASK
    established = (positions >= state.route_cursor[..., None]) & (
        positions < state.route_prerequisite_count[..., None]
    ) & established_identity_stages(state)
    capture = ~frozen(state) & (state.route_variant_bits != 0)
    capture &= jnp.any(established, axis=-1) & transition.accepted[:, None]
    # Even an unrelated clue may replace a supplier role later in this update.
    # Capture before every first accepted event, while its original proof exists.
    offsets = positions.astype(jnp.uint16) * 3
    windows = mask_reductions.union(
        state.route_candidate_indices.astype(jnp.uint16) << offsets, -1
    )
    windows |= mask_reductions.union(
        established.astype(jnp.uint16) << (positions.astype(jnp.uint16) + 12), -1
    )
    prompts = mask_reductions.union(
        (established & (kinds == int(hsm_types.RouteKind.PROMPT))).astype(jnp.uint32)
        << (positions.astype(jnp.uint32) + 25), -1
    )
    return state.replace(
        route_constraint_unavailable=jnp.where(
            capture, before[:, None] | prompts | FROZEN, state.route_constraint_unavailable
        ),
        route_constraint_starts=jnp.where(capture, windows, state.route_constraint_starts),
    )
