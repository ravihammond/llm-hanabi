# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain original clue groups without multiplying their interpretations."""

import jax
import jax.numpy as jnp

from . import hsm_types, prompt_waits
from .game_topology import Topology


def _original_record_ids(alive, masks, roles, candidates, conditional, waits=None):
    """Label equal original supplier geometry without including focus identity.

    Args:
        alive: Initially admitted route flags [..., L].
        masks: Original required identity words [..., L, S].
        roles: Original named response kinds [..., L, S].
        candidates: Original ordered candidate IDs [..., L, S, C].
        conditional: Original response-window flags [..., L, S].
        waits: Optional outside predecessor words [..., L, S, C].

    Returns:
        Uint8 first-equivalent-route labels [..., L], or 255 for unused lanes.
    """
    # Two focus identities can share one original response prescription. Freeze
    # that relationship now, before a cursor moves or a candidate is disabled.
    same = jnp.all(masks[..., :, None, :] == masks[..., None, :, :], axis=-1)
    same &= jnp.all(roles[..., :, None, :] == roles[..., None, :, :], axis=-1)
    same &= jnp.all(conditional[..., :, None, :] == conditional[..., None, :, :], -1)
    same &= jnp.all(candidates[..., :, None, :, :] == candidates[..., None, :, :, :],
                    axis=(-1, -2))
    if waits is not None:
        same &= jnp.all(waits[..., :, None, :, :] == waits[..., None, :, :, :],
                        axis=(-1, -2))
    same &= alive[..., :, None] & alive[..., None, :]
    labels = jnp.arange(hsm_types.MAX_PLAY_ROUTES, dtype=jnp.uint8)

    return jnp.min(jnp.where(same, labels, jnp.uint8(255)), axis=-1)


def make_play_routes(identities, alive, stage_identity_masks, stage_roles,
                     candidate_ids, conditional, *, evidence_allowed=None,
                     wait_masks=None):
    """Freeze original supplier geometry and initialize its event progress.

    Args:
        identities: Focus identities [..., 5], or -1 for unused alternatives.
        alive: Initially admitted alternative flags [..., 5].
        stage_identity_masks: Symbolic required identity words [..., 5, 4].
        stage_roles: NONE/Play/Prompt/Finesse kinds [..., 5, 4].
        candidate_ids: Original ordered stable IDs [..., 5, 4, 5].
        conditional: Original response-window flags [..., 5, 4].
        evidence_allowed: Connector evidence permissions [..., 5], or None to
            permit every admitted route's original evidence.
        wait_masks: Optional outside predecessors used by original attempts.

    Returns:
        Declared PlayRoutes with immutable originals and separate progress flags.
    """
    # Every original position keeps its ID. Later evidence changes enabled bits
    # or the cursor, preserving the original record label and dependency names.
    masks = stage_identity_masks.astype(jnp.uint32)
    roles = stage_roles.astype(jnp.uint8)
    # Stable IDs range from 0 through 49; -1 is the only padding value.
    # Compact immutable membership preserves every original supplier identity.
    candidates = candidate_ids.astype(jnp.int8)
    windows = conditional.astype(jnp.bool_)
    valid = alive.astype(jnp.bool_) & (identities >= 0)
    # Keep the receiver's possible interpretation even when its hidden
    # connector assumptions cannot establish evidence about another card.
    evidence = valid if evidence_allowed is None else valid & evidence_allowed
    positions = jnp.left_shift(jnp.uint8(1), jnp.arange(hsm_types.MAX_CANDIDATES,
                                                     dtype=jnp.uint8))
    enabled = jnp.sum(jnp.where(candidates >= 0, positions, jnp.uint8(0)), axis=-1,
                      dtype=jnp.uint8)

    return hsm_types.PlayRoutes(
        identities=identities.astype(jnp.int8), alive=valid,
        evidence_allowed=evidence.astype(jnp.bool_),
        retired=jnp.zeros(valid.shape, jnp.bool_),
        record_ids=_original_record_ids(valid, masks, roles, candidates, windows,
                                        wait_masks),
        stage_identity_masks=masks, stage_roles=roles, candidate_ids=candidates,
        candidate_enabled=enabled, cursor=jnp.zeros(masks.shape, jnp.uint8),
        done=jnp.zeros(masks.shape, jnp.bool_), conditional=windows,
        stage_retired=jnp.zeros(masks.shape, jnp.bool_),
        fulfilled_by=jnp.full(masks.shape, -1, jnp.int8))


def empty_play_routes(prefix):
    """Allocate original Play slots for a known observer or group prefix.

    Args:
        prefix: Static batch/observer axes, optionally including retained groups.

    Returns:
        Five unused alternatives with four empty stages and five empty originals.
    """
    # Save meanings never allocate supplier stages through this Play-only bank.
    lanes = tuple(prefix) + (hsm_types.MAX_PLAY_ROUTES,)
    stages = lanes + (hsm_types.MAX_STAGES,)
    candidates = stages + (hsm_types.MAX_CANDIDATES,)

    return make_play_routes(
        jnp.full(lanes, -1, jnp.int8), jnp.zeros(lanes, jnp.bool_),
        jnp.zeros(stages, jnp.uint32), jnp.zeros(stages, jnp.uint8),
        jnp.full(candidates, -1, jnp.int8), jnp.zeros(stages, jnp.bool_))


def make_save_routes(identities, kinds, alive):
    """Retain the five possible Save identities without allocating stages.

    Args:
        identities: Original focus identities [..., 5], with -1 padding.
        kinds: Five/Two/Critical Save role indices 3/4/5 [..., 5].
        alive: Initially admitted Save alternatives [..., 5].

    Returns:
        Stage-free SaveRoutes whose kind also defines original equivalence.
    """
    # Save classes are exclusive for each identity. The producer uses the same
    # five-identity clue codebook as Play without choosing between the meanings.
    valid = alive.astype(jnp.bool_) & (identities >= 0)
    valid &= (kinds >= 3) & (kinds <= 5)

    return hsm_types.SaveRoutes(
        identities.astype(jnp.int8), kinds.astype(jnp.uint8), valid,
        jnp.zeros(valid.shape, jnp.bool_))


def empty_save_routes(prefix):
    """Allocate only five unused Save slots for the requested record prefix.

    Args:
        prefix: Batch and observer axes, optionally including original groups.

    Returns:
        Empty SaveRoutes with no supplier or response-progress payload.
    """
    # An absent Save contributes no identity, role or source certificate.
    shape = tuple(prefix) + (hsm_types.MAX_SAVE_ROUTES,)

    return make_save_routes(jnp.full(shape, -1, jnp.int8),
                            jnp.zeros(shape, jnp.uint8),
                            jnp.zeros(shape, jnp.bool_))


def empty(batch_size: int, topology: Topology) -> hsm_types.ClueRecords:
    """Allocate the rule-derived clue bank without any accepted meanings.

    Args:
        batch_size: Number of independent games.
        topology: Standard player and hand dimensions.

    Returns:
        Empty original groups, with unused stable IDs explicitly set to -1.
    """
    # A standard game can spend at most 63 tokens even under the conservative
    # bound of eight initial tokens, fifty discards, and five completed stacks.
    groups = (batch_size, hsm_types.MAX_CLUES)
    observers = (batch_size, topology.num_players, hsm_types.MAX_CLUES)
    touches = observers + (topology.hand_size,)

    return hsm_types.ClueRecords(
        count=jnp.zeros((batch_size,), jnp.int32),
        giver=jnp.full(groups, -1, jnp.int32),
        target=jnp.full(groups, -1, jnp.int32),
        kind=jnp.zeros(groups, jnp.int8),
        value=jnp.zeros(groups, jnp.int8),
        touched_card_ids=jnp.full(groups + (topology.hand_size,), -1, jnp.int32),
        focus_card_ids=jnp.full(observers, -1, jnp.int32),
        accepted=jnp.zeros(observers, jnp.bool_),
        interpreted=jnp.zeros(observers, jnp.bool_),
        unresolved_focus_masks=jnp.zeros(observers, jnp.uint32),
        belief_retired=jnp.zeros(observers, jnp.bool_),
        play_routes=empty_play_routes(observers),
        save_routes=empty_save_routes(observers),
        touch_masks=jnp.zeros(touches, jnp.uint32),
        touch_belief_masks=jnp.zeros(touches, jnp.uint32),
        touch_strength=jnp.zeros(touches, jnp.uint8),
        touch_dependencies=jnp.zeros(touches + (2,), jnp.uint32),
        side_reserved_masks=jnp.zeros(touches, jnp.uint32),
        side_reserved_dependencies=jnp.zeros(touches + (2,), jnp.uint32),
        prompt_waits=prompt_waits.empty(
            observers, topology.num_players * topology.hand_size),
    )


def _write_group(table, value, group_index, apply, group_axis):
    """Write one original group per game while leaving inactive games intact.

    Args:
        table: Existing array whose first axis identifies games.
        value: One new value per game, with the group axis omitted.
        group_index: Original clue ordinal [B], clipped before indexing.
        apply: Boolean [B] atomic insertion flags.
        group_axis: Axis occupied by the original group index.

    Returns:
        Updated array with precisely the accepted insertion lanes changed.
    """
    # Move only the group axis; the observer and original touch order stay fixed.
    rows = jnp.moveaxis(table, group_axis, 1)
    games = jnp.arange(table.shape[0], dtype=jnp.int32)
    active = apply.reshape((apply.shape[0],) + (1,) * (value.ndim - 1))
    replacement = jnp.where(active, value, rows[games, group_index])
    updated = rows.at[games, group_index].set(replacement)

    return jnp.moveaxis(updated, 1, group_axis)


def insert(state, plan, actual_clue):
    """Append a real clue atomically, preserving rejected observers explicitly.

    Args:
        state: Pre-insertion immutable tracker state.
        plan: Frozen selected clue verdict and original meanings.
        actual_clue: Boolean [B] actual legal public clues.

    Returns:
        Updated state. Required storage failure sets overflow and inserts no
        partial group; the actual clue ordinal still advances without truncation.
    """
    # Original public ordinals are shared even when an observer accepts nothing.
    bank = state.clues
    overflow = actual_clue & (bank.count >= hsm_types.MAX_CLUES)
    apply = actual_clue & ~overflow
    index = jnp.minimum(bank.count, hsm_types.MAX_CLUES - 1)
    shared = ("giver", "target", "kind", "value", "touched_card_ids")
    observed = ("focus_card_ids", "accepted", "touch_masks", "touch_belief_masks",
                "touch_strength", "touch_dependencies", "side_reserved_masks",
                "side_reserved_dependencies")
    replacing = (apply[:, None] & plan.accepted & (plan.focus_masks != 0))
    replaced = (replacing[..., None] & bank.accepted
                & (bank.focus_card_ids == plan.focus_card_ids[..., None]))
    old_routes = bank.play_routes.replace(
        retired=bank.play_routes.retired | replaced[..., None])
    old_saves = bank.save_routes.replace(
        retired=bank.save_routes.retired | replaced[..., None])
    interpreted = plan.accepted if plan.interpreted is None else plan.interpreted
    unresolved = (jnp.zeros_like(plan.focus_masks) if plan.unresolved_focus_masks is None
                  else plan.unresolved_focus_masks)
    # Receiver supersession has its own lifetime; it cannot retire trusted facts.
    replacement = apply[:, None] & interpreted & (plan.focus_masks != 0)
    prior = (bank.interpreted | bank.accepted) & (
        bank.focus_card_ids == plan.focus_card_ids[..., None])
    retired_beliefs = bank.belief_retired | (replacement[..., None] & prior)
    updates = {name: _write_group(getattr(bank, name), getattr(plan, name),
                                 index, apply, 1) for name in shared}
    updates.update({name: _write_group(getattr(bank, name), getattr(plan, name),
                                      index, apply, 2) for name in observed})
    updates["interpreted"] = _write_group(bank.interpreted, interpreted, index, apply, 2)
    updates["unresolved_focus_masks"] = _write_group(
        bank.unresolved_focus_masks, unresolved, index, apply, 2)
    updates["belief_retired"] = _write_group(
        retired_beliefs, jnp.zeros_like(interpreted), index, apply, 2)
    updates["play_routes"] = jax.tree.map(
        lambda old, new: _write_group(old, new, index, apply, 2),
        old_routes, plan.play_routes)
    updates["save_routes"] = jax.tree.map(
        lambda old, new: _write_group(old, new, index, apply, 2),
        old_saves, plan.save_routes)
    updates["prompt_waits"] = _write_waits(bank, plan, index, apply)
    updates["count"] = bank.count + actual_clue.astype(jnp.int32)

    return state.replace(clues=bank.replace(**updates),
                         capacity_overflow=state.capacity_overflow | overflow)


def _write_waits(bank, plan, index, apply):
    """Keep each clue's outside suppliers beside its original response windows.

    Args:
        bank: Existing original clue bank.
        plan: Incoming selected clue and its frozen wait evidence.
        index: Original clue position per game.
        apply: Games admitting this real clue.

    Returns:
        Updated shared wait records, with legacy empty plans remaining empty.
    """
    # Native component premises can omit waits. They receive the same empty
    # packet as a clue with no independently established outside supplier.
    incoming = plan.prompt_waits
    if incoming is None:
        incoming = prompt_waits.empty(
            plan.accepted.shape, bank.prompt_waits.card_ids.shape[-1])
    return jax.tree.map(
        lambda old, new: _write_group(old, new, index, apply, 2),
        bank.prompt_waits, incoming)


def reset(bank, reset_mask, topology):
    """Clear original clue history for games reset by the authority.

    Args:
        bank: Existing immutable original-clue records.
        reset_mask: Boolean [B] games whose new authority is a fresh reset.
        topology: Standard player and hand dimensions.

    Returns:
        A bank with reset lanes empty and every continuing lane preserved.
    """
    # Reset all fields together so no old stable-ID reference enters a new game.
    fresh = empty(reset_mask.shape[0], topology)
    return jax.tree.map(
        lambda old, new: jnp.where(
            reset_mask.reshape((reset_mask.shape[0],) + (1,) * (old.ndim - 1)),
            new, old), bank, fresh)
