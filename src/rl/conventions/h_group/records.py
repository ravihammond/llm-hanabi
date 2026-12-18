# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain original clue groups without multiplying their interpretations."""

import functools

import jax
import jax.numpy as jnp

from . import anchor_slots

from . import hsm_types, prompt_waits, stage_words, storage, workers
from .game_topology import Topology

_UNUSED_RECORD_ID = 255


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

    return jnp.min(jnp.where(same, labels, jnp.uint8(_UNUSED_RECORD_ID)), axis=-1)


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

    # No route is alive and every candidate is padding. We already know the
    # labels and membership bits without comparing any pairs of routes.
    return hsm_types.PlayRoutes(
        identities=jnp.full(lanes, -1, jnp.int8),
        alive=jnp.zeros(lanes, jnp.bool_),
        evidence_allowed=jnp.zeros(lanes, jnp.bool_),
        retired=jnp.zeros(lanes, jnp.bool_),
        record_ids=jnp.full(lanes, _UNUSED_RECORD_ID, jnp.uint8),
        stage_identity_masks=jnp.zeros(stages, jnp.uint32),
        stage_roles=jnp.zeros(stages, jnp.uint8),
        candidate_ids=jnp.full(candidates, -1, jnp.int8),
        candidate_enabled=jnp.zeros(stages, jnp.uint8),
        cursor=jnp.zeros(stages, jnp.uint8),
        done=jnp.zeros(stages, jnp.bool_),
        conditional=jnp.zeros(stages, jnp.bool_),
        stage_retired=jnp.zeros(stages, jnp.bool_),
        fulfilled_by=jnp.full(stages, -1, jnp.int8),
    )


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


def empty(batch_size: int, topology: Topology, width=hsm_types.MAX_CLUES) -> hsm_types.ClueRecords:
    """Allocate the rule-derived clue bank without any accepted meanings.

    Args:
        batch_size: Number of independent games.
        topology: Standard player and hand dimensions.

    Returns:
        Empty original groups, with unused stable IDs explicitly set to -1.
    """
    # A standard game can spend at most 63 tokens even under the conservative
    # bound of eight initial tokens, fifty discards, and five completed stacks.
    groups = (batch_size, width)
    observers = (batch_size, topology.num_players, width)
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


def _write_group(destination, table, value):
    """Write one original group per game while leaving inactive games intact.

    Args:
        destination: One slot per game, optionally spanning all observers.
        table: Existing array whose first axis identifies games.
        value: One new value per game, with the group axis omitted.

    Returns:
        Updated array with precisely the accepted insertion lanes changed.
    """
    # Each game appears once in ascending order. Dropping out-of-range writes
    # lets inactive games keep their rows without reading them back first.
    if workers.parallel_tiles():
        # The new group and reset can share one pass over the old bank.
        # No valid slot equals the sentinel for a missing or full game.
        axis = len(destination) - 1
        slot = destination[-1]
        match = slot[:, None] == jnp.arange(table.shape[axis])
        shape = [1] * table.ndim
        shape[0], shape[axis] = table.shape[0], table.shape[axis]
        return jnp.where(match.reshape(shape), jnp.expand_dims(value, axis), table)

    return table.at[destination].set(
        value, mode="drop", indices_are_sorted=True, unique_indices=True)


def capacity(bank):
    """Return the number of original clue slots available to this reader."""
    # Candidate rows borrow their original game's bank and its exact bound.
    return getattr(bank, "original", bank).accepted.shape[-1]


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
    width = capacity(bank)
    overflow = actual_clue & (bank.count >= width)
    apply = actual_clue & ~overflow
    # Use the first slot past the bank to suppress every write for a skipped
    # game. Both layouts use the same game and clue ordinal for every field.
    games = jnp.arange(bank.count.shape[0], dtype=jnp.int32)
    slot = jnp.where(apply, bank.count, width)
    write_shared = functools.partial(_write_group, (games, slot))
    write_observed = functools.partial(_write_group, (games, slice(None), slot))

    shared = ("giver", "target", "kind", "value", "touched_card_ids")
    observed = ("focus_card_ids", "accepted", "touch_masks", "touch_belief_masks",
                "touch_strength", "touch_dependencies", "side_reserved_masks",
                "side_reserved_dependencies")
    # Only an inserted clue with a new meaning can supersede an earlier one.
    focus_masks = plan.focus_masks
    has_focus = apply[:, None] & (focus_masks != 0)
    same_card = bank.focus_card_ids == plan.focus_card_ids[..., None]
    replacing = has_focus & plan.accepted
    replaced = replacing[..., None] & bank.accepted & same_card
    old_routes = bank.play_routes.replace(
        retired=bank.play_routes.retired | replaced[..., None])
    old_saves = bank.save_routes.replace(
        retired=bank.save_routes.retired | replaced[..., None])
    interpreted = plan.accepted if plan.interpreted is None else plan.interpreted
    unresolved = (jnp.zeros_like(focus_masks) if plan.unresolved_focus_masks is None
                  else plan.unresolved_focus_masks)

    # A receiver can replace a belief while an earlier trusted fact survives.
    replacement = has_focus & interpreted
    prior = (bank.interpreted | bank.accepted) & same_card
    retired_beliefs = bank.belief_retired | (replacement[..., None] & prior)

    updates = {name: write_shared(getattr(bank, name), getattr(plan, name))
               for name in shared}
    updates.update({name: write_observed(getattr(bank, name), getattr(plan, name))
                    for name in observed})
    updates["interpreted"] = write_observed(bank.interpreted, interpreted)
    updates["unresolved_focus_masks"] = write_observed(
        bank.unresolved_focus_masks, unresolved)
    updates["belief_retired"] = write_observed(
        retired_beliefs, jnp.zeros_like(interpreted))
    incoming = plan.play_routes
    if isinstance(old_routes, stage_words.Routes):
        incoming = stage_words.pack(incoming)
        if old_routes.frame is not None:
            incoming = anchor_slots.locate(incoming, state)
    updates["play_routes"] = jax.tree.map(write_observed, old_routes, incoming)
    updates["save_routes"] = jax.tree.map(write_observed, old_saves, plan.save_routes)
    updates["prompt_waits"] = jax.tree.map(
        write_observed, bank.prompt_waits, _incoming_waits(bank, plan))
    updates["count"] = bank.count + actual_clue.astype(jnp.int32)

    return state.replace(clues=bank.replace(**updates),
                         capacity_overflow=state.capacity_overflow | overflow)


def _incoming_waits(bank, plan):
    """Supply an empty wait record when a clue omits outside suppliers.

    Args:
        bank: Existing original clue bank.
        plan: Incoming selected clue and its frozen wait evidence.

    Returns:
        The incoming wait evidence with the bank's observer and card axes.
    """
    # Native component premises can omit waits. They receive the same empty
    # packet as a clue with no independently established outside supplier.
    waits = plan.prompt_waits
    if waits is None:
        waits = prompt_waits.empty(plan.accepted.shape, bank.prompt_waits.source_proof.shape[-2])
    if isinstance(bank.prompt_waits, storage.WaitLedger):
        return storage.pack_waits(plan.play_routes.stage_identity_masks, waits)
    return waits


def reset(bank, reset_mask, topology):
    """Clear original clue history for games reset by the authority.

    Args:
        bank: Existing immutable original-clue records.
        reset_mask: Boolean [B] games whose new authority is a fresh reset.
        topology: Standard player and hand dimensions.

    Returns:
        A bank with reset lanes empty and every continuing lane preserved.
    """
    # Every game starts with identical empty history. Broadcast one fresh bank
    # across the reset lanes and keep all continuing games together.
    fresh = empty(1, topology, bank.accepted.shape[-1])
    fresh = fresh.replace(prompt_waits=_incoming_waits(bank, fresh))
    if isinstance(bank.play_routes, stage_words.Routes):
        routes = stage_words.pack(fresh.play_routes)
        if bank.play_routes.frame is not None:
            # Empty candidates borrow physical position zero on a fresh deal.
            routes = routes._replace(frame=jnp.full_like(routes.stages, 0x1041041))
        fresh = fresh.replace(play_routes=routes)
    return workers.select_lanes(reset_mask, fresh, bank)
