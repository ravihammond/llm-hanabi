# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Prepare shared promise facts and derive exact target omissions.

Direct meanings and ordered supplier activation are read once. Each omission
then filters the compact supplier ledger through bounded active tiles, without
replicating a full promise projection for every target card.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import promise_records
from rl.conventions.h_group import route_constraints
from rl.conventions.h_group import route_state

_GROUP_TILE_SIZE = 4


class PreparedPromises(NamedTuple):
    """Keep unchanged touch facts and candidate geometry across Route choices.

    Reuse requires unchanged hands and Good Touch card IDs, identity masks,
    memberships, and strengths. Selecting Route alternatives preserves these
    inputs; inserting or changing any touch requires fresh preparation.

    Attributes:
        good_touch: Original independent Good Touch projection.
        candidate_bits: Packed hand positions on original [stage, game, Route] axes.
        focus_masks: Optional restrictions for the unchanged original bank or
            decoded complete choices of that bank.
        focus_masks_valid: Whether the masks match the unchanged bank, or the
            decoded choice's plan partitions every selected group fully.
    """

    good_touch: hsm_types.PromiseProjection
    candidate_bits: jax.Array
    focus_masks: jax.Array | None = None
    focus_masks_valid: jax.Array | bool = False


class PromiseLedger(NamedTuple):
    """Store direct meanings and ordered supplier facts for every omission.

    Attributes:
        raw: Direct card meanings before supplier eligibility is intersected.
        hand_card_ids: Stable hand IDs [B, P, H], including absent slots.
        candidate_bits: Packed candidate hand positions [B, stage, Route], zero
            for stages with no remaining applicable prerequisites. Deferred
            ledgers have zero supplier stages across all supplier arrays.
        candidate_cards: Original supplier IDs [B, stage, Route, candidate].
        candidate_valid: Retained entries on the original supplier coordinates.
        required_masks: Required identities [B, stage, Route].
        supplier_active: Normal supplier activation [B, V, stage, Route].
        absent_supplier_active: Activation when direct records omit target -1.
        absent_promised_bits: Final promised hand positions for target -1 [B, V].
    """

    raw: hsm_types.PromiseProjection
    hand_card_ids: jax.Array
    candidate_bits: jax.Array
    candidate_cards: jax.Array
    candidate_valid: jax.Array
    required_masks: jax.Array
    supplier_active: jax.Array
    absent_supplier_active: jax.Array
    absent_promised_bits: jax.Array


def _pack_hand_flags(flags):
    """Pack at most 32 hand positions into one unsigned word.

    Args:
        flags: Boolean flags with the hand-position dimension last.

    Returns:
        Packed words with the final hand dimension removed.
    """
    # Positions, including absent slots, preserve the original equality relation.
    bits = jnp.uint32(1) << jnp.arange(flags.shape[-1], dtype=jnp.uint32)
    return mask_reductions.union(jnp.where(flags, bits, jnp.uint32(0)), -1)


def prepare_good_touch(state, variants):
    """Prepare unchanged touch facts before selecting any Route meanings.

    Args:
        state: Retained Good Touch records, memberships, and hands.
        variants: Leading observer variants to project.

    Returns:
        Initial promise projection containing only original Good Touch facts.
    """
    # Every Route choice starts from these same independent touch records.
    projection = promise_records.empty_promises(state, variants)
    facts = observer_state.variant_membership(state.good_touch_variant_bits, variants)
    lanes = jnp.arange(hsm_types.NUM_CARD_NOTES) == int(
        hsm_types.CardNoteKind.GOOD_TOUCH
    )
    lanes = jnp.broadcast_to(
        lanes, state.good_touch_card_id.shape + (hsm_types.NUM_CARD_NOTES,)
    )
    # Identity-only records narrow the same local domains without creating a
    # positive meaning, a useful-copy promise, or an instruction to play.
    kinds = state.good_touch_evidence_kind
    lanes &= (kinds != int(hsm_types.EvidenceKind.IDENTITY_ONLY))[..., None]
    return promise_records.apply_records(
        projection,
        state.hand_card_ids,
        facts,
        state.good_touch_card_id,
        state.good_touch_identity_mask,
        lanes,
        jnp.zeros_like(state.good_touch_card_id, dtype=jnp.bool_),
        requires_useful_copy=kinds == int(hsm_types.EvidenceKind.STRONG_POSITIVE),
    )


def _finesse_promises(state, memberships, remaining, position, projection):
    """Apply every Finesse at a stage before reading any supplier activation.

    Args:
        state: Retained Route bank.
        memberships: Prerequisite memberships after conditional deferral.
        remaining: Remaining-stage flags [B, R, K].
        position: Current prerequisite stage.
        projection: Raw accumulated direct meanings and useful promises.

    Returns:
        Projection including the stage's direct Finesse records.
    """
    # Waiting restrictions remain active; only current stages add Finesse notes.
    kind = route_state.stage_values(state.route_prerequisite_kinds, position)
    active = remaining[:, :, position] & (kind == int(hsm_types.RouteKind.FINESSE))
    lanes = jnp.arange(hsm_types.NUM_CARD_NOTES) == int(hsm_types.CardNoteKind.FINESSE)
    lanes = jnp.broadcast_to(lanes, kind.shape + (hsm_types.NUM_CARD_NOTES,))
    lanes &= (position == state.route_cursor)[..., None]
    return promise_records.apply_records(
        projection,
        state.hand_card_ids,
        memberships & active[:, None],
        route_state.stage_candidate(state, position),
        route_state.stage_values(state.route_prerequisite_identity_masks, position),
        lanes,
        jnp.zeros_like(kind, dtype=jnp.bool_),
    )


def _hand_position_bits(hand_card_ids):
    """Locate every original hand position by its Stable Card ID.

    Args:
        hand_card_ids: Current hands [B, P, H], including absent slots marked -1.

    Returns:
        Packed hand positions [B, MAX_CARDS + 1], indexed by Stable Card ID + 1.
        Entry zero retains every absent slot's original position.
    """
    # Each position contributes a distinct bit, so addition unions repeated IDs.
    hands = hand_card_ids.reshape(hand_card_ids.shape[0], -1)
    positions = jnp.uint32(1) << jnp.arange(hands.shape[-1], dtype=jnp.uint32)
    result = jnp.zeros((hands.shape[0], hsm_types.MAX_CARDS + 1), jnp.uint32)
    games = jnp.arange(hands.shape[0])[:, None]
    return result.at[games, hands.astype(jnp.int32) + 1].add(positions[None])


def _supplier_candidates(state, membership, position, hand_positions):
    """Pack candidate hand positions independently of supplier activation.

    Args:
        state: Current Route bank and hands.
        membership: Prerequisite membership supplying game and observer geometry.
        position: Original prerequisite stage.
        hand_positions: Original packed hand positions indexed by Stable Card ID + 1.

    Returns:
        Packed candidate hand positions [B, R], including retained absent IDs.
    """
    # Retained absent IDs preserve the original candidate-to-hand equality.
    cards, retained, _, _ = promise_records.supplier_frame(
        state, membership, position, None
    )
    games = jnp.arange(cards.shape[0])[:, None, None]
    candidates = hand_positions[games, cards.astype(jnp.int32) + 1]
    return mask_reductions.union(jnp.where(retained, candidates, jnp.uint32(0)), -1)


def prepare_promises(state, variants):
    """Prepare unchanged facts and supplier geometry before selecting Routes.

    Args:
        state: Original hands, touch facts, candidate windows, and Route memberships.
        variants: Observer width shared by every later complete Route choice.

    Returns:
        Independent touch facts and packed candidate geometry. Later choices may
        disable original Routes or finish stages, but must preserve hands, touch
        facts, and candidate windows and cannot activate an originally idle stage.
    """
    # Every choice keeps the same physical candidates even when activation changes.
    hand_positions = _hand_position_bits(state.hand_card_ids)
    membership = (state.route_variant_bits != 0)[:, None]
    remaining = route_state.remaining_prerequisites(state)
    active = jnp.any(membership[..., None] & remaining[:, None], axis=(0, 1, 2))
    geometry = jnp.zeros(
        (remaining.shape[-1],) + state.route_variant_bits.shape, jnp.uint32
    )

    def prepare(position, current):
        """Pack one original stage without changing its later activation rules.

        Args:
            position: Original active prerequisite stage.
            current: Packed geometry accumulated for earlier stages.

        Returns:
            Geometry with this stage's retained candidate positions filled.
        """
        # Preserve absent-card equality and original candidate coordinates exactly.
        packed = _supplier_candidates(state, membership, position, hand_positions)
        return current.at[position].set(packed)

    candidates = promise_records.apply_active_records(active, prepare, geometry)
    return PreparedPromises(prepare_good_touch(state, variants), candidates)


def prepare_choice_promises(state, prepared, plan, *, original_focus_masks=None):
    """Prepare exact focus restrictions for choices of one original Route bank.

    Args:
        state: Scalar original bank with observer membership mapped to bit zero.
        prepared: Unchanged facts and supplier geometry for that bank.
        plan: Complete-choice plan with original memberships and group keys.
        original_focus_masks: Optional full group unions [1, 1, R] prepared from
            this same original bank and membership before any choice or omission.

    Returns:
        Prepared evidence with certified focus restrictions. Partially forced
        groups retain the ordinary union lookup when each choice is compiled.
    """
    # A complete conditional group contributes one selected alternative. Other
    # groups retain every original member and therefore keep their original union.
    original = (
        route_state.grouped_focus_masks(state, plan.membership[None, None])
        if original_focus_masks is None else original_focus_masks
    )
    masks = jnp.where(plan.conditional[None, None], state.route_identity_mask[:, None], original)
    return prepared._replace(focus_masks=masks, focus_masks_valid=plan.groups_complete)


def _supplier_stage(
    state, membership, remaining, position, raw, absent_promised, candidate_bits
):
    """Record both normal and absent-direct supplier activation exactly.

    Args:
        state: Current Route bank and hands.
        membership: Deferred prerequisite membership [B, V, R].
        remaining: Remaining-stage flags [B, R, K].
        position: Current prerequisite position.
        raw: Projection after all Finesses at this stage.
        absent_promised: Packed prior promises when direct records skip -1 slots.
        candidate_bits: Prepared candidate hand positions [B, R] for this stage.

    Returns:
        Updated raw promises, absent-mode bits, and compact stage ledger arrays.
    """
    # Only Prompt adds new promises, so both modes share its ordered prefix.
    hands = state.hand_card_ids.reshape(state.hand_card_ids.shape[0], -1)
    shape = membership.shape[:2] + (hands.shape[-1],)
    initial = _pack_hand_flags(raw.promised.reshape(shape))
    occupied = _pack_hand_flags(hands >= 0)[:, None]
    absent_promised = (absent_promised & ~occupied) | (initial & occupied)
    active = membership & remaining[:, None, :, position]
    kinds = state.route_prerequisite_kinds[:, None, :, position]
    if membership.shape[-1] == 0:
        return raw, absent_promised, (active, active)
    prompt = active & (kinds == int(hsm_types.RouteKind.PROMPT))
    additions = jnp.where(prompt, candidate_bits[:, None], jnp.uint32(0))
    inclusive = mask_reductions.prefix_union(additions)
    prefix = jnp.concatenate(
        (jnp.zeros_like(inclusive[..., :1]), inclusive[..., :-1]), -1
    )
    play = active & (kinds == int(hsm_types.RouteKind.PLAY))
    normal = prompt | (
        play & ((candidate_bits[:, None] & ~(initial[..., None] | prefix)) == 0)
    )
    absent = prompt | (
        play & ((candidate_bits[:, None] & ~(absent_promised[..., None] | prefix)) == 0)
    )
    bits = jnp.uint32(1) << jnp.arange(hands.shape[-1], dtype=jnp.uint32)
    promised = ((initial | inclusive[..., -1])[..., None] & bits) != 0
    raw = raw.replace(promised=promised.reshape(raw.promised.shape))
    return raw, absent_promised | inclusive[..., -1], (normal, absent)


def _activate_supplier_stages(
    state, membership, remaining, raw, prepared_candidates=None,
):
    """Prepare geometry and apply promises only for contributing stages.

    Args:
        state: Current Route records and physical hands.
        membership: Prerequisite memberships after conditional deferral.
        remaining: Unfinished prerequisite flags [B, R, K].
        raw: Direct meanings before any prerequisite stage is visited.
        prepared_candidates: Optional unchanged packed candidate geometry [K, B, R].

    Returns:
        Final raw meanings, absent-mode promises, candidate bits [K, B, R],
        and normal and absent supplier activation [B, V, K, R].
    """
    # Inactive stages have no supplier obligations, so their geometry stays empty.
    hands = state.hand_card_ids.reshape(state.hand_card_ids.shape[0], -1)
    hand_positions = (
        _hand_position_bits(state.hand_card_ids) if prepared_candidates is None else None
    )
    stages = remaining.shape[-1]
    candidates = jnp.zeros(
        (stages, membership.shape[0], membership.shape[-1]), jnp.uint32
    )
    absent = _pack_hand_flags(raw.promised.reshape(raw.promised.shape[:2] + (-1,)))
    absent &= _pack_hand_flags(hands >= 0)[:, None]
    records = jnp.zeros(
        membership.shape[:2] + (stages, membership.shape[-1]), jnp.bool_
    )
    active_stages = jnp.any(
        membership[..., None] & remaining[:, None], axis=(0, 1, 2)
    )

    def visit(position, carry):
        """Apply one original stage before recording its supplier activation.

        Args:
            position: Active prerequisite stage in original ascending order.
            carry: Raw meanings, absent-mode promises, geometry, and activity banks.

        Returns:
            Updated carry with this stage's activation at its original position.
        """
        # Finesses protect their cards before this stage's suppliers are evaluated.
        current, shadow, geometry, active, absent_active = carry
        packed = (
            _supplier_candidates(state, membership, position, hand_positions)
            if prepared_candidates is None else prepared_candidates[position]
        )
        current = _finesse_promises(state, membership, remaining, position, current)
        current, shadow, values = _supplier_stage(
            state, membership, remaining, position, current, shadow, packed,
        )
        return (
            current, shadow, geometry.at[position].set(packed),
            active.at[:, :, position].set(values[0]),
            absent_active.at[:, :, position].set(values[1]),
        )

    # Idle stages add no promises; occupied shadow bits already agree with raw.
    return promise_records.apply_active_records(
        active_stages, visit, (raw, absent, candidates, records, records)
    )


@functools.partial(jax.jit, static_argnames=("variants", "defer_conditional"))
def build_ledger(state, variants, *, defer_conditional=True, initial_promises=None):
    """Read direct meanings and supplier activation once for all omissions.

    Args:
        state: Retained record bank, hands, and memberships.
        variants: Leading observer variant count.
        defer_conditional: Whether paired prerequisites await complete choices.
        initial_promises: Optional PreparedPromises from the original Route bank,
            with unchanged hands, facts, candidate windows, and variant width.

    Returns:
        Compact ledger independent of guards and any particular omitted target.

    Raises:
        ValueError: The hand registry exceeds 32 physical positions.
    """
    # Standard supported game hands fit one uint32 hand-position set.
    hands = state.hand_card_ids.reshape(state.hand_card_ids.shape[0], -1)
    if hands.shape[-1] > 32:
        raise ValueError("Promise ledger needs at most 32 physical hand positions.")
    # Reuse independent facts; only certified complete choices share focus masks.
    raw = (
        prepare_good_touch(state, variants)
        if initial_promises is None else initial_promises.good_touch
    )
    prepared = None if initial_promises is None else initial_promises.candidate_bits
    membership = observer_state.variant_membership(state.route_variant_bits, variants)
    focus_masks = None
    if initial_promises is not None and initial_promises.focus_masks is not None:
        focus_masks = jax.lax.cond(
            initial_promises.focus_masks_valid,
            lambda: initial_promises.focus_masks,
            lambda: route_state.grouped_focus_masks(state, membership),
        )
    raw = promise_records.route_focus_promises(
        state, membership, raw, local_identity_masks=focus_masks
    )
    # Deferred groups have no independent supplier obligations. Keep that fact
    # in the ledger's shape so later omissions never trace a supplier traversal.
    stages = 0 if defer_conditional else state.route_prerequisite_kinds.shape[-1]
    remaining = route_state.remaining_prerequisites(state)[..., :stages]
    raw, absent, candidates, active, absent_active = _activate_supplier_stages(
        state, membership, remaining, raw, prepared,
    )
    cards = jnp.swapaxes(state.route_candidate_card_ids, 1, 2)[:, :stages]
    indices = jnp.swapaxes(state.route_candidate_indices, 1, 2)[:, :stages]
    counts = jnp.swapaxes(state.route_candidate_counts, 1, 2)[:, :stages]
    # Omission bookkeeping keeps the original window, including absent references.
    valid = route_state.candidate_window(cards, indices, counts)
    valid &= jnp.swapaxes(route_constraints.eligible(state), 1, 2)[:, :stages]
    return PromiseLedger(
        raw,
        state.hand_card_ids,
        jnp.moveaxis(candidates, 0, 1),
        cards,
        valid,
        jnp.swapaxes(state.route_prerequisite_identity_masks, 1, 2)[:, :stages],
        active,
        absent_active,
        absent,
    )


def _pad_groups(values, axis):
    """Pad one group dimension to a complete small slice.

    Args:
        values: Shared ledger array, without any omitted-target axis.
        axis: Supplier-group axis after flattening prerequisite stages.

    Returns:
        Neutral zero padding, including a traceable slice for an empty bank.
    """
    # Padding is shared across targets and does not create an obligation bank.
    size = values.shape[axis]
    padding = (-size) % _GROUP_TILE_SIZE if size else _GROUP_TILE_SIZE
    widths = [(0, 0)] * values.ndim
    widths[axis] = (0, padding)
    return jnp.pad(values, widths)


def _supplier_arrays(ledger):
    """Flatten immutable supplier facts without expanding requirements by view.

    Args:
        ledger: Shared normal and absent-mode supplier ledger.

    Returns:
        Padded candidates, required masks, both activity banks, IDs, and validity.
    """
    # Keep required identities B,G and activity B,V,G until a tile is consumed.
    batch, variants = ledger.raw.promised.shape[:2]
    groups = ledger.required_masks.shape[1] * ledger.required_masks.shape[2]
    slots = ledger.candidate_cards.shape[-1]
    return (
        _pad_groups(ledger.candidate_bits.reshape(batch, groups), 1),
        _pad_groups(ledger.required_masks.reshape(batch, groups), 1),
        _pad_groups(ledger.supplier_active.reshape(batch, variants, groups), 2),
        _pad_groups(ledger.absent_supplier_active.reshape(batch, variants, groups), 2),
        _pad_groups(ledger.candidate_cards.reshape(batch, groups, slots), 1),
        _pad_groups(ledger.candidate_valid.reshape(batch, groups, slots), 1),
    )


def _supplier_tile(arrays, index, omitted):
    """Resolve target-specific activity only for the next small supplier tile.

    Args:
        arrays: Shared padded ledger arrays from _supplier_arrays.
        index: Tile index in original flattened stage/Route order.
        omitted: Optional Stable Card target per game.

    Returns:
        Candidate hand bits and effective required masks for this tile alone.
    """
    # Neither activity selection nor required masks acquire a full target axis.
    candidates, required, normal, absent, cards, valid = arrays
    start = index * _GROUP_TILE_SIZE
    candidates = jax.lax.dynamic_slice_in_dim(candidates, start, _GROUP_TILE_SIZE, 1)
    required = jax.lax.dynamic_slice_in_dim(required, start, _GROUP_TILE_SIZE, 1)
    active = jax.lax.dynamic_slice_in_dim(normal, start, _GROUP_TILE_SIZE, 2)
    if omitted is not None:
        shadow = jax.lax.dynamic_slice_in_dim(absent, start, _GROUP_TILE_SIZE, 2)
        active = jnp.where((omitted == -1)[:, None, None], shadow, active)
        cards = jax.lax.dynamic_slice_in_dim(cards, start, _GROUP_TILE_SIZE, 1)
        valid = jax.lax.dynamic_slice_in_dim(valid, start, _GROUP_TILE_SIZE, 1)
        contains = jnp.any((cards == omitted[:, None, None]) & valid, -1)
        active &= ~(contains[:, None] & (omitted[:, None, None] >= 0))
    return candidates, jnp.where(active, required[:, None], jnp.uint32(0))


def _active_supplier_tiles(ledger):
    """Select tiles that can contribute under any supported omission query.

    Args:
        ledger: Shared normal and absent-direct supplier activation banks.

    Returns:
        Boolean flags in original tile order, without an omitted-target axis.
    """
    # Positive omissions only remove obligations; -1 selects the shadow bank.
    active = jnp.any(
        ledger.supplier_active | ledger.absent_supplier_active, axis=(0, 1)
    ).reshape(-1)
    tile_size = _GROUP_TILE_SIZE
    active = jnp.pad(active, (0, (-active.size) % tile_size))
    return jnp.any(active.reshape(-1, tile_size), axis=-1)


def _reduce_obligations(ledger, omitted):
    """Reduce only active original tiles through the shared stable iterator.

    Args:
        ledger: Shared supplier facts and raw direct meanings.
        omitted: Optional Stable Card target per game.

    Returns:
        Final identity eligibility and packed useful-copy requirements.
    """
    # Shared tile selection is independent of the current omitted target owner.
    shape = ledger.raw.promised.shape[:2]
    eligible = ledger.raw.prompt_eligible_masks.reshape(shape + (-1,))
    initial = (eligible, jnp.zeros(shape, dtype=jnp.uint32))
    arrays = _supplier_arrays(ledger)
    bits = jnp.uint32(1) << jnp.arange(eligible.shape[-1], dtype=jnp.uint32)

    def collect(index, carry):
        """Consume the next active original tile with bounded temporary arrays.

        Args:
            index: Original tile index selected by the packed iterator.
            carry: Eligibility masks and required-identity union.

        Returns:
            Constraints including this tile's applicable obligations.
        """

        # Consume the next active original tile with bounded temporary arrays.
        current, required_union = carry
        candidates, required = _supplier_tile(arrays, index, omitted)
        outside = (candidates[..., None] & bits) == 0
        forbidden = mask_reductions.union(
            jnp.where(outside[:, None], required[..., None], jnp.uint32(0)), 2
        )
        return current & ~forbidden, required_union | mask_reductions.union(
            required, -1
        )

    # Zero active tiles execute no body; each selected tile keeps its original rows.
    return promise_records.apply_active_records(
        _active_supplier_tiles(ledger), collect, initial
    )


def _direct_omission(ledger, omitted):
    """Choose useful promises and direct-record target flags without group banks.

    Args:
        ledger: Raw direct projection and final absent-mode promised bits.
        omitted: Optional Stable Card target per game.

    Returns:
        Useful-promise flags and positions whose direct meanings are omitted.
    """
    # Negative -1 selects its exact shadow; positive omissions clear the target.
    promised = ledger.raw.promised
    target = jnp.zeros_like(promised)
    if omitted is not None:
        hands = ledger.hand_card_ids.reshape(ledger.hand_card_ids.shape[0], -1)
        bits = jnp.uint32(1) << jnp.arange(hands.shape[-1], dtype=jnp.uint32)
        shadow = ((ledger.absent_promised_bits[..., None] & bits) != 0).reshape(
            promised.shape
        )
        promised = jnp.where((omitted == -1)[:, None, None, None], shadow, promised)
        target = ledger.hand_card_ids[:, None] == omitted[:, None, None, None]
        promised &= ~(target & (omitted[:, None, None, None] >= 0))
    return promised, target


@jax.jit
def derive_promises(ledger, omitted_card_ids=None):
    """Derive exact normal or omitted promises with bounded supplier workspace.

    Args:
        ledger: Shared raw meanings and exact supplier activation banks.
        omitted_card_ids: Optional Stable Card target per game.

    Returns:
        PromiseProjection equivalent to the untiled ledger derivation.
    """
    # The loop combines obligations before direct target fields are finalized.
    raw = ledger.raw
    eligible, required = _reduce_obligations(ledger, omitted_card_ids)
    promised, target = _direct_omission(ledger, omitted_card_ids)
    minimums = ((required[..., None] & hsm_types.IDENTITY_BITS) != 0).astype(jnp.int8)
    initial = jnp.where(
        ledger.hand_card_ids[:, None] >= 0, hsm_types.FULL_IDENTITY_MASK, jnp.uint32(0)
    )
    local = jnp.where(target, initial, raw.local_masks)
    eligible = eligible.reshape(raw.prompt_eligible_masks.shape)
    local &= jnp.where(promised, eligible, hsm_types.FULL_IDENTITY_MASK)
    return raw.replace(
        local_masks=local,
        promised=promised,
        prompt_eligible_masks=eligible,
        promise_minimums=minimums,
        reason_masks=jnp.where(target[..., None], jnp.uint32(0), raw.reason_masks),
        play_ready_masks=jnp.where(target, jnp.uint32(0), raw.play_ready_masks),
    )
