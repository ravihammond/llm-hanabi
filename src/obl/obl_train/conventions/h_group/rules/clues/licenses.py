"""Own clue Action License capacities, derivation, and canonical emission."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import (
    MAX_ACTIONS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
)
from ...solver.executable import GuardedTemporalConstraintProgram
from ...solver.vocabulary import LicenseKind
from ..canonical import CanonicalGTPDuplicateProjection
from ..meaning import Classifier, NUM_CLASSIFIERS
from .context import ActionLocalClueContext
from .physical import (
    MAX_HISTORICAL_FOCUS_LANES,
    PHYSICAL_SEMANTIC_VARIANT_COUNT,
)

LICENSE_CONTRIBUTION_COUNT = 2
_GUARDED_LICENSE_ROWS_PER_SET = 3
_GUARDED_LICENSE_COUNT = (
    MAX_HISTORICAL_FOCUS_LANES
    * PHYSICAL_SEMANTIC_VARIANT_COUNT
    * _GUARDED_LICENSE_ROWS_PER_SET
)


def _correlated_clue_duplicate_capacity(num_players: int, hand_size: int) -> int:
    """Return the clue-owned observer-visible duplicate-clause bound."""

    if num_players == 2:
        return 5 * hand_size * (hand_size - 1) // 2
    return 5 * hand_size * hand_size


def clue_action_license_capacity(num_players: int, hand_size: int) -> int:
    """Return the canonical direct-plan license bound for one clue action."""

    return (
        NUM_CLASSIFIERS * LICENSE_CONTRIBUTION_COUNT
        + _correlated_clue_duplicate_capacity(num_players, hand_size)
        + 3 * 5 * (num_players + 1)
    )


_CORRELATED_DUPLICATE_PREDICATE_COUNT = _correlated_clue_duplicate_capacity(
    MAX_PLAYERS, MAX_HAND_SIZE
)


def _derive_ordinary_license_columns(
    domain,
    save_principle_by_identity,
    identity_bits,
    rule_follow,
    override_active,
    opportunity_action_id,
    follow_domain,
    violation_domain,
    rule_violation,
    focus_card,
    correlated_duplicate_valid,
    correlated_new_card_ids,
    correlated_gotten_card_ids,
    correlated_identity_masks,
):
    """Derive ordinary Action License columns from calculated clue facts."""

    save_principle_domain = domain & jnp.bitwise_or.reduce(
        jnp.where(save_principle_by_identity, identity_bits, jnp.uint32(0))
    )
    rule_override = jnp.zeros(rule_follow.shape, dtype=jnp.bool_)
    rule_override = rule_override.at[
        int(Classifier.FOCUSED_CLUE), opportunity_action_id
    ].set(override_active)
    rule_override = rule_override.at[
        int(Classifier.SAVE_PRINCIPLE), opportunity_action_id
    ].set(override_active)
    follow_predicate = jnp.zeros_like(rule_override, dtype=jnp.uint32)
    violation_predicate = jnp.zeros_like(rule_override, dtype=jnp.uint32)
    follow_predicate = follow_predicate.at[
        int(Classifier.FOCUSED_CLUE), opportunity_action_id
    ].set(jnp.where(override_active, follow_domain, jnp.uint32(0)))
    follow_predicate = follow_predicate.at[
        int(Classifier.SAVE_PRINCIPLE), opportunity_action_id
    ].set(jnp.where(override_active, save_principle_domain, jnp.uint32(0)))
    violation_predicate = violation_predicate.at[
        int(Classifier.FOCUSED_CLUE), opportunity_action_id
    ].set(jnp.where(override_active, violation_domain, jnp.uint32(0)))
    follow_valid = jnp.where(rule_override, follow_predicate != 0, rule_follow)
    violation_valid = jnp.where(rule_override, violation_predicate != 0, rule_violation)
    valid = (
        jnp.zeros((LICENSE_CONTRIBUTION_COUNT,) + follow_valid.shape, dtype=jnp.bool_)
        .at[0]
        .set(follow_valid)
        .at[1]
        .set(violation_valid)
    )
    physical_predicate_count = (
        jnp.zeros(valid.shape, dtype=jnp.int32)
        .at[0]
        .set(rule_override & (follow_predicate != 0))
        .at[1]
        .set(rule_override & (violation_predicate != 0))
    )
    physical_card_ids = jnp.full(valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32)
    physical_card_ids = physical_card_ids.at[0, :, :, 0].set(
        jnp.where(rule_override, focus_card, -1)
    )
    physical_card_ids = physical_card_ids.at[1, :, :, 0].set(
        jnp.where(rule_override, focus_card, -1)
    )
    physical_identity_masks = jnp.zeros(
        valid.shape + (MAX_HAND_SIZE,), dtype=jnp.uint32
    )
    physical_identity_masks = physical_identity_masks.at[0, :, :, 0].set(
        follow_predicate
    )
    physical_identity_masks = physical_identity_masks.at[1, :, :, 0].set(
        violation_predicate
    )

    duplicate_shape = (
        _CORRELATED_DUPLICATE_PREDICATE_COUNT,
        follow_valid.shape[1],
    )
    duplicate_clause_valid = override_active & correlated_duplicate_valid
    good_touch_duplicate_valid = (
        jnp.zeros(duplicate_shape, dtype=jnp.bool_)
        .at[:, opportunity_action_id]
        .set(duplicate_clause_valid)
    )
    good_touch_duplicate_new_card_id = (
        jnp.full(duplicate_shape, -1, dtype=jnp.int32)
        .at[:, opportunity_action_id]
        .set(jnp.where(duplicate_clause_valid, correlated_new_card_ids, -1))
    )
    good_touch_duplicate_gotten_card_id = (
        jnp.full(duplicate_shape, -1, dtype=jnp.int32)
        .at[:, opportunity_action_id]
        .set(jnp.where(duplicate_clause_valid, correlated_gotten_card_ids, -1))
    )
    good_touch_duplicate_identity_mask = (
        jnp.zeros(duplicate_shape, dtype=jnp.uint32)
        .at[:, opportunity_action_id]
        .set(
            jnp.where(duplicate_clause_valid, correlated_identity_masks, jnp.uint32(0))
        )
    )
    return (
        valid,
        physical_predicate_count,
        physical_card_ids,
        physical_identity_masks,
        good_touch_duplicate_valid,
        good_touch_duplicate_new_card_id,
        good_touch_duplicate_gotten_card_id,
        good_touch_duplicate_identity_mask,
    )


def _guarded_clue_license_rows(
    predicate_set_ids: jnp.ndarray,
    action_id: jnp.ndarray,
    save_principle_by_lane: jnp.ndarray,
) -> tuple[jnp.ndarray, ...]:
    """Build Action License columns sharing guarded physical predicates."""

    row_axis = jnp.arange(_GUARDED_LICENSE_COUNT, dtype=jnp.int32)
    set_handle = row_axis // _GUARDED_LICENSE_ROWS_PER_SET
    contribution = row_axis % _GUARDED_LICENSE_ROWS_PER_SET
    lane = set_handle // PHYSICAL_SEMANTIC_VARIANT_COUNT
    predicate_set_id = predicate_set_ids.reshape(-1)[set_handle]
    set_valid = predicate_set_id >= 0
    save_row = contribution == 2
    valid = set_valid & (~save_row | save_principle_by_lane[lane])
    positive = contribution != 1
    kind = jnp.where(
        contribution == 1,
        int(LicenseKind.VIOLATION),
        int(LicenseKind.FOLLOW),
    ).astype(jnp.uint8)
    action_ids = jnp.where(valid, action_id, -1).astype(jnp.int8)
    classifier_ids = jnp.where(
        valid,
        jnp.where(
            save_row,
            int(Classifier.SAVE_PRINCIPLE),
            int(Classifier.FOCUSED_CLUE),
        ),
        -1,
    ).astype(jnp.int8)
    set_count = valid.astype(jnp.int32)
    set_ids = (
        jnp.full((_GUARDED_LICENSE_COUNT, MAX_HAND_SIZE), -1, dtype=jnp.int32)
        .at[:, 0]
        .set(jnp.where(valid, predicate_set_id, -1))
    )
    set_expected = jnp.ones(
        (_GUARDED_LICENSE_COUNT, MAX_HAND_SIZE), dtype=jnp.bool_
    )
    return (
        valid,
        positive,
        kind,
        action_ids,
        classifier_ids,
        set_count,
        set_ids,
        set_expected,
    )


def _append_action_license_rows(
    program: GuardedTemporalConstraintProgram,
    *,
    root_boundary: jnp.ndarray,
    guard_id: jnp.ndarray,
    source_by_transition: jnp.ndarray,
    valid: jnp.ndarray,
    positive: jnp.ndarray,
    action_id: jnp.ndarray,
    classifier_id: jnp.ndarray,
    kind: jnp.ndarray,
    source_transition: jnp.ndarray,
    required_source_count: jnp.ndarray,
    required_source_transitions: jnp.ndarray,
    physical_predicate_count: jnp.ndarray,
    physical_card_ids: jnp.ndarray,
    physical_identity_masks: jnp.ndarray,
    physical_predicate_set_count: jnp.ndarray,
    physical_predicate_set_ids: jnp.ndarray,
    physical_predicate_set_expected: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Resolve dependencies and append canonical Action License rows."""

    table = program.action_licenses
    local_count = valid.size
    required_slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    safe_source_transition = jnp.clip(source_transition, 0, MAX_TRANSITIONS - 1)
    source_id = source_by_transition[safe_source_transition]
    source_resolved = (source_transition < 0) | (
        (source_transition < MAX_TRANSITIONS) & (source_id >= 0)
    )
    required_slot = required_slot_axis[None, :] < required_source_count[:, None]
    safe_required_transition = jnp.clip(
        required_source_transitions, 0, MAX_TRANSITIONS - 1
    )
    required_source_ids = source_by_transition[safe_required_transition]
    dependencies_resolved = (
        (required_source_count >= 0)
        & (required_source_count <= MAX_HAND_SIZE)
        & jnp.all(
            ~required_slot
            | (
                (required_source_transitions >= 0)
                & (required_source_transitions < MAX_TRANSITIONS)
                & (required_source_ids >= 0)
            ),
            axis=1,
        )
    )
    resolved_valid = valid & source_resolved & dependencies_resolved
    packed = jnp.nonzero(resolved_valid, size=local_count, fill_value=0)[0]
    emitted_count = jnp.sum(resolved_valid, dtype=jnp.int32)
    start = table.count.astype(jnp.int32)
    capacity = table.valid.size
    within_capacity = start + emitted_count <= capacity
    local_axis = jnp.arange(local_count, dtype=jnp.int32)
    write = within_capacity & (local_axis < emitted_count)
    destination = start + local_axis
    target = jnp.where(write, destination, capacity)
    selected_required_count = required_source_count[packed]
    selected_physical_count = physical_predicate_count[packed]
    selected_set_count = physical_predicate_set_count[packed]
    licenses = table.replace(
        count=jnp.where(within_capacity, start + emitted_count, start),
        valid=table.valid.at[target].set(write, mode="drop"),
        positive=table.positive.at[target].set(
            jnp.where(write, positive[packed], False), mode="drop"
        ),
        root_boundary=table.root_boundary.at[target].set(
            jnp.where(write, root_boundary, jnp.int16(-1)), mode="drop"
        ),
        action_id=table.action_id.at[target].set(
            jnp.where(write, action_id[packed], -1).astype(jnp.int8), mode="drop"
        ),
        classifier_id=table.classifier_id.at[target].set(
            jnp.where(write, classifier_id[packed], -1).astype(jnp.int8), mode="drop"
        ),
        decision_id=table.decision_id.at[target].set(-1, mode="drop"),
        guard_id=table.guard_id.at[target].set(
            jnp.where(write, guard_id, -1), mode="drop"
        ),
        source_id=table.source_id.at[target].set(
            jnp.where(write & (source_transition[packed] >= 0), source_id[packed], -1),
            mode="drop",
        ),
        required_source_count=table.required_source_count.at[target].set(
            jnp.where(write, selected_required_count, 0), mode="drop"
        ),
        required_source_ids=table.required_source_ids.at[target].set(
            jnp.where(
                write[:, None]
                & (required_slot_axis[None, :] < selected_required_count[:, None]),
                required_source_ids[packed],
                -1,
            ),
            mode="drop",
        ),
        physical_predicate_count=table.physical_predicate_count.at[target].set(
            jnp.where(write, selected_physical_count, 0), mode="drop"
        ),
        physical_card_ids=table.physical_card_ids.at[target].set(
            jnp.where(write[:, None], physical_card_ids[packed], -1), mode="drop"
        ),
        physical_identity_masks=table.physical_identity_masks.at[target].set(
            jnp.where(write[:, None], physical_identity_masks[packed], jnp.uint32(0)),
            mode="drop",
        ),
        physical_predicate_set_count=table.physical_predicate_set_count.at[target].set(
            jnp.where(write, selected_set_count, 0), mode="drop"
        ),
        physical_predicate_set_ids=table.physical_predicate_set_ids.at[target].set(
            jnp.where(write[:, None], physical_predicate_set_ids[packed], -1),
            mode="drop",
        ),
        physical_predicate_set_expected=(
            table.physical_predicate_set_expected.at[target].set(
                jnp.where(write[:, None], physical_predicate_set_expected[packed], True),
                mode="drop",
            )
        ),
        formula_id=table.formula_id.at[target].set(-1, mode="drop"),
        formula_expected=table.formula_expected.at[target].set(True, mode="drop"),
        kind=table.kind.at[target].set(
            jnp.where(write, kind[packed], jnp.uint8(0)), mode="drop"
        ),
    )
    return program.replace(action_licenses=licenses), within_capacity


def append_clue_action_licenses(
    program: GuardedTemporalConstraintProgram,
    *,
    root_boundary: jnp.ndarray,
    source_by_transition: jnp.ndarray,
    clue: ActionLocalClueContext,
    peer_meaning_by_identity: jnp.ndarray,
    save_principle_by_identity: jnp.ndarray,
    rule_follow: jnp.ndarray,
    rule_violation: jnp.ndarray,
    duplicate_projection: CanonicalGTPDuplicateProjection,
    physical_predicate_set_ids: jnp.ndarray,
    guarded_save_principle_by_lane: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Append one clue action's ordinary, duplicate, and guarded licenses.

    Args:
        program: Canonical executable plan receiving the rows.
        root_boundary: Replay Boundary owning the clue action.
        source_by_transition: Canonical historical Source lookup.
        clue: Prepared action-local clue geometry and identity lanes.
        peer_meaning_by_identity: Focused Play/Save meaning by identity.
        save_principle_by_identity: Canonical Save Principle meaning by identity.
        rule_follow: Base classifier Follow facts for the selected action.
        rule_violation: Base classifier Violation facts for the selected action.
        duplicate_projection: Canonical unary and correlated Good Touch facts.
        physical_predicate_set_ids: Canonical guarded physical-predicate rows.
        guarded_save_principle_by_lane: Save Principle truth per focus lane.

    Returns:
        Updated Program and a scalar capacity proof.
    """

    domain = clue.outer_focus_post_clue_identity_domain
    identity_bits = clue.identity_bits
    follow_domain = domain & jnp.bitwise_or.reduce(
        jnp.where(peer_meaning_by_identity, identity_bits, jnp.uint32(0))
    )
    violation_domain = domain & ~follow_domain
    (
        valid,
        physical_count,
        physical_cards,
        physical_masks,
        duplicate_valid,
        duplicate_new_card_id,
        duplicate_gotten_card_id,
        duplicate_identity_mask,
    ) = _derive_ordinary_license_columns(
        domain,
        save_principle_by_identity,
        identity_bits,
        rule_follow,
        clue.valid,
        jnp.asarray(0, dtype=jnp.int32),
        follow_domain,
        violation_domain,
        rule_violation,
        clue.focus_card_id,
        duplicate_projection.correlated_valid.reshape((-1,)),
        duplicate_projection.correlated_new_card_id.reshape((-1,)),
        duplicate_projection.correlated_gotten_card_id.reshape((-1,)),
        duplicate_projection.correlated_identity_mask.reshape((-1,)),
    )
    positive = valid
    action_ids = jnp.reshape(clue.action_id.astype(jnp.int16), (1,))
    ordinary_action, ordinary_classifier, ordinary_kind = _ordinary_license_coordinates(
        valid, action_ids
    )
    source_transition = jnp.full(valid.shape, -1, dtype=jnp.int16)
    required_count = jnp.zeros(valid.shape, dtype=jnp.int32)
    required_transitions = jnp.full(
        valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int16
    )

    duplicate_shape = duplicate_valid.shape
    duplicate_action = jnp.broadcast_to(action_ids[None, :], duplicate_shape)
    duplicate_cards = (
        jnp.full(duplicate_shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32)
        .at[..., 0]
        .set(duplicate_new_card_id)
        .at[..., 1]
        .set(duplicate_gotten_card_id)
    )
    duplicate_masks = (
        jnp.zeros(duplicate_shape + (MAX_HAND_SIZE,), dtype=jnp.uint32)
        .at[..., 0]
        .set(duplicate_identity_mask)
        .at[..., 1]
        .set(duplicate_identity_mask)
    )
    (
        guarded_valid,
        guarded_positive,
        guarded_kind,
        guarded_action,
        guarded_classifier,
        guarded_set_count,
        guarded_set_ids,
        guarded_set_expected,
    ) = _guarded_clue_license_rows(
        physical_predicate_set_ids,
        clue.action_id,
        guarded_save_principle_by_lane,
    )

    def combine(ordinary, duplicates, guarded):
        """Flatten direct row families in canonical semantic order."""

        return jnp.concatenate(
            (
                ordinary.reshape(-1, *ordinary.shape[3:]),
                duplicates.reshape(-1, *duplicates.shape[2:]),
                guarded.reshape(-1, *guarded.shape[1:]),
            ),
            axis=0,
        )

    ordinary_set_count = jnp.zeros(valid.shape, dtype=jnp.int32)
    ordinary_set_ids = jnp.full(valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32)
    ordinary_set_expected = jnp.ones(
        valid.shape + (MAX_HAND_SIZE,), dtype=jnp.bool_
    )
    duplicate_refs = jnp.full(duplicate_shape, -1, dtype=jnp.int16)
    duplicate_required = jnp.full(
        duplicate_shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int16
    )
    guarded_refs = jnp.full(guarded_valid.shape, -1, dtype=jnp.int16)
    guarded_required = jnp.full(
        guarded_valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int16
    )
    empty_duplicate_sets = jnp.zeros(duplicate_shape, dtype=jnp.int32)
    empty_duplicate_set_ids = jnp.full(
        duplicate_shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32
    )
    empty_duplicate_set_expected = jnp.ones(
        duplicate_shape + (MAX_HAND_SIZE,), dtype=jnp.bool_
    )
    empty_guarded_cards = jnp.full(
        guarded_valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32
    )
    empty_guarded_masks = jnp.zeros(
        guarded_valid.shape + (MAX_HAND_SIZE,), dtype=jnp.uint32
    )
    program, within_capacity = _append_action_license_rows(
        program,
        root_boundary=root_boundary,
        guard_id=jnp.asarray(-1, dtype=jnp.int32),
        source_by_transition=source_by_transition,
        valid=combine(valid, duplicate_valid, guarded_valid),
        positive=combine(positive, duplicate_valid, guarded_positive),
        action_id=combine(ordinary_action, duplicate_action, guarded_action),
        classifier_id=combine(
            ordinary_classifier,
            jnp.full(duplicate_shape, int(Classifier.GOOD_TOUCH), dtype=jnp.int8),
            guarded_classifier,
        ),
        kind=combine(
            ordinary_kind,
            jnp.full(duplicate_shape, int(LicenseKind.VIOLATION), dtype=jnp.uint8),
            guarded_kind,
        ),
        source_transition=combine(source_transition, duplicate_refs, guarded_refs),
        required_source_count=combine(
            required_count,
            jnp.zeros(duplicate_shape, dtype=jnp.int32),
            jnp.zeros(guarded_valid.shape, dtype=jnp.int32),
        ),
        required_source_transitions=combine(
            required_transitions, duplicate_required, guarded_required
        ),
        physical_predicate_count=combine(
            physical_count,
            jnp.where(duplicate_valid, 2, 0).astype(jnp.int32),
            jnp.zeros(guarded_valid.shape, dtype=jnp.int32),
        ),
        physical_card_ids=combine(
            physical_cards, duplicate_cards, empty_guarded_cards
        ),
        physical_identity_masks=combine(
            physical_masks, duplicate_masks, empty_guarded_masks
        ),
        physical_predicate_set_count=combine(
            ordinary_set_count, empty_duplicate_sets, guarded_set_count
        ),
        physical_predicate_set_ids=combine(
            ordinary_set_ids, empty_duplicate_set_ids, guarded_set_ids
        ),
        physical_predicate_set_expected=combine(
            ordinary_set_expected,
            empty_duplicate_set_expected,
            guarded_set_expected,
        ),
    )
    return program, within_capacity


def _ordinary_license_coordinates(valid, action_ids):
    """Return canonical action, classifier, and license-kind coordinates."""

    ordinary_action_ids = jnp.broadcast_to(action_ids[None, None, :], valid.shape)
    ordinary_classifier_ids = jnp.broadcast_to(
        jnp.arange(NUM_CLASSIFIERS, dtype=jnp.int8)[None, :, None], valid.shape
    )
    ordinary_kind = jnp.broadcast_to(
        jnp.asarray(
            (int(LicenseKind.FOLLOW),)
            + (int(LicenseKind.VIOLATION),) * (valid.shape[0] - 1),
            dtype=jnp.uint8,
        )[:, None, None],
        valid.shape,
    )
    return ordinary_action_ids, ordinary_classifier_ids, ordinary_kind
