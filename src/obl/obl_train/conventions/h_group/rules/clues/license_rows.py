"""Own clue Action License row derivation and canonical-table emission."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
)
from ...solver.executable import GuardedTemporalConstraintProgram
from ...solver.vocabulary import LicenseKind
from ..meaning import Classifier, NUM_CLASSIFIERS
from ..relationships.state import ObligationKind

LICENSE_CONTRIBUTION_COUNT = 2 + MAX_HAND_SIZE


def correlated_clue_duplicate_capacity(num_players: int, hand_size: int) -> int:
    """Return the clue-owned observer-visible duplicate-clause bound."""

    if num_players == 2:
        return 5 * hand_size * (hand_size - 1) // 2
    return 5 * hand_size * hand_size


def clue_action_license_capacity(num_players: int, hand_size: int) -> int:
    """Return the canonical direct-plan license bound for one clue action."""

    return (
        NUM_CLASSIFIERS * (2 + hand_size)
        + correlated_clue_duplicate_capacity(num_players, hand_size)
        + 3 * 5 * (num_players + 1)
    )


CORRELATED_DUPLICATE_PREDICATE_COUNT = correlated_clue_duplicate_capacity(
    MAX_PLAYERS, MAX_HAND_SIZE
)


def compile_physical_license_rows(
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
    side_new,
    hand,
    side_good_touch_masks,
    focus_good_touch_domain,
    side_bad_touch_masks,
    slot_axis,
    active,
    focus_bad_touch_domain,
    correlated_duplicate_valid,
    correlated_new_card_ids,
    correlated_gotten_card_ids,
    correlated_identity_masks,
):
    """Build clue physical Action License rows on fixed semantic axes."""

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

    side_count = jnp.sum(side_new, dtype=jnp.int32)
    side_positions = jnp.cumsum(side_new.astype(jnp.int32))
    follow_clause_card_ids = (
        jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int32)
        .at[0]
        .set(focus_card)
        .at[jnp.where(side_new, side_positions, MAX_HAND_SIZE)]
        .set(hand, mode="drop")
    )
    follow_clause_identity_masks = (
        jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32)
        .at[0]
        .set(focus_good_touch_domain)
        .at[jnp.where(side_new, side_positions, MAX_HAND_SIZE)]
        .set(side_good_touch_masks, mode="drop")
    )
    every_side_has_good_identity = jnp.all(~side_new | (side_good_touch_masks != 0))
    good_touch_clause_valid = (
        jnp.zeros((LICENSE_CONTRIBUTION_COUNT,), dtype=jnp.bool_)
        .at[0]
        .set(active & (focus_good_touch_domain != 0) & every_side_has_good_identity)
        .at[1]
        .set(active & (focus_bad_touch_domain != 0))
        .at[2 + slot_axis]
        .set(
            active
            & side_new
            & (focus_good_touch_domain != 0)
            & (side_bad_touch_masks != 0)
        )
    )
    good_touch_predicate_count = (
        jnp.zeros((LICENSE_CONTRIBUTION_COUNT,), dtype=jnp.int32)
        .at[0]
        .set(1 + side_count)
        .at[1]
        .set(1)
        .at[2 + slot_axis]
        .set(2)
    )
    good_touch_card_ids = jnp.full(
        (LICENSE_CONTRIBUTION_COUNT, MAX_HAND_SIZE), -1, dtype=jnp.int32
    )
    good_touch_card_ids = good_touch_card_ids.at[0].set(follow_clause_card_ids)
    good_touch_card_ids = good_touch_card_ids.at[1, 0].set(focus_card)
    good_touch_card_ids = good_touch_card_ids.at[2 + slot_axis, 0].set(focus_card)
    good_touch_card_ids = good_touch_card_ids.at[2 + slot_axis, 1].set(hand)
    good_touch_identity_masks = jnp.zeros(
        (LICENSE_CONTRIBUTION_COUNT, MAX_HAND_SIZE), dtype=jnp.uint32
    )
    good_touch_identity_masks = good_touch_identity_masks.at[0].set(
        follow_clause_identity_masks
    )
    good_touch_identity_masks = good_touch_identity_masks.at[1, 0].set(
        focus_bad_touch_domain
    )
    good_touch_identity_masks = good_touch_identity_masks.at[2 + slot_axis, 0].set(
        focus_good_touch_domain
    )
    good_touch_identity_masks = good_touch_identity_masks.at[2 + slot_axis, 1].set(
        side_bad_touch_masks
    )
    good_touch_classifier = int(Classifier.GOOD_TOUCH)
    valid = valid.at[:, good_touch_classifier, opportunity_action_id].set(
        jnp.where(
            override_active,
            good_touch_clause_valid,
            valid[:, good_touch_classifier, opportunity_action_id],
        )
    )
    physical_predicate_count = physical_predicate_count.at[
        :, good_touch_classifier, opportunity_action_id
    ].set(
        jnp.where(
            override_active,
            jnp.where(good_touch_clause_valid, good_touch_predicate_count, 0),
            physical_predicate_count[:, good_touch_classifier, opportunity_action_id],
        )
    )
    physical_card_ids = physical_card_ids.at[
        :, good_touch_classifier, opportunity_action_id
    ].set(
        jnp.where(
            override_active & good_touch_clause_valid[:, None],
            good_touch_card_ids,
            physical_card_ids[:, good_touch_classifier, opportunity_action_id],
        )
    )
    physical_identity_masks = physical_identity_masks.at[
        :, good_touch_classifier, opportunity_action_id
    ].set(
        jnp.where(
            override_active & good_touch_clause_valid[:, None],
            good_touch_identity_masks,
            physical_identity_masks[:, good_touch_classifier, opportunity_action_id],
        )
    )

    duplicate_shape = (CORRELATED_DUPLICATE_PREDICATE_COUNT, follow_valid.shape[1])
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
        follow_valid,
        good_touch_duplicate_valid,
        good_touch_duplicate_new_card_id,
        good_touch_duplicate_gotten_card_id,
        good_touch_duplicate_identity_mask,
    )


def known_trash_slots(
    hand: jnp.ndarray,
    literal_identity_masks: jnp.ndarray,
    trash_identity_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Return recipient slots whose literal domain contains only Trash."""

    safe_hand = jnp.clip(hand, 0, MAX_CARDS - 1)
    hand_masks = literal_identity_masks[safe_hand]
    return (hand >= 0) & (hand_masks != 0) & (hand_masks & ~trash_identity_mask == 0)


def _response_license_source_values(
    *,
    archive,
    request,
    play_connections,
    obligations,
    semantic_actor,
    action_ids: jnp.ndarray | None,
) -> jnp.ndarray:
    """Return the unique relationship Source transition per response action."""

    action_axis = (
        jnp.arange(MAX_ACTIONS, dtype=jnp.int32)
        if action_ids is None
        else action_ids.astype(jnp.int32)
    )
    selected_play_slot = action_axis - archive.hand_size.astype(jnp.int32)
    selected_is_play = (selected_play_slot >= 0) & (
        selected_play_slot < archive.hand_size.astype(jnp.int32)
    )
    selected_action_card = archive.hand_card_ids[
        request.target_boundary,
        semantic_actor,
        jnp.clip(selected_play_slot, 0, MAX_HAND_SIZE - 1),
    ]
    connection_support = (
        selected_is_play[:, None]
        & play_connections.valid[None, :]
        & (play_connections.source_transition_index[None, :] >= 0)
        & (play_connections.focus_card_id[None, :] == selected_action_card[:, None])
    )
    candidate_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    obligation_candidate_valid = (
        candidate_axis[None, :] < obligations.candidate_count[:, None]
    )
    obligation_support = (
        selected_is_play[:, None]
        & obligations.valid[None, :]
        & (obligations.source_transition_index[None, :] >= 0)
        & jnp.any(
            obligation_candidate_valid[None, :, :]
            & (
                obligations.candidate_card_ids[None, :, :]
                == selected_action_card[:, None, None]
            ),
            axis=2,
        )
    )
    prompt_support = obligation_support & (
        obligations.kind[None, :] == int(ObligationKind.PROMPT)
    )
    finesse_support = obligation_support & (
        obligations.kind[None, :] == int(ObligationKind.FINESSE)
    )
    support = jnp.stack((connection_support, prompt_support, finesse_support))
    source_values = jnp.stack(
        (
            jnp.broadcast_to(
                play_connections.source_transition_index, connection_support.shape
            ),
            jnp.broadcast_to(
                obligations.source_transition_index, prompt_support.shape
            ),
            jnp.broadcast_to(
                obligations.source_transition_index, finesse_support.shape
            ),
        )
    )
    support_count = jnp.sum(support, axis=2, dtype=jnp.int32)
    source_value = jnp.min(jnp.where(support, source_values, MAX_TRANSITIONS), axis=2)
    unique_source = jnp.where(support_count == 1, source_value, -1)
    dense = jnp.full(
        (NUM_CLASSIFIERS, action_axis.size), -1, dtype=unique_source.dtype
    )
    dense = dense.at[int(Classifier.PLAY_RESPONSE)].set(unique_source[0])
    dense = dense.at[int(Classifier.PROMPT_RESPONSE)].set(unique_source[1])
    return dense.at[int(Classifier.FINESSE_RESPONSE)].set(unique_source[2])


def response_dependency_rows(
    archive,
    request,
    historical_play_connections,
    historical_obligations,
    acting_player,
    response_action_ids,
):
    """Resolve response Sources solely from accepted historical relations."""

    response_source_transition = _response_license_source_values(
        archive=archive,
        request=request,
        play_connections=historical_play_connections,
        obligations=historical_obligations,
        semantic_actor=acting_player,
        action_ids=response_action_ids,
    ).astype(jnp.int16)
    action_count = MAX_ACTIONS if response_action_ids is None else response_action_ids.size
    action_dependency_count = jnp.zeros((action_count,), dtype=jnp.int32)
    action_dependencies = jnp.full(
        (action_count, MAX_HAND_SIZE), -1, dtype=jnp.int16
    )
    return (
        response_source_transition,
        action_dependency_count,
        action_dependencies,
        jnp.zeros((action_count,), dtype=jnp.bool_),
    )


def attach_waiting_fallback_rows(
    valid,
    follow_valid,
    physical_predicate_count,
    physical_card_ids,
    physical_identity_masks,
    dependent_waiting,
):
    """Add source-dependent waiting-Play assertion/retraction alternatives."""

    fallback = dependent_waiting & follow_valid[int(Classifier.FOCUSED_CLUE)]
    valid = valid.at[2, int(Classifier.FOCUSED_CLUE)].set(fallback)
    valid = valid.at[3, int(Classifier.FOCUSED_CLUE)].set(fallback)
    positive = valid.at[3, int(Classifier.FOCUSED_CLUE)].set(False)
    for contribution in (2, 3):
        physical_predicate_count = physical_predicate_count.at[
            contribution, int(Classifier.FOCUSED_CLUE)
        ].set(
            jnp.where(
                fallback,
                physical_predicate_count[0, int(Classifier.FOCUSED_CLUE)],
                0,
            )
        )
        physical_card_ids = physical_card_ids.at[
            contribution, int(Classifier.FOCUSED_CLUE)
        ].set(
            jnp.where(
                fallback[:, None],
                physical_card_ids[0, int(Classifier.FOCUSED_CLUE)],
                -1,
            )
        )
        physical_identity_masks = physical_identity_masks.at[
            contribution, int(Classifier.FOCUSED_CLUE)
        ].set(
            jnp.where(
                fallback[:, None],
                physical_identity_masks[0, int(Classifier.FOCUSED_CLUE)],
                jnp.uint32(0),
            )
        )
    return (
        valid,
        positive,
        physical_predicate_count,
        physical_card_ids,
        physical_identity_masks,
    )


def append_action_license_rows(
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
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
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
    return (
        program.replace(action_licenses=licenses),
        start,
        jnp.where(within_capacity, emitted_count, 0),
        within_capacity,
    )


def ordinary_license_coordinates(valid, action_ids):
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
