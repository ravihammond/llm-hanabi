"""Own Good Touch, known-Trash side touches, and duplicate conditions."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import MAX_CARDS, MAX_HAND_SIZE, NUM_IDENTITIES
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import HSMEvaluationRequest
from ...replay.state import CardZone
from ...solver.executable import GuardedTemporalConstraintProgram
from ...solver.vocabulary import LicenseKind, OutputKind, OutputSubjectKind
from ..meaning import Classifier, HSMApplicationMeaning, HSMApplicationRule
from .context import ActionLocalClueContext
from .license_storage import append_rule_licenses
from .output_storage import append_rule_outputs

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1


def correlated_duplicate_capacity(num_players: int, hand_size: int) -> int:
    """Return the exact clue-local correlated-duplicate row bound."""

    if num_players == 2:
        return 5 * hand_size * (hand_size - 1) // 2
    return 5 * hand_size * hand_size


def good_touch_license_capacity(num_players: int, hand_size: int) -> int:
    """Return Good Touch follow, Bad Touch, and duplicate license capacity."""

    return 2 + hand_size + correlated_duplicate_capacity(num_players, hand_size)


def known_trash_slots(
    hand: jnp.ndarray,
    literal_identity_masks: jnp.ndarray,
    trash_identity_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Return recipient slots whose literal domain contains only Trash."""

    safe_hand = jnp.clip(hand, 0, MAX_CARDS - 1)
    hand_masks = literal_identity_masks[safe_hand]
    return (hand >= 0) & (hand_masks != 0) & (hand_masks & ~trash_identity_mask == 0)


def _identity_domains(
    candidate_identity_mask: jnp.ndarray,
    trash_identity_mask: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Partition identities by future usefulness for Good Touch."""

    useful_mask = jnp.bitwise_and(
        jnp.bitwise_not(trash_identity_mask),
        jnp.asarray(_FULL_IDENTITY_MASK, dtype=jnp.uint32),
    )
    return (
        candidate_identity_mask & useful_mask,
        candidate_identity_mask & trash_identity_mask,
    )


def _unary_duplicate_identity_masks(
    *,
    source_identity_domains: jnp.ndarray,
    outer_identity_domains: jnp.ndarray,
    card_in_hand: jnp.ndarray,
    card_owner: jnp.ndarray,
    already_gotten_after_clue: jnp.ndarray,
    candidate_card_ids: jnp.ndarray,
    giver: jnp.ndarray,
) -> jnp.ndarray:
    """Pack duplicate identities established by the historical clue giver."""

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    safe_candidates = jnp.clip(candidate_card_ids, 0, MAX_CARDS - 1)
    candidate_domains = jnp.take_along_axis(
        source_identity_domains, safe_candidates, axis=-1
    )
    candidate_possible = (candidate_domains[..., :, None] & identity_bits) != 0
    other_possible = (
        card_in_hand[..., :, None]
        & already_gotten_after_clue[..., :, None]
        & ((source_identity_domains[..., :, None] & identity_bits) != 0)
    )
    outer_domain_is_exact = (outer_identity_domains != 0) & (
        outer_identity_domains & (outer_identity_domains - jnp.uint32(1)) == 0
    )
    outer_proves_identity = outer_domain_is_exact[..., :, None] & (
        outer_identity_domains[..., :, None] == identity_bits
    )
    hidden_from_giver = card_owner == giver[..., None]
    unary_other_identity = hidden_from_giver[..., :, None] | (
        ~hidden_from_giver[..., :, None] & outer_proves_identity
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=candidate_card_ids.dtype)
    distinct_card = candidate_card_ids[..., :, None] != card_axis
    candidate_valid = (candidate_card_ids >= 0) & (candidate_card_ids < MAX_CARDS)
    unary_relation = (
        candidate_valid[..., :, None, None]
        & distinct_card[..., :, :, None]
        & candidate_possible[..., :, None, :]
        & other_possible[..., None, :, :]
        & unary_other_identity[..., None, :, :]
    )
    duplicate_by_identity = jnp.any(unary_relation, axis=-2)
    return jnp.bitwise_or.reduce(
        jnp.where(duplicate_by_identity, identity_bits, jnp.uint32(0)), axis=-1
    )


def _duplicate_conditions(
    *,
    source_identity_domains: jnp.ndarray,
    outer_identity_domains: jnp.ndarray,
    card_in_hand: jnp.ndarray,
    card_owner: jnp.ndarray,
    already_gotten_after_clue: jnp.ndarray,
    newly_touched_by_card: jnp.ndarray,
    candidate_card_ids: jnp.ndarray,
    outer_hand_card_ids: jnp.ndarray,
    clue_identity_bits: jnp.ndarray,
    giver: jnp.ndarray,
    outer_observer: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Construct unary and correlated duplicates without a carrier table."""

    unary_identity_mask = _unary_duplicate_identity_masks(
        source_identity_domains=source_identity_domains,
        outer_identity_domains=outer_identity_domains,
        card_in_hand=card_in_hand,
        card_owner=card_owner,
        already_gotten_after_clue=already_gotten_after_clue,
        candidate_card_ids=candidate_card_ids,
        giver=giver,
    )
    safe_candidates = jnp.clip(candidate_card_ids, 0, MAX_CARDS - 1)
    safe_outer_cards = jnp.clip(outer_hand_card_ids, 0, MAX_CARDS - 1)
    candidate_domains = jnp.take_along_axis(
        source_identity_domains, safe_candidates, axis=-1
    )
    outer_source_domains = jnp.take_along_axis(
        source_identity_domains, safe_outer_cards, axis=-1
    )
    outer_domains = jnp.take_along_axis(
        outer_identity_domains, safe_outer_cards, axis=-1
    )
    candidate_new = jnp.take_along_axis(newly_touched_by_card, safe_candidates, axis=-1)
    outer_new = jnp.take_along_axis(newly_touched_by_card, safe_outer_cards, axis=-1)
    candidate_in_hand = jnp.take_along_axis(card_in_hand, safe_candidates, axis=-1)
    outer_in_hand = jnp.take_along_axis(card_in_hand, safe_outer_cards, axis=-1)
    outer_gotten = jnp.take_along_axis(
        already_gotten_after_clue, safe_outer_cards, axis=-1
    )
    outer_domain_is_unresolved = (outer_domains != 0) & (
        outer_domains & (outer_domains - jnp.uint32(1)) != 0
    )
    candidate_valid = (candidate_card_ids >= 0) & (candidate_card_ids < MAX_CARDS)
    outer_valid = (outer_hand_card_ids >= 0) & (outer_hand_card_ids < MAX_CARDS)
    distinct_card = (
        candidate_card_ids[..., :, None] != outer_hand_card_ids[..., None, :]
    )
    canonical_orientation = ~outer_new[..., None, :] | (
        candidate_card_ids[..., :, None] < outer_hand_card_ids[..., None, :]
    )
    identity_bits = clue_identity_bits[..., None, None, :]
    correlated_valid = (
        (giver != outer_observer)[..., None, None, None]
        & candidate_valid[..., :, None, None]
        & outer_valid[..., None, :, None]
        & candidate_new[..., :, None, None]
        & candidate_in_hand[..., :, None, None]
        & outer_in_hand[..., None, :, None]
        & outer_gotten[..., None, :, None]
        & outer_domain_is_unresolved[..., None, :, None]
        & distinct_card[..., :, :, None]
        & canonical_orientation[..., :, :, None]
        & ((candidate_domains[..., :, None, None] & identity_bits) != 0)
        & ((outer_source_domains[..., None, :, None] & identity_bits) != 0)
    )
    shape = correlated_valid.shape
    return (
        unary_identity_mask,
        correlated_valid,
        jnp.broadcast_to(candidate_card_ids[..., :, None, None], shape),
        jnp.broadcast_to(outer_hand_card_ids[..., None, :, None], shape),
        jnp.broadcast_to(identity_bits, shape),
    )


def _good_touch_payload(
    *,
    candidate_identity_mask: jnp.ndarray,
    newly_touched: jnp.ndarray,
    duplicate_identity_mask: jnp.ndarray,
    trash_identity_mask: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Build Bad Touch truth and useful identity domains for one clue."""

    reachable_domains, trash_domains = _identity_domains(
        candidate_identity_mask, trash_identity_mask[..., None]
    )
    duplicate_domains = candidate_identity_mask & duplicate_identity_mask
    bad_identity_domains = trash_domains | duplicate_domains
    useful_domains = reachable_domains & ~duplicate_domains
    entirely_useful = (candidate_identity_mask != 0) & (bad_identity_domains == 0)
    bad_touch_by_card = newly_touched & ~entirely_useful
    return (
        jnp.any(bad_touch_by_card, axis=-1),
        bad_touch_by_card,
        useful_domains,
        bad_identity_domains,
    )


def historical_good_touch_facts(
    boundary: PreparedReplayBoundary,
    clue: ActionLocalClueContext,
    candidate_card_ids: jnp.ndarray,
    already_gotten_by_card: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return source-faithful Good Touch truth and useful card domains."""

    replay = boundary.replay
    source = clue.source_boundary
    identity_bits = clue.identity_bits
    trash_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            boundary.actors.trash_identity_membership[source],
            identity_bits,
            jnp.uint32(0),
        )
    )
    newly_touched = clue.touched_by_card & ~already_gotten_by_card
    post_clue_gotten = already_gotten_by_card | newly_touched
    duplicate_masks = _unary_duplicate_identity_masks(
        source_identity_domains=clue.source_post_clue_identity_domains,
        outer_identity_domains=clue.outer_post_clue_identity_domains,
        card_in_hand=replay.card_zone[source] == int(CardZone.HAND),
        card_owner=replay.card_owner_seat[source],
        already_gotten_after_clue=post_clue_gotten,
        candidate_card_ids=candidate_card_ids,
        giver=clue.giver,
    )
    _, _, useful_domains, _ = _good_touch_payload(
        candidate_identity_mask=clue.source_post_clue_identity_domains,
        newly_touched=newly_touched,
        duplicate_identity_mask=duplicate_masks,
        trash_identity_mask=trash_identity_mask,
    )
    literal_domains = replay.literal_identity_mask_before[source, clue.recipient]
    known_trash_by_card = (literal_domains != 0) & (
        literal_domains & ~trash_identity_mask == 0
    )
    no_good_touch_world = jnp.any(
        newly_touched & ~known_trash_by_card & (useful_domains == 0)
    )
    return clue.valid & ~no_good_touch_world, useful_domains


def append_good_touch(
    program: GuardedTemporalConstraintProgram,
    *,
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    clue: ActionLocalClueContext,
    source_by_transition: jnp.ndarray,
    trash_identity_mask: jnp.ndarray,
    known_trash: jnp.ndarray,
    clue_identity_masks: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Construct and emit every Good Touch license and Card Note directly."""

    replay = boundary.replay
    transition = request.target_boundary.astype(jnp.int32)
    card_in_hand = replay.card_zone[transition] == int(CardZone.HAND)
    post_clue_gotten = clue.already_gotten_by_card | clue.touched_by_card
    (
        unary_duplicate_masks,
        correlated_valid,
        correlated_new_card,
        correlated_gotten_card,
        correlated_identity_mask,
    ) = _duplicate_conditions(
        source_identity_domains=clue.source_post_clue_identity_domains,
        outer_identity_domains=clue.outer_post_clue_identity_domains,
        card_in_hand=card_in_hand,
        card_owner=replay.card_owner_seat[transition],
        already_gotten_after_clue=post_clue_gotten,
        newly_touched_by_card=clue.touched_by_card & ~clue.already_gotten_by_card,
        candidate_card_ids=clue.hand_card_ids,
        outer_hand_card_ids=boundary.actors.hand_card_ids_by_player[
            transition, request.perspective_player.astype(jnp.int32)
        ],
        clue_identity_bits=clue_identity_masks,
        giver=clue.giver,
        outer_observer=request.perspective_player.astype(jnp.int32),
    )
    hand_domains = clue.source_post_clue_identity_domains[clue.safe_hand_card_ids]
    _, _, useful_domains, bad_domains = _good_touch_payload(
        candidate_identity_mask=hand_domains,
        newly_touched=clue.newly_touched,
        duplicate_identity_mask=unary_duplicate_masks,
        trash_identity_mask=trash_identity_mask,
    )
    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    focus_slot = jnp.clip(clue.focus_slot, 0, MAX_HAND_SIZE - 1)
    focus_good = useful_domains[focus_slot]
    focus_bad = bad_domains[focus_slot]
    focus_new = clue.newly_touched[focus_slot]
    side_new = clue.newly_touched & (slot_axis != clue.focus_slot)
    side_requires_play = side_new & ~known_trash
    side_positions = jnp.cumsum(side_new.astype(jnp.int32))
    follow_cards = (
        jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int32)
        .at[0]
        .set(jnp.where(focus_new, clue.focus_card_id, -1))
        .at[jnp.where(side_requires_play, side_positions, MAX_HAND_SIZE)]
        .set(clue.hand_card_ids, mode="drop")
    )
    follow_masks = (
        jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32)
        .at[0]
        .set(jnp.where(focus_new, focus_good, jnp.uint32(0)))
        .at[jnp.where(side_requires_play, side_positions, MAX_HAND_SIZE)]
        .set(useful_domains, mode="drop")
    )
    ordinary_count = 2 + MAX_HAND_SIZE
    ordinary_valid = (
        jnp.zeros((ordinary_count,), dtype=jnp.bool_)
        .at[0]
        .set(
            clue.valid
            & (~focus_new | (focus_good != 0))
            & jnp.all(~side_requires_play | (useful_domains != 0))
        )
        .at[1]
        .set(clue.valid & focus_new & (focus_bad != 0))
        .at[2 + slot_axis]
        .set(
            clue.valid
            & side_requires_play
            & (~focus_new | (focus_good != 0))
            & (bad_domains != 0)
        )
    )
    ordinary_cards = jnp.full((ordinary_count, MAX_HAND_SIZE), -1, dtype=jnp.int32)
    ordinary_cards = ordinary_cards.at[0].set(follow_cards)
    ordinary_cards = ordinary_cards.at[1, 0].set(clue.focus_card_id)
    ordinary_cards = ordinary_cards.at[2 + slot_axis, 0].set(
        jnp.where(focus_new, clue.focus_card_id, -1)
    )
    ordinary_cards = ordinary_cards.at[2 + slot_axis, 1].set(clue.hand_card_ids)
    ordinary_masks = jnp.zeros((ordinary_count, MAX_HAND_SIZE), dtype=jnp.uint32)
    ordinary_masks = ordinary_masks.at[0].set(follow_masks)
    ordinary_masks = ordinary_masks.at[1, 0].set(focus_bad)
    ordinary_masks = ordinary_masks.at[2 + slot_axis, 0].set(
        jnp.where(focus_new, focus_good, jnp.uint32(0))
    )
    ordinary_masks = ordinary_masks.at[2 + slot_axis, 1].set(bad_domains)

    known_trash_side = known_trash & (slot_axis != clue.focus_slot)
    duplicate_valid = (
        clue.valid & correlated_valid & ~known_trash_side[:, None, None]
    ).reshape(-1)
    duplicate_new = correlated_new_card.reshape(-1)
    duplicate_gotten = correlated_gotten_card.reshape(-1)
    duplicate_mask = correlated_identity_mask.reshape(-1)
    duplicate_cards = (
        jnp.full((duplicate_valid.size, MAX_HAND_SIZE), -1, dtype=jnp.int32)
        .at[:, 0]
        .set(duplicate_new)
        .at[:, 1]
        .set(duplicate_gotten)
    )
    duplicate_masks = (
        jnp.zeros((duplicate_valid.size, MAX_HAND_SIZE), dtype=jnp.uint32)
        .at[:, 0]
        .set(duplicate_mask)
        .at[:, 1]
        .set(duplicate_mask)
    )
    valid = jnp.concatenate((ordinary_valid, duplicate_valid))
    kinds = jnp.concatenate(
        (
            jnp.asarray(
                (int(LicenseKind.FOLLOW),)
                + (int(LicenseKind.VIOLATION),) * (ordinary_count - 1),
                dtype=jnp.uint8,
            ),
            jnp.full(duplicate_valid.size, int(LicenseKind.VIOLATION), dtype=jnp.uint8),
        )
    )
    cards = jnp.concatenate((ordinary_cards, duplicate_cards))
    masks = jnp.concatenate((ordinary_masks, duplicate_masks))
    program, licenses_fit = append_rule_licenses(
        program,
        root_boundary=request.target_boundary,
        valid=valid,
        positive=jnp.ones(valid.shape, dtype=jnp.bool_),
        action_id=jnp.full(valid.shape, clue.action_id, dtype=jnp.int16),
        classifier_id=jnp.full(valid.shape, int(Classifier.GOOD_TOUCH), dtype=jnp.int8),
        kind=kinds,
        physical_card_ids=cards,
        physical_identity_masks=masks,
        physical_predicate_set_ids=jnp.full(valid.shape, -1, dtype=jnp.int32),
    )

    note_valid = jnp.concatenate(
        (
            jnp.reshape(
                clue.valid
                & (clue.focus_slot >= 0)
                & (clue.focus_slot < MAX_HAND_SIZE)
                & (useful_domains[focus_slot] != 0),
                (1,),
            ),
            clue.valid & clue.hand_valid & clue.newly_touched & (useful_domains != 0),
        )
    )
    note_slots = jnp.concatenate(
        (jnp.reshape(clue.focus_slot.astype(jnp.int32), (1,)), slot_axis)
    )
    note_masks = jnp.concatenate(
        (jnp.reshape(useful_domains[focus_slot], (1,)), useful_domains)
    )
    note_cards = jnp.concatenate(
        (jnp.reshape(clue.focus_card_id, (1,)), clue.hand_card_ids)
    )
    program, _, _, outputs_fit = append_rule_outputs(
        program,
        request=request,
        acting_player=clue.giver,
        outer_observer=request.perspective_player,
        source_by_transition=source_by_transition,
        valid=note_valid,
        kind=jnp.full(note_valid.shape, int(OutputKind.CARD_NOTE), dtype=jnp.uint8),
        target_index=note_slots,
        auxiliary_index=jnp.full(note_valid.shape, 8, dtype=jnp.int32),
        identity_mask=note_masks,
        physical_card_id=note_cards,
        predicate_set_id=jnp.full(note_valid.shape, -1, dtype=jnp.int32),
        application_rule_id=jnp.full(
            note_valid.shape, int(HSMApplicationRule.CARD_NOTE), dtype=jnp.int16
        ),
        application_meaning_id=jnp.full(
            note_valid.shape,
            int(HSMApplicationMeaning.GOOD_TOUCH_NOTE),
            dtype=jnp.int16,
        ),
        subject_kind=jnp.full(
            note_valid.shape, int(OutputSubjectKind.STABLE_CARD), dtype=jnp.uint8
        ),
        subject_id=note_cards.astype(jnp.int16),
    )
    return program, licenses_fit & outputs_fit, useful_domains, bad_domains
