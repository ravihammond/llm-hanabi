"""Post Clue ownership moved from the mature compiler."""

from __future__ import annotations


from functools import partial
from typing import TYPE_CHECKING


import jax.numpy as jnp
from jax import jit


from ...replay.projection import (
    HSMEvaluationRequest,
    ObserverReplayProjection,
)
from ...replay.state import CardZone
from ...canonical_semantics import (
    canonical_focused_save_meanings,
    canonical_gtp_unary_duplicate_identity_masks,
    canonical_gtp,
    canonical_gtp_payload,
    canonical_save_principle,
    canonical_two_save_visible_copy_eligibility,
    canonical_visible_copy_matches,
)
from ...replay.copy_evidence import unreachable_identity_mask
from ...replay.hand_geometry import (
    select_chop_slot,
    select_focus_slot,
)
from ...replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ..relationships.state import ObligationKind


from ..meaning import (
    Classifier,
    EvidenceFlag,
    FocusedMeaning,
)

from ...projections.semantic import HSMResult

from ...solver.capacities import license_contribution_count

if TYPE_CHECKING:
    from ...solver.capacities import RuntimeShape
from ...solver.program import KnowledgeFrameKind

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from ..relationships.projection import (
    HistoricalSemanticReplay,
    canonical_play_connection_projection,
    effective_or_observer_identity_domains,
    literal_owner_identity_domains,
    pack_public_play_prerequisites,
    representative_identity,
)


def _candidate_clue_geometry(archive, request):
    """Decode canonical clue actions into observer-visible hand geometry."""

    action_axis = jnp.arange(request.legal_action_mask.shape[0], dtype=jnp.int32)
    acting_player = archive.current_player[request.target_boundary]
    hand_size = archive.hand_size.astype(jnp.int32)
    clue_start = 2 * hand_size
    color_span = 5 * (archive.num_players.astype(jnp.int32) - 1)
    clue_end = request.noop_action_id.astype(jnp.int32)
    owns_decision = ~archive.terminal[request.target_boundary]
    clue_valid = (
        (action_axis >= clue_start)
        & (action_axis < clue_end)
        & request.legal_action_mask
        & owns_decision
    )
    is_color = action_axis < clue_start + color_span
    clue_local = jnp.where(
        is_color, action_axis - clue_start, action_axis - clue_start - color_span
    )
    recipient_offset = clue_local // 5 + 1
    recipient = (
        acting_player.astype(jnp.int32) + recipient_offset
    ) % archive.num_players.astype(jnp.int32)
    clue_value = clue_local % 5
    cards = archive.hand_card_ids[request.target_boundary, recipient]
    card_valid = cards >= 0
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    identities = representative_identity(archive, safe_cards)
    colors = identities // 5
    ranks = identities % 5
    attributes = jnp.where(is_color[:, None], colors, ranks)
    touched = card_valid & (attributes == clue_value[:, None]) & clue_valid[:, None]
    return (
        action_axis,
        acting_player,
        hand_size,
        clue_start,
        clue_end,
        clue_valid,
        is_color,
        clue_value,
        recipient,
        cards,
        card_valid,
        safe_cards,
        identities,
        touched,
    )


def _project_clue_result(
    request,
    result,
    clue_valid,
    focused_follow,
    focused_violation,
    good_touch_follow,
    good_touch_violation,
    play,
    five_save,
    two_save,
    critical_save,
    ready_play,
    waiting_play,
    prompt_connection,
    finesse_connection,
    save_principle,
    tempo,
    mcvp_follow,
    connection_projection,
    prerequisite_count,
    prerequisite_card_ids,
    prerequisite_identity,
    focus_card_id,
    focus_identity,
    focus_slot,
    prompt_owner,
    finesse_owner,
):
    """Pack direct-clue meanings, relationships, obligations, and capacity."""

    save_follow = save_principle
    mcvp_enabled = request.mcvp_enabled
    mcvp_follow = clue_valid & mcvp_enabled & mcvp_follow
    mcvp_violation = clue_valid & mcvp_enabled & ~mcvp_follow
    rule_follow = result.action_classification.rule_follow_mask
    rule_violation = result.action_classification.rule_violation_mask
    rule_follow = rule_follow.at[int(Classifier.FOCUSED_CLUE)].set(focused_follow)
    rule_violation = rule_violation.at[int(Classifier.FOCUSED_CLUE)].set(
        focused_violation
    )
    rule_follow = rule_follow.at[int(Classifier.GOOD_TOUCH)].set(good_touch_follow)
    rule_violation = rule_violation.at[int(Classifier.GOOD_TOUCH)].set(
        good_touch_violation
    )
    rule_follow = rule_follow.at[int(Classifier.SAVE_PRINCIPLE)].set(save_follow)
    rule_follow = rule_follow.at[int(Classifier.MCVP)].set(mcvp_follow)
    rule_violation = rule_violation.at[int(Classifier.MCVP)].set(mcvp_violation)
    focused_meanings = result.action_classification.focused_meaning_mask
    focused_meanings = focused_meanings.at[:, int(FocusedMeaning.PLAY)].set(
        clue_valid & play
    )
    focused_meanings = focused_meanings.at[:, int(FocusedMeaning.FIVE_SAVE)].set(
        clue_valid & five_save
    )
    focused_meanings = focused_meanings.at[:, int(FocusedMeaning.TWO_SAVE)].set(
        clue_valid & two_save
    )
    focused_meanings = focused_meanings.at[:, int(FocusedMeaning.CRITICAL_SAVE)].set(
        clue_valid & critical_save
    )
    evidence = result.action_classification.semantic_evidence_mask
    evidence = evidence.at[:, int(EvidenceFlag.PLAY_READY)].set(clue_valid & ready_play)
    evidence = evidence.at[:, int(EvidenceFlag.PLAY_WAITING)].set(
        clue_valid & waiting_play
    )
    evidence = evidence.at[:, int(EvidenceFlag.PLAY_PROMPT)].set(
        clue_valid & prompt_connection
    )
    evidence = evidence.at[:, int(EvidenceFlag.PLAY_FINESSE)].set(
        clue_valid & finesse_connection
    )
    evidence = evidence.at[:, int(EvidenceFlag.TEMPO)].set(clue_valid & tempo)
    evidence = evidence.at[:, int(EvidenceFlag.SAVE_PRINCIPLE_APPLIED)].set(save_follow)
    classification = result.action_classification.replace(
        rule_follow_mask=rule_follow,
        rule_violation_mask=rule_violation,
        focused_meaning_mask=focused_meanings,
        semantic_evidence_mask=evidence,
        clue_focus_slot=jnp.where(clue_valid, focus_slot, -1).astype(jnp.int8),
    )
    connection_actions = jnp.nonzero(
        clue_valid & play, size=result.play_connections.valid.shape[0], fill_value=0
    )[0]
    connection_count = jnp.sum(clue_valid & play, dtype=jnp.int32)
    connection_axis = jnp.arange(result.play_connections.valid.shape[0])
    connection_valid = connection_axis < connection_count
    selected_prerequisite_count = prerequisite_count[connection_actions]
    selected_prerequisites_internal = prerequisite_card_ids[connection_actions]
    selected_prerequisite_identity_internal = prerequisite_identity[connection_actions]
    selected_prerequisites, selected_prerequisite_identity_masks = (
        pack_public_play_prerequisites(
            selected_prerequisites_internal,
            selected_prerequisite_identity_internal,
            selected_prerequisite_count,
        )
    )
    connections = result.play_connections.replace(
        valid=connection_valid,
        source_transition_index=jnp.where(
            connection_valid, request.target_boundary, -1
        ).astype(jnp.int16),
        available_from_boundary=jnp.where(
            connection_valid, request.target_boundary + 1, -1
        ).astype(jnp.int16),
        provenance_id=jnp.where(connection_valid, connection_axis, -1).astype(
            jnp.int16
        ),
        focus_card_id=jnp.where(
            connection_valid, focus_card_id[connection_actions], -1
        ).astype(jnp.int8),
        focus_identity_mask=jnp.where(
            connection_valid,
            jnp.left_shift(
                jnp.uint32(1), focus_identity[connection_actions].astype(jnp.uint32)
            ),
            jnp.uint32(0),
        ).astype(jnp.uint32),
        prerequisite_count=jnp.where(
            connection_valid, selected_prerequisite_count, 0
        ).astype(jnp.int8),
        prerequisite_card_ids=jnp.where(
            connection_valid[:, None], selected_prerequisites, -1
        ).astype(jnp.int8),
        prerequisite_identity_masks=jnp.where(
            connection_valid[:, None],
            selected_prerequisite_identity_masks,
            jnp.uint32(0),
        ).astype(jnp.uint32),
    )
    selected_prompt = prompt_connection[connection_actions] & connection_valid
    selected_finesse = finesse_connection[connection_actions] & connection_valid
    selected_obligation = selected_prompt | selected_finesse
    selected_obligation_owner = jnp.where(
        selected_prompt,
        prompt_owner[connection_actions],
        finesse_owner[connection_actions],
    )
    ordered_candidate_ids = connection_projection.candidate_card_ids[
        connection_actions, 0
    ]
    candidate_count = connection_projection.candidate_counts[connection_actions, 0]
    candidate_valid = (
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)[None, :] < candidate_count[:, None]
    )
    obligations = result.obligations.replace(
        valid=selected_obligation,
        source_transition_index=jnp.where(
            selected_obligation, request.target_boundary, -1
        ).astype(jnp.int16),
        available_from_boundary=jnp.where(
            selected_obligation, request.target_boundary + 1, -1
        ).astype(jnp.int16),
        provenance_id=jnp.where(selected_obligation, connection_axis, -1).astype(
            jnp.int16
        ),
        kind=jnp.where(
            selected_prompt,
            int(ObligationKind.PROMPT),
            jnp.where(selected_finesse, int(ObligationKind.FINESSE), 0),
        ).astype(jnp.uint8),
        owner_player=jnp.where(
            selected_obligation, selected_obligation_owner, -1
        ).astype(jnp.int8),
        focus_card_id=jnp.where(
            selected_obligation, focus_card_id[connection_actions], -1
        ).astype(jnp.int8),
        focus_identity_mask=jnp.where(
            selected_obligation,
            jnp.left_shift(
                jnp.uint32(1), focus_identity[connection_actions].astype(jnp.uint32)
            ),
            jnp.uint32(0),
        ).astype(jnp.uint32),
        candidate_count=jnp.where(selected_obligation, candidate_count, 0).astype(
            jnp.int8
        ),
        current_candidate_index=jnp.where(selected_obligation, 0, -1).astype(jnp.int8),
        candidate_card_ids=jnp.where(
            selected_obligation[:, None] & candidate_valid, ordered_candidate_ids, -1
        ).astype(jnp.int8),
        candidate_identity_masks=jnp.where(
            selected_obligation[:, None] & candidate_valid,
            selected_prerequisite_identity_masks[:, :1],
            jnp.uint32(0),
        ).astype(jnp.uint32),
    )
    capacity = result.capacity_diagnostics.replace(
        connection_count=connection_count.astype(jnp.int8),
        obligation_count=jnp.sum(selected_obligation, dtype=jnp.int8),
    )
    return result.replace(
        action_classification=classification,
        play_connections=connections,
        obligations=obligations,
        capacity_diagnostics=capacity,
    )


def _historical_clue_context(
    archive, request, result, historical_replay, include_history
):
    """Select the ordinary historical context or Boundary-zero empties."""

    if include_history:
        assert historical_replay is not None
        return (
            historical_replay.timeline.already_gotten_before[request.target_boundary],
            historical_replay.timeline.effective_identity_mask_before[
                request.target_boundary
            ],
            archive.literal_identity_mask_before[request.target_boundary],
            historical_replay.result.obligations,
        )
    return (
        jnp.zeros((MAX_CARDS,), dtype=jnp.bool_),
        jnp.zeros((MAX_CARDS,), dtype=jnp.uint32),
        jnp.full((MAX_PLAYERS, MAX_CARDS), _FULL_IDENTITY_MASK, dtype=jnp.uint32),
        result.obligations,
    )


@partial(jit, static_argnames=("include_history",))
def compile_post_clue_projection(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    historical_replay: HistoricalSemanticReplay | None,
    *,
    include_history: bool = True,
) -> HSMResult:
    """Compile immutable counterfactual direct-clue facts at one boundary.

    Args:
        include_history: Whether historical touches and ready-Play sources may
            contribute to current clue meaning. Boundary 0 passes `False` so
            those unreachable operations are not staged.
    """
    (
        action_axis,
        acting_player,
        hand_size,
        clue_start,
        clue_end,
        clue_valid,
        is_color,
        clue_value,
        recipient,
        cards,
        card_valid,
        safe_cards,
        identities,
        touched,
    ) = _candidate_clue_geometry(archive, request)
    (
        already_gotten_by_card,
        effective_identity_by_card,
        literal_by_player,
        historical_obligations,
    ) = _historical_clue_context(
        archive, request, result, historical_replay, include_history
    )
    already_gotten = already_gotten_by_card[safe_cards] & card_valid
    newly_touched = touched & ~already_gotten
    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    chop_slot = select_chop_slot(card_valid, already_gotten)
    has_chop = chop_slot < hand_size
    focus_slot = select_focus_slot(
        touched, already_gotten, card_valid, archive.hand_size
    )
    safe_focus_slot = jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)
    focus_identity = jnp.take_along_axis(identities, safe_focus_slot[:, None], axis=1)[
        :, 0
    ]
    focus_card_id = jnp.take_along_axis(cards, safe_focus_slot[:, None], axis=1)[:, 0]
    focus_color = focus_identity // 5
    focus_rank = focus_identity % 5
    focus_on_chop = has_chop & (focus_slot == chop_slot)
    fireworks = archive.fireworks[request.target_boundary]
    ready_play = fireworks[focus_color] == focus_rank
    card_in_hand = archive.card_zone[request.target_boundary] == int(CardZone.HAND)
    card_owner = archive.card_owner_seat[request.target_boundary]
    prompt_identity_domains = literal_owner_identity_domains(
        literal_by_player, card_owner
    )
    source_domains = effective_or_observer_identity_domains(
        effective_identity_by_card,
        archive.observer_identity_mask_by_boundary[
            request.target_boundary, acting_player
        ],
    )
    owner_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    owner_has_unresolved_finesse = jnp.any(
        historical_obligations.valid[:, None]
        & (historical_obligations.kind[:, None] == int(ObligationKind.FINESSE))
        & (historical_obligations.owner_player[:, None] == owner_axis[None, :]),
        axis=0,
    )
    connection_projection = canonical_play_connection_projection(
        focus_identity=focus_identity,
        focus_card_id=focus_card_id,
        giver=acting_player,
        recipient=recipient,
        num_players=archive.num_players,
        fireworks=fireworks,
        hand_card_ids=archive.hand_card_ids[request.target_boundary],
        card_in_hand=card_in_hand,
        card_owner=card_owner,
        card_slot=archive.card_slot[request.target_boundary],
        already_gotten_by_card=already_gotten_by_card,
        prompt_candidate_gotten_by_card=archive.literal_gotten_before[
            request.target_boundary
        ],
        prompt_identity_domains=prompt_identity_domains,
        finesse_identity_domains=source_domains,
        blocked_finesse_owner=owner_has_unresolved_finesse,
    )
    prerequisite_count = connection_projection.prerequisite_count
    prerequisite_identity = connection_projection.prerequisite_identities
    prerequisite_card_ids = connection_projection.prerequisite_card_ids
    finesse_owner = connection_projection.finesse_owner
    waiting_play = connection_projection.waiting_play
    trash_identity_mask = unreachable_identity_mask(
        fireworks, archive.discard_counts[request.target_boundary]
    )
    focus_identity_bits = jnp.left_shift(
        jnp.uint32(1), focus_identity.astype(jnp.uint32)
    )
    remaining_copies = _COPY_COUNTS[focus_identity] - archive.discard_counts[
        request.target_boundary, focus_identity
    ].astype(jnp.uint8)
    critical = remaining_copies == 1
    visible_hands = archive.hand_card_ids[request.target_boundary]
    visible_safe = jnp.clip(visible_hands, 0, MAX_CARDS - 1)
    visible_domains = archive.card_identity_mask[visible_safe]
    visible_to_actor = (visible_hands >= 0) & (
        jnp.arange(archive.hand_card_ids.shape[1], dtype=jnp.int8)[:, None]
        != acting_player
    )
    matching_visible = canonical_visible_copy_matches(
        visible_to_giver=visible_to_actor[None, :, :],
        visible_identity_domains=visible_domains[None, :, :],
        visible_card_ids=visible_hands[None, :, :],
        identity_bits=focus_identity_bits,
        focus_card_id=focus_card_id,
        focus_can_be_identity=archive.card_identity_mask[
            jnp.clip(focus_card_id, 0, MAX_CARDS - 1)
        ]
        & focus_identity_bits
        != 0,
    )
    visible_previously_touched = already_gotten_by_card[visible_safe] & (
        visible_hands >= 0
    )
    ordinary_two_eligible = canonical_two_save_visible_copy_eligibility(
        matching_visible, visible_hands, visible_previously_touched
    )
    save_meanings = canonical_focused_save_meanings(
        focus_on_chop=focus_on_chop,
        clue_is_color=is_color,
        clue_value=clue_value,
        focus_rank=focus_rank,
        focus_ready=ready_play,
        focus_critical=critical,
        focus_trash=trash_identity_mask & focus_identity_bits != 0,
        focus_firework_rank=fireworks[focus_color],
        two_save_visible_copy_eligible=ordinary_two_eligible,
        clue_matches_focus=jnp.where(
            is_color, focus_color == clue_value, focus_rank == clue_value
        ),
    )
    five_save = save_meanings.five_save
    two_save = save_meanings.two_save
    critical_save = save_meanings.critical_save
    prompt_owner_count = connection_projection.prompt_owner_count[:, 0]
    prompt_owner = connection_projection.prompt_owner[:, 0]
    prompt_connection = connection_projection.prompt_connection
    finesse_connection = connection_projection.finesse_connection
    connection_package = prompt_connection | finesse_connection
    waiting_play &= connection_package
    play = ready_play | waiting_play
    peer_meaning = play | five_save | two_save | critical_save
    focus_selector = slot_axis[None, :] == focus_slot[:, None]
    side_new = newly_touched & ~focus_selector
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    identity_ranks = identity_axis % 5
    identity_colors = identity_axis // 5
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    pre_clue_literal_mask = literal_by_player[recipient[:, None], safe_cards]
    candidate_matches_identity = jnp.where(
        is_color[:, None],
        identity_colors[None, :] == clue_value[:, None],
        identity_ranks[None, :] == clue_value[:, None],
    )
    candidate_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(candidate_matches_identity, identity_bits[None, :], jnp.uint32(0)),
        axis=1,
    )
    source_post_clue_identity_mask = source_domains[safe_cards] & jnp.where(
        touched,
        candidate_identity_mask[:, None],
        jnp.bitwise_xor(candidate_identity_mask, jnp.uint32(_FULL_IDENTITY_MASK))[
            :, None
        ],
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=cards.dtype)
    target_card_match = card_valid[:, :, None] & (
        cards[:, :, None] == card_axis[None, None, :]
    )
    target_domains_by_card = jnp.bitwise_or.reduce(
        jnp.where(
            target_card_match, source_post_clue_identity_mask[:, :, None], jnp.uint32(0)
        ),
        axis=1,
    )
    target_card_present = jnp.any(target_card_match, axis=1)
    source_post_clue_domains_by_card = jnp.where(
        target_card_present, target_domains_by_card, source_domains[None, :]
    )
    newly_gotten_by_card = jnp.any(target_card_match & touched[:, :, None], axis=1)
    post_clue_gotten_by_card = already_gotten_by_card[None, :] | newly_gotten_by_card
    duplicate_identity_masks = canonical_gtp_unary_duplicate_identity_masks(
        source_identity_domains=source_post_clue_domains_by_card,
        outer_identity_domains=source_post_clue_domains_by_card,
        card_in_hand=jnp.broadcast_to(
            archive.card_zone[request.target_boundary] == int(CardZone.HAND),
            source_post_clue_domains_by_card.shape,
        ),
        card_owner=archive.card_owner_seat[request.target_boundary],
        already_gotten_after_clue=post_clue_gotten_by_card,
        candidate_card_ids=cards,
        giver=acting_player,
    )
    (
        actual_bad_touch,
        counterfactual_bad_touch_by_slot,
        good_touch_identity_domains,
        bad_touch_identity_domains,
    ) = canonical_gtp_payload(
        candidate_identity_mask=source_post_clue_identity_mask,
        newly_touched=newly_touched,
        duplicate_or_already_gotten_identity_mask=duplicate_identity_masks,
        trash_identity_mask=trash_identity_mask,
    )
    side_future_play = (good_touch_identity_domains != 0) & (
        bad_touch_identity_domains == 0
    )
    focus_bad_touch = jnp.any(focus_selector & counterfactual_bad_touch_by_slot, axis=1)
    literal_recipient_mask = pre_clue_literal_mask
    known_trash = (
        card_valid
        & (literal_recipient_mask != 0)
        & (literal_recipient_mask & ~trash_identity_mask == 0)
    )
    recipient_has_known_trash = jnp.any(known_trash, axis=1)
    focus_newly_touched = jnp.any(focus_selector & newly_touched, axis=1)
    focus_known_trash = jnp.any(focus_selector & known_trash, axis=1)
    focus_already_gotten = already_gotten_by_card[
        jnp.clip(focus_card_id, 0, MAX_CARDS - 1)
    ]
    protective_meaning = (
        ready_play
        | prompt_connection
        | finesse_connection
        | five_save
        | two_save
        | critical_save
    )
    save_principle = canonical_save_principle(
        clue_valid=clue_valid,
        focus_on_chop=focus_on_chop,
        focus_newly_gotten=focus_newly_touched,
        focus_bad_touch=focus_bad_touch,
        focus_already_gotten=focus_already_gotten,
        focus_known_trash=focus_known_trash,
        recipient_has_known_trash=recipient_has_known_trash,
        protective_meaning=protective_meaning,
    )
    tempo = play & ~jnp.any(newly_touched, axis=1) & ~connection_package
    valuable_new = jnp.any(
        newly_touched
        & ~known_trash
        & (focus_selector & peer_meaning[:, None] | side_future_play),
        axis=1,
    )
    mcvp_follow = (valuable_new | connection_package) & ~tempo
    focused_follow = clue_valid & peer_meaning
    focused_violation = clue_valid & ~peer_meaning
    good_touch_follow, good_touch_violation = canonical_gtp(
        clue_valid, actual_bad_touch
    )
    return _project_clue_result(
        request,
        result,
        clue_valid,
        focused_follow,
        focused_violation,
        good_touch_follow,
        good_touch_violation,
        play,
        five_save,
        two_save,
        critical_save,
        ready_play,
        waiting_play,
        prompt_connection,
        finesse_connection,
        save_principle,
        tempo,
        mcvp_follow,
        connection_projection,
        prerequisite_count,
        prerequisite_card_ids,
        prerequisite_identity,
        focus_card_id,
        focus_identity,
        focus_slot,
        prompt_owner,
        finesse_owner,
    )
