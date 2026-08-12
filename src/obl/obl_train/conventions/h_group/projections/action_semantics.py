"""Compose the action-local projection phases used by both H-Group workflows.

The module exposes one package-internal projection interface. Cohesive row and
solve phases live in sibling owners and exchange named semantic coordinates.
"""

from __future__ import annotations


from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp


from ..replay.projection import (
    HSMEvaluationRequest,
    ObserverReplayProjection,
)


from ..replay.limits import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)


from ..rules.meaning import (
    NUM_FOCUSED_MEANINGS,
    Classifier,
    EvidenceFlag,
    FocusedMeaning,
    HSMApplicationMeaning,
    HSMApplicationRule,
    HSMApplicationSubjectKind,
)

from .semantic import (
    HSMResult,
    empty_hsm_result,
)

from ..solver.capacities import license_contribution_count

if TYPE_CHECKING:
    from ..solver.capacities import RuntimeShape
from ..solver.program import (
    DecisionKind,
    KnowledgeFrameKind,
    OutputKind,
    ProgressState,
    WitnessKind,
)


from ..solver.work import (
    DEFAULT_COMPLETED_STATE_CAPACITY,
    DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
)


from ..solver.catalogue import (
    solve_exact_catalogue_program,
    solve_exact_selected_program,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from ..history.card_notes import project_observer_card_notes
from ..history.source_projection import empty_historical_semantic_timeline
from .work import (
    merge_knowledge_work_diagnostics,
    scheduler_knowledge_work_counts,
)
from ..solver.action_licenses import compact_action_licenses
from ..solver.license_opportunities import (
    ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
    TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT,
)
from ..rules.relationships.conditional import (
    append_conditional_geometry_action_licenses,
    append_conditional_ready_focus_connections,
)
from ..rules.relationships.guarded import (
    append_guarded_finesse_relationships,
    conditional_effective_geometry,
    mask_invalid_projected_rows,
)
from ..rules.relationships.projection import (
    HistoricalSemanticReplay,
    historical_side_good_touch_identity_masks,
    pad_profile_decision_axis,
)
from ..solver.knowledge_plan import (
    CompiledMultiRootSemantics,
    knowledge_frame_id,
)
from ..solver.source_formulas import attach_source_linked_predicate_formulas

from .action_context import (
    compact_projected_action_licenses,
    prepare_action_semantic_context,
    solve_projected_action_semantics,
)
from .output_rows import (
    build_output_semantic_metadata,
    build_output_semantic_references,
    pack_output_contribution_rows,
    prepare_output_semantic_context,
)
from .relationship_rows import pack_projected_relationship_rows


def aggregate_projected_action_semantics(
    compiled: CompiledMultiRootSemantics,
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    historical_replay: HistoricalSemanticReplay | None,
    *,
    disabled_source_transitions: jnp.ndarray,
    catalogue_actions: bool = False,
    selected_action_id: jnp.ndarray | None = None,
    selected_license_capacity: int | None = None,
    selected_physical_predicate_width: int | None = None,
    merge_cache_capacity: int = DEFAULT_COMPLETED_STATE_CAPACITY,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
) -> HSMResult:
    """Run projected action meaning through the shared exact reducers.

    The chronological compiler has already solved physical and counterfactual
    frames. This compact program contains only the semantic contributions for
    the selected replay coordinate, so final reduction cannot enumerate
    hypothetical clue combinations a second time.
    """

    (
        program,
        represented_decision_count,
        represented_query_count,
        acting_player,
        exact_frame_id,
        classification,
        safe_target_root_id,
        result,
        guarded_result_references,
        focused_meaning_valid,
        focused_meaning_physical_card_id,
        focused_meaning_identity_mask,
        hindsight_target,
        focused_meaning_source_transition,
        focused_meaning_provenance_id,
        source_axis,
        source_by_transition,
        predicate_formulas_within_capacity,
        decisions,
        identity_decision_count,
        sources,
        target_license_rows,
        compact_selected_action,
        licenses,
        connection_source_ids,
        obligation_source_ids,
        connection_guard_ids,
        obligation_connection_match,
        obligation_guard_ids,
    ) = prepare_action_semantic_context(
        compiled,
        archive,
        request,
        result,
        historical_replay,
        disabled_source_transitions,
        catalogue_actions,
        selected_license_capacity,
        selected_physical_predicate_width,
    )

    (
        action_guard_ids,
        result_connection_to_typed,
        result_obligation_to_typed,
        typed_relations_within_capacity,
        decisions,
        represented_decision_count,
        program,
    ) = pack_projected_relationship_rows(
        request,
        result,
        program,
        represented_decision_count,
        guarded_result_references,
        decisions,
        identity_decision_count,
        connection_source_ids,
        connection_guard_ids,
        obligation_connection_match,
    )

    (
        selected_result,
        license_capacity,
        license_count,
    ) = compact_projected_action_licenses(
        compiled,
        request,
        result,
        selected_action_id,
        selected_license_capacity,
        selected_physical_predicate_width,
        merge_cache_capacity,
        knowledge_cache_capacity,
        knowledge_queries_enabled,
        program,
        represented_query_count,
        acting_player,
        exact_frame_id,
        classification,
        hindsight_target,
        predicate_formulas_within_capacity,
        decisions,
        sources,
        target_license_rows,
        compact_selected_action,
        licenses,
        typed_relations_within_capacity,
    )
    if compact_selected_action:
        return selected_result

    (
        result,
        note_masks,
        note_fields,
        note_slots,
        note_output_valid,
        side_contribution_source_transition,
        side_contribution_valid,
        side_contribution_masks,
        side_note_slots,
        side_contribution_cards,
        side_contribution_source_ids,
        side_contribution_provenance_ids,
        note_source_transitions,
        note_source_ids,
        note_provenance_ids,
        note_physical_cards,
        note_slot_by_card,
        focused_meaning_note_field,
        connection_rows,
        prerequisite_rows,
        connection_focus_valid,
        prerequisite_output_valid,
        obligation_rows,
        candidate_rows,
        obligation_focus_valid,
        candidate_output_valid,
        focused_actions,
        focused_fields,
        evidence_actions,
        evidence_fields,
        target_guarded_semantics,
        guarded_output_valid,
        guarded_action_id,
        guarded_output_is_meaning,
        guarded_output_kind,
        guarded_output_auxiliary,
        guarded_output_identity_mask,
        guarded_output_set_id,
        guarded_output_connection_id,
    ) = prepare_output_semantic_context(
        compiled,
        archive,
        request,
        result,
        historical_replay,
        disabled_source_transitions,
        classification,
        safe_target_root_id,
        guarded_result_references,
        source_axis,
        source_by_transition,
        result_connection_to_typed,
    )

    (
        output_valid_opportunities,
        output_kind_opportunities,
        output_target_opportunities,
        output_auxiliary_opportunities,
        output_mask_opportunities,
        output_source_transition_opportunities,
        output_rule_opportunities,
        output_meaning_opportunities,
        output_subject_kind_opportunities,
    ) = build_output_semantic_metadata(
        request,
        result,
        classification,
        focused_meaning_valid,
        focused_meaning_identity_mask,
        focused_meaning_source_transition,
        note_masks,
        note_fields,
        note_slots,
        note_output_valid,
        side_contribution_source_transition,
        side_contribution_valid,
        side_contribution_masks,
        side_note_slots,
        note_source_transitions,
        connection_rows,
        prerequisite_rows,
        connection_focus_valid,
        prerequisite_output_valid,
        obligation_rows,
        candidate_rows,
        obligation_focus_valid,
        candidate_output_valid,
        focused_actions,
        focused_fields,
        evidence_actions,
        evidence_fields,
        guarded_output_valid,
        guarded_action_id,
        guarded_output_is_meaning,
        guarded_output_kind,
        guarded_output_auxiliary,
        guarded_output_identity_mask,
    )

    (
        output_subject_opportunities,
        output_physical_card_opportunities,
        output_provenance_opportunities,
        output_source_opportunities,
        output_guard_opportunities,
        output_connection_opportunities,
        output_predicate_set_count_opportunities,
        output_predicate_set_id_opportunities,
        output_predicate_set_expected_opportunities,
        output_formula_id_opportunities,
        output_formula_expected_opportunities,
        output_historical_actor_opportunities,
    ) = build_output_semantic_references(
        archive,
        request,
        result,
        classification,
        guarded_result_references,
        focused_meaning_physical_card_id,
        focused_meaning_provenance_id,
        connection_source_ids,
        obligation_source_ids,
        connection_guard_ids,
        obligation_guard_ids,
        action_guard_ids,
        result_connection_to_typed,
        result_obligation_to_typed,
        note_masks,
        note_slots,
        side_contribution_masks,
        side_contribution_cards,
        side_contribution_source_ids,
        side_contribution_provenance_ids,
        note_source_ids,
        note_provenance_ids,
        note_physical_cards,
        focused_actions,
        evidence_actions,
        target_guarded_semantics,
        guarded_output_valid,
        guarded_action_id,
        guarded_output_is_meaning,
        guarded_output_set_id,
        guarded_output_connection_id,
        output_source_transition_opportunities,
    )

    output_capacity, output_count, output_valid, outputs = (
        pack_output_contribution_rows(
            archive,
            request,
            program,
            hindsight_target,
            identity_decision_count,
            output_valid_opportunities,
            output_kind_opportunities,
            output_target_opportunities,
            output_auxiliary_opportunities,
            output_mask_opportunities,
            output_source_transition_opportunities,
            output_rule_opportunities,
            output_meaning_opportunities,
            output_subject_kind_opportunities,
            output_subject_opportunities,
            output_physical_card_opportunities,
            output_provenance_opportunities,
            output_source_opportunities,
            output_guard_opportunities,
            output_connection_opportunities,
            output_predicate_set_count_opportunities,
            output_predicate_set_id_opportunities,
            output_predicate_set_expected_opportunities,
            output_formula_id_opportunities,
            output_formula_expected_opportunities,
            output_historical_actor_opportunities,
        )
    )

    projected_result = solve_projected_action_semantics(
        request,
        result,
        catalogue_actions,
        merge_cache_capacity,
        knowledge_cache_capacity,
        program,
        represented_decision_count,
        represented_query_count,
        exact_frame_id,
        classification,
        predicate_formulas_within_capacity,
        decisions,
        sources,
        licenses,
        typed_relations_within_capacity,
        license_capacity,
        license_count,
        note_masks,
        note_slot_by_card,
        focused_meaning_note_field,
        output_capacity,
        output_count,
        output_valid,
        outputs,
    )
    return projected_result
