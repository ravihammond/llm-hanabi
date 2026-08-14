# H-Group issue #228 module responsibility and dependency map

Generated from immutable branch point c1bb4772f9657738bb0c91b5732467bfe7e7b753. The generator parses the complete module graph, contracts it to PRD domains, audits replay implementation imports, and compares affected files with the branch point.

## Contracted domain DAG

Permitted direction: entrypoint/profiler -> composition -> semantics -> replay. Domains may depend on themselves.

- entrypoint -> composition; entrypoint -> semantics; profiler -> composition; profiler -> semantics; profiler -> replay; composition -> semantics; composition -> replay; semantics -> replay
- Raw module graph: 44 modules, 120 edges, zero cycles.
- Contracted domain graph: zero cycles and zero reverse dependencies.

## Final folder tree

    h_group/
      __init__.py
      _runtime_shapes.py
      _shared_core/__init__.py
      _shared_core/analyzer.py
      _shared_core/clue_availability.py
      _shared_core/connections.py
      _shared_core/hierarchy.py
      _shared_core/history.py
      _shared_core/physical.py
      _shared_core/plan.py
      _shared_core/solver.py
      canonical_semantics.py
      compiler.py
      config.py
      contract.py
      focused_clues.py
      outcomes.py
      physical_semantics.py
      pipeline.py
      profile.py
      profile_protocol.py
      profile_supervisor.py
      profile_worker.py
      profiler/__init__.py
      profiler/catalogue.py
      profiler/inspection.py
      profiler/report.py
      profiler/run.py
      profiler/structured.py
      profiler/terminal.py
      program.py
      replay/__init__.py
      replay/archive.py
      replay/copy_evidence.py
      replay/hand_geometry.py
      replay/limits.py
      replay/normalization.py
      replay/preparation.py
      replay/projection.py
      replay/state.py
      runtime.py
      solver.py
      training.py
      wrapper.py

## Responsibility, interface, source, and disposition

| Final module | PRD domain | Responsibility | Public definitions | Pre-refactor source / disposition | Direct dependencies |
|---|---|---|---|---|---|
| __init__ | entrypoint | Selected-action H-Group training interface. | none | __init__.py; byte-for-byte retained from the branch point | contract, training |
| _runtime_shapes | semantics | Private fixed shapes for the two retained H-Group projections. | RetainedProjection, ProgramTable, TopologyShape, StaticHistoryShape, CompilerShape, CacheShape, RuntimeShape, license_contribution_count, correlated_duplicate_predicate_count, guarded_clue_physical_predicate_set_count, guarded_clue_action_license_count, conditional_geometry_action_license_count, root_action_license_count, selected_action_license_count, standard_topology_shape, retained_runtime_shape | _runtime_shapes.py; boundary-owner edit in #228 | contract |
| _shared_core | semantics | Private shared H-Group analyzer used by retained workflow projections. | none | _shared_core/__init__.py; byte-for-byte retained from the branch point | none |
| _shared_core.analyzer | semantics | Analyze migrated current actions through both retained projections. | is_early_game, CurrentActionFacts, ProfiledClassification, HierarchyWork, CatalogueProjection, analyze_selected_semantics, project_selected_follow_violation, project_profiler_catalogue | _shared_core/analyzer.py; boundary-owner edit in #228 | _shared_core.clue_availability, _shared_core.connections, _shared_core.hierarchy, _shared_core.physical, _shared_core.plan, _shared_core.solver, contract, replay |
| _shared_core.clue_availability | semantics | Classify sibling clue availability needed by selected Early Game. | direct_qualifying_clue_remains | _shared_core/clue_availability.py; boundary-owner edit in #228 | _shared_core.connections, canonical_semantics, contract, focused_clues, replay |
| _shared_core.connections | semantics | Compile exact Play Connection and live response-state semantics. | PromptConnectionPlan, finesse_qualifying_owner_mask, select_finesse_owner, effective_gotten, successful_play_identity_outcome, current_obligation_candidate_card_ids, compile_prompt_connections | _shared_core/connections.py; byte-for-byte retained from the branch point | contract |
| _shared_core.hierarchy | semantics | Sole Follow/Violation hierarchy reduction for shared H-Group semantics. | HierarchyResult, reduce_hierarchy, project_action_hierarchy | _shared_core/hierarchy.py; byte-for-byte retained from the branch point | contract |
| _shared_core.history | semantics | Resolve accepted historical meanings and Mistaken Action dependencies. | HistoricalSourceDependencies, resolve_mistaken_actions | _shared_core/history.py; byte-for-byte retained from the branch point | contract, program, replay.projection, solver |
| _shared_core.physical | semantics | Canonical observer-relative physical identity domains and multiplicities. | CardinalityRelations, PhysicalDomains, physical_domains_from_boundary, matching_feasible, matching_solution, copy_supported_identity_membership | _shared_core/physical.py; boundary-owner edit in #228 | contract, replay |
| _shared_core.plan | semantics | Lower one literal-history candidate into the private shared ``SolverPlan``. | ConventionApplicationProgram, MeaningConstraints, ExecutionSlices, SolverPlan, compile_action | _shared_core/plan.py; boundary-owner edit in #228 | _shared_core.physical, contract, replay |
| _shared_core.solver | semantics | Fold exact physical worlds for the Boundary-0 tracer. | WorldFold, TrainingWorldFold, fold_training_worlds, fold_profiler_worlds | _shared_core/solver.py; boundary-owner edit in #228 | _shared_core.physical, _shared_core.plan, contract, replay |
| canonical_semantics | semantics | Canonical, phase-independent H-Group semantic predicates. | canonical_gtp, canonical_gtp_identity_domain, CanonicalFocusedSaveMeanings, CanonicalGTPDuplicateProjection, CanonicalSignedDNF, CanonicalSignedDNFTruth, CanonicalFinesseUniquenessProjection, CanonicalTwoSaveVisibleCopyProjection, canonical_clue_identity_bits, canonical_gtp_unary_duplicate_identity_masks, canonical_gtp_duplicate_projection, canonical_gtp_payload, canonical_signed_dnf_truth, useful_later_identity_mask, canonical_trash_identity_mask, known_duplicate_trash_identity_mask, canonical_hidden_source_finesse_uniqueness, canonical_two_save_eligible, canonical_two_save_visible_copy_eligibility, canonical_two_save_visible_copy_dnf, canonical_focused_save_meanings, canonical_visible_copy_matches, canonical_save_principle | canonical_semantics.py; byte-for-byte retained from the branch point | contract, focused_clues, replay.projection |
| compiler | semantics | Chronological observer-relative knowledge compilation for the HSM. | CanonicalPlayConnectionProjection, HistoricalSemanticTimeline, HistoricalSourceFacts, HistoricalBoundaryProjection, HistoricalSemanticTape, HistoricalSemanticReplay, ProjectedBaseKnowledge, ChronologicalKnowledgeCompilation, SelectedKnowledgeProjection, SelectedActionSemantics, select_action_semantics, CompiledSemanticRootIndex, CompiledMultiRootSemantics, CompiledCluePhysicalSemantics, compile_chronological_knowledge, compile_multi_root_semantics, ActionLicenseOpportunities, CluePhysicalSemanticOpportunities, GuardedClueLicenseOpportunities, CorrelatedGoodTouchDuplicateOpportunities, RootActionLicenseOpportunities, PackedActionLicenses, GuardedSemanticRowReferences, GuardedResultSemanticReferences, ConditionalEffectiveGeometry, project_compiled_knowledge, project_profiled_catalogue_knowledge, project_modeled_self_beliefs | compiler.py; byte-for-byte retained from the branch point | _runtime_shapes, _shared_core.connections, _shared_core.history, canonical_semantics, contract, focused_clues, physical_semantics, program, replay.preparation, replay.projection, replay.state, solver |
| config | semantics | Static semantic-option configuration for the canonical HSM. | mcvp_enabled_from_config | config.py; byte-for-byte retained from the branch point | none |
| contract | semantics | Numeric, fixed-shape public contract for the canonical HSM. | SelectedActionMode, FollowViolation, Classifier, FocusedMeaning, EvidenceFlag, HSMProfileCounter, HSMApplicationRule, HSMApplicationMeaning, HSMApplicationSubjectKind, ObligationKind, HSMEvaluationFailureCategory, HSMEvaluationPhase, HSMSemanticCoordinateKind, CardNotes, ModeledSelfBeliefs, PlayConnections, Obligations, ActionClassification, MistakenActions, SolverDiagnostics, CapacityDiagnostics, HSMProfileProgramStatistics, HSMProfileSearchStatistics, HSMProfileDecisionLedger, HSMProfileGameState, HSMProfileTelemetry, HSMResult, HSMUnsatisfiableCore, HSMEvaluationFailure, HSMProfiledCatalogueComputation, empty_hsm_result, empty_hsm_profile_telemetry | contract.py; byte-for-byte retained from the branch point | none |
| focused_clues | semantics | Retained Level-1 Finesse geometry and replay-owned focus consumers. | select_finesse_position_slot | focused_clues.py; boundary-owner edit in #228 | contract, replay |
| outcomes | semantics | Publication policy for exact profiler outcomes. | profiled_catalogue_status | outcomes.py; boundary-owner edit in #228 | contract, replay |
| physical_semantics | semantics | Compiler-internal packing for canonical physical semantic predicates. | PhysicalPredicateSetOpportunities, PackedPhysicalPredicateSets, pack_physical_predicate_sets | physical_semantics.py; byte-for-byte retained from the branch point | canonical_semantics, contract, program |
| pipeline | semantics | Pure selected-action and profiler composition. | HSMNamedRegion, evaluate_profiled_catalogue_jax, evaluate_selected_action_jax | pipeline.py; boundary-owner edit in #228 | _runtime_shapes, _shared_core.analyzer, compiler, contract, outcomes, program, replay |
| profile | profiler | Compose the installed one-game read-only-boundary profiler command. | parse_profile_args, main | profile.py; boundary-owner edit in #228 | profile_supervisor, profiler.run, profiler.terminal |
| profile_protocol | profiler | Define the private bounded wire contract for the profiler worker. | ProtocolFrameKind, ProfileWorkerPhase, ProfileWorkerFailureKind, encode_frame, decode_header, decode_payload | profile_protocol.py; byte-for-byte retained from the branch point | none |
| profile_supervisor | profiler | Process-tree supervision and structured protocol for HSM Profiler Runs. | ProfilePhaseObservation, ProfileSupervisorEvidence, SupervisedProfileRun, supervise_profile_worker | profile_supervisor.py; byte-for-byte retained from the branch point | profile_protocol |
| profile_worker | profiler | Worker entry point for one canonical HSM Profiler Run. | encode_profile_config, decode_profile_config, main | profile_worker.py; boundary-owner edit in #228 | profile_protocol |
| profiler | profiler | Private installed-profiler implementation ownership. | none | private profiler domain package extracted from profile.py | none |
| profiler.catalogue | profiler | Build profiler-owned action, belief, and calculation catalogue rows. | none | action, belief, and work explanation projection extracted from profile.py | contract, program |
| profiler.inspection | profiler | Replay preset authority history and inspect one unchanged boundary. | run_profile | authority replay and unchanged-boundary inspection extracted from profile.py | contract, profile_protocol, profiler.catalogue, profiler.report, profiler.run, profiler.structured, replay, runtime |
| profiler.report | profiler | Project synchronized profiler data into one human-readable report. | none | human-readable report projection extracted from profile.py | contract, profiler.catalogue, profiler.run |
| profiler.run | profiler | Own one profiler run's validated coordinates and worker outcome. | ProfileConfig, ProfileRun | run configuration and worker outcome extracted from profile.py | _runtime_shapes, profile_protocol, profile_supervisor |
| profiler.structured | profiler | Project synchronized profiler data into the versioned structured report. | none | versioned structured projection extracted from profile.py | contract, profiler.catalogue, profiler.report, profiler.run |
| profiler.terminal | profiler | Present one supervised profiler result in text or terminal form. | none | terminal presentation extracted from profile.py | profile_protocol, profiler.run, profiler.structured |
| program | semantics | Typed fixed-shape Guarded Temporal Constraint Program schemas. | DecisionKind, KnowledgeFrameKind, KnowledgeQueryKind, WitnessKind, ProgressState, LicenseKind, PhysicalPredicatePolarity, PredicateFormulaKind, OutputKind, DecisionTable, GuardTable, KnowledgeFrameTable, IdentityRestrictionTable, KnowledgeQueryTable, CardinalityTable, FocusedInterpretationTable, PlayConnectionTable, PlayPrerequisiteTable, WitnessTable, ObligationTable, ProgressTable, ActionLicenseTable, SourceTable, EvidenceAvailabilityTable, ProvenanceTable, OutputContributionTable, PhysicalPredicateSetTable, PredicateFormulaTable, GuardedTemporalConstraintProgram, empty_constraint_program | program.py; byte-for-byte retained from the branch point | _runtime_shapes, contract |
| replay | replay | Canonical chronology-to-observer-semantics boundary. | HGroupLaneState, HGroupAdvanceResult, StableCardLocation, CanonicalReplay | replay/__init__.py; boundary-owner edit in #228 | replay.archive, replay.hand_geometry, replay.limits, replay.normalization, replay.preparation, replay.projection, replay.state |
| replay.archive | replay | Deterministic physical replay spine for one HSM Archive Generation. | ArchiveReplay | replay/archive.py; boundary-owner edit in #228 | replay.hand_geometry, replay.limits, replay.state |
| replay.copy_evidence | replay | Prepare public copy multiplicity and reachability evidence. | unreachable_identity_mask, known_duplicate_identity_mask | replay preparation extracted from pre-refactor canonical_semantics.py | replay.limits, replay.projection |
| replay.hand_geometry | replay | Own observer-relative HSM Hand Slot and literal clue-focus geometry. | select_chop_slot, select_focus_slot | replay preparation extracted from pre-refactor focused_clues.py | replay.limits |
| replay.limits | replay | Fixed Standard Hanabi replay and authority limits. | none | replay-owned fixed schemas extracted from pre-refactor contract.py | none |
| replay.normalization | replay | Normalize supported JAXMARL authority inputs into canonical replay facts. | boundary_zero_from_jaxmarl_state, JAXMARLHSMAdapter, canonical_transition_from_action_id | replay/normalization.py; boundary-owner edit in #228 | replay.archive, replay.limits, replay.state |
| replay.preparation | replay | Prepare observer-relative replay inputs for shared H-Group semantics. | PreparedActorBoundaries, PreparedReplayBoundary, prepare_observer_boundary, remaining_identity_counts | replay/preparation.py; boundary-owner edit in #228 | replay.copy_evidence, replay.limits, replay.projection, replay.state |
| replay.projection | replay | Build Observer Replay Projections and Observer-Legal Evidence domains. | HSMEvaluationRequest, ObserverReplayProjection, observer_identity_domains, build_observer_projection | replay/projection.py; boundary-owner edit in #228 | replay.limits, replay.state |
| replay.state | replay | Own Archive Generation identity and immutable replay-state schemas. | generation_id_from_game_seed_key, CardZone, ActionKind, BoundaryZeroGame, CanonicalTransition, GroundedRepair, ReplayBoundaryRef, ReplayBoundaryState, HSMArchiveState | replay/state.py; byte-for-byte retained from the branch point | none |
| runtime | composition | Composition of canonical replay with the two supported H-Group runtimes. | initialize_h_group_lane, initialize_h_group_lane_from_authority, evaluate_h_group_selected_action, evaluate_h_group_profiled_catalogue, advance_h_group_lane, project_h_group_legal_actions, h_group_generation_id, h_group_constraint_info, admit_h_group_repair | runtime.py; boundary-owner edit in #228 | _runtime_shapes, contract, pipeline, replay |
| solver | semantics | Exact fixed-shape identity feasibility for compiled HSM programs. | GuardStatus, SolverState, KnowledgeQueryCache, SelectedCompletedStateIndex, ExactSemanticProgram, KnowledgeWorkCounts, empty_knowledge_work_counts, MultiRootExactSummary, DepthFirstSearchState, FrameSolution, KnowledgeFrameCache, CardinalityCache, KnowledgeWorkCache, ExactSolveResult, SchedulerDiagnostics, ExactSelectedSolveResult, knowledge_work_counts, add_knowledge_work_counts, empty_knowledge_query_cache, empty_knowledge_frame_cache, knowledge_frame_cache_lookup, knowledge_frame_cache_store, empty_cardinality_cache, cardinality_cache_lookup, cardinality_cache_store, empty_knowledge_work_cache, query_cache_lookup, query_cache_store, initialize_solver_state, narrow_decision, enforce_copy_feasibility, physical_predicate_set_truth, PredicateFormulaTruth, predicate_formula_truth, solve_knowledge_frame, solve_knowledge_queries, profile_decision_coordinates, solve_exact_catalogue_program, solve_exact_selected_program, solve_exact_multi_root | solver.py; byte-for-byte retained from the branch point | _shared_core.hierarchy, contract, program |
| training | entrypoint | Minimal selected-action training ownership. | HGroupRuntime | training.py; byte-for-byte retained from the branch point | none |
| wrapper | entrypoint | Canonical HSM environment boundary for compiled environment rollouts. | HGroupWrapperState, HGroupWrapper | wrapper.py; boundary-owner edit in #228 | runtime |

## Enforced ownership conclusions

- Both supported runtime functions call CanonicalReplay.prepare exactly once. Installed-command parity is separately proven behaviorally.
- Every cross-owner private replay implementation import is rejected. Semantic owner-qualified schema imports must be published by the durable replay interface; profiler and composition consumers depend on that interface directly.
- No compatibility, live-debug, synthetic-history, or forwarding adapter survives.
- No changed module adds a generic result/context/state carrier. The pre-refactor contract.HSMResult is byte-for-byte unchanged and remains assigned to projection ticket #236.
- Affected function bodies have no AST-equivalent duplicates and affected non-package modules are not forwarding-only.
- Package exports remain exactly FollowViolation and HGroupRuntime; CanonicalReplay is the small durable replay contract.
