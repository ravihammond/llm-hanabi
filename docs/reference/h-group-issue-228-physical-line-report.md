# H-Group issue #228 physical line report

Generated from immutable branch point c1bb4772f9657738bb0c91b5732467bfe7e7b753 and failed-review fixed point 74eb83d36d998c4bdb6649c576dee10a21dc597b. Affected files are final handwritten production files whose AST differs beyond imports. Consumers changed only to replace a private replay path with the durable interface are separately enumerated and proven to have no implementation change. Blank lines, comments, decorators, and docstrings are counted; tests, generated reports, and vendored files are excluded.

Hard gates: every affected file is at most 1,000 physical lines; every function or method is at most 300; every callable over 200 has an explicit cohesion review.

## Affected file summary

| File | Physical lines | Largest callable | Callable lines |
|---|---:|---|---:|
| _runtime_shapes.py | 471 | retained_runtime_shape | 32 |
| _shared_core/analyzer.py | 691 | _classify_action | 141 |
| _shared_core/clue_availability.py | 271 | direct_qualifying_clue_remains | 236 |
| _shared_core/physical.py | 300 | _matching_reachability | 75 |
| _shared_core/plan.py | 171 | compile_action | 73 |
| _shared_core/solver.py | 549 | _fold_feasible_worlds | 248 |
| focused_clues.py | 30 | select_finesse_position_slot | 17 |
| outcomes.py | 138 | _unsatisfiable_core | 49 |
| pipeline.py | 620 | _profile_telemetry_from_result | 277 |
| profile.py | 281 | parse_profile_args | 126 |
| profile_worker.py | 181 | main | 109 |
| profiler/__init__.py | 1 | none | 0 |
| profiler/catalogue.py | 599 | _action_calculation_rows | 104 |
| profiler/inspection.py | 627 | run_profile | 282 |
| profiler/report.py | 390 | _format_production_failure_report | 124 |
| profiler/run.py | 128 | __post_init__ | 54 |
| profiler/structured.py | 312 | _profile_structured_result | 187 |
| profiler/terminal.py | 409 | _format_supervision_summary | 90 |
| replay/__init__.py | 397 | advance_with_reset | 37 |
| replay/archive.py | 916 | initialize_archive | 233 |
| replay/copy_evidence.py | 107 | known_duplicate_identity_mask | 46 |
| replay/hand_geometry.py | 72 | select_focus_slot | 41 |
| replay/limits.py | 16 | none | 0 |
| replay/normalization.py | 276 | boundary_zero_from_jaxmarl_state | 66 |
| replay/preparation.py | 378 | _prepare_projected_boundary | 183 |
| replay/projection.py | 360 | build_observer_projection | 131 |
| runtime.py | 272 | evaluate_h_group_profiled_catalogue | 57 |
| wrapper.py | 197 | step | 98 |

## Boundary-only dependency rewires

These complete files differ from the branch point only in import declarations; their function and method ASTs are unchanged.

| Consumer file | Physical lines | Changed functions or methods |
|---|---:|---|
| _shared_core/history.py | 263 | none |
| canonical_semantics.py | 1098 | none |
| compiler.py | 10425 | none |
| contract.py | 1121 | none |

## Explicit cohesion reviews for callables over 200 lines

| File and callable | Lines | Review |
|---|---:|---|
| _shared_core/clue_availability.py:direct_qualifying_clue_remains | 236 | Owns one action-vector projection of authority-legal sibling clues from the prepared boundary. Focus, direct Save, Prompt/Finesse connection, and Tempo exclusion share the same counterfactual action axis; splitting them would duplicate or expose a partially classified clue carrier. |
| _shared_core/solver.py:_fold_feasible_worlds | 248 | Owns the bounded streaming fold over the two semantic query branches. The nested branch solver, witness reduction, and training/profiler result split share one JAX loop state; extracting them would expose that private state or create a shallow orchestration constellation. |
| pipeline.py:_profile_telemetry_from_result | 277 | Owns the single projection from an exact catalogue result to installed-profiler telemetry. Decision coordinates and counter derivation are already extracted; the remaining fields share one synchronized result and splitting them would create shallow partial telemetry builders. |
| profiler/inspection.py:run_profile | 282 | Owns the installed worker's single lifecycle from authority reset through two separately compiled dispatches and one failure-atomic report result. Replay scanning, boundary inspection, report projection, and structured projection are already cohesive extracted owners; splitting the remaining phase sequence would expose partially synchronized device state. |
| replay/archive.py:_record_card_jax | 208 | Owns the atomic play/discard transition: hand compaction, Stable Card Registry allocation, public piles, terminal counters, and observer memory must commit as one archive replacement. Its local calculations do not define reusable interfaces and remain below the hard maximum. |
| replay/archive.py:initialize_archive | 233 | Owns the one-time construction of every canonical replay array from authority-normalized initial state. The fields form one immutable archive invariant and decomposition would require a partial archive that is not a valid replay value. |

## Complete affected callable report

| File | Start | Function or method | Physical lines |
|---|---:|---|---:|
| _runtime_shapes.py | 303 | license_contribution_count | 11 |
| _runtime_shapes.py | 316 | correlated_duplicate_predicate_count | 21 |
| _runtime_shapes.py | 339 | guarded_clue_physical_predicate_set_count | 11 |
| _runtime_shapes.py | 352 | guarded_clue_action_license_count | 11 |
| _runtime_shapes.py | 365 | conditional_geometry_action_license_count | 11 |
| _runtime_shapes.py | 378 | root_action_license_count | 16 |
| _runtime_shapes.py | 396 | selected_action_license_count | 15 |
| _runtime_shapes.py | 413 | standard_topology_shape | 24 |
| _runtime_shapes.py | 440 | retained_runtime_shape | 32 |
| _shared_core/analyzer.py | 53 | _known_trash | 12 |
| _shared_core/analyzer.py | 67 | is_early_game | 60 |
| _shared_core/analyzer.py | 79 | classify_prior | 41 |
| _shared_core/analyzer.py | 82 | classify_discard | 28 |
| _shared_core/analyzer.py | 201 | _ready_play_slot | 63 |
| _shared_core/analyzer.py | 266 | _classify_action | 141 |
| _shared_core/analyzer.py | 409 | analyze_selected_semantics | 32 |
| _shared_core/analyzer.py | 443 | _analyze_profiler_action | 67 |
| _shared_core/analyzer.py | 512 | _project_current_action_facts | 63 |
| _shared_core/analyzer.py | 577 | _current_action_rule_rows | 16 |
| _shared_core/analyzer.py | 595 | project_selected_follow_violation | 45 |
| _shared_core/analyzer.py | 642 | project_profiler_catalogue | 50 |
| _shared_core/clue_availability.py | 36 | direct_qualifying_clue_remains | 236 |
| _shared_core/physical.py | 63 | physical_domains_from_boundary | 34 |
| _shared_core/physical.py | 99 | _matching_reachability | 75 |
| _shared_core/physical.py | 143 | assign_identity | 18 |
| _shared_core/physical.py | 176 | matching_feasible | 22 |
| _shared_core/physical.py | 200 | matching_solution | 61 |
| _shared_core/physical.py | 228 | recover_identity | 25 |
| _shared_core/physical.py | 263 | copy_supported_identity_membership | 38 |
| _shared_core/physical.py | 282 | support_cell | 17 |
| _shared_core/physical.py | 285 | support_identity | 12 |
| _shared_core/plan.py | 99 | compile_action | 73 |
| _shared_core/solver.py | 71 | _propagate_cardinalities | 99 |
| _shared_core/solver.py | 101 | condition | 5 |
| _shared_core/solver.py | 107 | body | 51 |
| _shared_core/solver.py | 172 | _supported_identity_membership | 59 |
| _shared_core/solver.py | 194 | support_cell | 27 |
| _shared_core/solver.py | 199 | support_identity | 20 |
| _shared_core/solver.py | 233 | _select_mrv_query | 41 |
| _shared_core/solver.py | 276 | _fold_feasible_worlds | 248 |
| _shared_core/solver.py | 315 | visit_choice | 120 |
| _shared_core/solver.py | 375 | solve_branch | 28 |
| _shared_core/solver.py | 447 | continue_training | 9 |
| _shared_core/solver.py | 457 | fold_choice | 5 |
| _shared_core/solver.py | 465 | scan_choice | 7 |
| _shared_core/solver.py | 526 | fold_training_worlds | 11 |
| _shared_core/solver.py | 539 | fold_profiler_worlds | 11 |
| focused_clues.py | 14 | select_finesse_position_slot | 17 |
| outcomes.py | 19 | _topology_id_from_action_count | 19 |
| outcomes.py | 40 | _unsatisfiable_core | 49 |
| outcomes.py | 91 | profiled_catalogue_status | 48 |
| pipeline.py | 53 | _compile_chronological_knowledge | 16 |
| pipeline.py | 71 | _compile_multi_root_semantics | 30 |
| pipeline.py | 103 | _solve_and_project_selected_action | 45 |
| pipeline.py | 150 | _solve_and_project_profiled_catalogue | 67 |
| pipeline.py | 219 | _profile_telemetry_from_result | 277 |
| pipeline.py | 498 | evaluate_profiled_catalogue_jax | 44 |
| pipeline.py | 544 | _evaluate_selected_action_computation_jax | 50 |
| pipeline.py | 596 | evaluate_selected_action_jax | 25 |
| profile.py | 27 | _non_negative | 5 |
| profile.py | 34 | _positive_float | 5 |
| profile.py | 41 | _preset_actions | 11 |
| profile.py | 54 | parse_profile_args | 126 |
| profile.py | 182 | _profile_worker_command | 11 |
| profile.py | 194 | main | 88 |
| profile_worker.py | 21 | encode_profile_config | 18 |
| profile_worker.py | 41 | decode_profile_config | 26 |
| profile_worker.py | 69 | main | 109 |
| profiler/catalogue.py | 19 | _render_seconds | 2 |
| profiler/catalogue.py | 68 | _identity_possibilities | 9 |
| profiler/catalogue.py | 79 | _action_description | 41 |
| profiler/catalogue.py | 122 | _action_catalogue_rows | 46 |
| profiler/catalogue.py | 170 | _canonical_action_ids | 24 |
| profiler/catalogue.py | 196 | _action_calculation_rows | 104 |
| profiler/catalogue.py | 207 | glyph | 2 |
| profiler/catalogue.py | 302 | _format_decision_ledger | 99 |
| profiler/catalogue.py | 325 | ordinal_reference | 2 |
| profiler/catalogue.py | 403 | _card_belief_rows | 46 |
| profiler/catalogue.py | 451 | _rate_record | 8 |
| profiler/catalogue.py | 461 | _profile_rate_records | 26 |
| profiler/catalogue.py | 489 | _format_rate | 8 |
| profiler/catalogue.py | 499 | _technical_telemetry_rows | 101 |
| profiler/inspection.py | 67 | _initialize_profile_environment | 21 |
| profiler/inspection.py | 90 | _acting_legal_actions | 18 |
| profiler/inspection.py | 110 | _make_replay_scan | 96 |
| profiler/inspection.py | 122 | replay_one | 74 |
| profiler/inspection.py | 140 | advance | 31 |
| profiler/inspection.py | 172 | skip | 17 |
| profiler/inspection.py | 197 | replay_scan | 7 |
| profiler/inspection.py | 208 | _make_boundary_inspection | 82 |
| profiler/inspection.py | 234 | evaluate_boundary | 28 |
| profiler/inspection.py | 263 | reject_boundary | 13 |
| profiler/inspection.py | 277 | inspect_boundary | 11 |
| profiler/inspection.py | 291 | _host_snapshot_bytes | 4 |
| profiler/inspection.py | 297 | _finish_failure | 47 |
| profiler/inspection.py | 346 | run_profile | 282 |
| profiler/report.py | 44 | label | 7 |
| profiler/report.py | 69 | _format_production_success_report | 121 |
| profiler/report.py | 192 | _format_production_failure_report | 124 |
| profiler/report.py | 318 | _compact_authority_game_rows | 21 |
| profiler/report.py | 341 | _authority_hand_snapshot | 27 |
| profiler/report.py | 370 | _identity_context | 21 |
| profiler/run.py | 51 | __post_init__ | 54 |
| profiler/run.py | 107 | game_seed | 4 |
| profiler/run.py | 125 | json_result | 4 |
| profiler/structured.py | 33 | _seconds | 4 |
| profiler/structured.py | 39 | _json_value | 5 |
| profiler/structured.py | 46 | _json_dataclass_fields | 7 |
| profiler/structured.py | 55 | _report_timings | 6 |
| profiler/structured.py | 62 | _profile_structured_result | 187 |
| profiler/structured.py | 251 | _base_timings | 26 |
| profiler/structured.py | 279 | _failure_structured_result | 34 |
| profiler/terminal.py | 24 | _format_supervision_summary | 90 |
| profiler/terminal.py | 116 | _with_supervision_observations | 66 |
| profiler/terminal.py | 184 | _terminal_presentation_enabled | 10 |
| profiler/terminal.py | 196 | _completed_report_width | 8 |
| profiler/terminal.py | 206 | _ansi | 2 |
| profiler/terminal.py | 210 | _style_card_shorthand | 20 |
| profiler/terminal.py | 232 | _style_completed_content | 65 |
| profiler/terminal.py | 299 | _wrapped_report_lines | 38 |
| profiler/terminal.py | 339 | _render_completed_terminal_report | 61 |
| profiler/terminal.py | 349 | close_panel | 5 |
| profiler/terminal.py | 355 | flush_blank_lines | 4 |
| profiler/terminal.py | 402 | _replace_report_duration | 8 |
| replay/__init__.py | 96 | __init__ | 5 |
| replay/__init__.py | 102 | initialize | 10 |
| replay/__init__.py | 113 | initialize_from_authority | 12 |
| replay/__init__.py | 126 | advance | 13 |
| replay/__init__.py | 140 | advance_with_reset | 37 |
| replay/__init__.py | 153 | initialize_reset_lane | 7 |
| replay/__init__.py | 178 | admit_grounded_repair | 8 |
| replay/__init__.py | 187 | boundary | 8 |
| replay/__init__.py | 196 | prepare | 8 |
| replay/__init__.py | 205 | selected_evaluation_request | 30 |
| replay/__init__.py | 236 | profile_evaluation_request | 18 |
| replay/__init__.py | 256 | _evaluation_request | 23 |
| replay/__init__.py | 280 | grounded_identity_domain | 12 |
| replay/__init__.py | 293 | observer_identity_domain | 13 |
| replay/__init__.py | 307 | hand | 15 |
| replay/__init__.py | 323 | card_location | 31 |
| replay/__init__.py | 355 | accepted_action_ids | 7 |
| replay/__init__.py | 363 | project_legal_actions | 10 |
| replay/__init__.py | 375 | generation_id | 4 |
| replay/archive.py | 40 | initialize_archive | 233 |
| replay/archive.py | 274 | replay_boundary | 60 |
| replay/archive.py | 335 | record_transition | 28 |
| replay/archive.py | 364 | _record_card_jax | 208 |
| replay/archive.py | 573 | _record_clue_jax | 152 |
| replay/archive.py | 726 | admit_grounded_repair | 157 |
| replay/archive.py | 884 | grounded_identity_domain | 33 |
| replay/copy_evidence.py | 21 | unreachable_identity_mask | 39 |
| replay/copy_evidence.py | 62 | known_duplicate_identity_mask | 46 |
| replay/hand_geometry.py | 10 | select_chop_slot | 20 |
| replay/hand_geometry.py | 32 | select_focus_slot | 41 |
| replay/normalization.py | 21 | boundary_zero_from_jaxmarl_state | 66 |
| replay/normalization.py | 99 | __init__ | 8 |
| replay/normalization.py | 108 | record_action_archive | 31 |
| replay/normalization.py | 140 | project_legal_actions_archive | 35 |
| replay/normalization.py | 177 | canonical_transition_from_action_id | 35 |
| replay/normalization.py | 214 | _normalize_action_geometry | 63 |
| replay/preparation.py | 138 | prepare_observer_boundary | 16 |
| replay/preparation.py | 156 | remaining_identity_counts | 38 |
| replay/preparation.py | 196 | _prepare_projected_boundary | 183 |
| replay/preparation.py | 220 | prepare_actor | 94 |
| replay/projection.py | 134 | observer_identity_domains | 50 |
| replay/projection.py | 186 | _mask_checkpoint_suffix | 20 |
| replay/projection.py | 208 | _mask_transition_suffix | 20 |
| replay/projection.py | 230 | build_observer_projection | 131 |
| replay/projection.py | 291 | mask_checkpoint_suffix | 4 |
| replay/projection.py | 296 | mask_transition_suffix | 4 |
| runtime.py | 27 | initialize_h_group_lane | 22 |
| runtime.py | 51 | initialize_h_group_lane_from_authority | 22 |
| runtime.py | 75 | evaluate_h_group_selected_action | 50 |
| runtime.py | 127 | evaluate_h_group_profiled_catalogue | 57 |
| runtime.py | 186 | advance_h_group_lane | 8 |
| runtime.py | 196 | project_h_group_legal_actions | 7 |
| runtime.py | 205 | h_group_generation_id | 4 |
| runtime.py | 211 | h_group_constraint_info | 50 |
| runtime.py | 263 | admit_h_group_repair | 10 |
| wrapper.py | 41 | __init__ | 16 |
| wrapper.py | 58 | reset | 9 |
| wrapper.py | 68 | step | 98 |
| wrapper.py | 127 | reset_generation | 9 |
| wrapper.py | 137 | keep_generation | 2 |
| wrapper.py | 168 | _next_generation_id | 5 |
| wrapper.py | 175 | _h_group_step_info | 23 |
