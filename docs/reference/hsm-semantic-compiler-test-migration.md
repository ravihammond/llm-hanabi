# Semantic compiler test migration

The former `test_semantic_compiler.py` exercised a second, host-only semantics
engine built from Python sets, strings, and formula objects. The canonical HSM
now compiles one numeric `GuardedTemporalConstraintProgram`, solves it in JAX,
and limits the host layer to validation and deterministic materialization.
Keeping the old engine only to retain its tests would recreate the competing
semantic authority that the public contract forbids.

This map records where each former behavioral invariant is now tested. A
“retired” row identifies an implementation-specific behavior that deliberately
has no analogue in the numeric design and names the stronger replacement
invariant.

| Former test | Canonical replacement coverage |
| --- | --- |
| `test_semantic_records_do_not_add_a_projection_bypassing_public_compiler` | `test_api.py::test_public_surface_exposes_one_explicit_semantic_evaluation_operation` |
| `test_later_evidence_resolves_the_same_convention_application` | `test_focused_clues.py::test_hindsight_evidence_narrows_latent_meaning_without_rewriting_knowledge` |
| `test_alternate_justification_survives_selective_retraction` | `test_solver.py::test_streamed_output_retraction_survives_when_any_interpretation_disputes_it` and `test_focused_clues.py::test_following_historical_source_survives_beside_a_mistaken_clue` |
| `test_peer_meanings_coexist_unless_an_explicit_constraint_rejects_them` | `test_focused_clues.py::test_recorded_rank_two_clue_retains_play_or_save_ambiguity` and `test_contract.py::test_final_masks_are_disjoint_non_complementary_and_noop_neutral` |
| `test_formula_and_constraint_states_preserve_world_correlation` | `test_solver.py::test_exact_solver_materializes_correlated_diagnoses_and_exact_dnf_guards` |
| `test_compilation_preserves_correlated_diagnoses_and_merges_equal_signatures` | `test_solver.py::test_exact_solver_materializes_correlated_diagnoses_and_exact_dnf_guards`, `test_diagnostic_materialization.py::test_deep_validator_rejects_shape_padding_and_duplicate_signatures`, and `test_focused_clues.py::test_public_full_diagnostic_preserves_correlated_waiting_play_rows` |
| `test_semantic_signature_label_survives_unrelated_world_retraction` | `test_diagnostic_materialization.py::test_host_materialization_orders_exact_diagnoses_not_device_rows` and `test_diagnostic_materialization.py::test_transport_uses_one_sha_identity_and_opaque_symbolic_guards` |
| `test_requested_outputs_define_the_minimum_complete_semantic_partition` | `test_solver.py::test_exact_relevance_pruning_collapses_only_semantic_dont_cares` and `test_solver.py::test_compiler_output_declarations_define_distinct_application_fields` |
| `test_exact_solver_is_invariant_to_branch_and_query_policy` | `test_solver.py::test_fused_physical_diagnoses_match_separate_two_sided_reference` and `test_solver.py::test_branch_and_propagate_witness_matches_bounded_exhaustive_oracle` |
| `test_selected_classification_matches_full_projection_without_diagnoses` | `test_solver.py::test_selected_exact_executable_has_parity_without_diagnosis_storage` |
| `test_only_a_universal_violation_disables_its_action_wide_semantics` | `test_focused_clues.py::test_universal_mistaken_clue_disables_its_source_semantics` and `test_focused_clues.py::test_ambiguous_hindsight_violation_is_not_a_universal_mistake` |
| `test_mistaken_actions_cascade_through_authorized_exception_dependencies` | `test_focused_clues.py::test_mistaken_actions_cascade_without_ranking_genuine_alternatives` |
| `test_mistaken_action_proof_must_be_a_hierarchy_resolved_violation` | `test_solver.py::test_final_follow_is_universal_across_diagnoses_not_rule_rows` and `test_outcomes.py::test_universal_violation_remains_a_satisfiable_success` |
| `test_mistaken_action_proof_must_belong_to_the_candidate_transition` | `test_multi_root_solver.py::test_fused_multi_root_solve_preserves_root_specific_universal_facts` |
| `test_compilation_rejects_a_proven_record_as_an_unresolved_candidate` | Retired with the mutable `MistakenActionCandidate`/`MistakenAction` host record split; `test_program.py::test_program_has_one_typed_table_per_accepted_concept` and compiled prefix/reference validation now prevent undeclared record states. |
| `test_selected_classification_slices_to_its_witness_formulas` | `test_solver.py::test_selected_exact_executable_has_parity_without_diagnosis_storage` and the selected-executable assertions in `test_solver.py::test_production_jaxprs_exclude_complete_assignment_leaf_enumeration` |
| `test_later_evidence_resolves_a_correlated_composite_without_leaf_resolution` | `test_focused_clues.py::test_hindsight_evidence_narrows_latent_meaning_without_rewriting_knowledge` and `test_solver.py::test_streamed_output_masks_retain_identity_ambiguity` |
| `test_canonical_formulas_flatten_deduplicate_and_fold_safely` | Retired with the host Formula DAG; `test_program.py::test_jitted_compiled_invariant_detects_data_dependent_query_cycle` and `test_solver.py::test_exact_relevance_pruning_collapses_only_semantic_dont_cares` cover the numeric dependency graph and safe semantic folding. |
| `test_compilation_rejects_meaning_constraints_over_nonpeer_applications` | Retired with string-addressed `MeaningConstraint`; typed table ownership and references are covered by `test_program.py::test_program_validation_rejects_dangling_joint_relation_reference` and `test_program.py::test_program_validation_rejects_unknown_numeric_enum`. |
| `test_compilation_rejects_malformed_justification_graphs` | `test_program.py::test_program_validation_rejects_dangling_required_reference`, `test_program.py::test_program_validation_rejects_provenance_cycle`, and `test_program.py::test_jitted_compiled_invariant_detects_data_dependent_query_cycle` |
| `test_physical_and_semantic_records_have_distinct_kinds` | `test_program.py::test_program_has_one_typed_table_per_accepted_concept` and `test_diagnostic_materialization.py::test_transport_uses_one_sha_identity_and_opaque_symbolic_guards` |

The replacement tests operate on the public HSM result, its canonical numeric
program, or the host publication boundary. None invokes an independent
semantic compiler.

The five-player identity-restriction capacity is now derived as
`73 * 50 + 73 * 5 * 4 * 50 + 72 * 49 * 4 = 90,762`. The final term replaces
the old `49 * 4` estimate, which omitted the 72 reachable transition roots.
It is a safe bound over canonical root/action/hand-slot opportunities; the
compiler marks and compacts only valid root actions and occupied recipient
slots, so padded Cartesian coordinates are not published as restriction rows.
