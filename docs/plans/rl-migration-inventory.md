# RL migration ownership inventory

This inventory is anchored to `df844b204234bc02e397ced47a661640967f821c`.
Counts are static test definitions, not expanded parametrized pytest cases.
The external baseline's `test-definitions.tsv` preserves each definition's AST
fingerprint, including assertions and decorators. Its detached `original/`
checkout preserves fixtures, support, parameter expressions, and every resource.
No aggregate expensive-test collection was run.

Ticket 3 split `test_resolved_classifier.py` into the following existing scenario
families under `tests/obl/obl_train/conventions/`, pending the Ticket 10 namespace
move. All 63 test definitions and their executable bodies are preserved:

| Current file | Preserved test definitions |
| --- | ---: |
| `test_resolved_classifier.py` | 9 |
| `test_resolved_play.py` | 6 |
| `test_resolved_good_touch.py` | 11 |
| `test_resolved_saves.py` | 26 |
| `test_resolved_discards.py` | 11 |

The original 17 top-level state classes, provider classes, and builder functions
have one owner, `resolved_support.py`. Their executable ASTs also match the
baseline; documentation and imports are the only support-location changes.
There were no fixtures or parametrized cases in this original file. The external
`ticket3-resolved-test-moves.tsv` records every test's current location. All five
files passed together as 63 ordinary convention cases; no HSM tests were collected.

## Ticket 4 test ownership

The original 32 `test_eval_folder.py` definitions now live in four files under
`tests/obl/obl_train/`, pending the Ticket 10 namespace move:

| Current file | Preserved test definitions |
| --- | ---: |
| `test_eval_folder.py` | 11 |
| `test_eval_folder_remote.py` | 6 |
| `test_eval_folder_execution.py` | 7 |
| `test_game_render.py` | 8 |

`evaluation_test_support.py` owns the original render builders, command recorder,
and extracted folder setup. The original function-scoped autouse color fixture
is explicitly imported only by these four modules; its scope and body are
unchanged. Remote subprocess calls remain mocked.

The 11 `test_eval_inference.py` definitions (12 parametrized cases) and eight
`test_manual_game.py` definitions stay in their original modules. Two oversized
manual-play setups now use `manual_game_test_support.py`. An AST audit preserves
all 51 definitions' signatures, decorators, top-level assertions, and the complete
multiset of nested assertions. No cases are retired or added by this split.

## Tests and support

All files below are accounted for. `move` preserves the cases and fixtures;
`split` preserves every case while separating its existing responsibility.
Retirement is limited to the explicitly obsolete replay suite (19 files total)
and two LLM-only utility test modules. Searches of active RL, Live, and Willflame
source found no imports of either LLM utility being tested.

| Original file | Test definitions | Disposition | Final owner |
| --- | ---: | --- | --- |
| `tests/__init__.py` | 0 | retain | `tests` |
| `tests/hanabi_live/cli_pregame_test_support.py` | 0 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/cli_profile_test_support.py` | 0 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/cli_random_test_support.py` | 0 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/cli_remote_test_support.py` | 0 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/cli_test_support.py` | 0 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/cli_willflame_test_support.py` | 0 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/profiler_note_test_support.py` | 0 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/terminal_browser_fixture.py` | 0 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_action_codec.py` | 4 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_bot_failures.py` | 26 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_browser_terminal.py` | 26 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_build_cache.py` | 1 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cli_browser_links.py` | 4 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cli_cleanup.py` | 8 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cli_configuration.py` | 7 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cli_output.py` | 9 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cli_play.py` | 8 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cli_player_flags.py` | 4 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cli_pregame.py` | 2 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cli_presets.py` | 2 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cli_profile.py` | 7 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cli_random_bot.py` | 2 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cli_remote_access.py` | 4 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cli_remote_setup.py` | 5 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cli_replay.py` | 8 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cli_unified.py` | 6 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cli_willflame.py` | 2 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_cloudflare.py` | 17 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_compose_progress.py` | 4 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_compose_smoke.py` | 1 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_config.py` | 32 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_control_api.py` | 10 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_doctor.py` | 6 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_documentation.py` | 4 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_hsm_profiler_terminal.py` | 9 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_layout.py` | 4 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_live_hsm_profiler.py` | 16 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_live_profiler_worker.py` | 4 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_persistent_single_game.py` | 5 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_pregame_table.py` | 5 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_profiler_actions.py` | 2 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_profiler_metadata.py` | 1 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_profiler_notes.py` | 3 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_profiler_notes_entrypoint.py` | 1 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_profiler_report_bridge.py` | 7 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_profiler_worker_terminal.py` | 3 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_single_game_viewer_links.py` | 2 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_source_identity.py` | 3 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_stack.py` | 58 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_terminal_compose_smoke.py` | 1 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_terminal_entrypoint.py` | 14 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_terminal_shell_startup.py` | 8 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_timing.py` | 8 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_trained_bot.py` | 4 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_unified_compose_smoke.py` | 1 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_willflame.py` | 15 | retain | `tests/hanabi_live` |
| `tests/hanabi_live/test_willflame_offline.py` | 1 | retain | `tests/hanabi_live` |
| `tests/llm_hanabi/test_cli_progress.py` | 3 | move | `tests/rl` |
| `tests/llm_hanabi/test_game_layout.py` | 1 | move | `tests/rl` |
| `tests/llm_hanabi/test_game_seed.py` | 12 | move | `tests/rl` |
| `tests/llm_hanabi/test_hsm_capture_cli.py` | 7 | move | `tests/rl/hsm_profiler` |
| `tests/llm_hanabi/test_hsm_capture_storage.py` | 9 | move | `tests/rl/hsm_profiler` |
| `tests/llm_hanabi/test_hsm_profiler_cli.py` | 6 | move | `tests/rl/hsm_profiler` |
| `tests/llm_hanabi/test_profiler_cache_diagnostics.py` | 7 | move | `tests/rl/hsm_profiler` |
| `tests/llm_hanabi/test_profiler_compiler_configuration.py` | 7 | move | `tests/rl/hsm_profiler` |
| `tests/llm_hanabi/test_profiler_performance_metrics.py` | 6 | move | `tests/rl/hsm_profiler` |
| `tests/llm_hanabi/test_profiler_performance_output.py` | 2 | move | `tests/rl/hsm_profiler` |
| `tests/llm_hanabi/test_profiler_persistent_cache.py` | 3 | move | `tests/rl/hsm_profiler` |
| `tests/llm_hanabi/test_profiler_startup.py` | 4 | move | `tests/rl/hsm_profiler` |
| `tests/llm_hanabi/test_profiler_worker_reset.py` | 4 | move | `tests/rl/hsm_profiler` |
| `tests/obl/__init__.py` | 0 | retain | `tests/obl` |
| `tests/obl/obl_train/__init__.py` | 0 | move | `tests/rl` |
| `tests/obl/obl_train/constraints/test_adaptive_config.py` | 37 | move | `tests/rl/constraints` |
| `tests/obl/obl_train/constraints/test_adaptive_constraint_smoke_config.py` | 8 | move | `tests/rl/constraints` |
| `tests/obl/obl_train/constraints/test_adaptive_legacy_shim.py` | 1 | move | `tests/rl/constraints` |
| `tests/obl/obl_train/constraints/test_adaptive_training_wiring.py` | 12 | move | `tests/rl/constraints` |
| `tests/obl/obl_train/conventions/__init__.py` | 0 | move | `tests/rl/conventions` |
| `tests/obl/obl_train/conventions/h_group/approved_verifier_test_support.py` | 0 | move | `tests/rl/hgroup_verifier` |
| `tests/obl/obl_train/conventions/h_group/profiler_test_support.py` | 0 | split by responsibility | `tests/rl/conventions/h_group + tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/semantic_test_fixtures.py` | 0 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_approved_comparison.py` | 6 | move | `tests/rl/hgroup_verifier` |
| `tests/obl/obl_train/conventions/h_group/test_approved_verifier.py` | 3 | move | `tests/rl/hgroup_verifier` |
| `tests/obl/obl_train/conventions/h_group/test_approved_verifier_errors.py` | 5 | move | `tests/rl/hgroup_verifier` |
| `tests/obl/obl_train/conventions/h_group/test_approved_verifier_output.py` | 10 | move | `tests/rl/hgroup_verifier` |
| `tests/obl/obl_train/conventions/h_group/test_authority_preparation.py` | 1 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_authority_projection.py` | 15 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_batch_interface.py` | 14 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_boundary_compilation.py` | 1 | move | `tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_compilation_memory.py` | 5 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_conditional_established_plays.py` | 12 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_conditional_finesse_lifecycle.py` | 4 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_conditional_side_touches.py` | 10 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_connection_lifecycle.py` | 1 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_convention_trash.py` | 1 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_copy_grounding.py` | 29 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_discard_semantics.py` | 19 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_established_connections.py` | 6 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_finesse_connections.py` | 6 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_finesse_responses.py` | 8 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_good_touch_plays.py` | 9 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_matching_batches.py` | 3 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_matching_compilation.py` | 2 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_matching_queries.py` | 1 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_matching_retention.py` | 1 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_matching_subsets.py` | 2 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_minimum_clue_value.py` | 15 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_mixed_connection_views.py` | 1 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_action_snapshot.py` | 3 | move | `tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_beliefs.py` | 7 | split by responsibility | `tests/rl/conventions/h_group + tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_capture.py` | 3 | move | `tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_capture_failures.py` | 1 | move | `tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_clue_identities.py` | 3 | split by responsibility | `tests/rl/conventions/h_group + tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_corpus.py` | 2 | move | `tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_discard_boundaries.py` | 2 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_finesse.py` | 6 | split by responsibility | `tests/rl/conventions/h_group + tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_focus.py` | 2 | split by responsibility | `tests/rl/conventions/h_group + tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_hand_order.py` | 3 | move | `tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_integration.py` | 18 | split by responsibility | `tests/rl/conventions/h_group + tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_performance.py` | 4 | move | `tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_runtime_reset.py` | 1 | move | `tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_save_focus.py` | 1 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_semantic_evidence.py` | 7 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_session.py` | 4 | move | `tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_snapshot.py` | 7 | move | `tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_profiler_terminal.py` | 1 | move | `tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_prompt_connections.py` | 5 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_public_interface.py` | 1 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_recipient_clue_meanings.py` | 9 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_redundancy.py` | 1 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_redundancy_projection.py` | 1 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_rollout_performance.py` | 1 | move | `tests/rl/hsm_profiler` |
| `tests/obl/obl_train/conventions/h_group/test_route_storage.py` | 15 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_semantic_examples.py` | 20 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_semantic_trash.py` | 2 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_single_useful_clues.py` | 9 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_training_integration.py` | 2 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group/test_two_save_connections.py` | 8 | move | `tests/rl/conventions/h_group` |
| `tests/obl/obl_train/conventions/h_group_slow/capacity_proof_oracle.py` | 0 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/physical_csp_oracle.py` | 0 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/profiler_command_test_support.py` | 0 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_boundary_catalogue_command.py` | 12 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_canonical_replay.py` | 7 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_capacity_proofs.py` | 4 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_config.py` | 3 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_physical_csp_oracle.py` | 5 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_profile_resource_regression.py` | 6 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_profiler_command.py` | 16 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_profiler_corpus.py` | 5 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_profiler_corpus_generation.py` | 4 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_profiler_progress.py` | 14 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_profiler_supervision.py` | 12 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_profiler_transition.py` | 10 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_replay_architecture.py` | 4 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_selected_rollout_timing.py` | 18 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_timing_failure_atomicity.py` | 8 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/h_group_slow/test_workflow_adapters.py` | 3 | retire (Ticket 14) | `obsolete replay implementation` |
| `tests/obl/obl_train/conventions/test_adaptive_constraint_wrapper.py` | 6 | move | `tests/rl/conventions` |
| `tests/obl/obl_train/conventions/test_adaptive_logging.py` | 5 | move | `tests/rl/conventions` |
| `tests/obl/obl_train/conventions/test_configuration_routes.py` | 9 | move | `tests/rl/conventions` |
| `tests/obl/obl_train/conventions/test_resolved_classifier.py` | 63 | split by scenario family | `tests/rl/conventions` |
| `tests/obl/obl_train/test_eval_folder.py` | 32 | move | `tests/rl` |
| `tests/obl/obl_train/test_eval_inference.py` | 11 | move | `tests/rl` |
| `tests/obl/obl_train/test_manual_game.py` | 8 | move | `tests/rl` |
| `tests/test_changed_size_check.py` | 10 | retain | `tests` |
| `tests/test_dependency_tooling.py` | 23 | retain | `tests` |
| `tests/test_h_group_architecture_acceptance.py` | 3 | retain | `tests` |
| `tests/test_h_group_integration_boundaries.py` | 1 | retain | `tests` |
| `tests/test_h_group_performance_contract.py` | 2 | retain | `tests` |
| `tests/test_h_group_semantic_anchor_contract.py` | 2 | retain | `tests` |
| `tests/test_hsm_free_workflows.py` | 11 | retain | `tests` |
| `tests/utils/test_json_validator.py` | 47 | retire (Ticket 14) | `legacy-only LLM utilities` |
| `tests/utils/test_llm_model_wrapper.py` | 15 | retire (Ticket 14) | `legacy-only LLM utilities` |
| `tests/willflame_interface/test_bridge.py` | 5 | retain | `tests/willflame_interface` |
| `tests/willflame_interface/test_client.py` | 2 | retain | `tests/willflame_interface` |
| `tests/willflame_interface/test_eval_driver.py` | 23 | retain | `tests/willflame_interface` |
| `tests/willflame_interface/test_golden_parity.py` | 1 | retain | `tests/willflame_interface` |

## Semantic cases in mixed profiler modules

Keep semantic verdicts with HSM even when their fixture reaches a boundary through
the profiler. Move terminal rendering, snapshot transport, seed selection,
compilation reuse, and timing cases to the profiler. In particular:

- `test_profiler_integration.py`: keep narrow/rich semantic evidence agreement,
  unsupported-play verdicts, unique Two Save, Early Game chop restriction, and
  actor-known Prompt prerequisites with HSM; move command/report/timing cases.
- `test_profiler_focus.py`: keep active actor focus alternatives with HSM; move
  stable-ID-to-current-slot snapshot rendering to the profiler.
- `test_profiler_clue_identities.py`: keep foreign/inactive-variant evidence
  exclusion with HSM; move identity-set report rendering to the profiler.
- `test_profiler_finesse.py`: keep profiled ambiguous-clue connection and
  conditional-owner/blocking-card evidence with HSM; move explanation rendering.
- `test_profiler_beliefs.py`: keep universally known Trash, literal copy exclusion,
  trusted Play/Good Touch propagation, and partial Trash semantics with HSM;
  move reader coordinates and card-note rendering to the profiler.
- `test_profiler_semantic_evidence.py`, `test_profiler_save_focus.py`, and
  `test_profiler_discard_boundaries.py` retain their semantic HSM ownership.
- Move shared builders to support modules, preserving current fixture scopes;
  do not make either owner import another test module.

## Supported prototypes and historical experiments

- Retain all eighteen executable toy examples in
  `src/obl/obl_train/toy_examples/{cat_dog,cat_dog_rabbit,cat_dog_rabbit_lottery}` as supported training
  examples. Tickets 7 and 8 prepare their code; Ticket 10 moves them with RL.
- Starting classification: `prototypes/hsm-realtime` is historical research. Its integrated
  scanners, replay experiments, and even the exploratory forward-reward-machine
  adapter import retired `replay`, `solver`, or `profiler.transition` APIs. The
  forward prototype's README explicitly disclaims full equivalence and records
  a different summary/Unknown contract. None becomes a second production HSM.
- The user subsequently confirmed concurrent deletion of this historical tree.
  Preserve those deletions; do not restore or port its experiments. Any remaining
  historical source and evidence stays unchanged unless a supported operation
  consumes it. Do not rewrite imports merely to remove text.
- The supported operational tools are existing `scripts/validate_hsm_profiler_corpora.py`,
  checkpoint/download/sync tools, the memory guard, training/pipeline launchers,
  Live launchers, and their applicable AWS counterparts. Ticket 13 migrates them.
- Retire only `scripts/generate_preset_game_corpus.py` and
  `scripts/preset_game_corpus_authoring.py` as obsolete corpus authoring tools.
  Legacy-only LLM launchers and their support commands are handled in Ticket 14
  after their consumers are checked again.

## Resources

Ticket 3 also extracts canonical ordinary-convention helpers into
`src/obl/obl_train/conventions/card_checks.py` and `save_helpers.py`; these move
with ordinary RL source in Ticket 10. They do not contain a second HSM.
The two constraint test files retain all 45 original test definitions,
parametrization/decorators, and assertions; their new helpers only organize
existing scenario inputs and action setup. No additional tests are retired.

`resources.sha256.tsv` records 95 starting JSON/binary resource candidates;
`approved.sha256.tsv` separately records the one approved file, its SHA-256,
byte length, and physical JSON line count. The four profiler corpus resources
and committed proxy/model weights are retained resources. Approval data stays
at its original location through Ticket 11, then moves directly to its sole
final destination in Ticket 12. No approval has been edited or regenerated.
The starting manifest also includes historical prototype evidence; the user's
confirmed deletions retire those resources and do not permit changing retained
corpora, model weights, or approvals.

## Subsequent AH2AC2 removal request

The user added removal of the entire `src/obl/obl_train/ah2ac2/` directory and
its exclusively owned tests. No dedicated `tests/.../ah2ac2/` directory exists
in the starting test inventory. A repository-wide test-source audit found no direct imports or tests of the
removed AH2AC2 trainers, datasets, or neural-network modules. The only AH2AC2
reference in tests is the launcher path in
`test_dependency_tooling.py::test_make_and_shell_entrypoints_run_python_through_uv`;
retain that general tooling test and remove its retired launcher entry in
Ticket 14. Existing Live and proxy checkpoint tests consume the independent
proxy implementation and stay with their current owners.
All eighteen toy examples remain retained. AH2AC2 trainers inside the removed
tree require neither preparation nor behavioral reference capture. Shared
helpers needed by retained workflows acquire owners outside `ah2ac2`.

Required shared consumers identified before deletion:

- `bc.py`: dataset, dataloader, `make_trajectory_batcher`, and
  `transform_trajectory_batch`. Extract these without keeping AH2AC2 training.
- `ippo_hdr_ah2ac2.py`: `LstmCellWithHiddenStateReset`; preserve its parameter
  structure through a canonical recurrent-helper owner.
- `bc_ah2ac2.py` is an excluded standalone cloning trainer; it cannot justify
  retaining the removed package. Resolve its retirement/install status during
  the final contraction instead of restoring a compatibility package.
- `proxy_eval/multi_layer_lstm.py` already has an independent owner and is the
  implementation required by the retained proxy workflow.

## Ticket 5 proxy and pipeline preparation

Proxy policy construction, checkpoint/config parsing, recurrent actors, rollout
scoring, batched pipeline evaluation, configuration loading, and plotting now
have shared owners under the existing proxy_eval package. Public entry points
retain forwarding imports until Ticket 10 activates the coordinated namespace.
No tests were deleted or split. The proxy boundary test now uses package imports
without sys.path injection; all 44 existing top-level definitions across the four
relevant test files retain their executable assertions and decorators. All 80
proxy/pipeline resources, including five safetensors checkpoints and three NumPy
latents, remain byte-identical to the fixed baseline. No excluded trainer ran.

## Ticket 6 dataset and conversion preparation

Moved the retained dataset and dataloader from ah2ac2/datasets to canonical
obl.obl_train.datasets owners. Extracted only the six required trajectory
definitions from the retired trainer into datasets/trajectory.py; retained
bc.py now imports these modules explicitly. The original dataset paths are
absent and no compatibility shim exists. Whole-tree AH2AC2 retirement remains
Ticket 14; its trainer implementations were not repaired or executed.

No existing direct dataset, shared-trajectory, cloning, conversion, or plotting
tests were found at the fixed baseline or Ticket 5. No tests were deleted,
relocated, or rewritten in Ticket 6. All 188 tracked Python test/support files
remain byte-identical to Ticket 5, including the existing indirect shell-launcher
test, which passed. All 121 retained JSON/YAML/binary resources beneath RL source
and tests remain byte-identical to the fixed baseline. External synthetic data
and original/current reference captures provide dataset and command evidence.

## Ticket 7 feedforward and retained example preparation

The HDR workflow now has five owners under `src/obl/obl_train/`:
`ippo_hdr.py` retains its public factory and orchestration;
`ippo_hdr_setup.py`, `ippo_hdr_rollout.py`, `ippo_hdr_update.py`, and
`ippo_hdr_logging.py` own initialization, rollout collection, updates, and
logging. All 18 original toy modules remain: four under `cat_dog`, eight under
`cat_dog_rabbit`, and six under `cat_dog_rabbit_lottery`. These changes prepare
retained source structurally; no HDR or toy trainer was executed or repaired.

All 188 tracked Python test/support files and 1,271 named test definitions from
Ticket 6 remain. Only `constraints/test_adaptive_config.py` changes: it imports
`ippo_hdr_setup` and redirects the HDR wrapper-construction monkeypatch to that
owner. Its 37 tests and 110 assertions, and the unchanged adaptive wiring file's
12 tests and 35 assertions, preserve the fixed baseline's assertions, names,
decorators, and parametrized inputs. No direct toy tests were found at either
baseline or in the current tree; this is a coverage absence, not runtime proof.
All 121 retained JSON/YAML/binary resources beneath RL source and tests remain
byte-identical to both Ticket 6 and the fixed starting revision. The read-only
audit is recorded in `/tmp/ticket7-resource-test-review.md`, with per-file hashes
in `/tmp/ticket7-resource-hashes.json`.

## Ticket 8 recurrent preparation

`src/obl/obl_train/recurrent.py` now owns the shared
`LstmCellWithHiddenStateReset`. The retained `ippo_hdr_ah2ac2.py` imports that
owner directly, and `proxy_eval/multi_layer_lstm.py` forwards its existing public
class alias for retained proxy callers. The recurrent HDR trainer's structural
helpers are `ippo_hdr_recurrent_setup.py`, `ippo_hdr_recurrent_rollout.py`,
`ippo_hdr_recurrent_update.py`, and `ippo_hdr_recurrent_logging.py`. No excluded
HDR trainer was imported, executed, or repaired.

All 188 tracked Python test/support files remain byte-identical to Ticket 7,
preserving 1,271 named tests and 5,148 explicit assertions. All 121 audited
JSON/YAML/model resources remain byte-identical to Ticket 7 and the fixed
starting revision; 110 are outside the excluded AH2AC2 tree. No tests or
resources were retired. The existing evaluation-import boundary case and the
direct proxy-wrapper boundary case both passed. These checks cover retained
evaluation boundaries, not HDR training runtime. The read-only audit is recorded
in `/tmp/ticket8-resource-test-review.md`, with per-file evidence in
`/tmp/ticket8-test-hashes.json` and `/tmp/ticket8-resource-hashes.json`.

## Ticket 9 Live and WillFlame consumer preparation

Live now imports seed, layout, action-prefix, and progress helpers from their
`rl` owners. WillFlame imports `rl.game_seed` and `rl.game_layout`, and its
checkpoint/configuration factories use qualified `obl.obl_train.proxy_eval`
imports. Live's model adapter keeps its evaluation-policy import lazy. Legacy
proxy lookup paths remain until Ticket 10 activates the coordinated namespace;
algorithm and checkpoint identifiers retain their existing OBL spellings.

Nine existing Live adapter scenarios move from `test_eval_inference.py` to
`tests/hanabi_live/test_obl_model_adapter.py`; two direct evaluation scenarios
stay under RL. Three original checkpoint fixture helpers now have the shared
owner `tests/checkpoint_test_support.py`. The 23 WillFlame evaluation scenarios
remain: the external-toolchain smoke test stays in `test_eval_driver.py`, and
22 others move into `test_eval_driver_results.py`, `test_eval_driver_lifecycle.py`,
`test_eval_driver_actions.py`, and `test_eval_driver_policy.py`. Extracted fake
classes retain their original per-scenario lifetime. No scenario is retired.

The test/support inventory grows from 188 to 194 Python files while preserving
all 1,271 named tests and 5,148 explicit assertions. All names, signatures,
decorators, module pytest marks, and assertion ASTs match Ticket 8; 186 original
files remain byte-identical. The two changed original files are the splits
above. Dedicated extraction proofs preserve their original executable bodies,
including helper bindings and returned values. All 135 retained JSON/YAML/model
resources audited across Live, WillFlame, RL, tests, and configs remain
byte-identical to Ticket 8 and the fixed starting revision. Static evidence is
recorded in `/tmp/ticket9-resource-test-review.md`, with file hashes in
`/tmp/ticket9-test-hashes.json` and `/tmp/ticket9-resource-hashes.json`.

## Ticket 10 namespace migration and preservation audit

The explicit migration manifest moves 374 tracked files into `src/rl` and
`tests/rl`. Its 183 excluded originals remain byte-identical in their original
locations. These exclusions include the retired AH2AC2 and `h_group_slow`
implementations, standalone AH2AC2 cloning source/configuration, saved manual
traces, and the approved game. No tests are retired in this ticket. The 19
`h_group_slow` test/support files retain 131 named tests and 565 assertions; the
two legacy-only LLM utility test files retain 62 tests and 75 assertions pending
Ticket 14. The ten profiler test files under `tests/llm_hanabi` retain their 55
tests and 202 assertions pending Ticket 11. There is no exclusively owned
AH2AC2 test tree to migrate.

All 1,271 named tests and 5,148 explicit assertions remain across 196 Python
test/support files, up from 194 after splitting the existing HSM-free workflow
module. Its subprocess programs and parametrized case lists now live in
`tests/hsm_workflow_cases.py`; graph traversal, import blocking, and shared
setup live in `tests/hsm_workflow_test_support.py`. The eleven original tests
remain in `tests/test_hsm_free_workflows.py`. Full reconstruction preserves
function bodies, helper bindings, signatures, decorators, parameter values,
fixture scope, and embedded Python after explicit namespace, module-launch,
source-owner, and selected-test-location changes. Existing belief callback
mocks follow `BeliefModel` and `TrainState` to `rl.belief_evaluation`.

The ordinary migrated tests preserve 183 named tests and 710 assertions across
24 owned modules, with the real adaptive-wrapper environment setup extracted
into one helper. The only changed assertion metadata is the controller's new
`rl.constraints.adaptive` module name and the remote `-m rl.eval_folder` launch.
Caller-selected checkpoint output paths remain caller-selected paths.

The 60 migrated HSM/profiler/verifier test modules preserve all 340 named tests
and 1,745 assertions. Their complete executable ASTs match Ticket 9 after
qualified namespace/helper imports, two repository-root depth changes, the
relocated production-config locator, and one exact in-memory verifier-fixture
setup extraction. All pytest marks, parametrization, fixture lifetimes, and
expected semantic values remain. The selected-action and catalogue memory
cases retain their `[False, True]` parametrization, `selected`/`catalogue` IDs,
five-player geometry, `<700_000` temporary-buffer assertion, and `<6_000`
persistent-state assertion.

All 135 audited JSON/YAML/binary resources remain byte-identical to both Ticket
9 and the fixed starting revision. The approved game remains solely at
`tests/obl/obl_train/conventions/h_group/approved/games/0-5-28-7-9.json`, with
SHA-256 `346f1f421dd694b01eac3db7b3955164675837c752f452a0b5b67ad5b122db2c`
and 518,189 bytes. Its direct final relocation remains Ticket 12. Six ignored
generated checkpoint/config/source-snapshot files under
`src/obl/obl_train/outputs/2026-06-16/06-16-12/` remain unchanged in place.
No approved file was written, copied, regenerated, or captured.

Static evidence is recorded in `/tmp/ticket10-inventory-verification.json`,
`/tmp/ticket10-resource-hashes.json`, `/tmp/ticket10-owned-test-proof.json`,
`/tmp/ticket10-hsm-tests-migration-proof.json`, and
`/tmp/ticket10-workflow-test-proof.json`. The reusable read-only command is
`uv run python /tmp/ticket10_inventory_audit.py verify --moves /tmp/ticket10-move-manifest.json`.
It accepts only the three individually proven metadata/split deltas and
reports no unresolved test or resource difference. Runtime validation and
baseline failures are recorded separately in the master checklist evidence.

## Ticket 11 profiler test consolidation

The profiler now owns 27 test modules containing 109 named tests, plus
`profiler_test_support.py` and `finesse_report_test_support.py`, under
`tests/rl/hsm_profiler`. Ten modules move from `tests/llm_hanabi`; twelve whole
test modules and the common profiler support module move from H-Group. Five
mixed modules split by their existing assertions:

| Mixed module | HSM cases retained | Profiler cases moved |
| --- | ---: | ---: |
| `test_profiler_integration.py` | 5 | 13 |
| `test_profiler_focus.py` | 1 | 1 |
| `test_profiler_clue_identities.py` | 1 | 2 |
| `test_profiler_finesse.py` | 2 | 4 |
| `test_profiler_beliefs.py` | 5 | 2 |

Semantic evidence, Save focus, discard boundaries, and compilation-memory tests
remain with H-Group. In particular, the selected-action/catalogue memory test
retains its complete parametrization and thresholds. Approval tests and data
remain in their current locations until Ticket 12; this ticket changes only
profiler import paths in two verifier test/support modules.

Four HSM support modules own the original shared semantic builders:
`focus_test_support.py`, `established_play_test_support.py`,
`finesse_connection_test_support.py`, and `finesse_boundary_test_support.py`.
Moved profiler tests import these support modules instead of semantic test
modules. The three-player recipient runtime fixture stays module-scoped and
shared by its original two reporting cases; the opening runtime fixture and
compiler configuration autouse fixture retain their existing scope and bodies.
The conditional-report helpers have one profiler support owner shared by
semantic evidence and rendering tests.

The static reconstruction audit preserves all 1,271 named test bodies, 5,148
assertions, and 1,824 top-level function/class definitions from Ticket 10.
Signatures, decorators, parametrized inputs, fixture bodies, and all module
assignments are preserved. The explicitly normalized changes are profiler
import/module paths, three monkeypatch targets following the merged command's
actual `run` binding, and the corpus test's repository-root depth after moving.
No assertions or test cases are added, deleted, weakened, or duplicated.

The external move manifest is `/tmp/ticket11-test-move-manifest.json`;
`/tmp/ticket11_verify_tests.py` reconstructs executable bodies and checks style,
and `/tmp/ticket11_test_bindings.py` checks for newly unresolved global names.
The resulting proof is `/tmp/ticket11-test-preservation-proof.json`. Runtime
validation remains separately recorded in the master checklist evidence.

## Ticket 12 verifier test consolidation

The four verifier test modules and `approved_verifier_test_support.py` move
from `tests/rl/conventions/h_group` directly into `tests/rl/hgroup_verifier`.
Their 24 named tests (30 cases after existing parametrization), 171 assertions,
and 48 callables remain intact. The source imports now resolve to
`rl.hgroup_verifier.command` and `rl.hgroup_verifier.comparison`; shared test
support imports resolve within the protected verifier test directory.

Every moved file is byte-identical to Ticket 11 after those explicit import
substitutions. Full-module AST comparison preserves all fixtures, decorators,
parameter values, signatures, executable bodies, literal expected values, and
assertions. Static global-binding inspection finds no unresolved names before
or after the move. No source-location assertion needs adjustment: the existing
`profiler/snapshot.py:` suffix still describes the actual producer moved in
Ticket 11, and approved JSON filename and line-number assertions stay exact.

The files contain at most 325 code lines; their callables contain at most 41.
Every callable retains its Google-style documentation, applicable argument and
return sections, and a narrative comment in its own scope. No approved files
are created or modified by this test relocation; the separately authorized
single direct approval move is coordinated by the root agent.

External evidence: `/tmp/ticket12-verifier-test-moves.json`,
`/tmp/ticket12-verifier-test-replacements.json`, and
`/tmp/ticket12-verifier-test-proof.json`. The read-only static verification
command is `uv run python /tmp/ticket12_verify_test_moves.py`. Runtime results
are recorded separately in the master checklist evidence.

The final independent Ticket 12 audit also accounts for all 206 test/support
files: 1,271 named tests, 5,148 assertions, and 1,824 top-level definitions are
unchanged from Ticket 11 after authorized import and size-check locator changes.
All 135 retained resources remain byte-identical to both Ticket 11 and Ticket
1's fixed baseline. Exactly one authoritative approved JSON remains at its final
path, with its original 518,189 bytes, 19,039 lines, and SHA-256 unchanged.
The direct-move journal records preservation of its inode during the rename;
the old games directory is absent.

`/tmp/ticket12-independent-inventory-proof.json` records these comparisons,
source-producer coordinates, the repaired workflow link, and preservation of
all previously configured protection entries. It distinguishes configured
read protection from actual sandbox enforcement, which this static audit does
not claim. Rerun with `uv run python /tmp/ticket12_inventory_audit.py`.

## Ticket 13 supported operational ownership and residue

Supported executable operations use the installed `rl` modules and their new
package resources. The corpus validator imports `rl.game_seed` and
`rl.hsm_profiler.corpus`; its replay calculations, saved score expectations,
random-key progression, and output formatting are unchanged. The six proxy
and Willflame usage examples now show `uv run python -m rl...` commands, with
repository-relative paths for bundled policy configurations and unchanged
caller-selected checkpoint, dataset, and result paths.

All four retained Willflame shell launchers execute modules through an explicit
repository project selector. This also selects the repository environment when
the generator has changed its working directory to the external bot checkout.
Arguments, workload settings, and caller-relative output semantics stay intact.
Their default replay/dataset artifacts remain under the established
`src/obl/obl_train/willflame/data` storage directory. AWS checkpoint scripts also
retain their existing local destinations, remote commands, buckets, and key
prefixes; these storage paths are not legacy Python imports. Checkpoint fetching
recognizes outputs beneath either source layout or the repository root while
keeping its original checkpoint destination. Mutagen exclusions cover existing
artifact paths and the migrated resource paths.

A static audit of 235 supported Python files and 13 shell files finds no legacy
Python imports. The remaining old-namespace text in this executable scope
identifies intentional artifact storage or matching exclusions. Legacy-only
LLM/AH2AC2 launchers, their support commands, and the two obsolete corpus-authoring
scripts remain deferred to Ticket 14; they are not ported into the current HSM.
Historical prototype deletions remain untouched.

No tests or resource files change in this operational work. A supplemental audit
compares 141 tracked JSON/YAML and binary/image/PDF resources byte-for-byte with
Ticket 12 and finds no changes or unexpected binary differences. The operational
source proof compares executable ASTs and shell commands with both Ticket 12
and the fixed starting revision, allowing only the documented module/resource
locations and the checked checkout-root locator. All 17 affected operational
Python callables meet the style limits; shell syntax checks pass. The six usage
example edits change only module docstrings, with complete executable ASTs
unchanged from Ticket 12.

External evidence: `/tmp/ticket13-operational-proof.json`,
`/tmp/ticket13-operational-fixed-proof.json`,
`/tmp/ticket13-operational-residue-audit.json`, and
`/tmp/ticket13-operational-source-docs-proof.json`. Runtime results and the
complete changed-tree style check remain separately recorded in the master
checklist evidence; these static audits do not execute training, remote commands,
or capture.

## Ticket 14 explicitly retired implementations and tests

The retirement manifest removes 201 tracked files: the remaining 36 files in
`src/obl/obl_train/ah2ac2`, 123 files in `h_group_slow`, its 19 test/support
files, two legacy-only LLM utility test files, sixteen LLM shell launchers,
the two obsolete corpus-authoring scripts, `scripts/check_openrouter.py`, and
the standalone AH2AC2 cloning source and configuration. The three retired
source/test directories are absent, including 255 generated bytecode files
recorded before deletion. No replacement `rl.ah2ac2` or compatibility shim
is introduced.

The slow implementation's tests account for 131 named tests and 565 assertions;
the two LLM utility test files account for 62 tests and 75 assertions. These
are the only retired tests. No exclusively owned AH2AC2 test tree exists.
The remaining 185 Python test/support files retain 1,078 named tests and 4,508
assertions. The dependency-tooling test removes only its two explicit retired
launcher paths; its assertion and the glob checking remaining launchers stay
intact. Existing compatibility-forwarder consumers now name their canonical
owners, with their retained assertions unchanged.

Before deletion, caller inspection confirmed that `rl.bc` uses
`rl.datasets.dataset`, `rl.datasets.dataloader`, and `rl.datasets.trajectory`;
retained recurrent HDR and proxy workflows use `rl.recurrent`. The retained
`ippo_hdr_ah2ac2` module, its configuration, Make target, existing model paths,
and checkpoint assets remain. Only the standalone `bc-ah2ac2-detached` Make
target is removed. General workflow tests, manual play, checkpoint search,
download scripts, and all supported training/evaluation launchers remain.

Retired resources are explicit: eleven AH2AC2 training YAML files, its dataset
tutorial notebook, the standalone cloning YAML, and the obsolete slow
profiler's `preset_game_corpus_v1.json`. Retained corpora, approved games, JSON,
YAML, and binary assets are unchanged. Nine existing output/manual-game files,
including checkpoint binaries and a generated source snapshot, remain at their
original paths with matching hashes. No approval is moved, written, captured,
or regenerated. The frozen `src/llm_hanabi` tree is untouched; its 125 files were
hashed before handing protection configuration back to the root agent.

The explicit paths, retirement reasons, test counts, resource classifications,
and pre-deletion hashes are in `/tmp/ticket14-retirement-manifest.json`.
`/tmp/ticket14-retirement-proof.json` verifies absence of retired files and
preservation of retained assertions and resources against Ticket 13. Rerun the
static audit with `uv run python /tmp/ticket14_retirement_audit.py --verify`.
Packaging contents, actual permission enforcement, and runtime results are
separate acceptance evidence; this retirement audit does not claim those gates.

The subsequently authorized root `uv.lock` data exception adds one named public
checker regression test with five parametrized cases and two assertion nodes.
It covers the root data file, a nested lock, another lock name, ordinary text,
and an executable root lock. All original 1,078 retained tests and 4,508
assertions remain; the current total is 1,079 named tests and 4,510 assertions
across the same 185 Python test/support files. Removing only that new test from
the changed test module reproduces its complete Ticket 13 AST exactly.

## Ticket 15 final retirement and artifact preservation

The user's final cleanup instruction supersedes Ticket 14's retention of frozen
LLM source and packaging-only treatment of rejax. The complete `src/obl/`,
`tests/obl/`, `tests/llm_hanabi/`, `src/llm_hanabi/`, and `src/rejax/` roots are
now absent, including empty package markers and stale bytecode. Rejax was
already absent. The frozen LLM tree contained exactly its 125 pre-denial
snapshot paths: 39 tracked Python files and 86 ignored bytecode files, with no
unexpected artifacts. Its contents were not reread after denial; the removal
receipt uses the earlier hashes and freshly checked names, sizes, and status.

Before removing the remaining OBL directories, all 39 saved artifact files
were moved directly to `artifacts/legacy-obl/<old path relative to src/obl>`.
Their 269,849,390 bytes and original inodes were preserved: ten checkpoints,
six inert saved source snapshots, fifteen saved configurations, two manual game
traces, three training logs, two Finder metadata files, and one local tool
metadata file. The two manual traces remain tracked through Git renames; the
other 37 files remain ignored under the existing `artifacts/` rule. No snapshot
became active source or an installed package, and no remote storage was moved.

This final cleanup removes 526 files: 486 obsolete bytecodes, the 39 frozen
legacy Python files, and the docstring-only `tests/obl/__init__.py` marker.
It removes no further test case, fixture, or assertion. The retained Python
test/support inventory has 184 files. Before the new trace-data regression,
these retained the same 1,079 named tests and 4,510 assertion nodes.
Approved verifier, support, test, and JSON contents
were hashed before and after cleanup and remain unchanged. The separately
confirmed prototype and root-file deletions were preserved.

The exhaustive pre-removal inventory is
`/tmp/ticket15-remaining-retirement-inventory.json`; the per-file move/deletion
receipt is `/tmp/ticket15-final-retirement-receipt.json`. It records every path,
classification, size, hash provenance, tracking status, and final disposition.
Earlier Ticket 14 audits describe their historical intermediate layout;
Ticket 15's final audit must apply the authorized artifact mapping and necessary
location-only configuration/example changes. Those locator changes and final
installed/runtime validation are recorded separately in the master checklist.

The required byte-preserving relocation includes two tracked manual traces with
1,019 and 1,969 physical lines. The checker treats only these exact paths as
preserved non-executable run data. Its added public regression has four cases
and two assertions: each exact trace is accepted, another trace name is rejected,
and an executable file at an exempt path is rejected. The final inventory is
therefore 1,080 named tests and 4,512 assertions. Direct comparison with the fixed
starting revision accounts for all 1,069 retained original test names and their
decorators, all 17 fixture declarations, and all 4,489 retained original
assertions. Only the previously authorized namespace/launcher metadata and
stricter size/memory gates differ; extracted case lists are expanded for review.

The final resource audit checks 128 retained resources against the fixed Git
baseline: 114 remain byte-identical, and 14 YAML files differ only by individually
enumerated source or artifact locators or source-location comments. Eleven of
those YAML files change locator values; three change only source comments.
All 25 external absolute model, dataset, and output settings remain unchanged.
It independently reconstructs those
edits from the original bytes and records both original and current hashes.
All 39 archived artifacts still have their original bytes, inodes, and tracking
status. The final evidence is `/tmp/ticket15-inventory-audit.json`; the current
resource manifest for rebuilt distributions is
`/tmp/ticket15-allowed-resource-manifest.json`. Earlier distribution checks cover
only unchanged resources until the final archives are rebuilt and verified.

## Ticket 15 final mirrored test layout

The subsequent ML package organization is recorded in the
[complete source/test layout manifest](rl-ml-layout-manifest.md). Twenty-six
Python test/support files and three checkpoint fixture files move to their
canonical owners. Two existing Live layout adapter cases move into their own
adapter test module; their names, decorators, and executable bodies are
unchanged. Ten empty package markers support the new test packages. The test
root contains only its existing bootstrap. Application test directories match
real source directories; `tests/scripts` and `tests/repository` are the user's
explicit exceptions for tooling outside `src`.

The layout move preserves 195 Python test/support files, with the same 1,080
named tests, 4,512 assertions, and 17 fixture declarations. The independent
executable-AST audit reconstructs every original test/support module after
explicit module, node-ID, and resource-locator substitutions. Repository-depth
locators, nine selected pytest node IDs, and twenty workflow source/function
roots resolve to their actual final owners. The three checkpoint fixtures keep
their bytes and inodes; only their `current` paths change in the resource
manifest. Protected verifier tests, support, approved instructions, and approved
JSON remain untouched.

The newly relocated HSM contract tests receive documentation and narrative
comments. The 55-code-line semantic-anchor case now calls one 13-line helper
and contains 44 code lines. Inlining that helper reconstructs its original
executable body, including assertion order; no assertion or case is added or
removed. Evidence: `/tmp/ticket15-layout-final-test-proof.json` and
`/tmp/ticket15-layout-test-style-extraction.json`. These are static preservation
checks; serialized runtime validation remains separately recorded in the
master checklist.

Final packaging review found that the existing broad `models/` ignore rule hid
the canonical model source and mirrored tests. The two exact directory
exceptions preserve other ignored model artifacts. A new public size-checker
regression recognizes `.gitignore` while enforcing its existing 1,000-line
text limit: the 1,000-line case is accepted and the 1,001-line case rejected.
This adds one named test, two parametrized cases, and two assertions, bringing
the final inventory to 1,081 named tests, 4,514 assertions, and the same 17
fixtures across 195 Python files. Removing only this explicit addition allows
the final executable-AST proof to reconstruct all 1,080 pre-layout cases.
The intended red failure is recorded in
`/tmp/ticket15-layout-gitignore-red.log`; runtime validation belongs to the
serialized root validation record.
