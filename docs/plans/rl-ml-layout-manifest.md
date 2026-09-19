# Final ML package layout

Ticket 15 source/test relocation manifest. Canonical HSM, profiler, verifier,
approvals, configuration resources, and archived run artifacts keep their owners.
No runtime implementation is duplicated and no forwarding imports are retained.

## Source modules

| Before | After |
|---|---|
| `src/rl/action_prefix.py` | `src/rl/game/action_prefix.py` |
| `src/rl/agent.py` | `src/rl/models/agent.py` |
| `src/rl/bc.py` | `src/rl/training/bc.py` |
| `src/rl/belief_evaluation.py` | `src/rl/evaluation/belief_evaluation.py` |
| `src/rl/checkpoint_storage.py` | `src/rl/models/checkpoint_storage.py` |
| `src/rl/cli_progress.py` | `src/rl/cli/cli_progress.py` |
| `src/rl/cross_play.py` | `src/rl/evaluation/cross_play.py` |
| `src/rl/cross_play_rollout.py` | `src/rl/evaluation/cross_play_rollout.py` |
| `src/rl/eval.py` | `src/rl/evaluation/eval.py` |
| `src/rl/eval_folder.py` | `src/rl/evaluation/eval_folder.py` |
| `src/rl/eval_inference.py` | `src/rl/evaluation/eval_inference.py` |
| `src/rl/evaluation_environment.py` | `src/rl/envs/evaluation_environment.py` |
| `src/rl/evaluation_plots.py` | `src/rl/evaluation/evaluation_plots.py` |
| `src/rl/evaluation_report.py` | `src/rl/evaluation/evaluation_report.py` |
| `src/rl/game_layout.py` | `src/rl/game/game_layout.py` |
| `src/rl/game_render.py` | `src/rl/evaluation/game_render.py` |
| `src/rl/game_seed.py` | `src/rl/game/game_seed.py` |
| `src/rl/game_seed_contract.py` | `src/rl/game/game_seed_contract.py` |
| `src/rl/hanabi_render.py` | `src/rl/evaluation/hanabi_render.py` |
| `src/rl/ippo_hdr.py` | `src/rl/training/hdr/ippo_hdr.py` |
| `src/rl/ippo_hdr_ah2ac2.py` | `src/rl/training/hdr/ippo_hdr_ah2ac2.py` |
| `src/rl/ippo_hdr_logging.py` | `src/rl/training/hdr/ippo_hdr_logging.py` |
| `src/rl/ippo_hdr_recurrent_logging.py` | `src/rl/training/hdr/ippo_hdr_recurrent_logging.py` |
| `src/rl/ippo_hdr_recurrent_rollout.py` | `src/rl/training/hdr/ippo_hdr_recurrent_rollout.py` |
| `src/rl/ippo_hdr_recurrent_setup.py` | `src/rl/training/hdr/ippo_hdr_recurrent_setup.py` |
| `src/rl/ippo_hdr_recurrent_update.py` | `src/rl/training/hdr/ippo_hdr_recurrent_update.py` |
| `src/rl/ippo_hdr_rollout.py` | `src/rl/training/hdr/ippo_hdr_rollout.py` |
| `src/rl/ippo_hdr_setup.py` | `src/rl/training/hdr/ippo_hdr_setup.py` |
| `src/rl/ippo_hdr_update.py` | `src/rl/training/hdr/ippo_hdr_update.py` |
| `src/rl/jax_flax_compat.py` | `src/rl/models/jax_flax_compat.py` |
| `src/rl/manual_game.py` | `src/rl/evaluation/manual_game.py` |
| `src/rl/networks.py` | `src/rl/models/networks.py` |
| `src/rl/pipeline_train.py` | `src/rl/pipelines/pipeline_train.py` |
| `src/rl/production_step.py` | `src/rl/training/production_step.py` |
| `src/rl/recurrent.py` | `src/rl/models/recurrent.py` |
| `src/rl/rollout.py` | `src/rl/envs/rollout.py` |
| `src/rl/train.py` | `src/rl/training/train.py` |
| `src/rl/training_evaluation.py` | `src/rl/training/training_evaluation.py` |
| `src/rl/training_loop.py` | `src/rl/training/training_loop.py` |
| `src/rl/training_metrics.py` | `src/rl/training/training_metrics.py` |
| `src/rl/training_setup.py` | `src/rl/training/training_setup.py` |
| `src/rl/training_types.py` | `src/rl/training/training_types.py` |
| `src/rl/training_update.py` | `src/rl/training/training_update.py` |
| `src/rl/wrappers.py` | `src/rl/envs/wrappers.py` |

## Test ownership

Application tests follow their source directories. Repository-script tests use
`tests/scripts`; packaging and repository-metadata tests use `tests/repository`,
as explicitly approved by the user. The complete test/helper/fixture mapping
below was recorded before those files moved.

| Before | After |
|---|---|
| `tests/checkpoint_test_support.py` | `tests/rl/models/checkpoint_test_support.py` |
| `tests/fixtures/rcpo_eval_checkpoint/config.yaml` | `tests/rl/models/fixtures/rcpo_eval_checkpoint/config.yaml` |
| `tests/fixtures/rcpo_eval_checkpoint/seed_0.safetensors` | `tests/rl/models/fixtures/rcpo_eval_checkpoint/seed_0.safetensors` |
| `tests/fixtures/rcpo_eval_checkpoint/seed_1.safetensors` | `tests/rl/models/fixtures/rcpo_eval_checkpoint/seed_1.safetensors` |
| `tests/hanabi_live/test_obl_model_adapter.py` | `tests/hanabi_live/adapters/test_obl_model_adapter.py` |
| `tests/hsm_workflow_cases.py` | `tests/rl/conventions/h_group/hsm_workflow_cases.py` |
| `tests/hsm_workflow_test_support.py` | `tests/rl/conventions/h_group/hsm_workflow_test_support.py` |
| `tests/rl/constraints/test_adaptive_constraint_smoke_config.py` | `tests/rl/training/test_adaptive_constraint_smoke_config.py` |
| `tests/rl/constraints/test_adaptive_training_wiring.py` | `tests/rl/training/test_adaptive_training_wiring.py` |
| `tests/rl/conventions/test_adaptive_constraint_wrapper.py` | `tests/rl/envs/test_adaptive_constraint_wrapper.py` |
| `tests/rl/conventions/test_adaptive_logging.py` | `tests/rl/training/test_adaptive_logging.py` |
| `tests/rl/evaluation_test_support.py` | `tests/rl/evaluation/evaluation_test_support.py` |
| `tests/rl/manual_game_test_support.py` | `tests/rl/evaluation/manual_game_test_support.py` |
| `tests/rl/test_cli_progress.py` | `tests/rl/cli/test_cli_progress.py` |
| `tests/rl/test_eval_folder.py` | `tests/rl/evaluation/test_eval_folder.py` |
| `tests/rl/test_eval_folder_execution.py` | `tests/rl/evaluation/test_eval_folder_execution.py` |
| `tests/rl/test_eval_folder_remote.py` | `tests/rl/evaluation/test_eval_folder_remote.py` |
| `tests/rl/test_eval_inference.py` | `tests/rl/evaluation/test_eval_inference.py` |
| `tests/rl/test_game_layout.py` | `tests/rl/game/test_game_layout.py` |
| `tests/rl/test_game_render.py` | `tests/rl/evaluation/test_game_render.py` |
| `tests/rl/test_game_seed.py` | `tests/rl/game/test_game_seed.py` |
| `tests/rl/test_manual_game.py` | `tests/rl/evaluation/test_manual_game.py` |
| `tests/test_changed_size_check.py` | `tests/scripts/test_changed_size_check.py` |
| `tests/test_dependency_tooling.py` | `tests/repository/test_dependency_tooling.py` |
| `tests/test_h_group_architecture_acceptance.py` | `tests/rl/conventions/h_group/test_h_group_architecture_acceptance.py` |
| `tests/test_h_group_integration_boundaries.py` | `tests/rl/proxy_eval/test_h_group_integration_boundaries.py` |
| `tests/test_h_group_performance_contract.py` | `tests/rl/conventions/h_group/test_h_group_performance_contract.py` |
| `tests/test_h_group_semantic_anchor_contract.py` | `tests/rl/conventions/h_group/test_h_group_semantic_anchor_contract.py` |
| `tests/test_hsm_free_workflows.py` | `tests/rl/conventions/h_group/test_hsm_free_workflows.py` |

`tests/hanabi_live/test_layout.py` keeps layout validation and color mapping.
Exactly `test_jaxmarl_adapter_resolves_valid_deck_order_and_seat_order` and
`test_jaxmarl_adapter_reports_import_separately_from_layout_resolution` move
to `tests/hanabi_live/adapters/test_jaxmarl_layout.py`, preserving decorators
and executable bodies. No test functions are imported into another test module.

`tests/rl/test_lightweight_imports.py` remains the package-root contract.
Protected verifier tests, support, and approvals keep their existing paths and
bytes. The root test directory retains only its package bootstrap. Test helpers
and checkpoint fixtures follow their canonical source owners; script and
repository-metadata exceptions above are explicitly authorized.

The direct moves preserve all three checkpoint fixture byte streams and inodes.
Root-relative test locators are adjusted only for their increased directory
depth, and checkpoint lookups use the mirrored model-fixture directory. Ten
empty package markers make the new test owners importable without side effects.
The move/split audit preserves all 1,080 named tests and decorator expressions,
4,512 assertion ASTs, and 17 fixture declarations. Only added docstrings/comments
are ignored when comparing the five affected Live layout functions; their
executable bodies remain identical. Seven protected verifier/test/data files
remain unchanged. Global source/support import and pytest node-path updates are
verified by the final source/test namespace audits after all coordinated moves.
