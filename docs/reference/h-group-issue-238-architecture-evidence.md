# H-Group issue #238 architecture and workflow evidence

Issue #238 is slice 11 of PRD #227. This record is the slice-specific
completion ledger and the required final inventory. The branch point was
`381f8a94`; there were no pre-existing issue commits or working-tree changes.
The slice creates no HSM production folder and changes no H-Group semantic,
Game Authority, live-play, evaluation, or Willflame algorithm.

## Completion ledger

All 24 criteria were initially unchecked. Their exact text and clause-level
evidence follow.

The follow-up repair on `sandcastle/issue-238` preserves the evidence for the
22 criteria already checked in GitHub and strengthens only criteria 10 and 20,
which were the two criteria still unchecked when the repair began.

1. **Folder, rendering, replay, self-play, cross-play, proxy, belief, and training-triggered evaluation complete their supported behavior with canonical HSM implementation code unavailable.** Folder, rendering, replay, self-play, cross-play, proxy, belief, and training-triggered entry points are each imported in a fresh interpreter that rejects every canonical HSM import. Existing folder, rendering, replay, proxy, belief, and training-schedule behavior tests remain green.

2. **Normal no-debug Hanabi.live play completes its supported behavior with canonical HSM implementation code unavailable, and no HSM live-debugging route is restored.** The no-debug CLI test crosses import, stack start, join, accepted action, Saved Replay, and shutdown with both removed live HSM modules and canonical HSM modules unavailable. The new slice test independently completes no-stack Single Game configuration under the canonical HSM blocker. The residue inventory proves no debug entry point remains.

3. **Real external Willflame Bot raw cross-play retains its existing supported behavior and does not invoke a synthetic HSM comparison, local imitation, or alternate canonical HSM path.** The native Node Willflame Bot parity test passes for both bot seats through `willflame_interface`; the raw external URL seam passes; no synthetic comparison symbol, local bot imitation, or canonical HSM import exists in either workflow.

4. **Authority-neutral action conversion has one canonical Game Authority normalization owner rather than being copied into evaluation, live, Willflame, or HSM-specific adapters.** `replay/normalization.py::canonical_transition_from_action_id` remains the sole Canonical Transition conversion owner. Evaluation and live code do not define or import it. The Willflame bridge converts its external protocol only to a JAXMARL authority action ID and neither constructs Canonical Transitions nor imports HSM.

5. **Real Game Authority normalization adapters required by supported workflows remain and are explicitly distinguished from obsolete legacy adapters in the slice inventory.** The retained/obsolete adapter inventory below distinguishes the private real JAXMARL authority adapter, the real Willflame raw protocol bridge, and live layout/model adapters from every deleted synthetic, diagnostic, scenario, and forwarding adapter.

6. **Helpers and scenario machinery used only by tests are owned by tests when still necessary or are deleted; no test-only authority workflow remains in production ownership.** Worked Deck Orders, scenarios, exhaustive physical and capacity oracles, and the unavailable-HSM runner reside under `tests/`. Former production `scenarios.py`, `workflow_adapters.py`, and replay fixtures are absent.

7. **Evaluation HSM wrappers, callbacks, sidecars, metrics, semantic workloads, and synthetic comparison routes are deleted with their configurations, schemas, imports, and implementation-coupled tests.** The zero-residue gate rejects their former symbols across production Python, YAML, and packaging configuration. H-Group evaluation uses raw JAXMARL authority and emits only existing score/policy results.

8. **Live-debug workers, transports, caches, polling, compatibility calculations, policy-proposal paths, selected-action profiler paths, and their dormant or disabled entry points are deleted.** Parent and nested Hanabi.live trees contain no HSM implementation file. Removed-route symbols and configuration are absent; rejected historic configuration is covered by live configuration tests.

9. **Broad live or host-history dependencies retained only to provide action geometry are replaced by the authoritative neutral boundary and then deleted; no parallel conversion adapter remains.** Canonical Transition geometry is private to canonical replay normalization. Normal live modules do not import replay or HSM. The real Willflame bridge owns only its distinct external-protocol/JAXMARL boundary.

10. **Workflow-disconnection evidence exercises each named evaluation and live workflow with canonical HSM implementation code unavailable and fails if a direct, lazy, optional, reflective, callback, subprocess, or fallback dependency survives.** A test-owned `sitecustomize` blocker now makes the canonical HSM physical source unavailable under both package aliases in each fresh workflow process and every inherited Python child. It records attempted loads before raising, so swallowed optional or fallback attempts still fail the parent proof. The focused runtime matrix executes folder summaries, self-play and cross-play scheduling, rendering, Saved Replay opening, raw proxy authority, belief scheduling, training-triggered proxy evaluation, full no-debug live play through an accepted random-bot action and Saved Replay, and the external Willflame URL seam. Separate mutation-sensitivity cases prove that direct, lazy, optional, reflective-module, reflective-file, callback, subprocess, and fallback access each makes the evidence fail.

11. **HSM absence is established without weakening or removing the workflows themselves, their Game Authority legality, or their existing externally observable results.** Existing folder summaries, render results, explicit Game Seed behavior, replay opening, proxy raw-authority state, live Saved Replay, Willflame action/score parity, and JAXMARL legal-action projection tests pass unchanged.

12. **Real Willflame coverage uses the supported external raw cross-play seam rather than synthetic comparison fixtures that could conceal a production dependency.** Validation invokes the vendored native Node H-Group bot and replays its actions through the public bridge for both seats. A separate test exercises `run_eval` with an external bot URL. Neither test imports canonical HSM.

13. **Existing Game Authority, evaluation, live, Willflame, and HSM behavior is preserved by moving or reconnecting authoritative ownership; no relevant normalization, action conversion, workflow, or semantic algorithm is independently reimplemented.** This slice moves only configuration ownership: generic legacy verifier resolution no longer imports HSM, and selected-action training constructs `HGroupRuntime` through its owned `from_config`. No game or semantic formula changed.

14. **No compatibility facade, translator chain, fallback, dual workflow, feature-flagged old path, comparison-only implementation, or unreachable backup remains.** Generic `get_convention_runtime`, `FlatVerifierRuntime`, and `h_group_config` were deleted instead of retained as facades. Static residue and import gates cover every listed alternate-path form.

15. **Obsolete adapters, schemas, configuration, capacities, callbacks, caches, metrics, imports, dependency declarations, tests, and documentation are deleted or reconciled in the same slice as the behavior they supported.** The inventory below accounts for each category. Current reality is recorded here; older issue-specific references remain clearly labelled historical snapshots rather than current interfaces.

16. **The finished workflow boundaries are cohesive and do not consolidate removed behavior into a new evaluation, live, adapter, core, common, helper, utility, facade, or other replacement monolith; shallow forwarding wrappers are also absent.** The slice adds no production module. `conventions/utils.py` contracts from 181 to 120 lines and becomes legacy-verifier-only; HSM configuration remains with HSM training.

17. **A slice-specific zero-residue inventory accounts for every pre-slice and transitional evaluation, live-debug, synthetic-comparison, Willflame-adjacent, selected-profiler, and authority-adapter route as either the one retained supported owner or deleted, with no unresolved residue.** See the complete route inventory below; every row has a retained owner or a verified deletion.

18. **This slice creates no new HSM production folder, and no empty adapter package, forwarding module, compatibility re-export, or placeholder directory remains after deletion.** The final tree below contains no new production file or folder. The conformance test rejects empty HSM directories and generic replacement folders; direct inspection found no empty live adapter package.

19. **Test-only helpers and scenarios reside under test ownership or are deleted; no test-only implementation remains in production ownership.** The moved/deleted helper inventory below names every retained test owner and former production owner.

20. **Static and runtime dependency evidence proves every named unrelated workflow cannot reach HSM implementation code through any direct, lazy, optional, reflective, callback, subprocess, or fallback edge.** The static proof is a physical-file, root-specific transitive graph for folder, rendering, replay, self-play, cross-play, proxy, belief, training-triggered, normal-live, and external-Willflame workflows. It resolves canonical and script-style aliases, imports in every execution scope and branch, reflective import/file-load APIs, production callback owners, `python file.py` targets, and `python -m` targets. Route-sensitive roots distinguish the permitted selected-action training import from its unrelated raw-score and belief callbacks. Every root closure has no HSM file and no unresolved reflective target; analyzer mutation cases independently establish all seven prohibited edge classes. The inherited runtime audit supplies matching executed evidence across process boundaries.

21. **The final module dependency graph is acyclic, preserves genuine Game Authority ownership, and contains no private implementation reach-through; owned types, schemas, capacities, and invariants are colocated with their behavior.** The 111-module HSM graph has 436 local edges and zero cycles. External code reaches only the package-root selected training contract; profiler implementation remains behind its installed command. HSM config validation is colocated in `h_group/config.py`.

22. **No generic dumping ground, forwarding or re-export layer, compatibility facade, arbitrary shard, shallow wrapper, speculative seam or adapter, or distributed monolith remains.** The folder-name gate rejects `core`, `common`, `helpers`, `utils`, `models`, `contracts`, and `engine` within HSM. The slice removes a generic runtime union and adds no module or seam.

23. **Every handwritten H-Group production file is at most 1,000 physical lines, every function or method above 200 lines has explicit decomposition and cohesion review, and none exceeds 300 lines; comments and docstrings are counted and no waiver is used.** All 111 files and all functions are counted by the conformance test. The largest file is 990 lines, the largest function is 295 lines, and the explicit review is recorded below.

24. **The ticket attaches its final affected tree, responsibility/interface/dependency map, HSM-unreachability evidence, size report, export inventory, deleted legacy-file/package/dependency inventory, moved test-helper inventory, and explicit no-empty-adapter/no-catch-all/no-forwarder confirmation.** Every named artifact is a section of this record.

## Final affected tree

```text
docs/reference/
  h-group-issue-238-architecture-evidence.md
src/obl/obl_train/
  conventions/
    h_group/
      config.py
      training.py
    utils.py
  proxy_eval/
    sample_crossplay.py
  train.py
tests/
  test_hsm_free_workflows.py
  obl/obl_train/conventions/
    test_configuration_routes.py
```

No submodule entry changed. The final gitlink modes and commits remain:

| Path | Mode | Commit | Nested state |
| --- | ---: | --- | --- |
| `third_party/hanabi-live` | 160000 | `933edec105061c71165810d7163efca076817cca` | clean, detached at recorded commit |
| `third_party/willflame-bot` | 160000 | `0e4c0ea8188e3907f408eeb49410e64422141a77` | clean, detached at recorded commit |

## Responsibility, interface, and dependency map

| Owner | Responsibility | Narrow interface | Permitted dependency direction |
| --- | --- | --- | --- |
| `conventions/utils.py` | Legacy unit and legacy flat verifier construction only | `get_verifier` | evaluation/training reproduction code → legacy verifier implementations; never HSM |
| `h_group/config.py` | Selected-action HSM configuration validation and MCVP option | `validate_h_group_training_config`, `mcvp_enabled_from_config` | HSM training → owned configuration |
| `h_group/training.py` | Selected-action training integration | `HGroupRuntime.from_config`, `wrap_environment` | package root → training → wrapper/composition |
| `train.py` | Compose either selected-action HSM training or a legacy verifier | package/CLI training entry | route selection → lazy package-root HSM contract or legacy verifier, never both; evaluation callbacks do not reach HSM |
| `proxy_eval/sample_crossplay.py` | Raw policy evaluation and legacy-only optional metrics | existing evaluation CLI/functions | proxy evaluation → raw JAXMARL authority; legacy config → `get_verifier` |
| `hanabi_live` | Hanabi.live Game Authority and normal/live Willflame orchestration | installed live CLI/control protocol | live → live authority only; no canonical HSM edge |
| `willflame_interface` | External native Willflame raw cross-play | `run_eval`, raw action bridge, WebSocket client | external bot protocol ↔ JAXMARL authority; no canonical HSM edge |
| `tests/test_hsm_free_workflows.py` | Runtime blocker and structural conformance evidence | pytest only | tests may inspect production; production never imports tests |

The static graph gate traces local physical files from each workflow root. It
resolves direct and branch-local imports, both runtime alias layouts,
reflective APIs, callback owners, and Python subprocess targets. The only
non-HSM source edge into canonical HSM remains the lazy route-selected import
inside `train.make_train`; it is reachable only after selecting the permitted
ADR 0023 selected-action pathway. Function-rooted training evaluation closures
exclude that composition edge and cannot reach HSM. The installed
`hsm-profiler` entry point remains the other supported path.

## Workflow HSM-unreachability evidence

| Workflow | Runtime root exercised with HSM unavailable | Preserved behavior evidence |
| --- | --- | --- |
| Folder | `eval_folder.run_folder_eval` | checkpoint selection and score summary complete |
| Rendering | `run_folder_eval(render=True)`, compact authority renderer | a single-game render result and complete authority snapshot are emitted |
| Replay | `hanabi_live.cli replay open` | Saved Replay is imported and its local replay URL is exposed |
| Self-play | `run_folder_eval(all_models=True)`, `get_cross_play_scores` | self-play summaries and explicit Game Seed range are preserved |
| Cross-play | `run_folder_eval(all_models=True)`, `get_cross_play_scores` | directed cross-play summaries and batching are preserved |
| Proxy | `sample_crossplay.maybe_wrap_env_with_conventions` | canonical configuration retains raw JAXMARL authority inside `LogWrapper` |
| Belief | `eval.evaluate` | canonical configuration omits unsupported belief evaluation; legacy configuration dispatches its supported callback and metrics |
| Training-triggered | `pipeline_train.run_proxy_eval`, training evaluation callbacks | the real proxy scheduler child completes with an empty checkpoint directory; callback closures and proxy fallback have HSM-free graphs |
| Normal live | `hanabi_live.cli play` | stack start, game creation/join, accepted random-bot child action, Saved Replay, and shutdown complete |
| External Willflame | `willflame_interface.eval_driver.run_eval` | external bot URL evaluation returns and writes its supported structured score result |

The runtime blocker rejects both `obl.obl_train.conventions.h_group` and
`conventions.h_group`, and patches source loading so a renamed module cannot
execute any file below the physical HSM root. Its append-only audit is shared
through inherited environment and `PYTHONPATH`, covering grandchildren even
when a caller ignores their exit status. The static graph proves callback and
process targets before execution; the runtime matrix crosses the folder
streaming subprocess, proxy scheduler child, proxy subprocess fallback, and
live random-bot child. The zero-residue symbol scan remains supplemental and is
not used as reachability evidence.

## Retained and obsolete normalization adapters

| Adapter or conversion | Disposition | Reason |
| --- | --- | --- |
| `replay/normalization.py::canonical_transition_from_action_id` | Retained canonical owner | Sole authority-action-ID to Canonical Transition implementation for HSM replay |
| `replay/normalization.py::JAXMARLHSMAdapter` | Retained, private to `CanonicalReplay` | Genuine selected-training/profiler JAXMARL Game Authority normalization; six direct authority tests pass |
| `willflame_interface/bridge.py` | Retained | Genuine external Willflame protocol ↔ JAXMARL authority conversion; does not construct Canonical Transitions |
| `hanabi_live/adapters/jaxmarl_layout.py` | Retained | Genuine seeded-layout adapter for supported live workflows |
| `hanabi_live/adapters/obl_model.py` | Retained | Genuine trained-model bot adapter required by ADR 0007 |
| HSM evaluation adapters and callbacks | Deleted | Unsupported evaluation HSM route |
| `willflame_comparison.py` synthetic adapter | Deleted | Synthetic comparison was not real Willflame behavior |
| `workflow_adapters.py` and scenario/replay fixture adapters | Deleted or test-owned | No supported production authority consumer |
| Hanabi.live HSM debug transport/worker adapters | Deleted from parent and nested repositories | Live debug is unsupported |

## Slice-specific zero-residue inventory

| Historical route family | Retained supported owner | Deleted or reconciled residue |
| --- | --- | --- |
| Folder/render/replay/self/cross evaluation HSM | Raw JAXMARL evaluation in `eval.py`, `eval_folder.py`, `utils.py` | `h_group/evaluation.py`, HSM wrappers, callbacks, sidecars, metrics, performance config/schema, coupled tests |
| Proxy evaluation HSM | `sample_crossplay.py` raw authority; legacy metrics only when explicitly legacy | Nested HSM wrapper, HSM metrics, generic runtime union imports |
| Belief evaluation HSM | Supported legacy verifier belief evaluation; no HSM convention-belief job | HSM discovery/substitution and unsupported HSM belief schedule |
| Training-triggered evaluation HSM | Raw score evaluation from training | HSM evaluation sidecars/metrics and selected-action profiling |
| Normal Hanabi.live | `hanabi_live.cli`, `single_game.py`, control protocol | HSM capability, diagnostics, inspector, polling, cache, worker, transport, compatibility calculation, debug config |
| Real Willflame live | `DockerComposeWillflameRuntime` and vendored native client | Native replacement/local imitation absent |
| Real Willflame raw cross-play | `willflame_interface.run_eval`, client, bridge | Synthetic HSM comparison callback, fixture schema, disagreement masks |
| Selected-action training | Package-root `HGroupRuntime` returning Follow/Violation | Generic mode/result facade, selected profiler, performance sidecar |
| Installed profiler | `hsm-profiler` command | Policy proposal and library evaluation facade |
| Authority normalization | Private `JAXMARLHSMAdapter` and sole canonical conversion owner | Transitional, synthetic, test-only, live-debug, forwarding normalization adapters |
| Scenario/oracle machinery | Test-owned files listed below | Production `scenarios.py`, root program fixture builder, replay fixtures, equality adapter |
| Generic configuration resolution | Direct HSM training contract plus legacy-only `get_verifier` | `get_convention_runtime`, `FlatVerifierRuntime`, `h_group_config` |

The static zero-residue symbols are `HSM_EVAL_DIAGNOSTICS`,
`HSM_EVAL_PERFORMANCE`, `HSMSelectedActionPerformanceSidecar`,
`JAXMARLHSMEvaluationDecision`, `JAXMARLHSMEvaluationState`,
`hsm_action_time`, `hsm_performance_sidecar`, `policy_proposal`,
`run_willflame_comparison`, `selected_action_profiler`, and
`willflame_comparison`. None occurs in final production/configuration source.

## Test-only helper inventory

| Test owner | Test-only responsibility |
| --- | --- |
| `tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py` | Worked Deck Orders, action histories, Grounded Repairs, and two-path scenario assertions |
| `tests/obl/obl_train/conventions/h_group/physical_csp_oracle.py` | Independent exhaustive physical oracle |
| `tests/obl/obl_train/conventions/h_group/capacity_proof_oracle.py` | Offline exhaustive capacity proof machinery |
| `tests/test_hsm_free_workflows.py` | Inherited physical-source blocker, root-specific dependency graph, executed workflow matrix, graph/runtime mutation cases, cycle/size checks, and supplemental zero-residue gate |

No test helper moved into production in this slice. Former production
`scenarios.py`, `workflow_adapters.py`, replay fixtures, synthetic comparison
fixtures, and test-only program construction remain deleted.

## Public export inventory

| Seam | Final exports |
| --- | --- |
| H-Group package root | `FollowViolation`, `HGroupRuntime` |
| Selected-action configuration on `HGroupRuntime` | `from_config` |
| Installed process | `hsm-profiler` |
| Evaluation | Existing evaluation CLIs/functions; no HSM result, callback, metric, or sidecar export |
| Live | Existing Hanabi.live CLI/control interfaces; no HSM debug export |
| Willflame | `willflame_interface` raw evaluation/client/bridge; no comparison export |

There is no compatibility re-export, forwarding module, private HSM
reach-through, or generic public HSM result.

## Physical size and cohesion review

The conformance test counts comments and docstrings. It reports 111 handwritten
HSM Python files, largest file `rules/relationships/emission.py` at 990 lines,
and no file over 1,000. The two affected HSM files are `config.py` at 70 lines
and `training.py` at 60 lines.

Every function above 200 physical lines was reviewed:

| Lines | Function | Cohesion/decomposition review |
| ---: | --- | --- |
| 295 | `history/source_advancement.py::project_source_graph_boundary` | Retain: one Source-graph boundary projection; phase helpers are already separate owners |
| 289 | `rules/clues/outputs.py::_append_clue_output_rows` | Retain: one fixed-shape clue-output packing transaction |
| 269 | `rules/relationships/emission.py::_append_connection_tables` | Retain: one Play Connection table emission transaction |
| 262 | `solver/decisions.py::_scoped_relevant_decisions` | Retain: one deterministic Decision relevance calculation |
| 259 | `rules/clues/context.py::prepare_clue_context` | Retain: one canonical clue-context preparation from a Replay Boundary |
| 255 | `rules/relationships/emission.py::_append_relationship_outputs` | Retain: one relationship-output emission transaction |
| 250 | `solver/propagation.py::_apply_identity_relations` | Retain: one identity-relation propagation pass |
| 249 | `projections/profiler.py::_profile_telemetry_from_result` | Retain: one same-solve profiler telemetry projection |
| 238 | `solver/plan_storage.py::_empty_tables` | Retain: one schema-complete fixed-shape table constructor |
| 238 | `solver/activation.py::_reduce_output_contributions` | Retain: one output-contribution reduction kernel |
| 236 | `history/source_view.py::source_graph_view` | Retain: one read-only chronological Source graph view |
| 233 | `replay/archive.py::initialize_archive` | Retain: one Archive Generation initialization transaction |
| 230 | `rules/relationships/emission.py::_append_obligation_tables` | Retain: one Connection Obligation table emission transaction |
| 228 | `history/source_graph.py::compile_source_graph` | Retain: one chronological Source graph compilation |
| 208 | `replay/archive.py::_record_card_jax` | Retain: one transformed card-transition reducer |
| 204 | `solver/knowledge.py::solve_knowledge_frame_cached` | Retain: one cached exact Knowledge Frame solve |
| 204 | `rules/relationships/emission.py::append_clue_relationship_rows` | Retain: one clue relationship row emission transaction |

Each is below the 300-line hard gate. Each already delegates separable phases
to cohesive domain helpers; another split would create shallow state-passing
wrappers rather than a deeper module. No waiver is used.

## Final validation

- `uv sync` passed.
- `uv run python -c "import jax; print('JAX:', jax.__version__)"` reported JAX 0.4.33.
- The targeted evaluation/configuration/folder/inference/manual/bridge set passed 86 tests.
- The targeted no-debug live, Saved Replay, and Compose-managed Willflame set passed 3 tests.
- The external raw Willflame URL node passed.
- The native vendored Willflame Bot parity node passed for both seats.
- `tests/obl/obl_train/conventions/h_group/test_workflow_adapters.py` passed all 6 tests in its sole H-Group pytest process.
- `uv run python -m compileall -q src tests` passed.
- `git diff --check` passed.

The follow-up repair for criteria 10 and 20 additionally passed:

- All 31 nodes in `uv run pytest tests/test_hsm_free_workflows.py -q`.
- The 9 nearest existing folder, self-play, cross-play, rendering, replay,
  proxy, normal-live, and external-Willflame workflow nodes.
- All 23 route-validation nodes in
  `tests/obl/obl_train/conventions/test_configuration_routes.py`.
- The 2 short, explicitly selected H-Group training-schedule nodes proving raw
  evaluation runs and unsupported belief evaluation is not scheduled.
- A fresh JAX import check, followed by the syntax and whitespace checks above.

The H-Group aggregate guardrail was respected: no H-Group directory, glob,
loop, or broader suite was collected. No training, benchmark, W&B, or broad
JAX workload ran.

## Explicit final confirmations

There is no empty adapter package, HSM production placeholder, catch-all,
forwarder, compatibility re-export, generic result facade, private
implementation reach-through, dependency cycle, fallback, comparison path,
feature-flagged old route, test-only production workflow, or distributed
replacement monolith. Both submodules are unchanged and clean.
