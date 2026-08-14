# H-Group issue #231 architecture evidence

This report records the final implementation evidence for issue #231 under the
constrained-RL PRD #227. The implementation preserves the two retained
workflows and moves the rule families into cohesive owners under
`rules/clues/`; it does not add a third workflow or a compatibility route.

## Behavioral and ownership result

| Requirement | Final evidence |
| --- | --- |
| Focus and side Good Touch | `good_touch.append_good_touch` consumes `ActionLocalClueContext`, constructs focus and side physical clauses, and emits Good Touch Action Licenses and Card Notes. Only newly touched cards are constrained; a known-Trash side card is omitted from the future-play predicates. |
| Duplicate conditions | `good_touch._unary_duplicate_identity_masks` and `_duplicate_conditions` are the sole unary and correlated-copy algorithms. Correlated clauses retain Stable Card pairs and singleton identity masks directly in Good Touch licenses. No duplicate projection carrier remains. |
| Known Trash | `good_touch.known_trash_slots` owns the pre-action literal test. `append_good_touch` applies the side exception, `historical_good_touch_facts` applies the same exception at the source boundary, and Save/MCVP receive only the direct action-local fact they require. |
| Save Principle | `save_principle._save_principle_meaning` contains every applicability condition and authorized exception. `append_save_principle` constructs ordinary and guarded physical rows and directly emits its Action Licenses and evidence. |
| Tempo | `tempo.append_tempo` is the sole Tempo calculation and directly emits Tempo evidence. Its truth is supported Play, no newly touched card, and no Prompt/Finesse connection. |
| MCVP | `mcvp.append_mcvp` is the sole MCVP calculation and directly emits its Follow/Violation licenses. It remains statically gated by `request.mcvp_enabled`; `config.mcvp_enabled_from_config` remains default-off. |
| Current and history | `action_plan.compile_clue_action_plan` invokes the same four owners for current candidates and accepted historical actions. Current contexts are prepared at the target Replay Boundary; historical contexts are prepared chronologically and reused at their pre-action source boundary. `good_touch.historical_good_touch_facts` supplies the same owner's source-acceptance calculation needed to build effective chronology. |
| Hierarchy | Owners write classifier-specific Action Licenses directly. `solver.activation.activate_solution` scatters those active licenses and calls the sole `solver.hierarchy.reduce_hierarchy`; there is no clue conditional-classification or result-scan reducer. |
| Selected training | `test_direct_clue_rules_share_selected_action_projection`, `test_two_save_and_critical_save_share_selected_action_projection`, `test_save_principle_preserves_independent_bad_touch_at_selected_seam`, and `test_tempo_mcvp_uses_static_selected_action_profile` cover authoritative selected-action Follow/Violation. |
| Installed profiler | `test_direct_play_clue_matches_installed_profiler` runs the installed `hsm-profiler`, checks direct clue meanings/evidence and a historical response, then checks selected-training parity. |

The TDD pass caught a repeat-clue regression: a Tempo clue was initially made
to depend on the already-touched focus's Good Touch domain. The failing
selected-action Tempo/MCVP scenario established that Good Touch constrains only
newly touched cards; the Good Touch owner was corrected and all four targeted
selected-action scenarios then passed.

## Final affected folder tree

```text
src/obl/obl_train/conventions/h_group/
├── history/
│   └── source_projection.py
└── rules/
    ├── clues/
    │   ├── __init__.py
    │   ├── action_plan.py
    │   ├── availability.py
    │   ├── branch.py
    │   ├── context.py
    │   ├── direct_play.py
    │   ├── focused_saves.py
    │   ├── good_touch.py
    │   ├── history.py
    │   ├── license_storage.py
    │   ├── licenses.py
    │   ├── mcvp.py
    │   ├── output_storage.py
    │   ├── outputs.py
    │   ├── physical.py
    │   ├── relationships.py
    │   ├── save_principle.py
    │   └── tempo.py
    └── relationships/
        └── projection.py
```

The former root-level `rules/canonical.py` is deleted.

## Responsibility and interface map

| Module | Responsibility | Interface used outside the owner |
| --- | --- | --- |
| `clues/action_plan.py` | Sole action-local clue composition and row-capacity conjunction. | `compile_clue_action_plan` |
| `clues/context.py` | Canonical observer-relative clue input shared by current and historical actions. | `ActionLocalClueContext`, `prepare_clue_context` |
| `clues/good_touch.py` | Good Touch domains, focus/side clauses, known-Trash exception, duplicate algorithms, history source acceptance, owned capacity, licenses, and Card Notes. | `append_good_touch`, `historical_good_touch_facts`, `known_trash_slots`, `good_touch_license_capacity` |
| `clues/save_principle.py` | Save applicability/exceptions, guarded and direct physical rows, owned capacity, licenses, and evidence. | `append_save_principle`, `save_principle_license_capacity` |
| `clues/tempo.py` | Tempo classification and evidence. | `append_tempo` |
| `clues/mcvp.py` | Static default-off MCVP classification, priority contribution, and owned capacity. | `append_mcvp`, `mcvp_license_capacity` |
| `clues/licenses.py` | Focused-clue licenses and arithmetic composition of owner-provided capacity bounds. | `append_focused_clue_licenses`, `clue_action_license_capacity` |
| `clues/license_storage.py` | Mechanical packing of already-classified Action License columns. It does not infer a classifier, polarity, kind, physical formula, or applicability. | `append_rule_licenses` |
| `clues/output_storage.py` | Mechanical packing of already-classified Output/provenance columns. It does not infer evidence or meaning. | `append_rule_outputs` |
| `clues/outputs.py` | Direct focused meanings, direct Play evidence, Card Notes, and Focused Interpretation relationships not owned by this slice. | `append_direct_clue_outputs` |
| `clues/physical.py` | Signed physical DNF construction and storage for Prompt/Finesse/2-Save opportunities. The Finesse uniqueness algorithm moved here when the root catch-all was deleted. | `compile_clue_physical_semantics` and its constants |
| `clues/history.py` | Chronological construction of accepted clue Sources and canonical historical clue contexts. It delegates Good Touch calculation to the Good Touch owner. | `compile_historical_semantic_tape`, `install_clue_sources` |
| `history/source_projection.py` | Consumes canonical historical Source acceptance to project effective chronology. Its dead Good Touch domain cache was removed. | Existing history projection interfaces |
| `rules/relationships/projection.py` | Shared connection/history relation schemas. Its unused side–Good Touch reconstruction and imports were deleted. | Existing relationship projection interfaces |

The one durable package-level behavior interface remains the H-Group root's
selected-action surface. `rules/clues/__init__.py` deliberately exports
nothing; callers enter clue behavior through `compile_clue_action_plan`, not
through re-exports or owner-private functions.

## Dependency direction and cycle proof

Permitted direction is:

```text
replay/solver schemas
        ↓
clues/context + focused_saves + direct_play
        ↓
cohesive rule owners ──→ mechanical license/output storage
        ↓
clues/action_plan (composition)
        ↓
chronological_knowledge → exact solver → sole hierarchy reducer
```

The final intra-`rules/clues` edges relevant to this slice are:

```text
action_plan → context, good_touch, save_principle, tempo, mcvp,
              licenses, outputs, physical, branch, relationships
good_touch → context, license_storage, output_storage
save_principle → context, physical, license_storage, output_storage
tempo → context, output_storage
mcvp → context, license_storage
licenses → context, good_touch, save_principle, mcvp, license_storage
history → context, direct_play, good_touch
outputs → context, direct_play, physical, output_storage
physical → focused_saves
```

An AST import-graph check over every sibling module reported `cycles []` and
`private reach-through []`. No owner imports another owner's underscore-prefixed
implementation. `action_plan` is composition, not a semantic owner: its largest
function fell from 232 lines in #230's evidence to 188 lines and now only
prepares shared direct/focused facts, invokes owners, and appends unrelated
branch/relationship rows.

## Final public exports

`src/obl/obl_train/conventions/h_group/__init__.py` exports exactly:

- `FollowViolation`
- `HGroupRuntime`

`rules/clues/__init__.py` exports no symbols and explicitly states that it is
not a compatibility facade. No new root export, re-export facade, or legacy
alias was added.

## Zero-residue inventory

| Old or transitional region | Final disposition |
| --- | --- |
| `rules/canonical.py` Good Touch, duplicate projection `NamedTuple`, Save Principle, and mixed Finesse catch-all | File deleted. Good Touch/Save moved mechanically to their owners; Finesse uniqueness moved to `clues/physical.py`. |
| `clues/action_plan.py` duplicate projection, Good Touch payload, Save, Tempo, MCVP, classifier arrays, and generic semantic bundle construction | Deleted. The plan invokes the four owners directly. |
| `clues/licenses.py` 559-line generic classifier/opportunity reconstruction, correlated-duplicate carrier adapter, guarded rule reconstruction, and generic allocator | Deleted. The file now owns only focused-clue licenses and owner-capacity composition. |
| `clues/outputs.py` rule-specific Good Touch/Save/Tempo reconstruction and duplicated output allocator | Deleted. Rule-owned evidence moved to owners; the allocator moved once to storage-only `output_storage.py`. |
| Duplicated historical Good Touch algorithm in `clues/history.py` | Deleted. History calls `good_touch.historical_good_touch_facts`. |
| Unused `historical_side_good_touch_identity_masks`, its source-mask helper, and `HistoricalSemanticTimeline.good_touch_identity_mask_by_source_card` cache | Deleted from relationship/history modules together with constructors and imports. |
| Old proof-site names tied to `compile_clue_action_plan` reconstruction | Replaced by owner names in `capacity_proof_oracle.py`; the proof count and retained capacity coverage still pass. |
| Compatibility tests/adapters/diagnostics for the deleted paths | None remain and none were introduced. Existing tests exercise only the two retained public workflows. |

Repository searches find no `canonical_gtp`, `CanonicalGTP`,
`canonical_save_principle`, `append_clue_action_licenses`,
`append_clue_outputs`, deleted Good Touch timeline cache, or old
`compile_clue_action_plan_*` proof-site name in production or tests.

The two storage modules are the expressly permitted mechanical abstraction:
their callers must provide every semantic column. They cannot construct an
opportunity, choose a classifier, infer a meaning, or apply rule priority, so
they are neither a generic rule engine nor a distributed semantic monolith.

## Physical line-count report

Counts include comments and docstrings. The report covers every final
handwritten H-Group production file changed or added by this issue.

| File | Lines | Functions/methods (`name: physical lines`) |
| --- | ---: | --- |
| `history/source_projection.py` | 563 | `empty_historical_source_facts:34`; `batch_historical_source_facts:16`; `successful_play_by_boundary:17`; `empty_historical_semantic_timeline:20`; `project_historical_sources_at_boundary:299`; `matches_first_supported_lane:16`; `effective_geometry_from_projection:123`; `selected_reference:13` |
| `rules/clues/action_plan.py` | 351 | `_prepare_root_clue_contexts:71`; `reuse_historical:21`; `prepare_current:31`; `_append_action_local_clue:188`; `compile_clue_action_plan:58`; `emit_action:26`; `emit_valid:11` |
| `rules/clues/good_touch.py` | 457 | `correlated_duplicate_capacity:6`; `good_touch_license_capacity:4`; `known_trash_slots:10`; `_identity_domains:14`; `_unary_duplicate_identity_masks:48`; `_duplicate_conditions:77`; `_good_touch_payload:23`; `historical_good_touch_facts:43`; `append_good_touch:196` |
| `rules/clues/history.py` | 467 | `install_clue_sources:51`; `_historical_source_facts:112`; `_prepare_historical_clue_context:25`; `compile_historical_semantic_tape:217`; `compile_source:77` |
| `rules/clues/license_storage.py` | 101 | `append_rule_licenses:91` |
| `rules/clues/licenses.py` | 111 | `_focused_clue_license_capacity:4`; `clue_action_license_capacity:9`; `append_focused_clue_licenses:76` |
| `rules/clues/mcvp.py` | 62 | `mcvp_license_capacity:4`; `append_mcvp:41` |
| `rules/clues/output_storage.py` | 186 | `append_rule_outputs:175` |
| `rules/clues/outputs.py` | 516 | `_focused_output_columns:33`; `_semantic_evidence_column:22`; `_prepare_card_note_coordinates:42`; `_append_clue_output_rows:289`; `_append_focused_interpretations:62`; `append_direct_clue_outputs:31` |
| `rules/clues/physical.py` | 540 | `_hidden_source_finesse_uniqueness:79`; `_append_physical_predicate_sets:121`; `pack_clause_axis:5`; `_combine_physical_semantic_variants:75`; `compile_clue_physical_semantics:215` |
| `rules/clues/save_principle.py` | 173 | `save_principle_license_capacity:4`; `_save_principle_meaning:23`; `append_save_principle:117` |
| `rules/clues/tempo.py` | 60 | `append_tempo:42` |
| `rules/relationships/projection.py` | 522 | `pack_public_play_prerequisites:46`; `pad_profile_decision_axis:14`; `map_valid_prefix:44`; `store_row:9`; `apply_effective_identity_restrictions:23`; `canonical_play_connection_projection:146`; `identity_lanes:39` |

Every file is below 1,000 lines. No function exceeds 300 lines. The four
functions over 200 lines received explicit cohesion review:

- `history/source_projection.py:project_historical_sources_at_boundary` (299)
  remains one vectorized projection of canonical Source lanes at a Replay
  Boundary. This issue only removed its dead cached input; splitting unrelated
  connection chronology would enlarge this slice and introduce partial state.
- `clues/outputs.py:_append_clue_output_rows` (289) owns one ordered batch of
  direct focused outputs and the matching Focused Interpretation row IDs. The
  mechanical Output/provenance writer is already extracted; splitting the
  coordinate batch would duplicate ordering and row-ID coupling.
- `clues/physical.py:compile_clue_physical_semantics` (215) owns one fixed-shape
  signed-DNF batch for the related Prompt/Finesse/2-Save physical variants.
  Clause storage, variant combination, and Finesse uniqueness are already
  decomposed into cohesive private functions.
- `clues/history.py:compile_historical_semantic_tape` (217) owns the single
  chronological scan whose state is needed to prepare later clue contexts.
  Rule calculation is delegated to owners and its nested source step is 77
  lines; further splitting would expose partial scan state.

The deleted `rules/canonical.py` was 532 lines. No arbitrary line-range shard,
facade, generic `core/common/helpers/utils/models/contract/engine` module, or
shallow forwarding constellation replaced it.

## Validation evidence

All H-Group pytest invocations selected one explicitly relevant file or nodes
from that file, and only one pytest process ran at a time.

| Command | Result |
| --- | --- |
| `uv run python -c "import jax; print('JAX:', jax.__version__)"` | `JAX: 0.4.33` |
| `uv run pytest -q tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py::test_direct_clue_rules_share_selected_action_projection` | passed |
| `uv run pytest -q tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py::test_two_save_and_critical_save_share_selected_action_projection` | passed |
| `uv run pytest -q tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py::test_save_principle_preserves_independent_bad_touch_at_selected_seam` | passed |
| `uv run pytest -q tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py::test_tempo_mcvp_uses_static_selected_action_profile` | passed |
| `uv run pytest -q tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py::test_direct_play_clue_matches_installed_profiler` | passed; installed command, candidate evidence, historical response, and selected parity |
| `uv run pytest -q tests/obl/obl_train/conventions/h_group/test_config.py` | 3 passed; MCVP default-off/static option |
| `uv run pytest -q tests/obl/obl_train/conventions/h_group/test_capacity_proofs.py` | 13 passed; both retained shape families and reviewed emission inventory |
| `uv run python -m compileall -q src tests` | passed |
| `uv run black --check --fast` on all changed Python files | passed |
| `uv run flake8 --select=F` on all changed Python files | passed |
| AST sibling-import graph check | `cycles []`; `private reach-through []` |
| `git diff --check` | passed |

No aggregate H-Group suite, training job, performance benchmark, W&B command,
or prohibited broad JAX target was run.
