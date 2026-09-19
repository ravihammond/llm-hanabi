# RL package migration

Fixed starting revision: `df844b204234bc02e397ced47a661640967f821c`.
Integration branch: `rl-package-integration`.

Work proceeded strictly in ticket order. All 16 tickets are complete, including the local merge into `hgroup-ravi`.
Use subagents for independent work within the active ticket as much as practical.
Create fresh `ticket<N>_<descriptive_task>` agents for each ticket, including
nested agents. Never reuse, rename, resume, or reassign an older ticket's agent
for a later ticket. Same-ticket follow-up work may reuse that ticket's agents.
Finish all subagent work for the current ticket before creating the next set.
Keep pytest processes serialized and required benchmarks uncontended; root
verifies and reports each acceptance criterion individually.

Maintain two checklist views. Print every ticket and criterion before initial
implementation, immediately after each completed ticket, and after all tickets
are complete in the final response. After each other individually verified
criterion, mark it complete and print only the current ticket's complete
checklist. Do not batch updates. Print the required view directly in a visible
assistant message; tool output, file updates, links, and summaries do not
substitute for it. Preserve all criteria and verified checkbox states.

## Master checklist

Requirements are listed within each applicable ticket. All 16 tickets are complete.
The final integration is verified on the original parent branch, `hgroup-ravi`.

### 1. Establish behavioral references and the required validation gates

- [x] Confirm the actual starting verifier results; do not assume the remembered 32 differences are still current.
- [x] Record measured timing and memory, clearly distinguishing measurements from checked-in expectations.
- [x] A starting performance failure blocks the refactor; it does not authorize changing logic or weakening thresholds.
- [x] Inventory distinguishes moved tests, split tests, retired tests, supported prototypes, and historical experiments.
- [x] Size-check tests cover nested functions, multiline statements, comments, and docstrings.

### 2. Introduce lightweight `rl` helpers without breaking existing callers

- [x] Seed construction, physical deck reconstruction, prefix parsing, and progress behavior remain unchanged.
- [x] Importing `rl`, the seed contract, action parser, and progress module remains JAX-free.
- [x] Helper tests use the new package.
- [x] No permanent compatibility package or second HSM implementation is introduced.

### 3. Prepare the main training and reward workflow

- [x] IPPO, high-entropy IPPO, and RCPO with HSM rewards run successfully, and their controlled updates, policy outputs, reward/cost feedback, and metrics match Ticket 1.
- [x] JIT/scan boundaries, pytree fields, and Flax scopes remain unchanged.
- [x] HSM semantic calculations are not rewritten.
- [x] Existing public imports remain usable until the coordinated namespace move.

### 4. Prepare checkpoint evaluation and manual play

- [x] Existing checkpoints produce identical inference actions and recurrent carries.
- [x] Parameter names, serialization, seed selection, and evaluation outputs remain unchanged.
- [x] Shared evaluation functionality has one owner; consumers do not receive separate replacement implementations.
- [x] All changed or relocated evaluation, checkpoint, and manual-play modules and their tests meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [x] Evaluation and checkpoint extraction preserves numerical expressions, RNG splitting order, JAX transformations, shapes, dtypes, recurrent state, Flax parameter names, and checkpoint formats; introduce no algorithmic optimizations.
- [x] Preserve existing evaluation/manual-play test assertions and expected outputs, and keep retained JSON fixtures and binary checkpoints byte-identical.
- [x] After evaluation extraction, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 5. Prepare proxy evaluation and pipeline execution

- [x] Existing proxy fixtures produce the same actions and scores.
- [x] Configuration selection, subprocess failures, output locations, and frozen pipeline configuration behavior are preserved.
- [x] Bare `multi_layer_lstm` imports resolve to the existing proxy implementation.
- [x] Committed proxy model assets remain byte-identical.
- [x] All changed or relocated proxy/pipeline modules, extracted helpers, and their tests meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [x] Proxy policy construction and rollout extraction preserve numerical expressions, RNG splitting order, JAX transformations, shapes, dtypes, recurrent state, Flax parameter names, and checkpoint formats; introduce no algorithmic optimizations.
- [x] Preserve existing proxy/pipeline test assertions and expected scores; retained JSON configuration resources and binary model assets remain byte-identical.
- [x] After proxy/pipeline preparation, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 6. Prepare imitation learning and dataset workflows

- [x] Dataset fields, ordering, splits, masks, dropout RNG use, and checkpoint names remain unchanged.
- [x] Conversion and validation preserve existing command behavior.
- [x] Required dataset and cloning-code relocation is complete without requiring cloning training to run or repairing pre-existing failures.
- [x] Only genuinely identical shared behavior is centralized.
- [x] All changed or relocated dataset, conversion, retained cloning, and shared-helper modules and their tests meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [x] Dataset and cloning-code extraction preserves existing numerical expressions, RNG splitting order, JAX transformations, shapes, dtypes, recurrent state, Flax parameter names, and checkpoint formats by structural review; do not introduce algorithmic optimizations or expand trainer execution beyond the three supported workflows.
- [x] Preserve retained dataset/conversion/cloning test assertions and expectations, including shared-helper tests moved out of AH2AC2; retained JSON datasets, fixtures, and binary resources remain byte-identical.
- [x] After dataset/shared-helper preparation, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 7. Prepare feedforward training and best-response workflows

- [x] Required structural preparation preserves the existing expressions without requiring HDR/best-response or toy training to run.
- [x] RNG order, optimizer updates, advantage arithmetic, and JAX transformations remain unchanged.
- [x] Retained examples satisfy the style requirements; they are not silently retired.
- [x] No generalized training framework is introduced.
- [x] All changed or relocated retained feedforward/HDR modules, shared helpers, examples, and their tests meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [x] Feedforward/HDR extraction preserves shapes, dtypes, recurrent state where used, Flax parameter names, and checkpoint formats alongside the existing arithmetic and RNG requirements; verify structurally without executing excluded trainers or introducing algorithmic optimizations.
- [x] Preserve retained trainer/example test assertions and expectations, and keep retained JSON fixtures and binary model resources byte-identical.
- [x] After feedforward structural preparation, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 8. Prepare recurrent training workflows

- [x] Existing Flax module names and parameter-shape expressions are preserved structurally; HDR checkpoint execution is not required.
- [x] Recurrent carries, reset timing, scan axes, masks, schedules, and RNG progression are preserved.
- [x] Required recurrent-helper migration is complete without requiring HDR training to run or repairing pre-existing failures.
- [x] Existing arithmetic remains in the same order.
- [x] All changed or relocated retained recurrent/HDR modules, shared helpers, and their tests meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [x] Recurrent extraction preserves JAX transformation boundaries, shapes, dtypes, Flax parameter paths, and checkpoint formats alongside the existing carry, mask, arithmetic, and RNG requirements; verify structurally without executing HDR or introducing algorithmic optimizations.
- [x] Preserve retained recurrent-workflow and shared-helper test assertions and expectations, and keep retained JSON fixtures and binary checkpoints byte-identical.
- [x] After recurrent structural preparation, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 9. Prepare Hanabi Live and Willflame consumers

- [x] The committed-checkpoint Live adapter test still agrees with evaluation inference.
- [x] Live configuration, preset actions, physical card ordering, and protocol behavior remain unchanged.
- [x] Willflame evaluation retains its action traces, aggregation, and results.
- [x] Live integration tests stay under `tests/hanabi_live`; interface tests stay under `tests/willflame_interface`.
- [x] Algorithm-specific class and checkpoint names containing `OBL` remain unchanged.
- [x] All changed or relocated affected Live/Willflame modules, extracted helpers, and their tests meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [x] Live and Willflame inference preserve numerical expressions, RNG splitting order, JAX transformations, shapes, dtypes, recurrent state, Flax parameter names, and checkpoint formats wherever those paths are affected; introduce no algorithmic optimizations.
- [x] Preserve adapter/protocol/evaluation test assertions and expectations; retained replay JSON and committed binary checkpoints remain byte-identical.
- [x] Any profiler integration checks preserve approval/capture safeguards and never invoke the game-capture command or regenerate approved games.
- [x] After consumer preparation, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 10. Flatten active RL source and tests into the new namespace

- [x] Active training and evaluation import through `rl`.
- [x] Ordinary test cases retain their assertions, markers, fixture scope, and package-qualified imports.
- [x] HSM source remains functionally identical.
- [x] Generated outputs and saved source snapshots are excluded from automatic code rewriting.
- [x] No approved file moves as an incidental consequence of moving a parent directory.
- [x] All changed or relocated RL/HSM modules and tests, including import-only changes meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [x] Namespace and helper-import changes preserve numerical expressions, RNG splitting order, JAX transformations, shapes, dtypes, recurrent state, Flax parameter names, and checkpoint formats across retained code; introduce no algorithmic optimizations.
- [x] All retained JSON and binary resources remain byte-identical; approved files stay at their original location, untouched, until their single direct move in Ticket 12. Do not regenerate approvals or invoke capture.
- [x] Intermediate verifier import/locator changes preserve both modes' exact diagnostic ordering, categories, paths, missing values, typed expected/current values, action context, replay errors, and exit status. Only genuinely relocated source-reference metadata may change; do not adjust expected behavior to hide differences.
- [x] Preserve assertions and expectations in relocated HSM, profiler, and verifier tests, including every existing selected-action and catalogue memory-test case.
- [x] After namespace migration, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 11. Consolidate the profiler and its test ownership

- [x] Help and worker-client startup remain JAX-free.
- [x] Inspection, timing, cache diagnostics, worker protocol, and Live reporting retain their behavior.
- [x] `profiler_evidence.py` remains with the HSM.
- [x] Corpus hashes and all retained test cases remain unchanged.
- [x] Training has no dependency on profiler presentation or the verifier.
- [x] All changed or relocated consolidated profiler modules, shared test builders, and relocated tests meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [x] Profiler consolidation preserves workload arithmetic, RNG progression, JAX transformations, input/output shapes and dtypes, HSM state handling, and timing boundaries; introduce no algorithmic optimizations or extra catalogue work in rollout timing.
- [x] Preserve all moved runtime, rendering, snapshot, worker, and semantic test assertions and expectations; retained corpus JSON and binary resources remain byte-identical, without regeneration.
- [x] Preserve the existing selected-action and catalogue memory-test cases. Keep approval discovery and capture-destination safeguards intact; do not move approved games, regenerate approvals, or invoke capture.
- [x] Where verifier producer references or profiler integration change, preserve both verifier modes' exact diagnostic ordering, categories, paths, missing values, typed expected/current values, action context, replay errors, and exit status; only genuinely relocated source-reference metadata may change.
- [x] After profiler consolidation, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 12. Consolidate the verifier, tests, and approved games

- [x] Approved filenames, file counts, hashes, formatting, and JSON line numbers remain identical.
- [x] Exactly one authoritative approval directory remains.
- [x] Both verifier modes preserve the exact baseline diagnostic sequence and failure status.
- [x] The established `run_suite(...)` and `compare_value(...)` seams remain available through their new imports.
- [x] Directory protection covers implementation, tests, support, and approvals.
- [x] All changed or relocated verifier modules, support code, tests, and affected destination-validation code meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [x] Move approved files exactly once, directly from their original directory to tests/rl/hgroup_verifier/approved/games/; do not regenerate approvals, invoke capture, or rewrite retained JSON/binary resources.
- [x] In both modes, preserve diagnostic ordering, categories, paths, missing values, typed expected/current values, action context, replay errors, and exit status. Only genuinely relocated source-reference metadata may change; source-location assertion updates must describe real relocated producers.
- [x] Preserve verifier/support test assertions and expected behavior apart from authorized source-location metadata updates; introduce no comparison, replay, or HSM algorithmic optimizations.
- [x] After verifier consolidation, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 13. Update supported operations and repository-wide references

- [x] No supported executable depends on `obl.obl_train` or `llm_hanabi`.
- [x] Configuration, model, output, and resource paths resolve correctly.
- [x] Existing local outputs and remote storage are not silently moved or rewritten.
- [x] Repository/distribution names, Docker image names, S3 buckets, and genuine algorithm identifiers remain unchanged.
- [x] All supported test launchers respect the relocated resource guardrail.
- [x] All changed or relocated operational scripts, launchers, support code, and tests meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [x] Operational updates change launch/import/resource locations without altering training, inference, or HSM algorithms, numerical settings, RNG behavior, or checkpoint formats; introduce no algorithmic optimizations.
- [x] Preserve operational test assertions and expected behavior; retained JSON resources, corpora, approved games, and binary checkpoints remain byte-identical, and scripts must not regenerate approvals or invoke capture.
- [x] Test launchers and instructions require one explicitly selected HSM, profiler, or verifier test file (or selected nodes from it) per pytest process and only one pytest process at a time; retain this restriction for both old and new paths throughout migration.
- [x] Verifier launchers preserve both modes' diagnostic ordering, categories, paths, missing values, typed expected/current values, action context, replay errors, and exit status; update only genuinely relocated source-reference metadata.
- [x] After operational updates, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 14. Retire obsolete code and enforce final package isolation

- [x] The entire original `ah2ac2/` source tree and its exclusively owned tests are removed; no replacement `rl.ah2ac2` package or compatibility shim exists.
- [x] Fresh normal installations cannot import the retired namespaces.
- [x] Wheel and source-distribution contents exclude legacy source.
- [x] `uv sync` succeeds; any required lock refresh uses `uv lock`, never manual editing.
- [x] Existing capture-command prohibitions remain.
- [x] The actual sandbox profile enforces legacy read denial and verifier/test/data write protection.
- [x] Packaging exclusion is not mistaken for a security boundary; filesystem denial supplies that protection.
- [x] All changed or relocated retained code and tests after deletion and compatibility cleanup meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [x] Deletion and compatibility cleanup preserve retained algorithms, numerical expressions, RNG order, JAX transformations, shapes, dtypes, recurrent state, Flax names, and checkpoint formats; introduce no algorithmic optimizations.
- [x] Only explicitly retired tests disappear; preserve retained assertions, expected behavior, and selected-action/catalogue memory cases. Retained JSON, corpora, approved games, and binary assets remain byte-identical in the installed resources; do not move approvals again or regenerate them.
- [x] The installed verifier entry point preserves both modes' exact diagnostic ordering, categories, paths, missing values, typed expected/current values, action context, replay errors, and exit status; only genuinely relocated source-reference metadata may differ.
- [x] After packaging and isolation changes, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 15. Organize the final ML package and mirrored tests, then validate the refactor

- [x] The complete five-player seed-9 benchmark runs without concurrent heavy workloads and has an arithmetic mean strictly below 50 ms across all HSM turns.
- [x] Persistent state is <6,000 bytes, and the existing selected-action and catalogue temporary-buffer cases are each <700,000 bytes. Measure catalogue memory separately; do not add catalogue work to the mandatory rollout benchmark.
- [x] Both verifier modes match the starting baseline exactly in diagnostic ordering, categories, paths, missing values, typed expected/current values, action context, replay errors, and exit status; only genuinely relocated source-reference metadata may differ.
- [x] Approved JSON, retained corpora, and committed binary assets remain byte-identical.
- [x] Every retained test case is accounted for; only explicitly retired tests disappear, including the tests exclusively owned by the removed AH2AC2 implementation.
- [x] The original AH2AC2 source/test trees are absent, retained consumers resolve shared helpers outside that package, and the installed distribution contains no `rl.ah2ac2` package.
- [x] IPPO, high-entropy IPPO, and RCPO with HSM rewards run successfully; their fixed-seed updates and checkpoint inference match the baseline. Other trainers' runtime correctness is not an acceptance gate.
- [x] Final changed-tree style checks pass against the fixed starting revision: every changed or relocated code file has at most 800 code lines and every function at most 50, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate.
- [x] Installed-resource loading and actual sandbox restrictions are demonstrated, or explicitly reported as unresolved.
- [x] Preserve all existing retained assertions and expectations during final validation; do not regenerate approvals, invoke capture, or introduce algorithmic optimizations to make acceptance pass.
- [x] Final numerical comparisons for the three supported trainers cover policy outputs, reward/cost feedback, optimizer/controller state, recurrent carries, and final RNG state, with shapes, dtypes, JAX transformations, Flax parameter names, and checkpoint formats preserved.
- [x] Confirm that approved games moved only once, directly to their final directory, and that retained test inventory includes the original selected-action and catalogue memory-test cases.
- [x] Run only one explicitly selected HSM, profiler, or verifier test file (or selected nodes from that file) per pytest process, with only one pytest process running at a time; broad test commands must exclude those groups.

- [x] Every legacy implementation and obsolete test tree designated by the revised objective is absent, including src/obl/ (and obl_train/), tests/obl/ (and obl_train/), tests/llm_hanabi/, src/llm_hanabi/, src/rejax/, AH2AC2, slow HSM, exclusive tests, obsolete authoring tools, legacy-only launchers, temporary shims, empty legacy package markers, and stale bytecode; no replacement legacy namespace or symlink remains.
- [x] Inventory every remaining legacy-tree item before removal. Preserve saved checkpoints, manual games, outputs, and inert run snapshots byte-for-byte under artifacts/legacy-obl with prior tracking status; account explicitly for necessary location-only config/example changes without changing numerical settings, approved games, corpora, or model bytes.
- [x] All supported imports, launchers, local storage defaults, examples, tests, packaging, and source scanners use canonical source or documented artifact locations, and no supported operation recreates a retired source/test directory. Preserve external user paths and remote storage keys; record an exhaustive retirement manifest and verify it against the complete goal objective.

- [x] All retained RL root modules are organized into the documented responsibility-based ML packages; src/ contains no loose application modules and src/rl/ contains only package infrastructure. Existing canonical HSM/profiler/verifier owners remain fixed, and no catch-all package, duplicate implementation, or compatibility forwarding shim is introduced.
- [x] Every application test, helper, and fixture is located under the directory mirroring its actual source owner, including integration adapters; mixed-owner test files are split without losing cases, assertions, parametrizations, or fixture scope. Only package/pytest infrastructure remains at tests/ root; user-approved tests/scripts and tests/repository mirror owners outside src.
- [x] The complete relocation manifest accounts for every source module, test, helper, and fixture. All direct/dynamic imports, monkeypatch targets, embedded commands, launchers, configuration/resource/root locators, source scanners, and operational documentation use the final layout, with old flat-module imports removed and no runtime path injection.
- [x] After the final ML layout and mirrored tests are complete, verify normal and editable installations, wheel/sdist resources, lightweight JAX-free imports, actual sandbox protections, retained test/resource inventory, changed-tree style, the three supported numerical/checkpoint comparisons, both verifier baselines, and uncontended HSM timing plus separate memory gates before authorizing Ticket 16 integration.

### 16. Merge the verified refactor into its original parent branch

- [x] Identify and record the actual original parent branch from Git history, reflogs, and the starting snapshot; do not guess the merge target.
- [x] Begin final integration only after every expanded Ticket 15 ML-layout, mirrored-test, cleanup, and validation criterion is verified. Commit all authorized refactor changes while preserving unrelated user changes and the confirmed prototype deletions.
- [x] Merge the complete refactor branch into the original parent branch locally, resolving any integration conflicts without discarding either branch's intended changes or restoring retired code. Do not push or publish unless separately requested.
- [x] Verify the resulting parent-branch tree contains the complete canonical ML package layout, mirrored tests, legacy cleanup, and all other completed refactor changes, and preserves user work. If integration changes the tested code or configuration, rerun the affected gates, including the three supported trainers and HSM timing/memory/verifier gates where applicable, before declaring completion. Record the source branch, target branch, and final commit identifiers.

## Completed evidence

[Verified Tickets 1–8 evidence](rl-package-migration-evidence-1-8.md) records
all prior measurements, comparisons, scope corrections, and verification.
The complete master checklist remains above with its verified states intact.

[Verified Tickets 9–14 evidence](rl-package-migration-evidence-9-14.md)
records the completed namespace, tooling, packaging, and retirement checks.

## Ticket 15 final validation

Ticket 14 committed as 3837112 before final validation. Fresh agents
 ticket15_inventory_audit and ticket15_architecture_audit independently inspected
current files and original evidence; no earlier-ticket agent was reused. A third
fresh validation-scope agent could not spawn because of the thread limit, so
root handles that scope and all serialized runtime validation.

Final static architecture audit covers 226 active modules and the training
entry point's 94-module local dependency closure. There are no retired imports,
AH2AC2 replacements, or training dependencies on profiler/verifier presentation.
All current test/support bytes match the completed Ticket 14 commit. Direct
comparison with the fixed original revision accounts for 1,069 retained original
tests, 193 explicitly retired tests, 17 fixtures, and 4,489 original retained
assertions. The ten added tests produce a current total of 1,079 tests and
4,510 assertions. Six original assertion changes are individually checked:
namespace metadata, module-launch metadata, stricter size diagnostics, and the
authorized 700,000-byte memory threshold. Original parametrizations and memory
cases remain intact. All 128 retained resources match the original revision;
installed wheel and sdist contents preserve their corresponding resources.
Evidence: /tmp/ticket15-inventory-audit.json,
/tmp/ticket15-architecture-static-proof.json, and
/tmp/ticket15-complete-tree-doc-audit.json.

All three supported production configurations complete bounded fixed-seed
updates and exactly match original records, array paths, shapes and dtypes:
IPPO 7 records / 623 leaves, high-entropy IPPO 12 / 638, HSM RCPO 5 / 747.
The comparisons include policy rollout actions and feedback, optimizer/controller
state, recurrent carries, metrics, and final RNG state. No excluded trainer ran.
Twelve focused checkpoint and Live-adapter cases pass. Evidence:
/tmp/ticket15-training-comparison.log and /tmp/ticket15-checkpoint-tests.log.

Fresh installed-wheel runtime checks load all 40 packaged corpus games and the
three production configurations. Lightweight package, helper, profiler-command,
and client imports load neither JAX nor Flax. The current standard sandbox
profile denies all 16 protected operations without changing protected content.
This confirms actual child-profile enforcement; the outer session remains
unrestricted. Evidence: /tmp/ticket15-installed-runtime-proof.json and
/tmp/ticket15-sandbox-probe.log.

Recurrent checkpoint inference from the three serialized original training
references matches the original checkout exactly: sixteen decisions and 96
compared leaves per family across eight two-player turns, including carry reset.
Actions, labels, carry values, rewards, RNG values, shapes, dtypes, and tree
structures are equal. Evidence: /tmp/ticket15-recurrent-inference.log and .pkl.

The broader non-JAX validation completed with 774 passes, four skips, and ten
pre-existing failures. The command excluded old/new HSM, profiler, and verifier
groups, and omitted the seven nested-pytest wrapper cases from the outer pytest
process. Those seven existing workflow scenarios then passed through a plain
Python driver, creating only one pytest process at a time. All twelve focused
checkpoint cases also passed. No test assertion or expected output changed.
Evidence: /tmp/ticket15-broad-non-jax.log,
/tmp/ticket15-nested-workflow-cases.log, and /tmp/ticket15-checkpoint-tests.log.

All ten broad-suite failures are attributed to unchanged baseline conditions:
three dependency-tooling expectations (obsolete Docker-reset command and two
missing Sandcastle files), five missing H-Group reference documents/data,
the unchanged Compose/submodule revision mismatch, and the previously verified
HSM self-cycle assertion. Missing inputs are absent at the fixed original
revision too; affected tests and relevant inputs are identical. No missing
reference was invented, assertion weakened, or unrelated failure repaired.
Evidence: /tmp/ticket15-preexisting-failures-proof.json,
/tmp/ticket13-existing-tooling-failures-proof.json, and
/tmp/ticket10-baseline-graph-proof.json.

## Ticket 15 expanded retirement scope

**Final retirement scope, explicitly expanded by the user in Ticket 15:**
Leave no legacy implementation or obsolete test tree in the checkout. Remove
the entire remaining `src/obl/` tree (including `src/obl/obl_train/`),
`tests/obl/` (including `tests/obl/obl_train/`), and migrated legacy
`tests/llm_hanabi/` leftovers. Remove the previously frozen `src/llm_hanabi/`
and stale `src/rejax/` trees as well. This instruction supersedes the earlier
requirements to retain frozen LLM source and remove only rejax packaging.
Audit the entire objective's retirement list, including AH2AC2, slow HSM,
exclusive tests, obsolete corpus-authoring tools, legacy-only launchers,
temporary forwarding modules, bootstrap injection, empty package markers,
and stale bytecode. Do not recreate old namespaces through shims, symlinks,
second copies, or future output-directory creation. Retained workflows already
migrated to their canonical `rl` owners remain; an algorithm name such as OBL
alone is not a reason to delete otherwise retained functionality.

Preserve existing checkpoints, manual games, outputs, and historical run metadata
byte-for-byte outside the removed source/test trees, under
`artifacts/legacy-obl/<old path relative to src/obl>`. Saved source snapshots
remain inert run artifacts and must not become installed or active source.
Preserve their prior tracked/ignored status. This explicit cleanup supersedes
prior on-disk artifact-location preservation only for paths inside directories
now required to be absent. Update supported local defaults, examples, launchers,
and tests to the new locations, and point committed proxy assets to their actual
canonical `src/rl` owners. Necessary location-only changes to configuration and
example resources are permitted and must be individually accounted for; do not
change model settings, numerical behavior, external user-specified paths, S3
buckets/keys, approved JSON, corpus data, or checkpoint bytes. Keep the approved
verifier/data protections and capture prohibition. Preserve the separately
confirmed user deletions and historical prototypes.

The expanded cleanup removes all five legacy source/test roots. Its manifest
accounts for 526 removed files (486 bytecode files, 39 frozen source files,
and one empty test package marker) and 39 directly relocated artifacts totaling
269,849,390 bytes. Archived bytes, inodes, and tracked/ignored status match the
pre-removal inventory. No approved file was moved again.

Final resource review verifies 128 retained resources: 114 are byte-identical
to the fixed baseline and 14 YAML files have enumerated location/comment edits.
Twenty-five external absolute checkpoint/dataset/output settings retain their
original values; eight committed proxy locators follow their canonical owners.
The two archived manual-game traces retain their exact bytes; the size checker
exempts only those exact data paths from file-line limits. Its 33 cases pass,
including rejection of other archive files and executable trace content.

Post-cleanup gates: the uncontended exact seed-9 command completes all 54 turns
at 20.077 ms arithmetic mean, score 20, terminal. Persistent state is 5,046
bytes. The original selected-action/catalogue memory cases pass separately at
677,048 and 520,040 temporary bytes. Both verifier modes match original stdout,
stderr, and exit 1 after only actual source/approval location substitutions:
32 existing differences (21 added, 11 changed), zero replay errors.

The final source distribution and wheel build inside the actual standard
sandbox. Their 128 and 105 retained resources respectively match the reviewed
manifest; no retired package is included. A clean normal install loads all 40
corpus games and three production configs, and all 339 installed package files
match current source. Normal and editable discovery exclude retired namespaces;
lightweight imports remain JAX-free. The actual sandbox rejects all 15 protected
write-opens without modifying files. The legacy root is now absent; the earlier
Ticket 14 probe remains the evidence of read denial before its authorized removal.

Nineteen focused Live/documentation/remote-evaluation/Willflame tests pass after
the final path edits. Direct pipeline path checks preserve absolute caller
paths and resolve relative defaults into the archive. Four checkpoint-fetch
dry runs preserve remote source discovery and use the new destination, with no
remote execution. No runtime algorithm or retained assertion was changed.

Evidence: `/tmp/ticket15-final-{benchmark,memory,verifier-normal,verifier-verbose}.log`,
`/tmp/ticket15-final-verifier-proof.json`, `/tmp/ticket15-final-archive-proof.json`,
`/tmp/ticket15-final-installed-runtime.json`, `/tmp/ticket15-final-sandbox.log`,
`/tmp/ticket15-final-path-tests.log`, `/tmp/ticket15-final-local-path-proof.json`,
`/tmp/ticket15-external-path-audit.json`, and `/tmp/ticket15-inventory-audit.json`.

## Final merge authorization

The user explicitly requests a local merge of the complete refactor back into
its original parent branch after all expanded Ticket 15 cleanup and validation
gates pass. Ticket 16 records that final integration and verification. The
original parent will be established from Git evidence before merging. No push
or publication is requested. Preserve unrelated user changes and deletions.

Final post-cleanup numerical checks again match all original references:
IPPO 623 leaves, high-entropy IPPO 638, HSM-RCPO 747; checkpoint inference
matches 96 leaves and 16 decisions per family including carry resets.
Final changed-size validation passes for 471 files; the Python style audit
covers 329 files / 3,333 callables with maxima 785/50 and no documentation gaps.
All pytest runs were serialized; the final HSM run selected only the original
compilation-memory parametrization. Broader coverage excluded HSM, profiler,
and verifier groups; its ten established baseline failures remain documented.
Evidence: `/tmp/ticket15-final-training.log`,
`/tmp/ticket15-final-recurrent-inference.log`, `/tmp/ticket15-final-size.log`,
and `/tmp/ticket15-final-style.log`.

## Ticket 15 final layout scope

**Final ML layout, explicitly expanded by the user after initial Ticket 15 validation:**
The final checkout must use clear responsibility-based ML packages, not a flat
collection of training, model, evaluation, and utility files under `src/rl`.
This supersedes Ticket 10's flat intermediate layout while preserving the
objective's canonical package ownership and all verified Tickets 1–14.

Use this final organization (with tests under the matching `tests/rl` subtree):

| Source owner | Responsibilities |
|---|---|
| `src/rl/training/` | Production training entry point, setup, loop, updates, metrics, training evaluation, and retained cloning orchestration |
| `src/rl/training/hdr/` | Retained feedforward/recurrent HDR workflows and their existing helpers; structural changes only |
| `src/rl/models/` | Policy/belief networks, recurrent cells, agent model objects, checkpoint serialization, and Flax compatibility |
| `src/rl/evaluation/` | Inference, folder evaluation, cross-play, belief evaluation, reports, plots, rendering, and manual play |
| `src/rl/envs/` | Environment construction/wrappers and shared rollout shape adapters |
| `src/rl/game/` | Seed contract, seed/layout reconstruction, and action-prefix parsing |
| `src/rl/cli/` | Lightweight shared command-line progress support |
| `src/rl/pipelines/` | Multi-step training pipeline orchestration |

Retain coherent existing `datasets/`, `constraints/`, `conventions/`,
`proxy_eval/`, `willflame/`, and `toy_examples/` owners. Keep configuration
resources in their existing package-owned configuration directories unless a
specific move is necessary and recorded. Preserve `src/hanabi_live/` and
`src/willflame_interface/` integration ownership. Do not relocate the HSM,
profiler, verifier, or approved directory again: their established owners are
`rl/conventions/h_group`, `rl/hsm_profiler`, and `rl/hgroup_verifier`.
No standalone application modules belong directly in `src/`; only package
infrastructure such as `__init__.py` belongs directly in `src/rl/`.
Do not introduce a catch-all utilities package, speculative abstraction,
compatibility forwarding module, or duplicate implementation to achieve this.

Application tests must mirror the directories of their actual source owners:
`src/<package>/<area>/` maps to `tests/<package>/<area>/`. Move related test
helpers and fixtures with those owners; split mixed-owner test files when
needed, preserving test cases, assertions, parametrizations, and fixture scope.
For example, Live adapter tests belong in `tests/hanabi_live/adapters/`.
The user explicitly approved `tests/scripts/` for repository-script tests and
`tests/repository/` for packaging/build/repository-configuration tests whose
owners are outside `src/`. These are the only ownership exceptions; do not
invent production modules just to provide a matching test directory. Only
pytest/package infrastructure may remain at the `tests/` root. A package-root
contract test may remain beside the mirrored source package's `__init__.py`.

Before moving files, record a complete source/test/helper/fixture relocation
manifest. Update direct imports, qualified/dynamic imports, monkeypatch targets,
embedded Python, subprocess and module commands, launchers, source scanners,
configuration locators, and documentation together. Check Hydra-relative config
paths, repository-root depth, installed resource lookup, pipeline/archive roots,
checkpoint keys/Flax scopes, and the established saved source-snapshot name.
Remove old flat-module exposure instead of leaving forwarding shims. Keep
shared seeds/action parsing/progress and profiler startup JAX-free. Preserve
protected files, approved bytes, existing artifacts, external caller paths,
remote storage keys, and the independently confirmed prototype deletions.

Initial Ticket 15 cleanup and validation remain historical evidence. Reopen
only criteria affected by these new source/test moves and rerun their final
gates after the layout is complete. Training runtime validation still covers
only IPPO, high-entropy IPPO, and RCPO with HSM rewards. Do not start Ticket 16
or merge until every expanded Ticket 15 criterion is complete and verified.

## Ticket 15 final ML-layout validation

The final layout moves 44 source modules and 29 test/helper/fixture files,
and splits the Live adapter cases into their actual source owner's directory.
The complete mapping is in `rl-ml-layout-manifest.md`. Independent audits
preserve all 226 original modules' executable AST after authorized imports and
seven location corrections, resolve 651 local imports, and preserve all 1,080
pre-layout named tests. One new parametrized size-check regression brings the
inventory to 1,081 tests, 4,514 assertions, and 17 fixtures. Its two cases prove
`.gitignore` is recognized as text while its 1,000-line limit remains enforced.

The final uncontended seed-9 benchmark completes 54 turns with a 21.580 ms
arithmetic mean and 5,046-byte persistent state. The original separately run
memory cases pass at 677,048 selected-action bytes and 520,040 catalogue bytes.
No catalogue work was added to rollout timing. All pytest processes were
serialized; guarded groups were selected individually and excluded from broad
coverage. Focused checks passed 40 lightweight/progress/checker cases, 70
evaluation/game/adapter cases, seven workflow wrappers, and the final 35-case
checker run. Broad non-JAX coverage has 753 passes, four skips, and four proven
starting failures in Compose/tooling. The separately selected HSM workflow
file retains its proven starting self-cycle failure. These are baseline
failures, not newly passing tests. Missing historical HSM reference documents
remain documented in the earlier baseline evidence.

All three supported trainer references match exactly: IPPO 623 leaves,
high-entropy IPPO 638, and HSM-RCPO 747. Each family's checkpoint inference
matches 96 leaves and 16 decisions including recurrent-carry resets. Both
verifier modes retain the original exit status 1 and 32 differences (21 added,
11 changed, no replay errors); only actual relocated reference metadata is
normalized. Approved data and retained binary/corpus resources are unchanged.

Normal and editable installations work outside the checkout. All 44 new
module owners exist and old flat owners are absent; installed source agrees
with all 347 package files. All 40 corpus games and three production configs
load. Installed training entry-point config composition resolves those three
configs. Required lightweight imports remain JAX-free. Actual standard-profile
sandbox probes deny all 15 protected write opens without writing any bytes.
Retired source is absent; its read denial was demonstrated before removal.
Wheel and sdist resource audits preserve 105 and 128 resources respectively,
with the 14 authorized location-only YAML edits recorded individually.

Final changed-size validation covers 499 files. The Python style audit covers
352 files and 3,350 callables, with maxima of 785 file code lines and 50 callable
code lines and no documentation gaps. All retired paths remain absent; all
39 archived files preserve original hashes and inodes, and recorded external
paths and remote keys remain unchanged.

Evidence is recorded in `/tmp/ticket15-layout-{source-audit,final-test-proof,
archive-proof,verifier-proof,sandbox}.json`, the corresponding benchmark,
memory, training, inference, broad-non-JAX, nested-workflow, and final size/style
logs under `/tmp/ticket15-layout-*`, and the earlier per-file retirement receipt.

## Ticket 16 integration evidence

The original parent is `hgroup-ravi` at
`df844b204234bc02e397ced47a661640967f821c`. The starting `branch.txt` records
`hgroup-ravi`, `revision.txt` records that commit, and `status.txt` is empty.
At 2026-09-18 12:23:18 +0100 the HEAD reflog records moving from `hgroup-ravi`
to `rl-package-integration`; the new branch reflog records creation from HEAD.
The parent remains an ancestor of every refactor commit and is not checked out
in another worktree. Independent Ticket 16 agents confirmed the merge target
and reviewed preservation separately from the completed Ticket 15 agents.

The final source/layout/cleanup commit is
`1930305a575dd1791bb89809c239dced17acfe85`. Staging used an explicit reviewed
path inventory, excluding 413 prototype deletions, `§a`, and the separately
observed `sandcastle_dindtest` deletion. All 415 remain unstaged. Two trailing
blank lines identified by the staged whitespace check were removed before
commit; this does not alter executable code. All 39 archived artifacts and
13 protected files retain their recorded hashes; archive and approved-game
inodes are unchanged. No code/configuration integration conflict is expected.

The complete source branch `rl-package-integration` was fast-forwarded into
`hgroup-ravi` at `c5874d89bb05d5eabfccff8a1789a0eeefeb64c1`. The target's old
commit was checked atomically, after proving ancestry and that no other worktree
held the target. Advancing the target before switching between identical trees
avoided materializing the old source/approval paths. The active checkout is now
`hgroup-ravi`. No push or publication occurred. Both branch trees are identical
at the integration commit; only this completion record changes afterward.
No training, HSM, test, dependency, or configuration code changed during
integration, so the final Ticket 15 runtime gates apply without rerunning them.
The approved game's inode remains 259223153 and its hash remains unchanged;
all 415 unrelated deletions remain unstaged.

Final independent verification confirms the complete committed tree equals the
source branch and all source/test/configuration files remain unchanged in the
working tree. The only completion change is this record. All canonical model
modules and mirrored checkpoint fixtures are committed. The final changed-size
check passes for 499 files. `/tmp/ticket16-final-integration-proof.json` records
the source/target commit identifiers and integrated tree
`aaf3925b1647ffe5238428b7d9cd711974ac0df3`.
