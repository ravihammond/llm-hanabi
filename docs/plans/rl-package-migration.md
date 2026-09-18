# RL package migration

Fixed starting revision: `df844b204234bc02e397ced47a661640967f821c`.
Integration branch: `rl-package-integration`.

Work proceeds strictly in ticket order. Tickets 1–8 are complete; Ticket 9 is next.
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

Requirements are listed within each applicable ticket. Tickets 1–8 are complete.
Ticket 9 is next; Tickets 9–15 have not begun.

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

- [ ] The committed-checkpoint Live adapter test still agrees with evaluation inference.
- [ ] Live configuration, preset actions, physical card ordering, and protocol behavior remain unchanged.
- [ ] Willflame evaluation retains its action traces, aggregation, and results.
- [ ] Live integration tests stay under `tests/hanabi_live`; interface tests stay under `tests/willflame_interface`.
- [ ] Algorithm-specific class and checkpoint names containing `OBL` remain unchanged.
- [ ] All changed or relocated affected Live/Willflame modules, extracted helpers, and their tests meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [ ] Live and Willflame inference preserve numerical expressions, RNG splitting order, JAX transformations, shapes, dtypes, recurrent state, Flax parameter names, and checkpoint formats wherever those paths are affected; introduce no algorithmic optimizations.
- [ ] Preserve adapter/protocol/evaluation test assertions and expectations; retained replay JSON and committed binary checkpoints remain byte-identical.
- [ ] Any profiler integration checks preserve approval/capture safeguards and never invoke the game-capture command or regenerate approved games.
- [ ] After consumer preparation, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 10. Flatten active RL source and tests into the new namespace

- [ ] Active training and evaluation import through `rl`.
- [ ] Ordinary test cases retain their assertions, markers, fixture scope, and package-qualified imports.
- [ ] HSM source remains functionally identical.
- [ ] Generated outputs and saved source snapshots are excluded from automatic code rewriting.
- [ ] No approved file moves as an incidental consequence of moving a parent directory.
- [ ] All changed or relocated RL/HSM modules and tests, including import-only changes meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [ ] Namespace and helper-import changes preserve numerical expressions, RNG splitting order, JAX transformations, shapes, dtypes, recurrent state, Flax parameter names, and checkpoint formats across retained code; introduce no algorithmic optimizations.
- [ ] All retained JSON and binary resources remain byte-identical; approved files stay at their original location, untouched, until their single direct move in Ticket 12. Do not regenerate approvals or invoke capture.
- [ ] Intermediate verifier import/locator changes preserve both modes' exact diagnostic ordering, categories, paths, missing values, typed expected/current values, action context, replay errors, and exit status. Only genuinely relocated source-reference metadata may change; do not adjust expected behavior to hide differences.
- [ ] Preserve assertions and expectations in relocated HSM, profiler, and verifier tests, including every existing selected-action and catalogue memory-test case.
- [ ] After namespace migration, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 11. Consolidate the profiler and its test ownership

- [ ] Help and worker-client startup remain JAX-free.
- [ ] Inspection, timing, cache diagnostics, worker protocol, and Live reporting retain their behavior.
- [ ] `profiler_evidence.py` remains with the HSM.
- [ ] Corpus hashes and all retained test cases remain unchanged.
- [ ] Training has no dependency on profiler presentation or the verifier.
- [ ] All changed or relocated consolidated profiler modules, shared test builders, and relocated tests meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [ ] Profiler consolidation preserves workload arithmetic, RNG progression, JAX transformations, input/output shapes and dtypes, HSM state handling, and timing boundaries; introduce no algorithmic optimizations or extra catalogue work in rollout timing.
- [ ] Preserve all moved runtime, rendering, snapshot, worker, and semantic test assertions and expectations; retained corpus JSON and binary resources remain byte-identical, without regeneration.
- [ ] Preserve the existing selected-action and catalogue memory-test cases. Keep approval discovery and capture-destination safeguards intact; do not move approved games, regenerate approvals, or invoke capture.
- [ ] Where verifier producer references or profiler integration change, preserve both verifier modes' exact diagnostic ordering, categories, paths, missing values, typed expected/current values, action context, replay errors, and exit status; only genuinely relocated source-reference metadata may change.
- [ ] After profiler consolidation, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 12. Consolidate the verifier, tests, and approved games

- [ ] Approved filenames, file counts, hashes, formatting, and JSON line numbers remain identical.
- [ ] Exactly one authoritative approval directory remains.
- [ ] Both verifier modes preserve the exact baseline diagnostic sequence and failure status.
- [ ] The established `run_suite(...)` and `compare_value(...)` seams remain available through their new imports.
- [ ] Directory protection covers implementation, tests, support, and approvals.
- [ ] All changed or relocated verifier modules, support code, tests, and affected destination-validation code meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [ ] Move approved files exactly once, directly from their original directory to tests/rl/hgroup_verifier/approved/games/; do not regenerate approvals, invoke capture, or rewrite retained JSON/binary resources.
- [ ] In both modes, preserve diagnostic ordering, categories, paths, missing values, typed expected/current values, action context, replay errors, and exit status. Only genuinely relocated source-reference metadata may change; source-location assertion updates must describe real relocated producers.
- [ ] Preserve verifier/support test assertions and expected behavior apart from authorized source-location metadata updates; introduce no comparison, replay, or HSM algorithmic optimizations.
- [ ] After verifier consolidation, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 13. Update supported operations and repository-wide references

- [ ] No supported executable depends on `obl.obl_train` or `llm_hanabi`.
- [ ] Configuration, model, output, and resource paths resolve correctly.
- [ ] Existing local outputs and remote storage are not silently moved or rewritten.
- [ ] Repository/distribution names, Docker image names, S3 buckets, and genuine algorithm identifiers remain unchanged.
- [ ] All supported test launchers respect the relocated resource guardrail.
- [ ] All changed or relocated operational scripts, launchers, support code, and tests meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [ ] Operational updates change launch/import/resource locations without altering training, inference, or HSM algorithms, numerical settings, RNG behavior, or checkpoint formats; introduce no algorithmic optimizations.
- [ ] Preserve operational test assertions and expected behavior; retained JSON resources, corpora, approved games, and binary checkpoints remain byte-identical, and scripts must not regenerate approvals or invoke capture.
- [ ] Test launchers and instructions require one explicitly selected HSM, profiler, or verifier test file (or selected nodes from it) per pytest process and only one pytest process at a time; retain this restriction for both old and new paths throughout migration.
- [ ] Verifier launchers preserve both modes' diagnostic ordering, categories, paths, missing values, typed expected/current values, action context, replay errors, and exit status; update only genuinely relocated source-reference metadata.
- [ ] After operational updates, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 14. Retire obsolete code and enforce final package isolation

- [ ] The entire original `ah2ac2/` source tree and its exclusively owned tests are removed; no replacement `rl.ah2ac2` package or compatibility shim exists.
- [ ] Fresh normal installations cannot import the retired namespaces.
- [ ] Wheel and source-distribution contents exclude legacy source.
- [ ] `uv sync` succeeds; any required lock refresh uses `uv lock`, never manual editing.
- [ ] Existing capture-command prohibitions remain.
- [ ] The actual sandbox profile enforces legacy read denial and verifier/test/data write protection.
- [ ] Packaging exclusion is not mistaken for a security boundary; filesystem denial supplies that protection.
- [ ] All changed or relocated retained code and tests after deletion and compatibility cleanup meet the 800-code-line file and 50-code-line function limits, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate. Check the complete changed tree against Ticket 1's fixed starting revision.
- [ ] Deletion and compatibility cleanup preserve retained algorithms, numerical expressions, RNG order, JAX transformations, shapes, dtypes, recurrent state, Flax names, and checkpoint formats; introduce no algorithmic optimizations.
- [ ] Only explicitly retired tests disappear; preserve retained assertions, expected behavior, and selected-action/catalogue memory cases. Retained JSON, corpora, approved games, and binary assets remain byte-identical in the installed resources; do not move approvals again or regenerate them.
- [ ] The installed verifier entry point preserves both modes' exact diagnostic ordering, categories, paths, missing values, typed expected/current values, action context, replay errors, and exit status; only genuinely relocated source-reference metadata may differ.
- [ ] After packaging and isolation changes, run the complete five-player seed-9 benchmark (`uv run hsm-profiler --num-players 5 --num-games 1 --seed 9`) without concurrent heavy workloads: arithmetic mean <50 ms and persistent state <6,000 bytes. Verify existing selected-action and catalogue temporary-buffer cases remain <700,000 bytes, measuring catalogue memory separately from rollout timing. For HSM/profiler/verifier pytest validation, select only one explicit file or nodes from that file per process, and run only one pytest process at a time.

### 15. Validate the complete installed refactor

- [ ] The complete five-player seed-9 benchmark runs without concurrent heavy workloads and has an arithmetic mean strictly below 50 ms across all HSM turns.
- [ ] Persistent state is <6,000 bytes, and the existing selected-action and catalogue temporary-buffer cases are each <700,000 bytes. Measure catalogue memory separately; do not add catalogue work to the mandatory rollout benchmark.
- [ ] Both verifier modes match the starting baseline exactly in diagnostic ordering, categories, paths, missing values, typed expected/current values, action context, replay errors, and exit status; only genuinely relocated source-reference metadata may differ.
- [ ] Approved JSON, retained corpora, and committed binary assets remain byte-identical.
- [ ] Every retained test case is accounted for; only explicitly retired tests disappear, including the tests exclusively owned by the removed AH2AC2 implementation.
- [ ] The original AH2AC2 source/test trees are absent, retained consumers resolve shared helpers outside that package, and the installed distribution contains no `rl.ah2ac2` package.
- [ ] IPPO, high-entropy IPPO, and RCPO with HSM rewards run successfully; their fixed-seed updates and checkpoint inference match the baseline. Other trainers' runtime correctness is not an acceptance gate.
- [ ] Final changed-tree style checks pass against the fixed starting revision: every changed or relocated code file has at most 800 code lines and every function at most 50, excluding blank lines, comments, and docstrings; functions have Google-style docstrings, understandable narrative comments, and blank lines separating logical phases where appropriate.
- [ ] Installed-resource loading and actual sandbox restrictions are demonstrated, or explicitly reported as unresolved.
- [ ] Preserve all existing retained assertions and expectations during final validation; do not regenerate approvals, invoke capture, or introduce algorithmic optimizations to make acceptance pass.
- [ ] Final numerical comparisons for the three supported trainers cover policy outputs, reward/cost feedback, optimizer/controller state, recurrent carries, and final RNG state, with shapes, dtypes, JAX transformations, Flax parameter names, and checkpoint formats preserved.
- [ ] Confirm that approved games moved only once, directly to their final directory, and that retained test inventory includes the original selected-action and catalogue memory-test cases.
- [ ] Run only one explicitly selected HSM, profiler, or verifier test file (or selected nodes from that file) per pytest process, with only one pytest process running at a time; broad test commands must exclude those groups.

## Baseline evidence

Evidence directory (local, outside the repository):

`/var/folders/b4/90y8n7vj4vj7wzrp_kkqyy180000gn/T/rl-migration-baseline-yy8_1g0l`

- Starting working tree: clean. Original branch: `hgroup-ravi`.
- `uv sync`: passed. JAX: 0.4.33.
- Saved revision, branch, full tracked tree, starting status and binary patch.
- SHA-256 inventory: 95 retained-resource candidates and one approved file.
- Static inventory: 1,262 test definitions across 177 test/support files. [Ownership inventory](rl-migration-inventory.md) identifies moved, split, retained, and retired files, all 18 supported toy examples, and historical HSM experiments. Parametrization expressions and fixtures are preserved in the original checkout; these are not claimed as expanded collection counts.
- Required seed-9 CLI: exit 0, 54 timed calls, complete terminal game, score 20, mean 20.118 ms, persistent state 5,046 bytes, selected temporary buffers 650,952 bytes.
- Existing compilation-case inputs, default test compiler settings: selected temporary buffers 677,048 bytes; catalogue 520,040 bytes; persistent state 5,046 bytes. These were measured separately from the rollout benchmark.
- Existing parametrized selected/catalogue memory tests now enforce 700,000 temporary bytes; both cases passed. The complete seed-9 installed CLI regression also passed.
- Compact and verbose verifier: each exits 1 with 32 differences (21 ADDED, 11 CHANGED, zero REMOVED/TYPE), zero replay errors. Full stdout/stderr and status files are retained externally.
- Fixed-seed main-trainer references completed for feedforward, LSTM, and GRU configurations: two environments, two rollout steps, one optimizer update, seed 9. Each artifact includes initialization, production-step trajectories, logged numerical metrics, final optimizer state, recurrent carries, and RNG state.
- Retained `bc.py` references completed for feedforward, LSTM, and GRU configurations: a masked three-step/two-sequence batch, nonzero dropout, inference, one optimizer update, evaluation metrics, and caller/dropout RNG state. Both capture scripts run the original public interfaces from the detached checkout and store non-JSON artifacts outside the repository.
- `ippo_hdr.py` references completed for feedforward, LSTM, and GRU: real checkpoint loading, original rollout/update scans, metrics, optimizer state, checkpoint-save parameters, carries, and RNG. The retained `ippo_hdr_ah2ac2.py` workflow also completed a bounded capture with its own original actor checkpoint. That workflow discards its final scan result, so the capture observes the completed production scan as well as its unchanged public return value.
- All 18 retained toy examples were captured before the training-scope correction. Those references, along with OBL, belief-only, BC, and HDR captures, are now optional historical evidence and are not acceptance gates. Ticket 1 now requires references using the actual IPPO, high-entropy IPPO, and HSM RCPO configurations only.

## TDD evidence

- Documented/nested Python source: new CLI test failed under physical counting, then passed with token-based code counting.
- Function boundary: 51 code rows initially passed incorrectly; the new test passes after enforcing 50.
- File boundary: 801 code rows initially passed incorrectly; the new test passes after enforcing 800.
- All 28 size-check cases pass, including existing cases adapted to the requested code-count contract. Changed-tree check passes against the fixed revision.

## User scope correction

The entire `src/obl/obl_train/ah2ac2/` tree and its exclusively owned tests
must be removed; no `src/rl/ah2ac2/` replacement package is permitted. Its
trainers are excluded from preparation, compatibility repair, reference capture,
and trainer-specific validation. `bc_ah2ac2.py` remains outside cloning-trainer
scope. Shared helpers required by retained workflows move to canonical owners
outside `ah2ac2`, with their retained-consumer tests preserved. The authoritative
objective attachment and all affected tickets have been updated.

The separately authorized repair of `ah2ac2/training/ippo_ff.py` was superseded
by the user's subsequent removal request. Its external `compatibility/` worktree
contains only investigative changes and has not been merged. No further work
on that retired trainer is required. Preliminary AH2AC2 cloning reference
artifacts are excluded deliverables and will not drive further work.

The extended ownership audit found no direct AH2AC2-owned tests. Its old launcher
appears in one general tooling test, which remains retained with that launcher
entry removed during contraction. Shared retained consumers are explicitly listed
in the inventory. No tests have been removed by this refactor. The three supported training configurations govern remaining reference work.

The inventory criterion passed the additional AH2AC2 test-retirement audit.

The user confirmed that the concurrent deletions under `prototypes/hsm-realtime/`
are intentional and must be preserved. They were absent from the initial clean
snapshot and were not performed by this refactor. Historical-prototype inventory
entries describe the starting tree, not a requirement to restore these deleted
experiments. No supported executable will be ported from that deleted tree.

## Training validation scope correction

Only IPPO (`ippo.yaml`), high-entropy IPPO (`ippo_maxent.yaml`), and RCPO with HSM rewards (`ippo_maxent_hsm_rcpo.yaml`) must run and match numerical references. Do not spend further time executing, diagnosing, capturing, or repairing other trainers. Their existing failures do not block migration. Structural/style work and retained source/test preservation remain required, along with the profiler, verifier, packaging, protection, and HSM resource gates. The authoritative objective and affected checklist entries have been updated.

The in-progress canonical HSM RCPO capture completed successfully with the actual
standalone configuration and bounded workload sizes. Its five records include
initial state, two production transitions, numerical metrics, and final update
state. Dedicated Hydra-composed `ippo.yaml` and `ippo_maxent.yaml` captures also completed. All three artifacts have verified rollout records, one completed policy optimizer step, finite parameters, and the intended mode settings. Their hashes are recorded in `supported-training-references.sha256.tsv`; earlier base-configuration captures are not substituted for these settings.

## Ticket 1 completion

All baseline deliverables and shared gates are verified. Production source remains unchanged. The checker passed all 28 focused cases and the complete changed-tree check; memory tests passed both existing compiler cases; the complete uncontended seed-9 benchmark passed. Exact compact/verbose verifier failures are captured. The resource audit found 19 unchanged retained candidates and 76 prototype resources retired by the user, with no modified resource bytes. No approvals were changed or moved.

## Ticket 2 completion

The five canonical helpers now live under `src/rl`; the old implementations remain unchanged for callers whose owner tickets have not migrated yet. The package initializer imports no runtime modules. `pyproject.toml` temporarily includes `rl` and `uv sync` passed without a lockfile change.

- TDD: fresh-process imports first failed because `rl` was absent, then all four lightweight import checks passed. The moved helper tests first failed on the missing `rl.game_seed`, then all 19 seed/layout/progress cases passed.
- Executable AST comparison confirms all five helpers and all three moved test modules preserve their statements, expressions, assertions, decorators, and fixture signatures apart from the intended import changes. Documentation adds Google-style parameter descriptions and narrative comments.
- Public prefix parsing preserves empty/signed/whitespace inputs and the exact malformed-input diagnostic. Two focused dependency-metadata checks passed.
- The uncontended installed seed-9 CLI completed 54 actions with score 20: arithmetic mean 19.051 ms, persistent state 5,046 bytes, selected temporary buffers 650,952 bytes. The unchanged selected/catalogue compiler cases retain Ticket 1 measurements of 677,048/520,040 bytes.
- Full changed-tree size check passes (18 final-tree files); `git diff --check` passes. Existing HSM, verifier, approvals, corpus resources, and model binaries have no refactor changes. No additional compatibility package or HSM implementation was introduced.

## Ticket 3 progress — controller and classifier preparation

Ticket 3's four specific acceptance criteria and final shared gates are verified.
Ticket 4 has not started.

- Production-step assembly, training optimization, run naming, and actor–critic
  feature construction now use smaller ordinary functions. Flax module ownership,
  transformed update boundaries, and runner/transition fields are preserved.
- The adaptive controller delegates PI/PID feedback and scalar configuration
  validation to small helpers. All 67 existing adaptive-configuration cases pass,
  including clipping, integral anti-windup, and first/later derivative feedback.
- The ordinary resolved classifier separates clue resolution, legal action-mask
  combination, and selected-action flags. Its 63 existing tests pass before and
  after their split into five scenario files, sharing one support module.
  Executable AST comparison against the fixed baseline preserves every test body,
  decorator, assertion, and all 17 shared support definitions. No fixtures or
  parametrization were added or removed.
- Training setup now imports the canonical `rl.game_seed` helpers. All three
  supported production configurations match their immutable references exactly:
  IPPO 7 records/623 leaves, high-entropy IPPO 12 records/638 leaves, and HSM RCPO
  5 records/747 leaves. Comparison covers configuration, stable pytree structure,
  leaf paths/dtypes/values, optimizer/controller states, recurrent carries,
  numerical metrics, and RNG state. Log: `ticket3-controller-comparison.log` in
  the external evidence directory; candidate directory: `candidate-bad18byw`.
- Changed production functions and split test/support functions have Google-style
  argument documentation and narrative comments. Documentation-only edits pass
  executable AST comparisons. The changed-tree size check passes against the
  fixed starting revision, including untracked split test files.
- The uncontended seed-9 CLI exits 0 after 54 actions, terminal score 20:
  arithmetic mean 18.612 ms, persistent state 5,046 bytes, and selected temporary
  buffers 650,952 bytes (`ticket3-controller-benchmark.log`). Catalogue inputs and
  implementation remain unchanged; this run does not claim a new catalogue
  measurement. Ticket 3's final gate will be checked after its remaining changes.
- HSM implementation, protected verifier/comparator, and approved files have no
  changes against the starting revision. User-owned prototype deletions remain
  untouched. No excluded trainer was executed or repaired in this slice.

## Ticket 3 final preparation and verification

- Ordinary save, chop, play, good-touch, prompt, unit, and reward-wrapper
  responsibilities now fit the limits. Identical card checks and save focus
  calculations have one owner in `card_checks.py` and `save_helpers.py`.
  Canonical HSM source remains byte-identical to the starting revision.
- Thirty lifted numerical/callback bodies match the original executable ASTs.
  The public prompt-clue interface matches the original compiled implementation
  in 40 scenarios, including 18 positive cases and reversed acting seats.
  Existing mask order and even the legacy chop callback's unchanged return
  behavior are preserved; this ticket makes no algorithmic repairs.
- The two oversized constraint tests use smaller scenario/action setup helpers.
  All 45 original test definitions across those two files retain their
  signatures, parametrization/decorators, and assertion expressions. All 58
  adaptive configuration cases excluding HDR parameters pass. All 63 resolved
  scenarios and both selected controller-wrapper smoke cases pass together.
- The final three-family comparison passes exactly after all production edits:
  IPPO 7 records/623 leaves, high-entropy IPPO 12 records/638 leaves, HSM RCPO
  5 records/747 leaves. Evidence: `ticket3-final-comparison.log`, candidate
  directory `candidate-hrk3af4a`. No excluded trainer was run.
- Training JIT/scan call expressions, transformed decorators, and declared
  state fields match the baseline. The sole network vmap callback extraction
  binds `self` to the lifted existing belief-sampling function without changing
  axes or the transform boundary. Supported parameter paths, state structures,
  optimizer values, recurrent carries, metrics, and RNG leaves match exactly.
- All 71 original public definitions in the owned production modules remain
  importable through their existing package paths. A preliminary audit tried
  an unsupported bare import of the package-relative `production_step` module;
  using its established qualified import passed without a code change.
- All 26 owned production modules meet the function/file limits and have
  function docstrings. The complete changed-tree size check passes for 48 files;
  `git diff --check` passes. All 19 retained resource hashes match; the 76
  user-retired prototype resources remain deleted. Protected verifier,
  comparator, and approval files have no changes against the starting revision.
- Final uncontended seed-9 benchmark: exit 0, 54 turns, terminal score 20,
  arithmetic mean 18.933 ms, persistent state 5,046 bytes, selected temporary
  buffers 650,952 bytes (`ticket3-final-benchmark.log`). The two unchanged
  selected-action/catalogue cases in `test_compilation_memory.py` both pass
  their strict temporary-buffer and persistent-state limits, run separately
  from the rollout benchmark as the sole pytest process.

Ticket 3 is complete. All code and test changes are in the integration branch's
repository working tree; temporary comparison artifacts remain outside it.

## Ticket 4 progress — utility owners

Ticket 3 was committed as `ce54a4b` before Ticket 4 began. All Ticket 4 acceptance
boxes remain open while command, inference, manual-play, and test preparation
continues; Ticket 5 has not started.

- `utils.py` now forwards existing imports to checkpoint storage, cross-play,
  rendered games, plots, belief evaluation, and metric logging. The new modules
  contain the canonical implementations; shared raw/legacy evaluation environment
  construction has one owner in `evaluation_environment.py`.
- Checkpoint storage preserves comma-flattened parameter paths, checkpoint and
  config filenames, and the historical `utils.py` source-artifact name. That
  artifact now snapshots its canonical checkpoint writer. An original/current
  comparison produced byte-identical safetensors and YAML output.
- Existing checkpoint/manual inference checks passed before extraction (three
  selected cases). The original committed checkpoint produced fixed-seed
  evaluation references for legacy and raw HSM routes, each with two models,
  four joint policies, and two games per policy. The harness uses the existing
  folder-config normalization; its initial direct use of the raw fixture config
  hit the original unsupported boolean mask setting, without any production fix.
- Module moves, compiled-rollout extraction, and host batching/aggregation each
  match all original evaluation output arrays and committed-checkpoint inference
  values exactly. Evidence: `evaluation_reference.pkl`,
  `ticket4-evaluation-moved.pkl`, `ticket4-evaluation-rollout.pkl`, and
  `ticket4-evaluation-host.pkl` in the external evidence directory.
- The compiled cross-play loop preserves its 23-field carry and original
  nested vmap/JIT axes. Original SP/XP knowledge-result ordering is explicit,
  including their existing differing convention-slot field order.
- Render extraction matches all 335 output lines and final scores on each of
  the two existing routes. Eight selected formatting/board tests and all five
  adaptive logging tests pass. The shared environment extraction is an exact
  lift after those comparisons and awaits the ticket's final validation.
- Belief evaluation is prepared structurally, retaining its expressions and
  scan/vmap boundaries. It has not been executed or repaired.
- Current utility changes pass the changed-tree size check (57 files) and
  whitespace check. One existing rollout-setup test must update its monkeypatch
  targets to the canonical evaluation environment and cross-play owners during
  the owned test preparation. No test assertions are authorized to change.
- Manual play now uses `rl.game_seed` and the existing inference checkpoint
  matcher, with its original diagnostic handling retained. Turn display and
  optional JIT step construction have smaller owners. All eight existing
  manual-game cases pass, including recurrent-state advancement and seat order.
- Inference now loads comma-flattened checkpoint parameters through the
  canonical storage helper; all twelve inference cases pass. Its other edits
  are documentation-only and preserve the executable AST.
- `eval.py` separates environment-derived configuration, actor loading,
  initialization, and existing metric reporting. Belief-state setup moves to
  `belief_evaluation.py` structurally. An AST audit confirms every original
  belief-evaluation JAX/array/sampling call expression and transform axis is
  unchanged, without executing that excluded workflow.
- The latest changed-tree size check passes for 60 files. Remaining Ticket 4
  implementation: prepare `eval_folder.py`, split/shorten its owned tests and
  the two oversized manual-game tests, complete test documentation, update the
  one moved monkeypatch boundary, then run final focused workflow/numerical
  validation and shared resource gates. No Ticket 4 criterion is complete yet.

## Revised objective — ticket-specific requirements

The user-provided `/private/tmp/goal-objective.md` replaces the prior objective.
The active goal’s referenced objective file contains this revised text verbatim.
The former shared checklist is removed; its applicable requirements are explicit
acceptance criteria within Tickets 4–15. Completed Tickets 1–3 are unchanged.
Ticket 4 remains active; no criteria were marked complete by this administrative update.

## Ticket 4 progress — command and test preparation

- `eval_folder.py` now separates argument groups, checkpoint selection, execution,
  summary construction, and remote-command construction. `evaluation_report.py`
  owns formatting and summary records, with temporary forwards for old callers.
  Remote behavior was checked only through mocked subprocess tests.
- The original 32 folder tests are split by configuration/reporting, command
  construction, evaluation execution, and game rendering. Inference and manual
  test ownership is preserved. Shared setup shortens oversized cases without
  changing assertions, signatures, markers, parametrization, or fixture lifetime.
- All 52 focused evaluation/manual-play cases pass in one pytest process. The
  static audit accounts for 51 definitions, including the parametrized inference
  case, and every original assertion. All affected test/support functions now
  have docstrings and explanatory comments. Test imports were subsequently
  cleaned; the same static assertion/fixture audit still passes.
- Final cross-play output was captured after the environment, loading, and command
  extraction; its comparison remains pending. Additional recurrent inference
  evidence uses serialized original LSTM parameter leaves from the three supported
  training references, with eight two-player turns and an explicit carry reset.
  These artifacts remain outside the repository; no trainer was rerun to build them.
- The revised objective embeds requirements within the applicable tickets. Seven
  Ticket 4 criteria remain open while final evidence and checks are completed.

### Ticket 4 criterion 1 verified

Committed feedforward-checkpoint actions, labels, and carries match the original
checkout exactly after all source extractions. Three saved LSTM checkpoint
fixtures derived from the immutable IPPO, high-entropy IPPO, and HSM RCPO
references each match 16 inference decisions over eight two-player turns,
including an explicit carry reset. Tree structures, shapes, dtypes, every carry
value, actions, labels, rewards, and RNG values match exactly. Evidence:
`ticket4-recurrent-original.pkl`, `ticket4-recurrent-current.pkl`, and
`ticket4-evaluation-final.pkl` in the external evidence directory.

### Ticket 4 criterion 6 verified

The final focused test run passes all 52 cases after test import cleanup. An
independent subagent audit preserves all 51 original definitions, signatures,
return annotations, decorators/parametrization, and 177 assertion ASTs. The
function-scoped autouse color fixture is unchanged and imported only into the
four original-folder test descendants. All 19 retained resource inventory files
and the approved-game hash are byte-identical; the 76 missing resource entries
are exclusively user-confirmed prototype deletions. HSM, protected verifier,
comparator, and approvals remain unchanged. Test log:
`/tmp/ticket4-final-focused-tests.log`.

### Ticket 4 criterion 3 verified

Independent ownership review and root inspection confirm one implementation for
checkpoint storage/loading, cross-play execution, rendering, plots, reporting,
metric logging, and belief evaluation. `utils.py` contains zero replacement
definitions and directly forwards its original 34 definitions. Original public
definitions in eval, eval_folder, eval_inference, and manual_game remain bound.
Evaluation environment construction is shared by cross-play and rendering; all
affected checkpoint consumers use the canonical comma-key loader. Intentionally
different configuration flags, seed matchers, and wrapper choices remain distinct.

### Ticket 4 criterion 4 verified

Independent style review and root static verification cover 22 Ticket 4 files and
309 named functions. Every function has its parameter documentation and narrative
comment; 58 public return descriptions and clearer phase spacing were added
without executable-AST changes. Maximum sizes are 660 code lines per file and
49 per callable. Complete changed-tree size validation passes all 70 final-tree
files against `df844b204234bc02e397ced47a661640967f821c`; whitespace check passes.

### Ticket 4 criterion 7 verified

The exact uncontended seed-9 benchmark completed successfully: 54 timed HSM turns,
terminal game, score 20, arithmetic mean 19.628 ms, persistent state 5,046 bytes,
and selected temporary buffers 650,952 bytes. Root independently checked all
turn indices and the arithmetic mean from the log. The existing selected and
catalogue memory cases passed separately in one pytest process (two cases),
each enforcing temporary buffers below 700,000 bytes and state below 6,000.
Logs: `/private/tmp/ticket4-final-benchmark-20260918-performance.log` and
`/private/tmp/ticket4-final-memory-20260918-performance.log`. No concurrent heavy
workload was running; the slot was released before numerical comparisons resumed.

### Ticket 4 criterion 2 verified

Final full evaluation references match both legacy and raw HSM routes exactly:
30 leaves per route, preserving tree structure, leaf paths, shapes, dtypes, and
values. Both rendered games match all 335 original output lines and score 0.0.
Original/current checkpoint writers produce identical safetensors and YAML bytes,
filenames, and stdout using the same temporary SAVE_PATH. The `utils.py` sidecar
exactly snapshots the canonical writer source. Existing seed-selection and
folder-report expectations pass in the final focused tests. Evidence logs:
`ticket4-final-evaluation-and-checkpoint-comparison.log` and
`ticket4-final-render-comparison.log` in the external evidence directory.

### Ticket 4 criterion 5 verified — ticket complete

Independent structural review found unchanged JAX transforms/axes, RNG split
order, the original 23-field cross-play carry, shapes/dtypes, arithmetic/reduction
order, Flax paths, and checkpoint format. Mechanically checked calculations
match their original ASTs after helper inlining, including all 35 belief JAX/array/
sampling call expressions; excluded belief training/evaluation was not executed.
Final supported-training comparisons match IPPO (7 records, 623 leaves), high-entropy
IPPO (12 records, 638 leaves), and HSM RCPO (5 records, 747 leaves) exactly, including
configs, stable tree structures, paths, dtypes, shapes, and values. Immutable
reference hashes remain unchanged. Full evaluation and checkpoint comparisons
also pass. Evidence: `/private/tmp/ticket4-numerical-static-review.md` and external
`ticket4-final-supported-training-comparison.log`, candidate `candidate-qxmuxzfr`.
All seven Ticket 4 criteria are now verified individually; Ticket 5 may begin.

## Ticket 5 progress — original references and parallel preparation

Ticket 4 was committed as `d428f76` before Ticket 5 began. Fresh agents
`ticket5_proxy`, `ticket5_pipeline`, and `ticket5_plots` own independent source
areas; no agent from Ticket 4 is reused. Root owns baseline evidence, tests,
integration, and acceptance reporting.

- Original public proxy inference/scoring captures cover all five committed
  BC/VAE checkpoints in three pairings: BC1/BC2 greedy, VAE1/VAE2 sampled, and
  VAE3/BC1 greedy. Each covers direct actions, recurrent carry/reset behavior,
  two-game scoring, and batched joint-policy scoring. No trainer was run.
- Original public pipeline captures cover OBL, IPPO maxent grid, and OBL/BC
  pipeline configurations, frozen YAML bytes, step selection, success/failure/
  dry-run command arguments, and output. Subprocess execution was mocked; no
  legacy trainer or remote command ran. References are external immutable
  pickle files with `ticket5-references.sha256.tsv`.
- Source preparation is in progress; all eight Ticket 5 criteria remain open.

### Ticket 5 criterion 4 verified

Root byte comparisons against `df844b2` confirm all five committed proxy
safetensors checkpoints and three latent NPY arrays remain unchanged. An
independent audit also confirms all 72 proxy/pipeline YAML resources unchanged,
with no resource additions/deletions. Per-file hashes are recorded externally
in `/tmp/ticket5-resource-audit.json`; source preparation did not rewrite assets.

### Ticket 5 criterion 1 verified

Current public proxy inference and scoring match all three original checkpoint
pairings exactly: BC1/BC2 greedy, VAE1/VAE2 sampled, VAE3/BC1 greedy. Each comparison
covers 23 leaves, including actions, recurrent carries through reset, ordinary
two-game scores, and batched joint-policy scores. All five committed checkpoints
are exercised; tree structure, shapes, dtypes, and values match. Evidence:
`ticket5-proxy-reference.pkl`, `ticket5-proxy-current.pkl`, and
`/tmp/ticket5-proxy-current.log`. No cloning or other excluded trainer was executed.

### Ticket 5 criterion 2 verified

Root independently compared all 1,843 nested pipeline reference values. The only
normalization covers 18 representations of the identical virtualenv interpreter
path; all 17 frozen configuration steps and saved YAML byte strings match.
Mocked subprocess success/failure statuses, command arguments, GPU selection,
dry-run output, configuration labels, and numeric coercion match the original.
The three selected HSM-free subprocess/import tests and the Willflame relative
checkpoint-path test passed. Source review confirms saved-config preference,
caller-relative paths, package resource paths, and result destinations remain
unchanged. No excluded trainer executed. Evidence: /tmp/ticket5-final-pipeline-review.md,
/tmp/ticket5-hsm-free-tests.log, /tmp/ticket5-checkpoint-path-test.log, and the
immutable ticket5-pipeline reference/current captures in the baseline evidence directory.

### Ticket 5 criterion 6 verified

Root reviewed the structural audit of all extracted proxy policy/rollout phases:
55 executable-AST comparisons preserve the original expressions and ordering,
including Flax classes, checkpoint readers, constructor branches, transformed
rollout closures, carry layout, and manual/CLI orchestration. This corroborates
the exact 23-leaf comparisons for each of the three proxy fixture pairings,
covering all five committed checkpoints, reset carries, actions, ordinary scores,
and batched scores. No algorithmic optimization was introduced. Evidence:
/tmp/ticket5-final-numerical-review.md, /tmp/ticket5_review.py,
/tmp/ticket5-review-results.txt, and the proxy reference/current pickle captures.

### Ticket 5 criterion 5 verified

Root verified all 16 audited files and 185 function docstrings against the style
agent's pre-audit snapshot: executable ASTs remain identical after documentation
and comment cleanup. The reviewed files have at most 504 code lines and their
functions at most 42, within the 800/50 limits. Google-style parameter/return
coverage, phase comments, and spacing were reviewed. The complete changed-tree
size check against df844b204234bc02e397ced47a661640967f821c passes for 86 final-tree
files; git diff --check also passes. Evidence: /tmp/ticket5_style_before.pkl and
/tmp/ticket5_style_size_check.txt, corroborated by root's independent checks.

### Ticket 5 criterion 8 verified

The exact uncontended five-player seed-9 benchmark exited 0, completing all 54
actions with score 20 and terminal state. Its 54 timed HSM calls have arithmetic
mean 21.982 ms; persistent state is 5,046 bytes. Separately, the existing selected
and catalogue memory-test cases both pass with temporary buffers of 677,048 and
520,040 bytes respectively. The rollout executable uses 650,952 temporary bytes.
Benchmark and memory pytest ran sequentially with no competing heavy workload.
Only the single parametrized memory-test node was selected. Root reviewed the
logs and external measurement-only pytest plugin; no assertions or repository
files were changed. Evidence: /tmp/ticket5-final-performance-review.md,
/tmp/ticket5-final-benchmark.log, /tmp/ticket5-final-memory.log.

### Ticket 5 criterion 3 verified

Fresh-process imports from the repository root select the original proxy LSTM
class by identity in actor_policy and sample_crossplay, and manual_game selects
the same ActorLstm. An unrelated bare multi_layer_lstm module was deliberately
present in sys.modules; qualified proxy imports still resolved to the original
proxy_eval/multi_layer_lstm.py without touching that unrelated module. The
public boundary test also imports the package without proxy sys.path injection.
Existing Flax cell executable ASTs match the fixed baseline.

### Ticket 5 criterion 7 verified

Root independently compared all 80 proxy/pipeline configuration and binary
resources byte-for-byte against the fixed baseline, and compared executable ASTs
for all 44 existing top-level tests across the four relevant test files. Test
statements, assertions, signatures, and decorators are unchanged apart from
docstrings; the one changed test module removes obsolete import path injection.
Six focused existing workflow cases passed, covering the raw-authority boundary,
training-triggered proxy subprocesses, evaluation fallback/import isolation,
relative checkpoint paths, and repository convention configuration. Existing
proxy expected scores are corroborated by the exact baseline fixture comparisons.
Evidence: /tmp/ticket5-resource-audit.json, /tmp/ticket5-test-inventory.json,
/tmp/ticket5-boundary-test.log, /tmp/ticket5-hsm-free-tests.log,
/tmp/ticket5-checkpoint-path-test.log, /tmp/ticket5-configuration-routes-test.log.

### Ticket 6 preparation in progress

Fresh ticket6_datasets, ticket6_cloning, and ticket6_conversion agents prepared
dataset/trajectory extraction, retained bc.py structural phases, and conversion/
validation/plotting respectively. No excluded trainer has been imported or run.
Root captured original and current dataset behavior in 16 scenarios (two- and
five-player datasets, filtering/index selection/subsampling, color augmentation,
loader ordering across epochs, RNG progression, and invalid configurations).
All 877 nested values, including 636 arrays, match exactly in structure, shape,
dtype, and value. Five original/current converter CLI scenarios also match in
stdout, return values, output presence, and saved tensor contents. External
pickle evidence and comparison logs are in the baseline evidence directory;
original reference hashes are in ticket6-references.sha256.tsv.

At this preparation checkpoint, Ticket 6 acceptance remained open pending root
review of the structural proofs,
validation-command coverage, final retained-resource/test inventory and style
audit, and the Ticket 6 uncontended benchmark plus separate memory cases.
No Ticket 7 work has begun.

### Ticket 6 criterion 1 verified

Root independently reran structural comparisons for dataset initialization,
dataloader methods, the six trajectory definitions, and retained bc.py phases.
They preserve original executable statements after inlining only the extracted
helpers. Split selection, augmentation and loader key progression, masks,
training/validation dropout draws, and checkpoint-name expressions retain their
original order. The 16-scenario dataset comparison independently matches all
877 nested values, including 636 arrays, with exact structure/shapes/dtypes/values.
No cloning training was imported or executed. Evidence: /tmp/check_ticket6_bc.py,
/tmp/ticket6_verify_datasets.py, /tmp/ticket6-bc-structural-review.log, and
ticket6-dataset-comparison.log in the baseline evidence directory.

### Ticket 6 criterion 2 verified

Five original/current converter CLI scenarios preserve exact stdout, return
values, destination presence, and all 18 saved arrays. Three actual validator
CLI scenarios preserve exact stdout and status: matching data returns normally,
mismatched and verbose data exit 1 with unchanged score/bomb diagnostics and
detailed replays. A controlled reporting clock removes elapsed-time variability
without changing replay computation. Root reran the full-module structural
comparison: all 27 original conversion/validation/plot functions match after
inlining 16 extracted phases. The existing shell-launcher test also passes.
Only ownership documentation in converter help changes to name the canonical
dataset module. Evidence: ticket6-conversion-comparison.log and
ticket6-validation-comparison.log in the baseline evidence directory,
/tmp/check_ticket6_conversion_ast.py, /tmp/ticket6-launcher-test.log.

### Ticket 6 criterion 3 verified

The retained dataset and dataloader now live under obl.obl_train.datasets;
their original AH2AC2 paths are absent, with no shim. The canonical trajectory
module contains only the six required shared definitions and dependencies.
Retained bc.py imports these owners explicitly and its oversized phases are
prepared for Ticket 10's coordinated rl namespace move. Retired AH2AC2 trainers
and the excluded standalone cloning trainer were not refactored, imported,
executed, or repaired. Root confirmed the consumer imports, relocated files,
and exact structural proofs; no cloned training implementation was introduced.

### Ticket 6 criterion 4 verified

Root reviewed the only merged train/eval behavior: _prepare_batch restores the
original transform, squeeze, transpose, and recurrent-carry expressions exactly
for both callers after renaming their preexisting local variables. Training and
validation loops remain separate with their different RNG/dropout behavior.
Dataset validation/selection and command/plot phase helpers are extractions,
not replacements with generalized behavior. The six trajectory definitions are
unchanged shared dependencies now owned outside the retired trainer tree.
Evidence: /tmp/check_ticket6_bc.py and /tmp/ticket6_verify_datasets.py.

### Ticket 6 criterion 5 verified

Root reviewed the independent style audit and reran executable-AST equality
after documentation/comment cleanup. All eight affected Python modules and
83 named callables meet the documentation, narrative-comment, spacing, and size
requirements: largest file 352 code lines; largest callable 42. The complete
changed-tree checker against df844b204234bc02e397ced47a661640967f821c passes for
95 final-tree files, and git diff --check passes. No runtime behavior changed
during style cleanup. Evidence: /tmp/ticket6-style-review.md and
/tmp/ticket6_style_audit.py.

### Ticket 6 criterion 6 verified

Root's structural review covers every original dataset/dataloader class, all six
trajectory definitions, all retained cloning functions/classes, and all original
converter/validator/plotting functions. AST comparisons preserve arithmetic,
RNG draw sequence, jit/vmap/scan boundaries and axes, array shape/dtype expressions,
carry/record fields, Flax construction, and checkpoint calls. Extracted helpers
inline to the original statements; the only shared train/eval block differs
solely in original local variable names. Runtime dataset and command references
corroborate their public behavior. No algorithmic optimization or excluded
trainer execution occurred. Evidence: /tmp/ticket6_verify_datasets.py,
/tmp/check_ticket6_bc.py, /tmp/check_ticket6_conversion_ast.py.

### Ticket 6 criterion 7 verified

Root independently compared all 188 tracked Python test/support files with
Ticket 5: byte-identical, preserving assertions, fixtures, markers, and expected
values. The audit found no preexisting direct dataset/shared-trajectory/cloning/
conversion test cases to relocate; this absence is recorded explicitly. The
existing indirect launcher test passes. All 121 retained JSON/YAML/binary
resources beneath RL source and tests are byte-identical to the fixed baseline.
No committed dataset resource was rewritten; synthetic command inputs and
reference captures remain external. Evidence: /tmp/ticket6-resource-test-review.md,
/tmp/ticket6-resource-hashes.json, /tmp/ticket6-launcher-test.log.

### Ticket 6 criterion 8 verified

The exact uncontended five-player seed-9 benchmark exits 0: all 54 actions
complete, score 20, terminal state, 54 timed HSM calls, arithmetic mean 19.943 ms,
persistent state 5,046 bytes. Its selected rollout temporary buffer is 650,952
bytes. The separate single parametrized compilation-memory node exits 0 with
both original cases passing: selected temporaries 677,048 bytes; catalogue
520,040 bytes; persistent state 5,046 bytes each. Root reviewed the command
logs and process coordination; benchmark and pytest ran sequentially without
competing heavy validation. Evidence: /tmp/ticket6-final-performance-review.md,
/tmp/ticket6-final-benchmark.log, /tmp/ticket6-final-memory.log.

### Ticket 7 completed evidence

Ticket 6 was committed as 1e1d92f before Ticket 7 began. All Ticket 6 agent
work is complete. Fresh ticket7_feedforward, ticket7_toy_card_games, and
ticket7_toy_lottery agents own the feedforward trainer, twelve card-game
examples, and six lottery examples respectively. Source inventory records
19 retained files and 128 original named functions in the external
ticket7-source-inventory.json. No excluded trainer execution is planned.

Existing relevant tests are the run-naming and wrapper-configuration nodes in
test_adaptive_config.py and the public helper identity node in
test_adaptive_training_wiring.py. These can check configuration boundaries
without running HDR training. Any moved monkeypatch target will follow its
actual owner while preserving all assertions and input scenarios. No toy-example
tests were found. Ticket 7 criteria are verified individually below; Ticket 8 has
not begun.

Ticket 7 criterion 3: all eighteen toy modules remain present. Static review
covers 112 documented callables; largest file is 327 code lines and largest
function is 48 code lines. Lottery modules retain their exact executable AST;
card-game modules do too after inlining the two extracted second-player phases.
Both comparisons use Ticket 1's fixed revision and Ticket 6's commit. Root
reran the external AST/style verifiers without importing or executing examples.
Evidence: /tmp/ticket7_card_verify.py and /tmp/ticket7_lottery_verify.py.

Ticket 7 criterion 4: source review confirms four HDR-specific helper modules
containing ordinary phase functions and closures. Existing public factories,
Transition record, and ActorCritic owner remain; there is no framework base,
registry, plugin mechanism, or generalized training abstraction.

Ticket 7 criterion 7: all 188 retained Python test/support files remain, with
1,271 named test functions. Only two setup-owner references changed in the
adaptive configuration tests; assertions, parameterization, and expectations
are preserved. All 121 tracked JSON/YAML/binary resources match both baseline
revisions byte-for-byte. Twenty existing configuration/helper-contract cases
passed in one pytest process; wrapper construction stops at the existing test
sentinel before training. No excluded trainer was executed. Evidence:
/tmp/ticket7-resource-test-review.md, /tmp/ticket7-resource-hashes.json,
and /tmp/ticket7-focused-tests.log.

Ticket 7 criterion 5: complete changed-tree size verification against df844b2
passes all 118 final-tree files. HDR preparation has 48 documented functions
across five modules, with maxima of 335 file code lines and 50 function code
lines. Together with the eighteen toy modules, 160 callables received the
structural/style review. The existing configuration test changes add no
callables or logic. Google-style Args/Returns, explanatory comments, and phase
spacing were reviewed alongside the static size counts.

Ticket 7 criterion 1: root reran the strengthened HDR reconstruction proof.
All 30 extracted phases/factories reconstruct the exact original executable
AST against both df844b2 and 1e1d92f, checking actual return values, argument
ordering, dependency owners, and scope boundaries. Independent review found no
implementation defect; five intentionally invalid audit-AST mutations were
rejected. Toy modules have the corresponding exact static comparisons. No HDR,
best-response, or toy trainer was run or repaired. Evidence:
/tmp/ticket7_check_hdr.py and /tmp/ticket7-hdr-independent-review.md.

Ticket 7 criterion 2: the static comparison and closure review preserve each
random split and draw, clipped Adam construction, gradient/application order,
reward/cost advantage calculations, and normalization. Existing jit, pmap,
rollout/epoch/minibatch scans, reverse GAE scan, axes, and unroll settings retain
their original boundaries; extracted helpers add no transformations.

Ticket 7 criterion 6: the unchanged Transition class, runner-state fields,
network construction and apply expressions preserve shapes, dtypes, carries,
reset timing, and parameter paths. Checkpoint loading keeps comma-separated
unflattening and the params root; save calls retain the existing checkpoint
owner and argument order. No Flax module wrapper, serialization change, cast,
reshape, or algorithmic optimization was introduced. Evidence is structural;
it does not claim excluded HDR runtime correctness.

Ticket 7 criterion 8: exact five-player seed-9 benchmark completed all 54 turns,
terminal score 20, arithmetic mean 20.420 ms, persistent state 5,046 bytes,
and rollout temporaries 650,952 bytes. The two original compilation-memory
cases passed separately: selected temporaries 677,048 bytes and catalogue
temporaries 520,040 bytes, with 5,046-byte persistent state in each. Benchmark
and pytest ran sequentially without competing heavy work, both exiting zero.
Root checked the report and underlying logs. Evidence:
/tmp/ticket7-final-performance-review.md, /tmp/ticket7-final-benchmark.log,
and /tmp/ticket7-final-memory.log. All Ticket 7 agent work is complete.

### Ticket 8 completed evidence

Ticket 7 was committed as e410e7b before Ticket 8 began. Fresh
ticket8_recurrent_trainer, ticket8_recurrent_cell, and ticket8_resource_tests
agents own recurrent structural preparation, the retained shared reset cell,
and the independent test/resource audit. No excluded HDR trainer execution is
planned. Ticket 8 acceptance criteria are verified individually below.

Ticket 8 criterion 7: root reran the static resource/test audit. All 188 test
and support files remain byte-identical to Ticket 7, preserving 1,271 named
tests and 5,148 assertions. All 121 JSON/YAML/binary resources match Ticket 7
and the fixed starting revision byte-for-byte. The two existing evaluation
import and raw-authority proxy boundary tests pass; neither imports or executes
the excluded HDR trainer. No direct recurrent HDR or reset-cell tests exist in
the retained inventory. Evidence: /tmp/ticket8-resource-test-review.md,
/tmp/ticket8_resource_audit.py, and /tmp/ticket8-focused-tests.log.

Ticket 8 criterion 3: the retained reset cell has its canonical owner in
recurrent.py. The HDR trainer imports that owner; the proxy module preserves
its public alias for existing callers. Root reran the static proof: the cell
matches both original implementations and the entire reconstructed proxy
module matches both comparison revisions. The retired AH2 source remains
byte-identical pending Ticket 14 deletion. No trainer execution or repair was
needed. Evidence: /tmp/ticket8_verify_recurrent.py.

Ticket 8 criterion 1: root reran the complete recurrent-trainer reconstruction
against df844b2 and e410e7b. All original class bodies, decorators, layer
creation order, actor embedding position, and parameter-shape expressions are
exactly preserved after docstring removal. ActorLstm and ActorCriticRNN remain
in their original module, and the shared cell keeps its name and base class.
No new Flax wrapper or parameter scope was introduced; no HDR checkpoint was
executed. Evidence: /tmp/ticket8_check_recurrent.py.

Ticket 8 criterion 2: source and closure review preserve initial/per-step
carries, pre-action done flags, reset timing, time-major HDR scans, batch-major
proxy scans, axis-1 minibatch permutation, masks, and the original schedule.
Every random split remains in order, including the unused greedy-action split.
The nested greedy wrapper reads the enclosing training _rng at call time after
its final reassignment; no extraction freezes the earlier initialization key.

Ticket 8 criterion 4: the full reconstructed executable AST is identical for
both comparison revisions after 21 ordinary helper/factory extractions.
This covers advantage accumulation, clipping, normalization, entropy, KL
regularization, optimizer updates, and reductions in their original order.
The proof checks actual return expressions and arguments rather than assuming
the extraction metadata is correct; no algebraic rewrite was introduced.

Ticket 8 criterion 6: root source review and exact reconstruction preserve
all existing jit/scan/value_and_grad boundaries, reshapes, dtypes, Flax paths,
and checkpoint filename/serialization expressions. Both network initializations
still use the same split key; actor parameters retain the same collection
insertion. Checkpoint callbacks remain before optimization. The original final
scan result remains discarded and the initial runner state remains the return
value. Timing callbacks share the original per-train mutable list. No runtime
correctness repair, HDR execution, or algorithmic optimization was introduced.

Ticket 8 criterion 5: final complete changed-tree size check passes all 124
files against df844b2. The seven affected recurrent/proxy modules contain 49
documented callables, with maximum file size 149 code lines and maximum
function size 45. Root and independent review checked narrative comments,
phase spacing, and Google-style documentation; the final parameter/docstring
audit passes. Two inaccurate comment descriptions were corrected without
executable changes. Evidence: /tmp/ticket8_review_docstrings.py and
/tmp/ticket8-recurrent-independent-review.md.

Ticket 8 criterion 8: the exact five-player seed-9 benchmark completed all
54 turns, terminal score 20, arithmetic mean 19.755 ms, persistent state
5,046 bytes, and selected rollout temporaries 650,952 bytes. Separate original
compilation-memory cases passed: selected temporaries 677,048 bytes, catalogue
temporaries 520,040 bytes, and state 5,046 bytes in both. Benchmark and the sole
pytest process ran sequentially without competing heavy workloads; both exited
zero. Root verified the report and raw logs. Evidence:
/tmp/ticket8-final-performance-review.md, /tmp/ticket8-final-benchmark.log,
and /tmp/ticket8-final-memory.log. All Ticket 8 agent work is complete.
