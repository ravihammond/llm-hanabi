# RL package migration

Fixed starting revision: `df844b204234bc02e397ced47a661640967f821c`.
Integration branch: `rl-package-integration`.

Work proceeds strictly in ticket order. Tickets 1–3 are complete; Ticket 4 is next.

Print the entire master checklist directly in a user-visible assistant message
after each individually verified acceptance criterion, before continuing work.
Tool output, file updates, links, and partial summaries do not substitute for
the full visible checklist. Reprint it on resuming after a context handoff.

## Master checklist

Shared requirements apply independently to every implementation ticket:

- [ ] Every changed or relocated code file meets the **800-code-line limit**; every function meets the **50-code-line limit**, excluding blank lines, comments, and docstrings. Functions have Google-style docstrings and understandable narrative comments.
- [ ] Preserve numerical expressions, RNG splitting order, JAX transformations, shapes, dtypes, recurrent state, Flax parameter names, checkpoint formats, and existing test assertions.
- [ ] Retained JSON and binary resources remain byte-identical. Approved files move **once**, directly to their final destination.
- [ ] Preserve exact verifier diagnostics: ordering, categories, paths, missing values, typed expected/current values, action context, replay errors, and exit status. Only genuinely relocated source-reference metadata may change.
- [ ] Run the complete seed-9 benchmark without concurrent heavy workloads. Require arithmetic mean **<50 ms**, persistent state **<6,000 bytes**, and temporary buffers **<700,000 bytes**.
- [ ] Preserve the existing selected-action and catalogue memory-test cases. Measure catalogue memory separately; do not add catalogue work to the mandatory rollout benchmark.
- [ ] Run only one explicitly selected HSM, profiler, or verifier test file—or selected nodes from that file—per pytest process, with only one pytest process running at a time.
- [ ] Do not regenerate approvals, invoke capture, change expectations, or introduce algorithmic optimizations.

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

- [ ] Existing checkpoints produce identical inference actions and recurrent carries.
- [ ] Parameter names, serialization, seed selection, and evaluation outputs remain unchanged.
- [ ] `utils.py`, `eval_folder.py`, and their affected tests meet the limits.
- [ ] Shared evaluation functionality has one owner; consumers do not receive separate replacement implementations.

### 5. Prepare proxy evaluation and pipeline execution

- [ ] Existing proxy fixtures produce the same actions and scores.
- [ ] Configuration selection, subprocess failures, output locations, and frozen pipeline configuration behavior are preserved.
- [ ] Bare `multi_layer_lstm` imports resolve to the existing proxy implementation.
- [ ] Committed proxy model assets remain byte-identical.

### 6. Prepare imitation learning and dataset workflows

- [ ] Dataset fields, ordering, splits, masks, dropout RNG use, and checkpoint names remain unchanged.
- [ ] Conversion and validation preserve existing command behavior.
- [ ] Required dataset and cloning-code relocation is complete without requiring cloning training to run or repairing pre-existing failures.
- [ ] Only genuinely identical shared behavior is centralized.

### 7. Prepare feedforward training and best-response workflows

- [ ] Required structural preparation preserves the existing expressions without requiring HDR/best-response or toy training to run.
- [ ] RNG order, optimizer updates, advantage arithmetic, and JAX transformations remain unchanged.
- [ ] Retained examples satisfy the style requirements; they are not silently retired.
- [ ] No generalized training framework is introduced.

### 8. Prepare recurrent training workflows

- [ ] Existing Flax module names and parameter-shape expressions are preserved structurally; HDR checkpoint execution is not required.
- [ ] Recurrent carries, reset timing, scan axes, masks, schedules, and RNG progression are preserved.
- [ ] Required recurrent-helper migration is complete without requiring HDR training to run or repairing pre-existing failures.
- [ ] Existing arithmetic remains in the same order.

### 9. Prepare Hanabi Live and Willflame consumers

- [ ] The committed-checkpoint Live adapter test still agrees with evaluation inference.
- [ ] Live configuration, preset actions, physical card ordering, and protocol behavior remain unchanged.
- [ ] Willflame evaluation retains its action traces, aggregation, and results.
- [ ] Live integration tests stay under `tests/hanabi_live`; interface tests stay under `tests/willflame_interface`.
- [ ] Algorithm-specific class and checkpoint names containing `OBL` remain unchanged.

### 10. Flatten active RL source and tests into the new namespace

- [ ] Active training and evaluation import through `rl`.
- [ ] Ordinary test cases retain their assertions, markers, fixture scope, and package-qualified imports.
- [ ] HSM source remains functionally identical.
- [ ] Generated outputs and saved source snapshots are excluded from automatic code rewriting.
- [ ] No approved file moves as an incidental consequence of moving a parent directory.

### 11. Consolidate the profiler and its test ownership

- [ ] Help and worker-client startup remain JAX-free.
- [ ] Inspection, timing, cache diagnostics, worker protocol, and Live reporting retain their behavior.
- [ ] `profiler_evidence.py` remains with the HSM.
- [ ] Corpus hashes and all retained test cases remain unchanged.
- [ ] Training has no dependency on profiler presentation or the verifier.

### 12. Consolidate the verifier, tests, and approved games

- [ ] Approved filenames, file counts, hashes, formatting, and JSON line numbers remain identical.
- [ ] Exactly one authoritative approval directory remains.
- [ ] Both verifier modes preserve the exact baseline diagnostic sequence and failure status.
- [ ] The established `run_suite(...)` and `compare_value(...)` seams remain available through their new imports.
- [ ] Directory protection covers implementation, tests, support, and approvals.

### 13. Update supported operations and repository-wide references

- [ ] No supported executable depends on `obl.obl_train` or `llm_hanabi`.
- [ ] Configuration, model, output, and resource paths resolve correctly.
- [ ] Existing local outputs and remote storage are not silently moved or rewritten.
- [ ] Repository/distribution names, Docker image names, S3 buckets, and genuine algorithm identifiers remain unchanged.
- [ ] All supported test launchers respect the relocated resource guardrail.

### 14. Retire obsolete code and enforce final package isolation

- [ ] The entire original `ah2ac2/` source tree and its exclusively owned tests are removed; no replacement `rl.ah2ac2` package or compatibility shim exists.
- [ ] Fresh normal installations cannot import the retired namespaces.
- [ ] Wheel and source-distribution contents exclude legacy source.
- [ ] `uv sync` succeeds; any required lock refresh uses `uv lock`, never manual editing.
- [ ] Existing capture-command prohibitions remain.
- [ ] The actual sandbox profile enforces legacy read denial and verifier/test/data write protection.
- [ ] Packaging exclusion is not mistaken for a security boundary; filesystem denial supplies that protection.

### 15. Validate the complete installed refactor

- [ ] The complete-game arithmetic mean is strictly below 50 ms.
- [ ] Persistent state and existing selected/catalogue temporary-buffer cases satisfy the memory limits.
- [ ] Exact verifier differences and exit status match the starting baseline.
- [ ] Approved JSON, retained corpora, and committed binary assets remain byte-identical.
- [ ] Every retained test case is accounted for; only explicitly retired tests disappear, including the tests exclusively owned by the removed AH2AC2 implementation.
- [ ] The original AH2AC2 source/test trees are absent, retained consumers resolve shared helpers outside that package, and the installed distribution contains no `rl.ah2ac2` package.
- [ ] IPPO, high-entropy IPPO, and RCPO with HSM rewards run successfully; their fixed-seed updates and checkpoint inference match the baseline. Other trainers' runtime correctness is not an acceptance gate.
- [ ] Final changed-tree style checks pass against the fixed starting revision.
- [ ] Installed-resource loading and actual sandbox restrictions are demonstrated, or explicitly reported as unresolved.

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
