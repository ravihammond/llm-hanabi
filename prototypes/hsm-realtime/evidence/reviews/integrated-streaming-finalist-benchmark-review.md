# Integrated streaming finalist benchmark source review

Date: 2026-08-27  
Review type: independent static red-team review  
Execution status: source inspection only; no Python, JAX, pytest, benchmark, or
candidate import was run  
Candidate mutation status: none; the eight reviewed benchmark files remained
read-only  
Verdict: **REVISE — do not run or retain evidence from this frozen benchmark,
including the B0 smoke, until the blocking corrections below are frozen and
independently rereviewed.**

## 1. Scope and governing contract

This review covers the frozen eight-file redesign beside the current finalist:

1. `benchmark.py`;
2. `benchmark_common.py`;
3. `benchmark_contract.py`;
4. `benchmark_authority.py`;
5. `benchmark_fixtures.py`;
6. `benchmark_workers.py`;
7. `benchmark_envelopes.py`; and
8. `BENCHMARK.md`.

The source was checked against:

- sections 8--10 of
  `integrated-streaming-finalist-validation-gap-review.md`;
- the mature `integrated-retained-factorized` benchmark trio and its independent
  `integrated-batch-benchmark-contract-review.md`;
- the current finalist scalar and batch result interfaces;
- the current authority, accepted-transition, corpus, and repair helpers;
- root `AGENTS.md`, including the no-execution boundary and the 1,000-line file /
  100-line callable limits; and
- ADR-0024's ownership boundary between workflow state, selected evaluation,
  and protected authority.

This is a contract review, not evidence that any coordinate imports, compiles,
runs, matches, or meets a deadline. The benchmark documentation correctly says
that source presence alone supplies none of those claims.

## 2. Frozen source coordinate

### 2.1 Reviewed eight-file redesign

| File | Lines | SHA-256 |
| --- | ---: | --- |
| `benchmark.py` | 707 | `7352fbc59ff96e55ae06b68436e7a5287c054660ce8a91b01f1967cbeea1000c` |
| `benchmark_common.py` | 730 | `f056fc316ececf37db3b696baae77c82cc5b2be33772da6e24b8ed50570d5e2c` |
| `benchmark_contract.py` | 302 | `b88244fcb8cbec14c8c688e052c7fad44fb5231ee82330415fbbd56223e0ad76` |
| `benchmark_authority.py` | 470 | `b87c41117669c1c44e28d4f7c3fdf5dc99eb45dd1157609a36b2867d9dd1ce2c` |
| `benchmark_fixtures.py` | 266 | `cc23e57e6253f634b5b863360a0cccda1043a950233335d97045504140b2ce5b` |
| `benchmark_workers.py` | 702 | `9482874210355938ab319c5ebca82e46caedc64ba0c027db70cc78759f48a361` |
| `benchmark_envelopes.py` | 311 | `87b21851ffe535ae9c029a7c870facf9fbcea059b4f9429d8c46144f5c70abb4` |
| `BENCHMARK.md` | 141 | `113d9556f66e7d366056d6716dd787f822f29ce5341382c092a99df47c45029f` |

Any change to one of these bytes invalidates this verdict coordinate.

### 2.2 Decisive interfaces and comparison references

| Input | SHA-256 |
| --- | --- |
| finalist `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| finalist `batch.py` | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` |
| finalist `validation_fixtures.py` | `d5753b82c69cdd46f8f07cf3f248f6dfb1a9d98cfbbbc979962fda916c437843` |
| finalist `repair_fixtures.py` | `ac98d37ec951ec90495d711c13edfeeff6cfd83ba015041cfe5afcf2ad8b1ea6` |
| validation-gap review | `b68102392212208047fbfa3c5f1fd1c15b68a01ba990de66b633f277d81a0d00` |
| mature benchmark-contract review | `568bf981e37ce8b6fb0871d884d04f9d18de769546d86dba420c986b2ddedaf7` |
| mature `benchmark_batch.py` | `52ede5f82ddaee4f1ae0c0aacdfb6dc3bc7b1dd60763250fd4f7d7e0f97fdf31` |
| mature `benchmark_batch_common.py` | `15d88d2d14a50f72f7dddd27a361a0d118f308dc0ce251be6f2946c078688ed8` |
| mature `benchmark_batch_fixtures.py` | `982690937793b5571ed0149e177cfc17fd13d9397aebe70b8dc0869bc3e95c9d` |
| maximum-history corpus | `f0a64496c6a22a2f9181db8636e0f9e4126dd326e7986bf08ecd516475b569e1` |
| packaged Preset Game corpus | `126ffa770c0c5e4435bbde3faf94fb1188236d5cc577ab21732d76d29bf03e3e` |
| protected `profiler/transition.py` | `4be34ee28e43c4759f23244fd067d81850b72660fa0a0db968deb06d67122283` |
| protected `profiler/preset.py` | `27be6f997d997979c6dfc78aad0873dda355d5a7f7234c7058c4bb7c39e522ae` |

The governing root files were `AGENTS.md=f3c6d55a...517c1`,
`CONTEXT.md=3e5f56b1...b60c`, and ADR-0024=`f5b4a140...baf`.

## 3. Executive result

The redesign is materially closer to the mature benchmark contract than the
superseded scaffold. In particular, it has four distinct fresh-process roles,
disposable fixture compilation, all-timing-before-comparator ordering, two
excluded complete-output repeats, complete scalar and batch field/state
comparisons, hard process-group timeouts, atomic aggregate writes, stale-target
rejection, and honest serial `lax.map` labels. Those properties should be kept.

It is not ready to run. The frozen source has eight contract-level defects:

1. its late repair is B50, while the frozen authority/test coordinate is B46;
2. its repair certificate is not an authority certificate for the repaired
   lane;
3. decisive role-specific work facts are candidate-generated observations, not
   enforced workload requirements;
4. required width-one B51/repair scalar-to-batch and cyclic-order coordinates
   are absent;
5. a one-profile run can claim `canonical_campaign_complete`, and an omitted
   protected phase claims `protected_scope_complete`;
6. the claimed full finalist manifest omits the two decisive fixture helpers;
7. launcher interruption or an unexpected launcher exception loses completed
   temporary worker progress; and
8. success schemas are too shallow and have no benchmark-specific mutation or
   failure-path tests.

The B0 subset does not exercise every defect, but the frozen harness is one
evidence-producing unit. More importantly, B0 still relies on the incomplete
manifest, shallow success schema, non-durable progress path, and a candidate-
observed rather than literal zero-pass work contract. It is therefore not a
safe post-review micro-diagnostic at this hash.

## 4. Checklist verdict

| Requirement | Verdict | Static evidence |
| --- | --- | --- |
| four fresh roles | **PASS** | Fixture, timing, parity, and optional protected workers are separate supervised processes. Timing uses one new process per profile/coordinate. |
| disposable authority fixture | **PASS, except repairs** | Ordinary selected fixtures run in a disposable process and serialize a SHA-bound host bundle. Repair authority is defective as described in F1. |
| raw authority and accepted prefix | **PASS, scoped** | Every consumed ordinary/max prefix boundary records the raw 49-action mask, the accepted 0--47 mask, actor/roster/chronology facts, and all fields of accepted-transition evidence. This does not scan every legal alternative; the benchmark honestly delegates that to the separate scanner. |
| corpus identity and terminal handling | **PASS, scoped** | The Preset and maximum corpora are hashed and marked consumed. Maximum B71 consumes all 72 actions and requires matching terminal authority/archive state. Preset B51 and smoke intentionally stop at their requested prefix and record `corpus_fully_traversed=false`; they do not claim a full Preset game. |
| candidate timing isolation | **PASS** | Fixture candidate work exits before timing. Children disable bytecode and persistent compilation caching and receive unique empty cache directories. Candidate inputs are transferred before lowering; imports, fixture creation, transfer, lowering, compilation, and comparators are excluded. |
| candidate-before-comparator | **PASS** | Every timing coordinate completes before any parity process. A parity/protected process recomputes and digest-binds the candidate first, then starts its scalar/component/protected comparator. |
| synchronized whole-call samples | **PASS** | First call, warmups, repetitions, and both excluded validations synchronize every output leaf. Timed outputs are discarded between calls. Batch latency is never divided by width. |
| complete scalar result/state parity | **PASS, with work-contract caveat** | All 19 non-state fields of `IntegratedSelectedResult` and every retained-state leaf are compared exactly. The caveat is F2: expected work is generated by the same candidate and important literal role facts are not enforced. |
| complete batch result/carry parity | **PASS, with coordinate caveat** | All 25 non-carry `BatchSelectedResult` fields, retained state, unchanged lanes, and slot count are checked against fresh scalar outputs. Required width-one B51/repair coordinates are missing (F3). |
| repeat determinism | **PASS** | Two excluded complete output pytrees are domain-separated, fully digested, and required equal before success. |
| both static MCVP profiles | **REVISE** | Off/on are the default ordered profiles and compile separately, but the CLI permits a subset and aggregate canonical completion does not require both (F4). |
| B0/B1/B3/B18/B51/B71 | **PASS for catalogue presence** | Each exists as a scalar selected coordinate under each requested profile. Literal zero/one/two-pass and other work requirements are incomplete (F2). |
| q0/qmid/q46 repair | **REVISE** | q0=0 and qmid=25 are present; `repair_qlate` is incorrectly 50, not 46, and its authority evidence is copied from the unrepaired lane (F1). |
| homogeneous/heterogeneous widths | **REVISE** | B0/B71 homogeneous widths 1/2/4/8 and several heterogeneous widths 2/4/8 exist. Width-one B51 and repair parity and cyclic permutations required by sections 8--10 do not (F3). |
| current backend envelopes | **REVISE, narrow** | Scalar, scan 319/320/321, pair, rank 180, and rank 181 are catalogued with explicit backend/work expectations. The invalid rank-181 semantics are not independently fail-closed checked (F8). |
| historical backend envelopes | **PASS as synthetic component diagnostics** | Forced-pair ranks 1/2/3/8/9/16/17/41/42 and hybrid scans 511/512/513 exist. They compare complete compilation trees and later frozen derived relations/stage-zero fields, and are explicitly not called reachable turns. |
| serial versus parallel labels | **PASS** | `parallel_execution_claim=false`, `parallel_width=null`, serial compacted `lax.map`, nonqualifying serial-reference statuses, and false parallel gate are consistent across coordinates, workers, aggregate, and documentation. No width 16/32/64/1,024 claim is made. |
| source/corpus/Git/environment provenance | **REVISE** | The design records unusually broad before/after maps, Git, argv, environment, JAX/JAXLIB/runtime devices, JAXMARL path/version and Python source, protected HSM, both corpora, project metadata, and lockfile. The declared finalist closure is incomplete (F5). |
| atomic/stale/path safety | **PASS for final writes** | Existing aggregate output is rejected, paths are resolved, repository output is confined below `evidence/raw-results`, suffix must be JSON, and writes use same-directory temporary + flush + fsync + replace. |
| timeout/exit/partial failure | **REVISE** | Child timeout, exit, schema rejection, tails, command, and launcher manifest are preserved when the launcher reaches aggregation. Previously completed worker rows are not durably checkpointed and are lost on launcher interruption/exception (F6). |
| role schemas and aggregate completion | **REVISE** | Identity/status/digest basics are validated, but important success claims are unchecked and aggregate completion has false-positive booleans (F4/F7). |
| benchmark-specific tests | **REVISE** | Static search found no test importing or exercising these benchmark modules. Existing finalist tests do not test this launcher, schemas, coordinate catalogue, or failure recovery. |
| file/callable resource limits | **PASS** | Every reviewed file is below 1,000 physical lines. The largest statically delimited callable is `supervise` at 97 lines; `run_protected` is 96 and `measure_executable` is 94. |

## 5. Blocking findings and exact corrections

### F1 — The repaired workload is the wrong late cut and is not authority-certified

`benchmark_authority.py:13` declares:

```text
repair_q0 -> 0
repair_qmid -> 25
repair_qlate -> 50
```

The frozen repair owner declares qlate=B46
(`repair_fixtures.py:3-7,43`). B46 is the latest boundary intersecting the B51
actor's cached observer work; it produces the intended six-root suffix. B50 is
a two-root rebuild and does not test the required late invalidation envelope.

The benchmark's `_repair` also:

- hard-codes card 0 rather than choosing and proving a card born by the cut;
- does not prove that only the three repair tables changed;
- does not prove the unchanged prefix and exact singleton dense suffix;
- records `same_generation` without requiring it to be true;
- does not rerun actor, raw-mask, legality, roster, chronology, boundary, and
  generation validation on the repaired lane; and
- copies the ordinary unrepaired `authority_certificate` into the repaired row.

That last certificate is true about the ordinary archive, not the serialized
repaired archive. Candidate/full-rebuild agreement cannot replace ownership
and legality evidence.

Required patch:

1. use one import-light canonical repair-cut definition with q0=0, qmid=25,
   qlate=46;
2. port or call the frozen repair helper's born-card, non-repair-leaf,
   prefix/suffix, generation, and repaired-target authority checks;
3. serialize a distinct repaired-lane certificate, including card/birth,
   identity bit, cut, target boundary, raw mask, validator fields, and exact
   changed-leaf facts; and
4. require `used_full_rebuild=true` and exact solved-root counts 52, 27, and 6
   for q0, qmid, and q46 respectively before writing the bundle.

### F2 — Workload facts can self-confirm

The fixture compares incremental output with empty-state catchup, and later
workers compare the result/state exactly. That is valuable. It is not an
independent workload contract because both sides are the same candidate source.

`_coordinate` merely records `historical_pass_count`, `solved_root_count`,
current rectangle/scan/backend values, and rebuild flags. `_selected_input`
copies them into metadata. No literal role catalogue rejects a B0 nonzero pass,
a B1 pass count other than one, a B51 pass count other than two, or an incorrect
repair solve span. This contradicts `BENCHMARK.md`'s claim that B0/B1/B51
exercise zero/one/two passes and sections 8--10's requirement to validate exact
pass/root/rebuild/backend facts.

Required patch:

- add role-owned expected boundary, corpus kind/seed, pass count, rebuild flag,
  and repair root-count contracts;
- validate them inside the disposable fixture before serialization and again
  when assembling each timing workload;
- keep observed facts separate from expected facts in JSON; and
- make the supervisor reject success if workload validation is absent or false.

For facts that are not safely expressible as a literal, bind an independently
frozen component record and label its provenance. Do not silently treat a
candidate-produced expectation as an external oracle.

### F3 — Required batch coordinates and ordering probes are absent

The selected catalogue has scalar coverage for every named role and good B0/B71
homogeneous coverage. It does not implement phase-D's width-one scalar/batch
parity for B51 two-pass and a repair. Its heterogeneous rows use one fixed lane
order per width; the cyclic permutations required to detect scatter/order
aliasing in sections 8.1 and 9.3 are absent.

Required patch:

- add width-one homogeneous B51 and each repair role, at minimum B51 and q46,
  while retaining B0/B71;
- add a named eight-lane adversarial order containing B0, B3, B18, B51,
  B71, q0, qmid, and q46, plus every cyclic permutation or an equivalently
  exhaustive permutation contract;
- keep off and on as separate executable coordinates; and
- store expected scatter order and prove that permutation only permutes every
  result and retained-state leaf.

These remain serial-consistency diagnostics. They must retain null parallel
width and cannot satisfy the missing parallel architecture gate.

### F4 — Aggregate completion booleans are false-positive

`_build_aggregate` sets `canonical_campaign_complete` from only
`campaign == "canonical" and complete`. Therefore
`--campaign canonical --profiles off` can report canonical completion while
`both_static_profiles_complete` is false.

It also treats zero planned protected workers as a complete protected role, so
`protected_scope_complete` is true when `--protected-comparator` was not
requested. The optional protected phase need not block an ordinary diagnostic,
but “not requested” is not “complete.”

Required patch:

- define full canonical completion as exact canonical coordinates, exact
  `profiles == ["off", "on"]`, all required roles successful, and unchanged
  provenance;
- split `canonical_coordinate_set_complete` from
  `canonical_both_profiles_complete`;
- encode protected status as `NOT_REQUESTED`, `COMPLETE`, or `INCOMPLETE`
  (or nullable complete plus an explicit requested flag); and
- add a supervisor-owned aggregate validator that rejects internally
  contradictory booleans and counts before final measured status is written.

### F5 — The “all finalist source” manifest is incomplete

`provenance_paths` hashes benchmark modules, README/BENCHMARK, `test*.py`, the
scalar/batch source, prototype components, protected HSM Python/JSON, corpora,
JAXMARL Python, project metadata, and governing documents. This is strong.

It omits `validation_fixtures.py` and `repair_fixtures.py`, even though:

- the manifest includes the test modules that import those helpers;
- those helpers are the current finalist's decisive authority/replay and repair
  definitions used for comparison;
- `repair_fixtures.py` contains the correct qlate=B46 contract that the
  benchmark contradicts; and
- the candidate directory is currently untracked, so Git's dirty snapshot
  records only an unchanged `?? path` for these files, not their bytes.

Their contents can therefore drift while the benchmark's before/after manifest
and dirty snapshot remain equal. `BENCHMARK.md`'s claim that all finalist source
and the conservative closure are covered is false at this hash.

Required patch:

- include every finalist `.py` input needed by the declared validation
  contract, at least `validation_fixtures.py` and `repair_fixtures.py`;
- either generate an exact imported-module closure in each worker or maintain
  a reviewed explicit closure with a test that every path-loaded/imported local
  module and JAXMARL module is present;
- bind the imported JAXMARL module root/path to the external paths in the
  manifest, not only record the two independently; and
- test content drift of an untracked helper, corpus, protected file, Git state,
  argv, and relevant environment coordinate.

### F6 — Partial launcher progress is not durable

The launcher atomically writes one minimal `RUNNING_INCOMPLETE` envelope, then
stores every fixture/timing/parity/protected row under a
`TemporaryDirectory`. The aggregate is replaced only after the entire campaign
returns. If the launcher is killed after completed coordinates, the durable
target still contains only the generic running envelope. If an unexpected
launcher exception occurs, `_launcher_failure` receives no completed-row
accumulators. Temporary worker evidence is then discarded or orphaned.

Normal child timeout and nonzero-exit rows are well preserved if supervision
returns and final aggregation runs. That does not satisfy the required atomic
partial-progress contract for a long B51/B71 campaign.

Required patch:

- make the approved attempt output, or a sibling attempt directory, the durable
  supervisor-owned journal;
- atomically checkpoint the frozen plan, launcher provenance, role counts, and
  every completed/rejected/timed-out row after each `_supervise` return;
- retain partial accumulators in `_launcher_failure`;
- never delete worker artifacts until the final aggregate safely embeds them;
  and
- on restart, reject the old attempt rather than resume or reinterpret its
  partial rows as success.

### F7 — Success schemas do not validate the claims they expose

`validate_worker_payload` correctly binds exact identity, role/status, profile,
coordinate digest, fixture digest, source digests, timing output digest, and a
top-level parity match. It does not require most of the success contract.

Examples:

- fixture success does not schema-check corpus identities, selected role set,
  every consumed authority certificate, acceptance evidence, repair
  certificate, counts, or bundle byte length;
- timing success does not require two distinct validation records, equal repeat
  digests, exact sample/attempt counts, empty failures, serial labels, workload
  validation, transfer volume, or the documented memory labels;
- parity/protected success does not require the candidate-before-comparator
  booleans or complete field/state/work subclaims; and
- there is no final aggregate schema/duplicate/contradiction validator.

Because there is no benchmark-specific test module, malformed-positive,
timeout, stale-output, source-drift, duplicate, partial, and one-profile
aggregate paths are untested at the harness boundary.

Required patch:

1. define explicit role and aggregate schemas (typed code is sufficient; JSON
   Schema is optional);
2. validate every truth-bearing success field, exact list/count relationship,
   empty failure list, repeat-digest relationship, and source-map relationship;
3. validate exact planned identity uniqueness and reject duplicates/extras;
4. validate the final aggregate before assigning a measured status; and
5. add the minimum mutation/failure tests in section 7.

### F8 — Rank-181 invalid semantics use a same-source oracle

The current envelope fixture correctly forces ranks 180/181 and checks that 180
is valid while 181 returns invalid work sentinels and the unsupported backend.
For an invalid row, `_current_dense_parity` skips the dense comparison and only
compares the full fold to `expected_fold`, which was produced by the same
candidate `_classify_current` in the fixture worker.

Thus rank 181 could be invalid yet expose a nonneutral semantic bit and still
pass: fixture construction checks `valid_input`, rectangle count, scan cost,
and backend, not all nine fold fields.

Required patch:

- require the literal invalid fold:
  `valid_input=false`, every five semantic/result booleans false,
  `rectangle_count=-1`, `scan_cost=-1`, and `backend_id=BACKEND_UNSUPPORTED`;
- preserve the complete-tree repeat comparison; and
- if dense current rejects the same over-capacity input safely, compare it too;
  otherwise label the literal certificate as the independent oracle.

## 6. Properties that should remain unchanged

The correction should preserve these reviewed strengths:

- launcher and worker modules remain import-light before candidate/JAX work;
- the fixture process exits before any timing process;
- every timing coordinate has a fresh process and unique cache directory;
- all candidate timing finishes before any comparator starts;
- candidate execution precedes the comparator in each later worker;
- protected execution is semantic-only and never performance evidence;
- every scalar field and state leaf, and every batch field/carry leaf, remains
  exact rather than tolerance-based;
- the two excluded validation calls hash the complete output tree;
- samples remain synchronized whole-call values and throughput remains a
  separate width/sample statistic;
- synthetic private backends remain explicitly labeled non-reachable component
  envelopes;
- serial `lax.map` remains a nonparallel reference with `parallel_width=null`;
- deadline exceedance remains a measured diagnostic rather than a worker
  timeout; and
- no finite campaign may set semantic, sub-second, tail, maximum, or parallel
  qualification gates true.

## 7. Minimum correction tests (not run)

Add a focused import-light benchmark contract test module before any JAX run.
At minimum it must contain these behaviors:

```text
test_repair_catalogue_uses_q0_qmid_q46_and_exact_root_counts
test_selected_catalogue_has_exact_roles_profiles_widths_and_permutations
test_width_one_includes_b0_b51_repair_and_b71_scalar_batch_parity
test_canonical_complete_requires_both_profiles
test_protected_not_requested_is_not_protected_complete
test_manifest_contains_every_local_loaded_module_and_both_fixture_helpers
test_untracked_helper_content_drift_changes_manifest
test_success_schema_rejects_each_missing_or_false_required_field
test_schema_rejects_duplicate_extra_or_wrong_order_coordinate_identity
test_stale_aggregate_output_is_rejected_without_overwrite
test_timeout_nonzero_exit_and_malformed_output_are_typed_failures
test_launcher_exception_preserves_all_completed_rows_atomically
test_running_checkpoint_cannot_be_interpreted_as_measured_success
test_rank_181_literal_fold_is_fully_fail_closed
test_all_success_statuses_have_empty_failures_and_exact_count_equations
```

Use fakes/mocks for the import-light launcher, schema, output, and supervisor
tests; they do not need JAX or protected HSM execution. Then add the smallest
fixture-level targeted nodes, one process at a time under the root resource
rules:

```text
test_b0_fixture_has_raw_authority_zero_pass_and_rebuild_state_certificate[off]
test_b0_fixture_has_raw_authority_zero_pass_and_rebuild_state_certificate[on]
test_repair_fixture_certificate[q0/qmid/q46]
test_rank_181_private_envelope_is_literal_fail_closed
```

After code changes, run the repository changed-size check against the
coordinator-supplied fixed comparison revision. Do not run an H-Group directory,
glob, aggregate, parallel pytest process, or repo-wide suite merely because the
benchmark changed.

## 8. B0 micro-diagnostic decision

**NO-GO at the frozen hashes in section 2.** Do not execute either the documented
two-profile smoke or a smaller one-profile variant and retain its output as
reviewed benchmark evidence.

After F1--F8, the tests above, a new hash freeze, and an independent source
rereview, the smallest permitted diagnostic should be one static profile, B0
only, fresh fixture -> scalar timing -> width-one batch timing -> later parity,
with the protected public comparator included if the artifact is intended as a
semantic rather than harness-only diagnostic. Use zero warmups and the minimum
two repetitions only for a micro smoke, a new output filename, and the same
hard worker timeout. Run off first, preserve the complete artifact, inspect it,
then run on as a separate attempt. Neither result would be qualifying timing or
permission to broaden automatically.

The full canonical campaign remains later still: it requires both profiles,
the corrected q46 and work contracts, every selected/backend coordinate, exact
completion schemas, optional protected scope explicitly requested when that
evidence is sought, and durable partial progress.

## 9. Final verdict

**REVISE.** The process separation, exact field/state parity, timing boundary,
backend catalogue, and serial labeling are worth preserving. The q46 authority
error, self-confirming work facts, missing batch/permutation coordinates,
false-positive completion booleans, incomplete finalist closure, lost partial
progress, shallow schemas, and invalid-envelope oracle prevent this frozen
source from producing reviewed evidence. No benchmark execution was performed
by this review.
