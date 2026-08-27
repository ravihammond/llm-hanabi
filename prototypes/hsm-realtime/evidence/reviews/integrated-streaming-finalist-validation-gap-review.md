# Independent validation-gap review: integrated streaming finalist

Date: 2026-08-27 (Europe/London)

Review boundary: static, read-only source and evidence inspection. No Python,
JAX, pytest, lowering, compilation, oracle, fixture, or benchmark command was
run. No candidate, protected source, test, harness, corpus, or existing
evidence file was modified.

Target:
[`candidates/integrated-streaming-finalist/`](../../candidates/integrated-streaming-finalist/)

Authorities:

- the [adversarial validation plan](../validation/integrated-adversarial-plan.md);
- the [batch architecture](../design/integrated-batch-architecture.md);
- ADR-0024 and the canonical
  [runtime audit](../../../../docs/reference/hsm-runtime-complexity-audit.md);
- the frozen candidate sources/tests/benchmark;
- the independent
  [static review](integrated-streaming-finalist-static-review.md); and
- existing read-only validation/oracle artifacts under
  [`validation/integrated-final/`](../../validation/integrated-final/).

## 1. Decision first

**Beyond-B0 promotion decision: NO-GO.** Both current-hash B0 protected nodes
are green: MCVP-on was one selected/passed node, exit 0, tool-observed wall
about `43.4 s`; MCVP-off was one selected/passed node, exit 0, tool-observed
wall about `44.7 s`. There is no machine-readable raw/log artifact. An earlier
B0/off pass at predecessor scalar hash `5f9fcc...` is superseded for smoke
purposes but remains distinct historical evidence. These current debugging
smokes establish only that one selected preset action imports, lowers, runs,
and matches protected public bits under both profiles. They do not authorize
promotion, a benchmark, B3/B18/B51/B71 claims, complete-game capture, or a
batch claim.

**B1 debugging decision: GO as the next serialized smoke, not evidence
promotion.** The authored B1 node may now be run once on the unchanged hashes
as a localized one-pass test. It still lacks an authority
certificate, deep/component equality, MCVP-on positive history, and durable
capture schema. Its result must remain labelled a smoke diagnostic.

**Benchmark decision: NO-GO on the current harness.** The benchmark has
blocking stale-result, false-success, fixture-contamination, provenance, and
parity defects. It must be patched and independently rereviewed before any JSON
it writes is retained as performance evidence.

**Parallel gate decision: impossible for this frozen source.** `batch.py`
serializes complete downstream scalar bodies with `lax.map`, accepts only
widths 1/2/4/8, and has no rolled outer-game scan or homogeneous historical/
current backend worklists. It is a bounded correctness/memory reference, not
the batch architecture required for parallel JAX training. Tests or favorable
timings cannot turn that source topology into parallel execution.

No raw result in the candidate directory is attributable to these six hashes.
The two B0 pytest outcomes are debugging correctness smokes, not benchmark
records. Therefore the current evidence establishes no first-call, warmed
latency, p99, maximum, failure, compiler-memory, RSS, or batch-throughput fact
for this snapshot.

## 2. Frozen evidence coordinate

The first read coordinate was captured at `2026-08-27T01:08:39+01:00` and the
post-delta coordinate at `2026-08-27T01:16:49+01:00`, branch `hgroup-ravi`, Git commit
`b8cc6b2d1081167dc1232bfc49f4b9442cd52981`. The candidate and research tree
are untracked, so the commit alone does not identify their bytes.

### 2.1 Six candidate hashes

| File | SHA-256 | Lines |
| --- | --- | ---: |
| [README.md](../../candidates/integrated-streaming-finalist/README.md) | `9e2f7dc724e9a28816595bc17f0f03000392349f0de1f0ca8e1a50d9bb234c9b` | 322 |
| [integrated.py](../../candidates/integrated-streaming-finalist/integrated.py) | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` | 481 |
| [batch.py](../../candidates/integrated-streaming-finalist/batch.py) | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` | 381 |
| [benchmark.py](../../candidates/integrated-streaming-finalist/benchmark.py) | `40985b37ae117ec1623acc14cb728b6ee06588ef6adcded2a1aefcccdb11a323` | 471 |
| [test_integrated.py](../../candidates/integrated-streaming-finalist/test_integrated.py) | `29453fde810c0937eb806ca56d9a648bb7e4eab26a7fc060dbff168dbb97c0c3` | 182 |
| [test_batch.py](../../candidates/integrated-streaming-finalist/test_batch.py) | `d30f3fe9c40c0d9f049f6e8ff796e0690e966a2f1c04bbfcb231afb1761b3203` | 269 |

The independent static review froze the predecessor six-file coordinate
(`integrated.py=5f9fcc...`, `batch.py=a5f52d...`). It found the scalar
composition source-plausible under its trusted five-player
premises, while classifying tests, benchmark readiness, provenance, repair/
restore evidence, parallelism, and the universal latency claim `REVISE` or
unestablished. The current delta adds the transitive helper pins requested by
that review, updates the batch-to-scalar pin, documents the verdict/B0 smoke,
and adds one inactive-backend assertion; `benchmark.py` and the scalar tests
are unchanged. These narrow changes do not close any validation gate, and the
predecessor static review is not an independent approval of the exact current
hash. This review does not upgrade its semantic verdict; it audits validation
sufficiency and the delta's evidence boundary.

### 2.2 Governing evidence hashes

| Artifact | SHA-256 at review |
| --- | --- |
| adversarial plan | `9db52dcb384c93582d339aedaf0586039897a31bc169049dced57bfb68b5ae2e` |
| batch architecture | `d8bf2cf0751b3cba0597324d45c1c84c858f1fc137d14d426a12932bc73c847a` |
| static candidate review | `2d4dc50bd5947ce5504fe9a280599ea84861873761e9cd3afb8b6601f3463be3` |
| mature batch benchmark-contract review | `568bf981e37ce8b6fb0871d884d04f9d18de769546d86dba420c986b2ddedaf7` |
| maximum-history corpus | `f0a64496c6a22a2f9181db8636e0f9e4126dd326e7986bf08ecd516475b569e1` |
| runtime audit | `ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c` |

## 3. What the authored tests actually cover

`SOURCE FACT`: these are test bodies present in the frozen source. There is no
machine-readable raw test record for this six-file coordinate. Separately,
`MEASURED DEBUGGING SMOKE`: the coordinator reports the current scalar/test
hash passed both B0 protected nodes, one selected/passed each, exit 0; on took
about `43.4 s` and off about `44.7 s` of tool-observed wall. No raw/log artifact
was observed. The prior B0/off smoke at `integrated.py=5f9fcc...` is older-hash
evidence and is not merged with the current result. A console pytest pass is
not finalist evidence.

### 3.1 Scalar tests

| Test node | What it exercises | Exact assertions present | Important omissions |
| --- | --- | --- | --- |
| `test_b0_matches_protected_selected_action[False/True]` | Preset seed 0, selected B0 action 28, both static MCVP profiles, no-history route | Current hash: both nodes green. Protected Follow/Violation; final validity; action/protocol/chronology/direct-context/accepted/historical-complete/plan flags; pass count 0; solved roots `<=5` | No authority certificate; only one legal action; no archive-unchanged check; no exact retained-state/full-rebuild comparison; no deep chronology/history/context/fold equality; omits `historical_valid`, `current_complete`, `compact_complete`, backend/count evidence from the common helper |
| `test_b1_positive_history_matches_protected_selected_action` | Seed 0 B1 after candidate B0 adoption and `CanonicalReplay.advance`; MCVP off; one historical pass | Same public/selected checks; pass count 1; roots `<=5` | Prefix is not revalidated through raw authority/`accept_transition`; no MCVP on; no Source payload/cut/root equality; not the seed-18750 ambiguous anchor; no legal alternatives |
| `test_direct_context_uses_classifier_owner_pytree_type` | B0 private atomic-input context type | Exact owning `DensePhysicalContext` type and context/coordinate validity | No eight-field equality in this integrated call; B3/B18/B51/B71 captured context coordinates are only component evidence |
| `test_invalid_action_fails_closed_and_preserves_state` | Selected action `-1` | Invalid/action-invalid, false public bits, exact prior state | No No-op 48, upper out-of-range 49, inactive/terminal, authority-illegal-but-in-range, or named scalar failure evidence |
| `test_malformed_retained_state_is_not_partially_adopted` | Incremented schema version | Invalid protocol and exact incoming-state preservation | Does not assert both public bits false; tests no other retained field and no recoverable-rebuild policy |

### 3.2 Batch tests

| Test node | What it exercises | Exact assertions present | Important omissions |
| --- | --- | --- | --- |
| `test_supported_homogeneous_widths_match_scalar[1/2/4/8]` | Homogeneous B0 at every supported static width | Scalar equality for 19 semantic/schedule fields, retained state, zero failure bits, exact live-slot count | No protected comparator in the batch process; all lanes identical, active, no-history, and current-scalar; no raw execution; no outer `N>8` route |
| `test_heterogeneous_no_and_positive_history_match_scalars` | Width-two B0 + B1 | Scalar public/stage/state equality and pass counts `(0,1)` | No width 4/8 heterogeneity; no two-pass, repair, backend, invalid, inactive, or lane permutations |
| `test_inactive_lane_is_unscheduled_and_keeps_state` | Width two, inactive lane 0 and active B0 lane 1 | One live slot, inactive unscheduled/zero failure/unsupported backend, inactive state unchanged, active scalar equality | Does not assert inactive public bits false or complete inactive diagnostics; source still performs width-wide chronology before masking |
| `test_invalid_action_and_state_fail_without_adoption` | One `-1` action and one schema-invalid state | Both invalid, action failure bit exact, protocol/chronology bit for schema lane, whole state unchanged | Does not assert false public bits; accepts either of two failure stages; no valid peer; no downstream-stage injection |
| `test_context_failure_bit_precedes_downstream_failures` | Synthetic one-lane status tuple | Context bit wins | Does not execute the integrated path; other failure stages and catch-all are untested |
| `test_static_mcvp_profiles_each_match_scalar_width_one` | B0 action 8, width one, both profiles | Batch/scalar equality | No protected equality or proof that MCVP emitted/changed a row; no positive MCVP history |

The batch helper does not compare `action_valid`, `execution_active`,
`request_action_valid`, `semantic_scheduled`, `downstream_slot_count`, or the
unchanged archive-lane part of `next_carry`. Several fields are asserted
outside the helper in individual tests, but no one common comparator covers
the complete batch contract.

## 4. Coordinate and adversary gap matrix

The “adjacent evidence” column identifies reusable fixtures or component
oracles. It does not transfer their result to the new composition.

| Required coordinate/adversary | Frozen finalist coverage | Reusable adjacent evidence | Missing before closure | Status |
| --- | --- | --- | --- | --- |
| B0 selected action | Current-hash off/on nodes green; no raw record; older off result kept distinct | Older candidate B0 capture; frontier/direct/current component tests | Authority certificate; all flags/state/deep equality; durable capture | `DEBUG SMOKE PASS`, MFG open |
| B0 every legal alternative | None | Patched legal-action scanner method targets the older candidate | Raw authority mask, all non-No-op actions, protected/component/public equality, alternative-state identity | `MISSING` |
| B1 ordinary positive history | Authored selected action, MCVP off; unexecuted | Old seed-18750 ambiguous anchor and component B1 captures | Authority acceptance, protected/component deep parity, MCVP on, all legal actions | `SMOKE ONLY` |
| B2 search-heavy anchor | None | Old seed-18755 anchor JSON | Port fixture to new hashes; authority certificate; public/deep parity | `MISSING` |
| B3 accepted-fit edge `[28,6,9]` | None | Direct context B3 and historical captured component differentials | Prove `accepted_complete=true` despite defective raw aggregate fit; selected/all-legal protected and component parity | `MISSING` |
| B18 / B33 middle | None | Direct context B18; historical B18/MCVP component captures | Current full selected parity, state/full-catchup equality, both profiles, all legal alternatives | `MISSING` |
| B51 late/two-pass | None | Historical derived and factorized B51 two-stage component tests; direct context B51 | Assert pass count 2, exact first/final disabled cuts, per-root rules/final bits, state parity, protected output | `MISSING` |
| B71 maximum history | None; benchmark cannot construct max corpus | Authority-generated 72-action corpus; direct/historical B71 component tests; old work envelope | New-candidate sequential state through B70, B71 selected/all-legal parity, terminal transition 72, no B72 selected call | `MISSING` |
| Complete games P0/P2/M0/M1, both profiles | None | Old P0 capture stopped after B11; reusable corpora | 504 minimum selected comparisons, every timeout/failure retained, authority and state adoption at each turn | `MISSING` |
| Source pass zero | B0 asserts pass 0 | Component no-positive proof | Deep empty Mistaken equality and proof no family work occurred | `PARTIAL` |
| Source pass one | B1 asserts pass 1 | Component chronology/query tests | Exact root/cut fields and Source order/payload equality | `PARTIAL` |
| Source pass two/stability | None | Frozen B51 component test | Integrated private-seam and public selected parity; stable disabled set; no third pass | `MISSING` |
| Multiple/equal/literal Sources | None | Factorized ordered-Source tests | Integrated same-call provenance and final fold effects | `MISSING` |
| Active MCVP | B0 public profile and width-one scalar parity only | Historical MCVP B18 component and final-fold profile tests | Writer-emitting Tempo/connection case, positive historical MCVP, protected off/on difference, literal state equality | `MISSING` |
| Grounded Repair q0/qmid/qlate | None | Chronology component and mature old batch fixture implement q0; plan specifies early/late | Integrated full rebuild, exact full-catchup state, downstream failure non-adoption, unaffected batch peers | `MISSING` |
| Skip/backlog/rollback | None | Chronology component skip, unpaired, source-change tests | Integrated output/state, declared recover-vs-reject policy, batch isolation | `MISSING` |
| Generation reset/terminal | None | Chronology generation test; max corpus terminal record | Workflow-owned archive/state reset, B71 then terminal 72, nonzero-generation mismatch rejection | `MISSING` |
| Same-generation fork/restore mismatch | None | Plan only | Branch-A state presented to B, exact rebuild or rejection; no stale row reuse | `MISSING` |
| Retained invalidity injections | Schema version only | Chronology component covers several fields | Every plan/state/source/coordinate/padding premise one at a time; neutral bits and byte-exact non-adoption | `MISSING` |
| Direct current frontier/copy failures | Type only | Direct component B0/B3/B18/B51/B71, reduced exhaustive, unguarded/cardinality/Decision negatives | Same integrated coordinate and final invalidity propagation | `MISSING` |
| Historical axis/pair/rank limits | None | Component rank 0/2/8/16/42 and B0/B3/B18/B51/B71 | Integrated edges 1/2/3/8/9/16/17/41/42; scan 511/512/513; overflow; legal versus synthetic labels | `MISSING` |
| Current scalar/axis/pair | Only naturally scalar B0 evidence is intended | Final component captures scalar, pair, rank 180/181, bucketed batch | Integrated scalar; scan 319/320/321; pair; Source on/off; empty/final-word/complement cases | `MISSING` |
| Plan/capacity caps | None | Component selected rows 180/181/182 and current rank 180/181 | Full valid prefix and first overflow for supported writer families; exact neutral failure/non-adoption | `MISSING` |
| Reduced exhaustive semantics | None integrated | Frontier, rectangles, three-relation Source components have reduced tests | Composition-level seam equality and preserved instance-count evidence | `PARTIAL COMPONENT ONLY` |
| Repeat/determinism | Benchmark repeats same input but compares no outputs across repeats | Component fixed-seed tests | Full result/state digest equality across repeats and fresh processes | `MISSING` |

## 5. Existing evidence cannot be attributed to the finalist

`SOURCE FACT`: the existing integrated-final artifacts load
`candidates/integrated-retained-factorized/integrated.py` at hash
`a2b8fc...`, not this finalist's current `integrated.py=4decfb...` and
`batch.py=5aa2c1...`.

- The old B0 smoke has one authority-legal public match.
- The preserved old P0 progress has exact public matches at B0--B11, but the
  protected B11 call took `550.351 s`; B12 exceeded the declared `600 s`
  ceiling and the capture terminated. It proves nothing about B12 onward.
- The old seed-18750 B1 and seed-18755 B2 anchor JSONs report public equality,
  but have no source manifest sufficient to bind the new candidate.
- The old maximum-history work envelope reaches B71 and is useful for locating
  ranks/routes, but it is neither protected parity nor selected-action timing.
- The maximum-history corpus itself is reusable input because it is an
  authority-generated action corpus with a pinned hash; each new capture must
  still revalidate authority/replay consistency.
- `oracle_capture.py`, `anchor_diagnostic.py`, `inspect_envelope.py`, and
  `scan_legal_action_envelope.py` currently target the older candidate. The
  current scanner hash also postdates its earlier independent scanner review,
  so it requires rereview after retargeting.

The component captures imported by the finalist are stronger than examples:
they provide exact private-seam oracles at B0/B3/B18/B51/B71 and rank/capacity
counterexamples. They remain component evidence. A new composition can mix
coordinates, mishandle final validity, use the wrong owning pytree, or corrupt
state after every component passes independently.

## 6. Hard-gate assessment

| Hard qualification gate | Current frozen evidence | Verdict |
| --- | --- | --- |
| 1. Required observable semantics | Conditional predecessor source review plus current-hash B0 off/on public smoke; no authority/deep B0, convention corpus, repair, or capacity envelope | `OPEN` |
| 2. Integrated runnable prototype and differentials | Current scalar imports/lowers/runs at B0 under both profiles; other routes and batch remain unexecuted at this evidence boundary | `PARTIAL` |
| 3. Every warmed complete five-player turn `<1.0 s` | No finalist raw timing; no complete-game harness coordinate | `OPEN` |
| 4. No later/adversarial turn `>=1.0 s` | B51/B71, pair routes, repairs, and max history unmeasured | `OPEN` |
| 5. Preferred safety margin | No finalist p99/max evidence | `OPEN` |
| 6. Complexity/hard-cap analysis | Finite five-player caps are source-established, but 5.906B historical and 2.531B current pair MAC envelopes remain unmeasured | `PARTIAL`, not latency proof |
| 7. JAX path without host control | Source uses static JAX control; no lowering/HLO execution evidence | `OPEN` |
| 8. Parallel simultaneous games | Complete downstream work is serial `lax.map`; no rolled outer scan or homogeneous buckets | `FAILS CURRENT SOURCE` |
| 9. Batch makespan/throughput/memory/scaling | Scaffold exists but is blocked; no results | `OPEN` |
| 10. Independent semantic/complexity/JAX/benchmark/adversarial approval | Static semantic source review exists; all execution-oriented approvals absent | `OPEN` |
| 11. Raw results and reproduction commands | Commands exist; no attributable raw result; scaffold can write false/stale success | `OPEN` |
| 12. Protected paths unchanged | Not assessed by candidate tests; final worktree audit remains coordinator-owned | `OPEN` |

The current source can at most become a scalar/reference finalist after the
missing correctness and latency evidence. It cannot become the required
parallel-training candidate without a batch-source redesign.

## 7. Batch-architecture mismatches

| Reviewed architecture requirement | Frozen implementation | Consequence |
| --- | --- | --- |
| Roll outer `N` through fixed chunks in one compiled scan | Supports only `N in {1,2,4,8}`; no outer scan | No logical 16/32/64/1,024-lane execution gate |
| Classify inactive/request-invalid before physical chronology | Runs retained chronology batch before applying `execution_active`/action scheduling | Inactive and invalid-action lanes can still pay ordinary/full chronology work |
| Materialize literal plan only for compact semantic lanes | Retained batch finishes a plan for every lane | Plan memory scales across static width |
| Homogeneous historical axis and pair/rank worklists | Invokes complete scalar downstream body per live lane | Correct branch locality, but no cross-lane parallelism |
| Homogeneous current scalar/axis/pair buckets | Same scalar downstream body | One pair lane serializes the batch; no bucket throughput evidence |
| Optional pass-one worklist | Scalar resolver handles it inside each lane | Exact source route plausible, but no batch-level compact second-pass evidence |
| Report outer `N` separately from semantic concurrency `S` | Only one `width` field | Cannot characterize reviewed scheduling profiles |
| Heterogeneous eight-lane chunk and cyclic permutations | Only B0/B1 width two | Scatter/divergence/failure isolation untested |

There is also a specification ambiguity to resolve before authoring the
eight-lane MFG fixture. The adversarial plan names one `MCVP-on Tempo` lane in
the required heterogeneous chunk, while the batch architecture forbids a
dynamic per-lane profile and requires executable-wide MCVP. The exact repair
is two separately compiled chunks (all-off and all-on), or a clarified rule
that the entire named chunk uses the on profile. Do not silently mix one lane's
profile inside a static executable.

## 8. Benchmark fixture, provenance, parity, and failure defects

The independently reviewed mature
[batch benchmark contract](integrated-batch-benchmark-contract-review.md)
already supplies the safe pattern. Port that contract instead of extending the
current single-worker scaffold piecemeal.

### 8.1 Blocking fixture defects

| Defect | Exact source behavior | Why it matters | Required patch |
| --- | --- | --- | --- |
| Candidate setup contaminates timing worker | `_fixture` compiles/runs scalar selected evaluation for every prefix turn before batch lowering | Later timing inherits JIT/module caches, allocator state, live buffers, code/data cache, RSS, and thermal effects | Build/validate host fixture in a disposable worker; serialize a SHA-bound private bundle; exit; load in a fresh timing worker |
| Preset-only fixture | Uses trusted preset actions and rejects boundaries beyond its 51--56 turns | Cannot construct B71/max history | Add explicit preset/max corpus kind and hash the consumed corpus/game entry |
| Homogeneous replication only | Stacks one lane/state/action `width` times; active is all true | No divergence, repairs, failures, padding, different actions, or backend mixtures | Scenario-owned ordered lane roles, expected boundaries/cursors/passes/rebuilds/backends, plus cyclic permutations |
| No raw authority certificate | Uses `CanonicalReplay.advance` and trusted corpus actions without `acting_legal_actions`/`accept_transition` | Fixture does not prove selected action legality, acceptance, actor mapping, or archive consistency | Disposable fixture worker must own JAXMARL authority and record every transition certificate and raw legal mask |
| Candidate creates its own expected state | Prefix state is adopted from the same candidate later benchmarked | A state bug can self-confirm batch/scalar parity | Bind candidate state to full-rebuild/component parity during fixture creation and independently validate coordinate/cursor before timing |

### 8.2 Blocking provenance/output defects

| Defect | Consequence | Required patch |
| --- | --- | --- |
| Worker writes measured status before encoding parity/provenance failure | Failed validation can look measured-successful | Derive final `ok`; emit `FAILED_DIAGNOSTIC` unless every workload, parity, repeat, and manifest gate passes |
| Controller preserves a pre-existing output when an early worker fails | A stale prior success can survive a failed rerun | Reject or remove/move existing output before launch; always write this attempt's failure envelope |
| Direct non-atomic `write_text` | Kill can leave truncated apparent evidence | Same-directory temporary, flush/fsync where supported, atomic replace |
| Output path may target source/corpus | Harness can overwrite an input outside the evidence boundary | Resolve and reject every source/corpus path; require an approved raw-result directory or outside-repo aggregate path |
| Timeout/exit records lack the source coordinate | Negative artifact cannot identify what failed | Every supervisor record includes attempt ID, command, commit/branch/dirty snapshot, before manifest, environment, return code, and tails |
| Manifest omits consumed preset/max corpus, `game_seed.py`, JAXMARL source/version, exact command, commit/dirty state, candidate README, and validation contract | Executable/workload cannot be reproduced fully | Port the mature transitive manifest and selected corpus identities; store full before and after maps plus digest |
| Import-time direct pins omit transitive helpers | Dependency drift can pass `_verify_dependencies()` | Generate/package a complete executable dependency closure; benchmark manifest does not repair ordinary test provenance |
| No aggregate/sweep validator | Missing coordinates can be silently mistaken for a completed campaign | Supervisor-owned expected coordinate list, role-specific schemas, duplicate rejection, exact success/failure/timeout counts |

### 8.3 Blocking parity defects

Current `_parity` compares only Follow, Violation, and `valid_input`. It does
not compare retained state, stage flags, schedule fields, failure bits, counts,
backends, or lane carry. It also has no protected comparator. `_projection`
hashes one batch result but compares that hash to nothing, so it is not a repeat
or parity check.

Patch the parity worker to require:

1. exact scalar equality for every common result field;
2. exact equality of every retained-state leaf and unchanged archive lanes;
3. trusted active lanes valid, zero failure bits, expected boundary/cursor,
   pass/root/rebuild/backend facts, and inactive lanes neutral/unchanged;
4. two excluded post-timing executions with equal full-output digests;
5. protected public and selected deep-oracle equality from a separately
   captured immutable coordinate; and
6. scalar/batch comparison in a later fresh process, never in the timing
   process.

### 8.4 Measurement-schema gaps

The scaffold correctly separates lowering, compilation, first postcompile,
warmups, synchronized raw samples, p50/p95/p99/max, variance, whole-batch
latency, throughput, compiler buffer analysis, and lifetime RSS. It still
lacks:

- successful/failed attempted-call counts and partial-sample persistence;
- first-call deadline status and phase-specific failure identity;
- backend allocator/device-peak evidence or an explicit unavailable field;
- simultaneous/phase-resolved host-device memory evidence;
- HLO/optimized schedule evidence for scalar branch workspaces;
- transfer-volume evidence;
- descriptive-tail qualification tied to repetition count;
- an exact width/scenario/profile identity validated by the supervisor; and
- a canonical multi-coordinate aggregate with deadline/timeout totals.

## 9. Patch-ready validation additions

These are specifications for a later author. This review does not modify the
frozen candidate.

### 9.1 New authority-owned fixture helper

Add `validation_fixtures.py` beside the candidate or under a new finalist
validation directory. Keep each callable under 100 lines.

Required public helpers:

```text
build_coordinate(kind, seed, boundary, mcvp_profile)
  -> authority, replay, lane, incoming_state, selected_action,
     raw_legal_mask, accepted_prefix, transition_certificates

build_repair_coordinate(kind, seed, boundary, available_from)
  -> repaired lane, unrepaired state, selected action, repair certificate

build_heterogeneous_chunk(profile)
  -> eight ordered lane/state/action/active roles plus exact role metadata
```

Use `acting_legal_actions`, `validate_transition`, and `accept_transition` for
every prefix. Adopt candidate state only after candidate validity and the
accepted transition certificate. For immutable oracle fixtures, also record a
full empty-state catchup digest and retain typed arrays, not only digests.

### 9.2 Scalar integrated tests

Prefer a new `test_integrated_adversarial.py` so the existing small smoke file
stays readable. Add these exact nodes:

```text
test_b3_activation_normalized_fit_matches_protected_and_components[off/on]
test_middle_selected_matches_protected_and_components[B18/B33-off/on]
test_b51_two_source_passes_match_deep_oracles[off/on]
test_b71_maximum_history_matches_protected_and_components[off/on]
test_all_legal_alternatives_match_and_return_identical_literal_state[B0/B3/B18/B51/B71-off/on]
test_active_mcvp_writer_changes_only_semantic_rows
test_repair_full_rebuild_matches_empty_state_catchup[q0/qmid/qlate]
test_repair_then_downstream_invalid_does_not_adopt
test_generation_reset_terminal_rollback_and_fork_protocols
test_each_publicly_reachable_invalidity_fails_closed
test_private_historical_rank_and_scan_edges_match_frozen_oracle
test_private_current_scalar_axis_pair_and_rank_edges_match_frozen_oracle
```

The common result assertion must compare all fields of
`IntegratedSelectedResult`, every retained-state leaf, archive immutability,
expected work counts, and protected public bits. Deep nodes compare chronology,
accepted roots/Sources, Mistaken disabled cuts/rule/final booleans, current
compact plan, all eight physical-context fields, and all six final fold fields.

Invalidity cases must assert:

```text
valid_input == false
follows == false
violates == false
state byte/leaf equal to incoming state
archive unchanged
the expected exact stage certificate is false
```

Do not inject an arbitrary public plan: plan/Source/Decision/Guard mutations
belong at the compiler-owned private seam, followed by a test that final
validity prevents adoption.

### 9.3 Batch tests

Add `test_batch_adversarial.py` with:

```text
test_complete_common_output_and_state_parity[width=1/2/4/8]
test_eight_lane_adversarial_chunk_and_cyclic_permutations[off/on]
test_one_repair_lane_does_not_change_ordinary_peers[q0/qmid/qlate]
test_two_pass_pair_and_current_pair_lanes_scatter_uniquely
test_inactive_invalid_and_terminal_lanes_are_neutral_and_unsolved
test_every_failure_stage_is_named_and_never_adopted
test_lane_permutation_only_permutes_outputs_and_states
test_repeated_batch_is_deterministic
```

Port the older mature batch tests for all-inactive, No-op/upper range,
accepted/historical/current/compact/plan/final failure ordering, downstream
non-adoption, inactive repair, and one repair among ordinary peers. Do not
infer work isolation only from masked outputs: expose counters or inspect HLO
to prove inactive/request-invalid lanes did not run chronology.

The eight-lane role set is B0, B3, B18, B51 two-pass, repair, malformed,
MCVP-sensitive Tempo, and B71. Because MCVP is executable-wide, build separate
all-off and all-on chunks and state which role is MCVP-sensitive.

### 9.4 Dedicated oracle capturer

Add a new capturer targeting the six-file finalist; do not silently retarget
old raw artifacts. Base its authority certificate on the current legal-action
scanner and its semantic record on adversarial-plan section 4.

Required changes from the old capturer:

- supervisor-owned fresh process per game/profile or bounded coordinate;
- full six-file and transitive manifests before/after;
- raw authority mask and all transition evidence;
- exact public, every candidate flag/count, state adoption, fresh-rebuild, and
  alternative-state digests;
- typed/lossless deep sidecars for decisive coordinates;
- atomic per-turn progress so a protected timeout cannot erase earlier rows;
- explicit `TIMEOUT_UNMET_GATE`, never a skipped row; and
- selected action adopted only after authority acceptance and candidate final
  validity.

The old protected B12 timeout makes this especially important. Component
captures may localize errors and reduce wasted protected calls, but they cannot
replace the required protected public comparison.

### 9.5 Benchmark replacement

Split the current scaffold into the mature four-role pattern:

1. disposable authority/fixture worker;
2. fresh candidate timing worker;
3. later fresh scalar-parity worker; and
4. optional later protected/baseline worker.

Port role-specific schemas, atomic outputs, stale-output rejection, full
manifests, partial failure evidence, workload validation, aggregate completion,
and candidate-before-comparator ordering from the independently reviewed
`integrated-retained-factorized` benchmark trio.

Required scenario/profile coordinates before any claim:

- scalar/reference B0, B3, B18, B51, B71, q0/qmid/qlate repair;
- current scalar/axis-threshold/pair/rank-cap adversaries;
- historical no-positive/one-pass/two-pass, axis/pair/rank-cap adversaries;
- homogeneous and heterogeneous widths 1/2/4/8 under both static profiles;
- repeated identical and alternating/divergent role sets; and
- after implementing the reviewed outer scan/buckets, outer widths
  16/32/64 and logical production width 1,024 with semantic width reported
  separately.

Do not benchmark the current serial width-eight map and present it as the
parallel architecture. It may be retained as a scalar-consistency/memory
baseline.

## 10. Serialized smallest-first execution schedule

Every step is one process and stops on mismatch, timeout, source drift, or
malformed evidence. Recheck the six hashes before and after every process.
The commands below are proposals; none was run by this review.

### Phase A: current-hash debugging smoke only

1. Completed by the coordinator, not this reviewer: B0 MCVP off, one
   selected/passed node, exit 0, about `44.7 s` tool-observed wall:

   ```bash
   uv run pytest prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_integrated.py::test_b0_matches_protected_selected_action[False] -q
   ```

2. Completed by the coordinator, not this reviewer: B0 MCVP on, one
   selected/passed node, exit 0, about `43.4 s` tool-observed wall:

   ```bash
   uv run pytest prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_integrated.py::test_b0_matches_protected_selected_action[True] -q
   ```

3. Next smallest gate: B1 as a nonpromotion smoke:

   ```bash
   uv run pytest prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_integrated.py::test_b1_positive_history_matches_protected_selected_action -q
   ```

4. Stop and preserve the result. Do not run the current benchmark or broaden to the full two test
   files. Patch, freeze, and independently rereview the validation/harness
   changes first.

### Phase B: patched cheap structural and component gates

Run one exact node per process, in this order:

1. B3 activation-normalized accepted-fit seam.
2. B51 two-pass historical private-seam differential.
3. B71 direct-context and historical private-seam differentials.
4. Current scalar/axis 319/320/321 and pair/rank 180/181 component seams.
5. Historical ranks 1/2/3/8/9/16/17/41/42 and scans 511/512/513.
6. One invalidity parameter family at a time; require exact neutral output and
   non-adoption.
7. q0 repair at a small boundary, then qmid, then qlate.
8. Generation/reset, rollback, fork, and restore mismatch.

These gates compare frozen component oracles before spending protected-oracle
minutes. They are necessary but not sufficient.

### Phase C: patched protected and authority gates

1. Authority-certified `ALL-B0` off, then on.
2. Seed-18750 B1 and seed-18755 B2 anchors.
3. Selected B3, B18, B33, B51, and B71, each profile in its own process.
4. All-legal B3/B18/B33/B51/B71, one boundary/profile per process.
5. `GAME-P0`, `GAME-P2`, `GAME-M0`, and `GAME-M1`, one game/profile per fresh
   supervised process with per-turn progress.
6. Targeted convention, privacy, physical-copy, and hierarchy witnesses.

A protected timeout is an unmet gate. Preserve it and return to component/
source diagnosis; do not sample around it and call the game passed.

### Phase D: patched scalar and batch semantic gates

1. Width one exact scalar/batch parity at B0, B51 two-pass, repair, and B71.
2. Width two heterogeneous parity.
3. Width four heterogeneous parity.
4. Width eight adversarial chunk, then each cyclic permutation, off and on in
   separate executables.
5. All-inactive, partial active padding, invalid-stage isolation, repeated
   state, and lane-permutation properties.
6. After the outer-scan implementation exists, widths 16/32/64 and logical
   1,024 through declared chunks.

### Phase E: performance only after correctness freeze

1. Fresh-process scalar/reference diagnostics B0/B3/B18/B51/B71 and repairs.
2. Synthetic/legal historical and current backend envelopes.
3. Widths 1/2/4/8, whole-batch makespan and throughput, both profiles.
4. Fresh-process rerun of the worst coordinate.
5. Only after parallel batch source exists: saturation and logical-width runs.
6. Independent benchmark, JAX/HLO/memory, adversarial, and semantic review of
   the complete raw campaign.

## 11. Exit checklist for proceeding beyond smoke

Do not classify evidence as beyond-B0 validation until all of these are true:

- [x] both B0 profile nodes passed against current `integrated.py=4decfb...`
      and unchanged scalar test bytes; console evidence only, no raw artifact;
- [ ] B0 carries a fresh authority certificate and complete common-field/state
      comparison;
- [ ] the benchmark false-success/stale-output/fixture/parity defects are
      patched and independently rereviewed;
- [ ] a complete transitive source/corpus manifest is frozen;
- [ ] B3, B51 two-pass, and B71 component seams match their frozen oracles;
- [ ] repair and invalidity tests prove final non-adoption;
- [ ] the dedicated capturer preserves every mismatch, timeout, and typed deep
      sidecar; and
- [ ] the distinction between scalar reference evidence and parallel batch
      evidence is explicit in every schema/status.

Even after this checklist, `FINALIST` requires the full MFG campaign and
`QUALIFYING` requires every hard correctness, latency, maximum, parallel,
memory, review, reproducibility, and protected-file gate. No current evidence
meets either status.

## 12. Final hash recheck

The six candidate files were rehashed after this review was written. The final
values equal section 2.1:

```text
README.md          9e2f7dc724e9a28816595bc17f0f03000392349f0de1f0ca8e1a50d9bb234c9b
integrated.py      4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088
batch.py           5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b
benchmark.py       40985b37ae117ec1623acc14cb728b6ee06588ef6adcded2a1aefcccdb11a323
test_integrated.py 29453fde810c0937eb806ca56d9a648bb7e4eab26a7fc060dbff168dbb97c0c3
test_batch.py      d30f3fe9c40c0d9f049f6e8ff796e0690e966a2f1c04bbfcb231afb1761b3203
```

Any later mismatch invalidates this review coordinate.
