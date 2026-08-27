# Independent static review: integrated streaming finalist snapshot

Date: 2026-08-27 (Europe/London)

Reviewer: `/root/legal_envelope_review`, independent of the snapshot author

Review target:
`prototypes/hsm-realtime/candidates/integrated-streaming-finalist/`

Execution boundary: static source, authority, prior-review, design, test, and
benchmark inspection only. I did not run or import Python or JAX, run pytest,
lower or compile an executable, inspect HLO, construct a fixture, or run a
benchmark. I did not modify candidate or protected source. This review is the
only file written for this task.

## 1. Decision before execution

**Overall verdict: REVISE before using execution from this six-file snapshot as
promotion or benchmark evidence.**

This is not a rejection of the scalar semantic design. The more precise
dispositions are:

- **Scalar semantic composition: PASS by source, conditional.** For an
  authority-legal, active five-player/four-card selected action and a trusted,
  compiler-produced archive/retained-state pair, I found no source
  counterexample in the new same-call composition. Retained literal chronology,
  activation-normalized accepted history, the direct current ONTIC context,
  factorized/streaming historical Mistaken resolution, final Source preparation,
  current compilation, selected compaction, and the private all-nine-classifier
  fold share one request and one compiler-owned plan lineage.
- **Scalar invalidity and retained-state adoption: PASS by source.** Final fold
  validity contains the complete integrated certificate, Follow/Violation fail
  closed, and every retained-state leaf is adopted only under that final bit.
- **Batch semantic scheduling: PASS by source on widths 1/2/4/8, conditional on
  the scalar theorem and retained-batch theorem.** Live lane IDs are compacted
  without collision, the complete downstream body receives a scalar predicate
  in a scalar `lax.map` iteration, and results/states scatter back to unique
  lanes. This avoids the rejected lane-varying outer `vmap` of historical
  axis/pair branches at source level.
- **Batch performance/parallelism: REVISE.** The downstream schedule is serial,
  retained chronology still performs width-wide speculative work and builds a
  literal plan for every lane, and inactive or invalid-action lanes enter
  chronology before `execution_active` is used. It is a bounded width-eight
  reference, not parallel simultaneous-game execution.
- **Tests: REVISE.** The authored tests are useful smoke tests but omit the
  decisive late, maximum-history, two-pass, repair/fork, active MCVP,
  current-axis/pair, capacity-edge, and heterogeneous width-eight cases.
- **Benchmark contract: REVISE before running for retained evidence.** The
  worker can write `MEASURED_DIAGNOSTIC_NOT_QUALIFYING` and then fail parity or
  provenance, the controller can leave a stale old result after a worker
  failure, late fixtures compile and execute the scalar candidate inside the
  timing worker before batch lowering, and scalar parity does not compare
  retained state or require a valid trusted workload.
- **Sub-second and hard-gate status: NOT ESTABLISHED.** No execution belongs to
  this frozen snapshot. The finite worst-case historical and current pair
  routes remain large enough that source inspection cannot project a universal
  sub-second maximum.

Accordingly, targeted smoke execution could produce useful debugging
information, but the benchmark must be repaired before its JSON is treated as
durable evidence. Nothing in this review promotes the directory to `FINALIST`,
`QUALIFYING`, or parallel-training-ready.

## 2. Frozen review coordinate

The six author-reported hashes reproduced at review start:

| File | SHA-256 | Lines |
| --- | --- | ---: |
| `integrated.py` | `5f9fcc3da1843caaba5701ad56e09e382b0427a3997121e91beeb89d3b95f00c` | 451 |
| `batch.py` | `a5f52dc17ca73c341273207e7f12c53dd05a266ed1440c965fac743674708dcb` | 378 |
| `test_integrated.py` | `29453fde810c0937eb806ca56d9a648bb7e4eab26a7fc060dbff168dbb97c0c3` | 182 |
| `test_batch.py` | `784c7def3de3d8068b53b14ecd7f18b8bc0025317f6813b73a8124b88c149707` | 266 |
| `benchmark.py` | `40985b37ae117ec1623acc14cb728b6ee06588ef6adcded2a1aefcccdb11a323` | 471 |
| `README.md` | `7645e47003e10d3790d4aaac93d12b6d642d3c41453ec9fe0d5c80e289cf49b5` | 304 |

Every file is below the repository's 1,000-line limit. Static callable spans
in the six files are below 100 physical lines.

The ten import-time hashes in `integrated._EXPECTED_HASHES` also reproduced:

| Dependency | SHA-256 |
| --- | --- |
| retained chronology | `30ea51a3ebcf0e754040284c0e27184b58710f1b3d74529a8e71245e817c540d` |
| factorized historical IR | `00e9cd06945afd159f7b3ccb495398bafa0af76117ec1b24b9a1ab5447aaa889` |
| atomic historical adapter | `e7ac979a5f0d0a838a04e4addb99ca68087ddd5cd9748f89e3a9f1f739c3c48b` |
| direct current context | `204109a43e021dfccc8384cd0e56f58656a5831f8c6ee402608960e5b708f399` |
| historical streaming resolver | `6c8abdb544ce98c1613ddaf5e53e70e844fd495d42a89314347abe9ea41f9993` |
| current compiler | `3e6fcc359d47b63759578f4ebe17c4b69af56f6b37fdcb22edf624cf2b0bdf62` |
| final streaming fold | `1f389cc608efd59b8d086275e8d92b5aaf762dc81600ef6731b2f62530324bba` |
| frontier subset DP | `5a7c893845579c5a6f17c8762db3e20116c96845b3cb56c9275741514ea8d7f4` |
| dense physical mask | `180a56c71b46f6109eadf8002d007ced2152575956bc6a8dde54242c525d1476` |
| historical dense certificates | `c15021c894135d3f9d8978f027792b35a2895c20d16d274236ec12db5d013d68` |

Those ten are not the complete executable graph. Decisive unpinned transitive
files include at least:

| Unpinned input | SHA-256 at review |
| --- | --- |
| `chronology-direct/chronology_direct.py` | `11b43b436e4989d75aef519e36cd35bc8b258aa0a1bf8e3eb7e5ba774ae0555c` |
| `integrated-dense-engine/accepted_history.py` | `7f1827d5ba806dd68489dbb8ab38279232ca7206af3ae783d7ce1bea88ea6a06` |
| `integrated-dense-engine/normalizer.py` | `b35b5d8771acc0b62abd701a0b18dc9cb853ec34c318e3e27ce3ce6472c2a340` |
| `integrated-dense-engine/selected_classifier.py` | `d93c6399ad892059bbf5dd999a586b92ebfcb89b328543bd6fe351ca3d5d0df9` |
| `final-streaming-classifier/certificates.py` | `eb05019143a2eace8913b332611de7020fea542f52cab4ca4a9ec0f524c0ca67` |
| `sparse-rectangle-backend/backend.py` | `e9b156885bb761e7995b7bfa87ff8ae16b41ae636b4d318c4cc3196b258cb995` |

`frame_solver.py` and further classifier helpers are also loaded transitively.
The broad benchmark manifest partially mitigates drift during a benchmark, but
it does not make the import-time statement “reviewed component hashes” complete.
Changing only `certificates.py`, `accepted_history.py`, or
`chronology_direct.py` currently passes `_verify_dependencies()`.

I applied root `AGENTS.md`, `CONTEXT.md`, ADR-0024, and canonical `AUDIT`
sections 6--12. ADR-0024 fixes the semantic input as one already
authority-legal pre-transition action and the public result as only
`FollowViolation`; raw action legality and archive advancement are workflow
responsibilities outside the selected semantic operation. I also read the
integrated batch architecture and the independent chronology, accepted-fit,
historical-factorized, direct-context, historical-streaming, final-streaming,
prior integrated-semantic, and mature batch-benchmark-contract reviews. Prior
component passes are conditional inputs, not automatic approval of this new
composition.

## 3. Exact scalar composition

### 3.1 One private coordinate: PASS, conditional

`_request_and_boundary` derives target/evidence boundary and outer observer
from the supplied archive. No prepared plan, context, Source cut, fit Boolean,
factor history, or current fold program crosses the public seam.

`_atomic_inputs` then uses one retained chronology result to:

1. compile accepted history with activation-normalized
   `accepted_complete_fit`;
2. construct the direct current ONTIC context immediately from that exact
   accepted plan, boundary, request, and literal compilation;
3. rewrap the eight context leaves in the owning classifier's exact
   `DensePhysicalContext` pytree type;
4. derive historical played Stable Cards from the same prepared boundary; and
5. conjoin the adapter's complete coordinate certificate with retained
   chronology `exact_output` and `protocol_valid`.

This closes the standalone direct-context review's lookalike-NamedTuple defect
and public stored-plan defect. The remaining appended non-`BRANCH` Decision
metadata condition is an immediate canonical-writer premise. That premise is
acceptable here because the plan never crosses storage, mutation,
serialization, or the public API. It must be validated if that ownership ever
changes.

The retained chronology state holds only literal physical projection data. It
does not retain append-unstable accepted licenses, Decisions, Guards, Formulas,
Sources, Mistaken state, current plans, or classifier results. Those are rebuilt
on each call, consistent with the retained-chronology and accepted-state
reviews.

### 3.2 Historical Mistaken composition: PASS, conditional

The complete positive historical-Violation census occurs before factor IR
construction. A no-positive history still checks root fit/frame geometry,
accepted-plan safety, activation-normalized completeness, and the shared
coordinate before returning exact empty Mistaken state.

A positive history is built from the same `_AtomicInputs` and passed directly
to the frozen streaming resolver. Under the reviewed current-writer fragment,
it preserves:

- the exact Focused-minus-Finesse/2-Save, Good Touch, and Source-payload
  sufficient relations;
- scalar Violation channels, including MCVP;
- the exact correlated current ONTIC base and standard-copy constraints;
- ordered Stable-Card Source query-before-add;
- one empty-cut query plus the optional Source-disabled query; and
- the final disabled-set stability test before Mistaken publication.

The new integrated surface closes the streaming component's rejected public
trusted-IR seam: `history`, `FactorizedHistory`, base words, coordinate bits,
and disabled mask all have compiler-owned producers inside this call.

The finite pair fallback remains a performance risk, not a source semantic
counterexample. The all-72-root rank-42 envelope has 5,906,250,000 pair MAC
slots and has not been shown reachable or fast enough.

### 3.3 Current action and final fold: PASS, conditional

The Mistaken resolver's final disabled mask feeds both protected-compatible
`prepare_current_action` and `_prepare_action_plan`. Current clue and
play/discard writers retain activation-normalized fit. The final gate conjoins:

- action range;
- chronology exactness and protocol;
- accepted completeness;
- Mistaken capacity and validity;
- current active-writer completeness;
- selected compaction fit; and
- the all-false structural certificate.

`_classify_current` then derives selected-license gates and the private fast
program itself. It separately requires exact context validity/canonicality,
frame equality, the complete upstream gate, and program validity before scalar,
axis, or pair folding. This is the atomic private correction required by the
standalone final-streaming review: callers cannot forge `CurrentWriterProvenance`
or select a different Source cut/base.

The fold retains all `2 kinds * 2 polarities * 9 classifiers`, positive union
minus negative union, rule-local and hierarchy Violation precedence, nonempty
world gates, and existential/universal reductions. The rank-180 bound is
counted before packing; rank 181 fails rather than truncating. The independent
prior integrated review supplies a source theorem for supported current writer
ranks at or below 180, but this snapshot still lacks execution at the boundary.

One naming qualification: `plan_complete` does not itself include
`context.valid_input` or final-program validity; `fold.valid_input` does. This
is semantically sound, but benchmark/test code must use final validity rather
than treating `plan_complete` alone as the complete selected certificate.

### 3.4 MCVP: PASS by source; evidence REVISE

MCVP is a static JIT profile in both scalar and batch entry points. Retained
literal state is profile-independent, while accepted and current semantic rows
are rebuilt under the selected profile. Historical streaming carries classifier
6 and the current fold contains all nine classifier slots.

The tests compare MCVP off/on at B0 and width one, but do not use a history and
clue where the MCVP writer is demonstrably active, nor do they test an
MCVP-sensitive historical Mistaken/Source interaction. That is not enough to
promote the static source pass to integrated parity evidence.

### 3.5 Validity and state adoption: PASS by source

Scalar state selection is leafwise
`where(fold.valid_input, chronology.state, previous_state)`. Therefore a
speculative generation reset, suffix rebuild, accepted failure, historical
failure, current failure, compaction failure, context failure, rank overflow,
or final-fold failure cannot partially commit retained state.

The batch recomputes the equivalent selection from `scheduled &
semantics.valid_input` and the proposed chronology state. It intentionally
keeps the old archive lane; workflow-owned archive/authority advancement is
outside the selected-operation bracket and must later adopt archive and
retained state together.

Failure-bit ordering is coherent: the first failed ready stage is named, and a
catch-all covers any active invalid lane with no named bit. Inactive lanes have
zero bits, false semantic output, and unchanged state. The `historical_valid`
versus `historical_complete` distinction is exposed but shares one historical
failure category; that is diagnostic granularity, not semantic loss.

### 3.6 Repair, generation, fork, and restore: source-conditional PASS; evidence REVISE

At dependency hash `30ea51...`, retained chronology has the reviewed repair,
birth, source-prefix, generation, rollback, and frontier invalidation rules. Its
root-72 padded fast scatter uses the one-past-end drop sentinel. The explicit
batch runs full suffix work only in compacted exceptional `lax.map` slots, and
final selected validity controls whether a rebuilt state is adopted.

This remains a trusted pairing theorem. A mechanically forged but
self-consistent archive/state checkpoint is not authenticated. The candidate
does not own terminal generation replacement, raw authority state, repair
admission, checkpoint admission, or restore. No finalist test exercises q=0
repair, late repair, one repair among ordinary lanes, same-generation fork,
rollback, restore mismatch, boundary-72 chronology, or terminal reset.

## 4. Batch control-flow review

### 4.1 Does `lax.map` avoid naive `vmap` branch predication?

**Yes at source level for the complete downstream semantic body.**

`_run_compacted_semantics` computes fixed-size live IDs, then maps over
`(lane_id, run)`. Inside one map iteration, `run` is scalar and owns a scalar
`lax.cond`; the true branch calls the complete scalar
`_evaluate_from_chronology`. Thus historical no-positive/positive,
axis/pair/rank, optional second Source pass, and current scalar/axis/pair
predicates do not acquire a lane batch axis. This directly avoids the measured
heterogeneous outer-`vmap` failure in which the streaming historical component
grew to about 0.894 seconds at width two.

The fixed map still has `width` iterations. Only `count` iterations enter the
heavy branch; padding reads lane zero but returns the small empty result and
scatters to target `width` with `mode="drop"`. Live IDs from `nonzero` are unique,
so no lane-zero or lane-order collision exists.

This is a source schedule, not an optimized-HLO fact. Both branches are present
in the executable, and only lowering/HLO/buffer evidence can establish whether
the backend reserves branch workspaces or changes realized control. The map is
also serial: it bounds downstream heavy replication but supplies no downstream
parallelism.

### 4.2 Retained chronology is still width-wide

The shared chronology batch is not wrapped around the scalar full/ordinary
conditional, which is good. It does, however:

1. `vmap` preparation and eligibility for every lane;
2. unconditionally `vmap` the homogeneous five-root ordinary DP for every lane,
   including exceptional, inactive, and invalid-action lanes;
3. run the 73-root full suffix in scalar compact exceptional map slots; and
4. `vmap` `_finish_update`, constructing a protected-compatible literal plan
   for every lane before downstream compaction.

This is exact by the retained review, but it means one exceptional lane pays
five speculative roots plus its full suffix, and an inactive repair/malformed
lane can trigger full chronology even though no semantic result will be used.
`execution_active` and action validity are not consulted until after chronology
returns. That contradicts the integrated batch architecture's desired
classification of inactive/request-invalid lanes before physical solving.

Patch either the retained batch interface or its caller so only
`execution_active & boundary.active & action_in_range` lanes enter chronology.
Use compact live IDs and a reviewed canonical surrogate for padding/all-inactive
batches; preserve old state and zero diagnostics for inactive lanes. Do not
merely mask the returned chronology after doing the work.

### 4.3 Static width and parallel-training boundary

Widths are enforced as exactly 1, 2, 4, or 8. This gives a finite local memory
and work cap. It does not define how 1,024 simultaneous training lanes are
rolled through width-eight chunks inside one compiled environment step, and a
caller-side outer `vmap` of this batch API would be the wrong composition.

For `k` scheduled lanes, downstream work is the sum of `k` scalar bodies plus
`width-k` cheap map iterations. Whole-batch makespan can therefore grow nearly
linearly through width eight. This is suitable as a correctness/memory baseline,
not as the required parallel JAX training design. A successor needs a compiled
outer scan over capped chunks and/or the architecture's homogeneous historical
and current axis/pair work buckets, with measured semantic concurrency `S`
reported separately from outer game count `N`.

## 5. Work and memory bounds

All capacities are finite for the five-player specialization, so later turns
cannot grow beyond `H=72`. That is not a latency proof.

Source-level dominant envelopes include:

- retained chronology: 2,460,375 subset pair visits for an ordinary five-root
  lane and 35,921,475 for a complete 73-root schedule;
- literal plan logical payload: about 8,208,713 bytes per chronology lane, so
  about 65,669,704 bytes at width eight before accepted/current values;
- retained chronology state: 144,304 logical bytes per lane;
- three historical derived relations: 10,547,712 logical bytes inside one live
  downstream map body;
- one historical pair join: 7,812,500 logical bytes, with up to 82,031,250 MAC
  slots at rank 42 for one root;
- all-72 historical rank-42 pair envelope: 5,906,250,000 MAC slots; and
- current pair fallback: 2,531,250,000 MAC slots and a named approximately
  66.1-MB source-shaped subtotal for one selected lane.

Because chronology returns every lane's compilation before the scalar map, the
batch does **not** have one-lane total plan memory. Only downstream accepted,
direct-context, historical-derived, current, and final-fold heavy values are
source-local to one map iteration. Chronology DP temporaries scale with the
homogeneous five-root lane `vmap`, and persistent archive/state input/output
still scale with width.

Optimized HLO, compiler argument/output/temp/code memory, process RSS, actual
device peak, transfer volume, and buffer aliasing remain mandatory. Neither a
logical subtotal nor source-level `lax.map` proves physical peak memory.

## 6. Test contract review

The frozen tests have useful narrow coverage:

- protected B0 parity under both static MCVP profiles;
- protected positive-history B1 parity under MCVP-off;
- exact owning context pytree type;
- scalar invalid-action and malformed-state non-adoption;
- B0 scalar/batch equality at widths 1/2/4/8;
- heterogeneous B0/B1 equality at width two;
- inactive padding and invalid action/state handling;
- one synthetic failure-bit ordering case; and
- width-one batch/scalar equality under both static profiles.

They do not support complete integrated promotion. Before qualifying execution,
add at least:

1. protected/public parity at B3 (including the ordinary Play/Discard
   activation-normalized accepted-fit case), B18, B51, B71, and every maximum
   corpus boundary selected for qualification;
2. a proven one-pass and a proven two-pass Mistaken case, multiple Sources for
   one Stable Card, and a proof that disappears after Source removal;
3. an actually emitting MCVP clue/history under both static profiles;
4. q=0 and late Grounded Repair, repair followed by downstream failure and
   exact non-adoption, generation reset, rollback/fork, restore mismatch, and
   root-72 chronology padding;
5. current scalar, scan-cost 319/320/321 axis/pair, rank 180/181, empty-base,
   Source-on/off, complement-heavy, and final-word cases, comparing all six
   semantic fold fields where the protected-compatible intermediate exists;
6. historical rank bucket edges 1/2/3/8/9/16/17/41/42 and scan costs
   511/512/513 through the integrated private seam;
7. failure injection at accepted, context, historical capacity/status, current,
   compaction, all-false, program, and final-fold stages with byte-exact old
   retained state; and
8. heterogeneous widths 2/4/8 containing inactive, invalid, no-positive,
   one-/two-pass, repair, historical-pair, and current-pair lanes in nonzero
   positions, with complete scalar equality and unique scatter.

The batch comparator should include `action_valid`, `final_complete`, scheduling
fields, every diagnostic field, and every retained-state leaf. The present
test helper compares most semantic/stage fields and state but not the complete
batch contract.

## 7. Benchmark contract review

### 7.1 What is sound

The scaffold uses a fresh supervised worker for one coordinate, disables the
persistent compilation cache, times the complete compiled batch call, blocks on
every result leaf, separates lowering/compilation/first/warm/measured phases,
retains raw samples and interpolated p50/p95/p99/max/mean/variance, counts
deadline exceedances, reports whole-batch latency without division, reports
throughput separately, labels compiler memory as buffer assignment rather than
observed peak, records process-lifetime RSS honestly, and hashes a broad graph
before and after. The controller owns a process-group timeout.

Those are good diagnostic mechanics. The following defects prevent this exact
harness from producing reliable retained evidence.

### 7.2 False-success and stale-result defects: blocking

After parity and the final manifest check, `_worker` always writes status
`MEASURED_DIAGNOSTIC_NOT_QUALIFYING`; only its process return code changes. A
parity mismatch or source drift therefore leaves a success-labelled JSON. A
consumer inspecting only the artifact can misclassify failed validation as a
measurement.

Separately, the controller writes `worker_exit_without_result` only when the
output path does not already exist. If a prior good JSON exists and a new worker
fails before writing, the old file remains untouched while the controller
returns nonzero. Direct `write_text` is also non-atomic, so a kill during write
can leave a truncated artifact.

Patch-ready correction:

1. refuse a pre-existing output or move it aside explicitly before launch;
2. give every attempt a supervisor-owned identity and result envelope;
3. derive `ok = parity && workload_validation && manifest_unchanged` before
   persistence and use `FAILED_DIAGNOSTIC` on false;
4. always replace stale output on timeout/nonzero exit, regardless of existence;
5. write a temporary file, `fsync` as appropriate, and atomically replace the
   target; and
6. include return code, command, bounded stdout/stderr, start/end manifests, and
   attempt identity in every success or failure artifact.

### 7.3 Parity is too weak

`_parity` compares only Follow, Violation, and `valid_input`. It does not compare
retained state or stage/schedule evidence. `_projection` hashes only the batch
output; it has no expected digest to compare. Consequently:

- changing only `_adopt_states` can corrupt persistent state while parity
  reports true; and
- if both scalar and batch incorrectly return invalid on the trusted fixture,
  parity reports true because it never requires all expected lanes to be valid,
  failure-free, or at the requested boundary/cursor.

Use exact common-output and every-state-leaf equality against sequential scalar
results, require trusted active lanes to have `valid_input=true`, zero failure
bits, expected target/cursor/root/pass/rebuild fields, unchanged lane carry, and
the requested width/profile/scenario identity. Retain a full-output repeat
digest to detect nondeterminism in fields outside the projected semantic digest.
Candidate-internal scalar parity still does not replace protected HSM parity.

### 7.4 Fixture and timing contamination

For every boundary above zero, `_fixture` compiles and executes the scalar
integrated JIT repeatedly in the same worker before batch lowering. The later
batch timing can inherit module/JIT caches, device allocator state, live
buffers, code/data cache state, and thermal effects. Its process RSS already
includes fixture and scalar compilation. The retained variable `first` also
keeps one complete output live through warmups and measured calls.

Build and validate the host fixture in a disposable process, serialize a
private manifest-bound array artifact, then load it in a fresh timing worker.
Alternatively construct the archive prefix without candidate semantic
evaluation and supply a separately frozen retained state. Release/synchronize
each output before the next call. Run protected parity, sequential scalar
parity, and any naive-`vmap` baseline only in later fresh processes.

### 7.5 Scenario/provenance gaps

The only fixture is a homogeneous trusted-preset coordinate. There is no mixed
lane, late/max corpus matrix, repair, two-pass, backend adversary, invalid lane,
or full-`vmap` baseline. The manifest omits non-Python inputs such as the
candidate README and any conditionally consumed corpus, and it omits
`src/llm_hanabi/game_seed.py`, repository commit/dirty state, exact invocation,
and JAXMARL version/source identity. The CLI permits two repetitions while
emitting p99 with no finite-sample qualification.

Adopt the already independently reviewed mature integrated batch benchmark
contract: separate fixture, timing, baseline, and parity workers; role-specific
schemas; canonical width/scenario sweep; full transitive/protected/corpus
manifest; partial-sample preservation; exact workload validation; atomic
aggregate; and explicit labels that empirical p99 from `n` samples is
descriptive, not a tail guarantee.

The whole-worker timeout is useful negative evidence, but there is no hard
per-call timeout and successful samples are not persisted incrementally. A
single hung call loses all partial samples. Record attempted/completed phases
and partial synchronized samples in a supervisor-safe journal or per-coordinate
child result.

## 8. Patch-ready counterexamples and execution gates

### C1. Transitive drift escapes import pinning

Change only `final-streaming-classifier/certificates.py` or
`integrated-dense-engine/accepted_history.py`. `_verify_dependencies()` still
passes although current row gates or `A_complete` can change.

Fix: generate and verify a complete executable dependency manifest, including
protected owners and every dynamically loaded helper, or package these modules
under stable imports and pin the package/source snapshot as one unit.

### C2. Inactive repair lane performs full chronology

At width two, put a normal active B0 lane at index one and an inactive lane at
index zero whose otherwise trusted state needs a full rebuild. The output for
lane zero is correctly inactive and unchanged, but chronology still performs
its speculative ordinary work and full suffix before downstream scheduling.

Fix/test: compact request-valid execution lanes before chronology; assert the
inactive lane has zero installed/solved work and does not affect active-lane
makespan beyond fixed cheap scheduling overhead.

### C3. Serial width-eight deep history

Place eight positive late/two-pass lanes in one batch. Source semantics are the
sum of eight complete scalar map bodies. This may be exact and bounded yet fail
the simultaneous-game makespan/throughput requirement.

Fix/test: compare serial-map reference against homogeneous axis/pair bucket
schedules at widths 1/2/4/8; retain the reference as an oracle/fallback only if
its measured universal maximum is itself acceptable.

### C4. Repair proposal followed by downstream rejection

Use a same-generation q=0 repair that requires the complete suffix, then induce
a reviewed current rank-181 or compaction/program failure. The returned state
must be byte-identical to the pre-repair state; the next valid call must rebuild
again rather than consume the rejected proposal.

This directly tests final atomicity across repair, not merely malformed schema.

### C5. Active MCVP history

Use a canonical clue where the MCVP writer emits under `mcvp_enabled=true` and
does not under false, including an accepted historical MCVP row if reachable.
Compare protected Follow/Violation and candidate scalar/batch results under two
separately compiled profiles. B0 action 8 alone is not proof that the writer
route was exercised.

### C6. Benchmark validation failure

Make a test-only batch state adopter return the wrong state while preserving
Follow/Violation/validity, or force `source_manifest_after` to differ. The
current worker writes a measured status. Pre-create a prior result and force an
early worker exception; the controller can leave the prior file.

Fix: the status/atomic-supervision changes in section 7.2, with regression tests
for parity failure, manifest drift, stale output, timeout, truncated worker
output, and successful replacement.

## 9. Exact gate assessment

| Gate | Static assessment |
| --- | --- |
| Exact protected Follow/Violation semantics | **PASS by source, conditional on the declared authority-legal/trusted-pair profile; execution parity incomplete** |
| Same-call provenance and direct context | **PASS by source** |
| Historical factorized/streaming composition | **PASS by source, conditional; adversarial performance open** |
| Current nine-classifier fold composition | **PASS by source, conditional; route/capacity execution open** |
| MCVP | **PASS by source; integrated active-writer evidence REVISE** |
| Capacity/failure propagation | **PASS by source; injected coverage REVISE** |
| Final retained-state adoption | **PASS by source** |
| Repair/fork/restore lifecycle | **REVISE for evidence and workflow ownership** |
| Width-1/2/4/8 batch semantic scatter | **PASS by source** |
| Avoidance of naive downstream `vmap` predication | **PASS at source level; HLO unverified** |
| Parallel simultaneous-game execution | **REVISE / not implemented by this serial downstream schedule** |
| Finite non-growing turn envelope | **PASS for five-player static capacities** |
| Universal sub-second maximum | **NOT ESTABLISHED** |
| Test sufficiency | **REVISE** |
| Benchmark readiness | **REVISE before retained execution evidence** |
| Dependency provenance | **REVISE; ten direct pins match but are incomplete** |
| Production/ADR-0024 integration readiness | **REVISE; isolated research only** |

## 10. Final disposition and no-run statement

The frozen scalar algorithm is a credible exact-semantics integration candidate
and closes the important public-provenance defects of its component prototypes.
The scalar-map batch is also a sound exact reference schedule and, unlike naive
outer `vmap`, preserves scalar heavy branch control at source level.

The six-file snapshot is still **REVISE before execution is used as evidence**.
Repair the benchmark's false-success/stale-output/parity/fixture defects, add
the missing semantic and repair/adversarial tests, and treat the serial map as a
bounded baseline rather than parallel training support. Then execute on frozen
hashes, inspect optimized HLO and memory, and let measured maxima—not the finite
shape proof—decide whether the scalar and batch schedules survive the hard gate.

I did not run or import Python/JAX, run pytest, lower/compile, or execute a
benchmark while producing this review. Candidate hashes were rechecked after
writing; the final recheck is recorded below.

## 11. Final hash recheck

The six reviewed files were unchanged at the final static recheck:

```text
integrated.py       5f9fcc3da1843caaba5701ad56e09e382b0427a3997121e91beeb89d3b95f00c
batch.py            a5f52dc17ca73c341273207e7f12c53dd05a266ed1440c965fac743674708dcb
test_integrated.py  29453fde810c0937eb806ca56d9a648bb7e4eab26a7fc060dbff168dbb97c0c3
test_batch.py       784c7def3de3d8068b53b14ecd7f18b8bc0025317f6813b73a8124b88c149707
benchmark.py        40985b37ae117ec1623acc14cb728b6ee06588ef6adcded2a1aefcccdb11a323
README.md           7645e47003e10d3790d4aaac93d12b6d642d3c41453ec9fe0d5c80e289cf49b5
```
