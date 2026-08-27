# Independent review: direct current ONTIC context prototype

Date: 2026-08-27

Reviewer: `/root/chronology_retained_author/benchmark_contract_review`,
independent of the component author

Execution: source and existing-JSON inspection only. I did not import JAX, run
Python, run pytest, execute a benchmark, lower or compile an executable, or edit
any candidate/protected source. The only computations were read-only shell
inspection, SHA-256 hashing, and `jq`/`awk` recomputation of committed numbers.

## Overall verdict

**PASS only for the stated isolated, conditional `VIABLE COMPONENT` contract;
REVISE before integration or any qualifying claim.** I found no source
counterexample to the eight-field physical-context equality when the function
is called privately and immediately on the canonical compiler-owned values
named in its docstring. The source implements the conditional theorem in the
prior independent review: current five-player ONTIC evidence, standard copy
counts, exact four-card residual support, and the same dense packer as the
comparison path.

That approval has three hard boundaries:

1. The accepted-plan certificate does not validate canonical metadata for an
   appended non-`BRANCH` Decision. This does not change protected
   `restore_solver_state` validity for the requested counterexample, and an
   unreferenced row does not change the protected physical context. It is still
   a real trusted-writer premise that must be documented beside the fail-closed
   claim or enforced before the seam accepts stored, mutated, or user-authored
   plans.
2. The component is not referenced by `integrated.py` or `batch.py`. Its
   `DensePhysicalContext` is also a distinct Python `NamedTuple` class from the
   owning classifier's class, a mismatch already exposed by the first attempted
   benchmark comparison. Field equality alone is not a drop-in JAX-pytree
   integration contract.
3. The five captures are coherent component diagnostics, not qualifying
   evidence. They time three scalar physical-context executables in a fixed
   order in one process per capture; they exclude accepted-plan construction
   and the rest of selected-action evaluation, have incomplete transitive
   provenance, and provide neither batch nor physical peak-memory evidence.

## Separate dispositions

| Axis | Verdict | Boundary |
| --- | --- | --- |
| Semantics | **PASS, conditional** | Exact for the private same-call canonical writer seam. It is not an arbitrary-`ActionLocalPlan` validator. The non-`BRANCH` metadata premise must stay explicit. |
| Complexity | **PASS, with one arithmetic correction** | Work is fixed with respect to `B`; the exact DP visits 2,025 ternary pairs in each of forward, reverse, and support passes, 6,075 total, before the fixed `25^4` pack. |
| JAX and memory | **PARTIAL / REVISE for promotion** | Source is statically shaped and the existing scalar captures prove that these snapshots compiled on one CPU backend. Full-constructor `vmap`, declared batch widths, physical/device peak, and common pytree type are not established. |
| Measurement | **PASS for internal diagnostic integrity; REVISE for qualification** | All stored sample statistics and README timing transcriptions recompute. Ordering, provenance, failure handling, RSS scope, workload diversity, and excluded work prevent causal or complete-path conclusions. |
| Integration | **REVISE: absent** | The component is test/benchmark-only. Wire it at the immediate accepted-history context seam, preserve upstream validity/capacity gates, return the owner's exact context type, and revalidate the full scalar and batched candidate. |

The exact PASS/REVISE boundary is therefore:

```text
PASS:
  source-scoped exact physical-context replacement
  + canonical five-player current ONTIC coordinate
  + immediate canonical compiler/accepted-writer provenance
  + all certificate and capacity premises true

REVISE:
  arbitrary/stored/mutated plan fail-closed claim
  or direct/generic fallback inside one JAX branch
  or integrated selected-action correctness/latency/memory/batching claim
```

## Frozen snapshot and authorities

### Candidate and evidence

```text
direct_current_context.py
  204109a43e021dfccc8384cd0e56f58656a5831f8c6ee402608960e5b708f399
test_direct_current_context.py
  9632ca9b240481536ead4947bf804563ee757dc00f0a4e16fd24b1991374d712
benchmark_direct_current_context.py
  4872933cf79f4706c9a3fed5194580ef66f537e4efc2e99c81fe48f0de6d148b
direct-current-context-README.md
  c4631185c9575ae91d81ce433ae448b4a06ac0a56f81f6f0aa825a2b511ec94e

raw-direct-context-b0.json
  3babfb399d4702f3eb2f63a8b6ff4936d1595d163a66ef6b861cf87dda3f6fa0
raw-direct-context-b3.json
  a6deb39bcfc639b6af5661abf9841a2f4f9d64cc13103876808429dccc245eff
raw-direct-context-b18.json
  b619cb9fb456bb8bc466ddb6f51c4177c3326ec694b78e746086d28149eb0df6
raw-direct-context-b51.json
  98613a60e228744151b9416de7e65f22428cc14c5e540d99a177c79e50530109
raw-direct-context-b71.json
  150f0dd31ac84ca7fe3eeb525f0eb8298f60398ec64d208100c6d36dc3346c2c
```

### Direct dependencies and prior reviews

```text
frontier-subset-dp/frontier_dp.py
  5a7c893845579c5a6f17c8762db3e20116c96845b3cb56c9275741514ea8d7f4
dense-physical-mask/dense_mask.py
  180a56c71b46f6109eadf8002d007ced2152575956bc6a8dde54242c525d1476
integrated-dense-engine/historical_dense.py
  c15021c894135d3f9d8978f027792b35a2895c20d16d274236ec12db5d013d68
direct-current-ontic-context-review.md
  086d0e71751837022e547db80894af098703292242489efb1e54d72400a06db6
frontier-subset-dp-prototype-review.md
  5d3f6604cf4a7453f52e4d303a2c1a65e4719dfd68af55751ffff58af53b757a
dense-physical-mask-prototype-review.md
  5744c3e0b2ce6cea8443d0dfcfa89d834c41c1d6d0f7b088393e26b5f755423b
```

The frontier review contains a superseding re-review of exactly the
`5a7c...` source and passes it as a narrow physical-copy component. The older
dense review covers more than the packer used here; I independently checked
the exact current `180a...` `build_physical_base` and `pack_words` source rather
than importing unrelated old Source-scan dispositions.

### Owning and integration sources

```text
docs/reference/hsm-runtime-complexity-audit.md
  ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c
solver/state.py
  8f7fd4f01ad9b6b3b13a17c6392e2784f0ffa35f10fc901ae30fb312ea88c9cc
solver/knowledge.py
  bd8430122a451edc5e7f7bd01b0f6514782d25d6a39ca8a530a986a0a704f4a0
solver/plan_compilation.py
  67db60c0f50fe6f4bb606bc05d69f9857e1a0bacda371e030a7a240938014568
solver/decisions.py
  87de0911c3ab592938d33b66fbe26da4535fcb22fb01a1b717794674b510fed7
solver/solve.py
  2734083746c82c7ff19ed9ba3dc5aa6aa8a85f718831c4cbd8d002003162dc51
solver/matching.py
  b89ecf79facbb788d1e169df3f21be5862fc6a070f73310bc601a7658b3f8801
solver/vocabulary.py
  91073c4c11a63402907b4a1a404a4983a4f0e8ed2464a8b31fe69356f2e4384b

integrated-retained-factorized/benchmark.py
  3227a03c6bf9f3e0110efe6fc3db654556ca2ec36f2df039a866447360987fcb
integrated-retained-factorized/integrated.py
  a2b8fc188887797b4e67177cf86826e6512e07cc7ca9316b877cfa7bb57dc465
integrated-retained-factorized/batch.py
  7ffd4572ee978d279b713eab261c1af4ec904252fd967fe4d45bc6d9740c00e0
integrated-dense-engine/accepted_history.py
  7f1827d5ba806dd68489dbb8ab38279232ca7206af3ae783d7ce1bea88ea6a06
integrated-dense-engine/selected_classifier.py
  d93c6399ad892059bbf5dd999a586b92ebfcb89b328543bd6fe351ca3d5d0df9
integrated-dense-engine/frame_solver.py
  567289b1fd619741073f509276d65b70a73d1ef86fdc4959b760248352556db5
historical-factorized/adapter.py
  e7ac979a5f0d0a838a04e4addb99ca68087ddd5cd9748f89e3a9f1f739c3c48b
integrated-dense-engine/trusted_fixture.py
  0c27a6046d21c85689841097cbbacaadeccd4dcf6da0e78b1ca2393b236dfa07
validation/max-history-corpus/corpus.json
  f0a64496c6a22a2f9181db8636e0f9e4126dd326e7986bf08ecd516475b569e1
```

These are current review coordinates. The raw files embed only five source
hashes; all five agree with the first three dependency hashes and the two
direct harness/component hashes above. They do not embed the rest of this
transitive authority set.

## Semantic review

### Declared seam: PASS, conditional

The implementation realizes the prior theorem's P1-P5 shape:

- `_coordinate_certificate` restricts the call to a five-player, four-card,
  current-actor request with target equal to evidence boundary.
- `_birth_geometry` reads the current replay projection, preserves a born zero
  domain as an inconsistency rather than dropping the card, and masks unborn
  rows out of the modeled frame.
- The literal compilation must have the exact Identity Decision prefix, unique
  current ONTIC Frame row, literal current-frame Restriction slice, and exactly
  25 current standard-copy Cardinality rows.
- The accepted plan must preserve that package, have canonical counted
  prefixes, satisfy the reviewed all-false writer certificate, and carry the
  accepted-completeness result.
- `_frame_4` computes exact supported identity edges under residual standard
  copies. `_post_support_geometry` then derives the same supported domains,
  singleton census, residual vector, canonical four-card frontier, and
  satisfiability inputs used by the owning path.
- `dense_mask.build_physical_base` is the identical packer used by the generic
  comparison module, so it preserves the complete correlated relation rather
  than multiplying marginal supports.

Invalid certificate, malformed high-bit domain, frontier overflow, negative
residual, or an unsatisfiable world yields an empty packed base and/or false
status through the same returned eight fields. A born zero domain can leave
`valid_input=true` while making `satisfiable=false`; the generic current path
has the same distinction because solver-state consistency participates in
satisfiability, not `FastFrameResult.valid_input`.

The existing tests are well targeted on paper: exact fieldwise differentials
at B0/B3/B18/B51/B71, four negative certificate mutations, and
`4 * 3 * 3^4 = 972` reduced support cases. I did not execute them. They do not
include the appended non-`BRANCH` malformed-metadata case below, and the full
authenticated constructor is not persistently vmapped in this file.

### Appended non-BRANCH Decision counterexample: proved and scoped

Consider one free accepted-plan Decision row appended at the canonical prefix
end with:

```text
valid       = true
kind        = WITNESS          # or an out-of-enum uint8 such as 255
domain_size = 1
domain_mask = 0b10             # nonzero, but outside a size-one domain
source_id   = -1
```

Increment `count`, preserve the valid prefix, and leave the row unreferenced.
For an otherwise certified plan:

1. In `_decision_certificate`, the row is `appended` and is not `branch`.
   The non-branch arm checks only `domain_mask != 0`. Neither `domain_size`,
   kind range, the mask's high bits relative to the declared axis, nor one-hot
   writer shape is checked. The accepted-plan `allow_appends=true` count check
   also passes.
2. `plan_all_false_certificate` validates prefixes and every relevant
   Guard/Source/relationship/constraint package, but does not inspect metadata
   of an unreferenced non-`BRANCH` Decision. The direct certificate therefore
   accepts this row.
3. Protected `restore_solver_state` computes consistency as
   `all(valid -> decision_domains != 0)`. It also ignores Decision kind,
   `domain_size`, and range. With mask `0b10`, protected consistency remains
   true. Thus the requested malformed row does **not** create a direct-versus-
   protected validity counterexample.
4. The protected all-false physical context validates canonical `BRANCH`
   domains, and physical restrictions/cardinalities may only use the canonical
   true-only branch Guards certified here. An unreferenced appended row has no
   physical consumer. The generic current context is consequently unchanged.
5. This tolerance does not transfer to the general solver. If a malformed
   non-`BRANCH` row becomes relevant, protected DFS enumerates all 32 mask bits,
   not `domain_size`; a high bit can create an extra branch. An out-of-kind row
   can also perturb canonical ordering/semantics outside this quotient.

Current relationship writers emit `WITNESS`, `OWNER`, and `PROGRESS` rows with
writer-specific finite sizes and one-hot masks, so immediate private provenance
supplies the missing fact. The README also says arbitrary user-authored plans
are intentionally not modeled. Its fail-closed paragraph is sound only as an
enumerated statement about the injected restrictions, relationships, copy row,
truncation, and coordinate it names—not as a claim that all malformed Decision
metadata is rejected.

Before integration, either:

- state adjacent to that paragraph that canonical non-`BRANCH` Decision
  metadata is a trusted same-writer premise and is not independently
  authenticated; or
- validate the enum, writer-specific `domain_size`, low-domain mask, one-hot
  shape, and ownership/reference structure, with regressions for size-one mask
  `0b10`, high bits, and an out-of-enum kind.

If the seam ever crosses storage, serialization, a public API, or any mutation
boundary, certificate hardening is required; provenance alone is insufficient.

## Exact DP and dense-pack arithmetic

For frontier width four, `_make_geometry(4)` enumerates all `3^4 = 81`
disjoint `(prefix,current)` pairs and all `2^4 = 16` subsets. The recurrence is
exact:

```text
forward[q,S]  iff identities below q can assign exactly S
backward[q,U] iff identities q..24 can assign exactly U
```

The support pass accepts edge `(card,q)` exactly when a reachable prefix, a
capacity/domain-valid current subset containing that card, and a reachable
suffix partition the complete target. Because valid choices cannot contain a
padded card, `target XOR (prefix union current)` is exact set subtraction.

The asymptotic README statement `O(25 * 3^4)` is correct, but an exact operation
count must retain the constant number of passes:

```text
forward pair visits      25 * 81 = 2,025
reverse pair visits      25 * 81 = 2,025
support pair visits      25 * 81 = 2,025
total ternary pair visits          = 6,075
```

The prior review's `2,025 transitions` figure is therefore a per-pass bound, not
the whole forward/reverse/support kernel. This does not change the complexity
class or measured conclusion.

Logical stored DP arrays are exactly:

```text
choice_valid [25,16] bool     400 bytes
forward      [26,16] bool     416 bytes
backward     [26,16] bool     416 bytes
total                           1,232 bytes
```

Static geometry is 1,116 bytes: 16 `uint32` choices, 16 `int32` popcounts,
three 81-row `int32` pair arrays, and four `uint32` card bits.

Dense packing arithmetic also checks exactly:

```text
25^4 assignments                         390,625
ceil(390,625 / 32) uint32 words            12,208
packed base payload                         48,832 bytes
padded assignment bits                     390,656
unused final-word bits                           31
LAST_WORD_MASK                                    1
ASSIGNMENT_AXES [4,390625] int32 payload   6,250,000 bytes
```

The dense source performs fixed `O(4^2 * 25^4)` occurrence comparisons plus
domain/capacity tests and packing. It dominates the tiny DP tables. The
authenticated constructor additionally scans fixed-capacity replay and plan
tables, including the full all-false certificate. All of this is independent
of logical history prefix `B` at the frozen five-player shape, but it is not
equivalent to doing only 2,025 small operations.

## JAX and memory review

### Source topology

The reviewed path uses fixed-shape array operations, fixed-size `nonzero`,
`lax.scan`, reductions, scatter updates, and the fixed dense pack. I found no
data-dependent Python loop or host callback inside the transformed constructor.
The five existing captures report that the scalar functions from their five
embedded-hash files lowered and compiled under JAX/jaxlib 0.4.33 on
`TFRT_CPU_0`; this review did not reproduce that execution, and their
transitive source snapshot is incomplete.

The full-constructor `vmap` statement remains unmeasured. Only the residual
support function is vmapped in the persistent direct test, and the five raw
files are scalar. Source shape is compatible with mapping, but that does not
establish batch latency, cross-lane memory, physical scheduling, or the
declared integrated widths.

The two context classes have the same fields but different pytree node types.
The README records that JAX rejected their direct tree comparison in the first
B0 attempt. A `lax.cond` direct/fallback branch would have the same structural
problem. Integration must return the exact owning
`selected_classifier.DensePhysicalContext` type, or move the shared type to one
authority imported by both branches.

### Compiler and observed memory

Compiler memory is identical across all five boundaries for each path:

| Path | Arguments | Output | Alias | Temporary | Generated code |
| --- | ---: | ---: | ---: | ---: | ---: |
| Protected generic | 5,324,705 B | 49,172 B | 0 B | 8,205,760 B | 14,168,520 B |
| Authenticated direct | 5,125,698 B | 49,172 B | 0 B | 8,205,744 B | 14,236,176 B |
| Pre-certified physical | 255 B | 49,172 B | 0 B | 7,813,104 B | 14,098,736 B |

The pre-certified 255-byte input is exactly the logical certificate
(`bool + int32 + 50 bool + 50 uint32`). The context's source-dtype payload is
49,108 bytes; compiler output is 49,172 bytes, 64 bytes above the logical sum
and consistent with backend padding/alignment. The raw record does not identify
the cause. Neither number is process or device peak.

The raw macOS `ru_maxrss` values are:

| Capture | Raw bytes | GiB |
| --- | ---: | ---: |
| B0 | 2,550,218,752 | 2.375 |
| B3 | 3,294,904,320 | 3.069 |
| B18 | 2,684,305,408 | 2.500 |
| B51 | 3,077,111,808 | 2.866 |
| B71 | 2,456,600,576 | 2.288 |

These are cumulative whole-process high-water marks after input preparation,
three compilations, three first calls, warmups, and samples. Earlier results,
executables, caches, and the roughly 20-23 seconds of untimed fixture work can
all contribute. The figures are not current RSS, path-attributed RSS, device
RSS, allocator peak for one call, or batch memory. Their nonmonotone 2.288-3.069
GiB range cannot be used as a history-scaling curve.

## Five-file measurement audit

Each file contains 20 synchronized warmed samples per path, one untimed
warmup, raw samples, linear-interpolated p50/p95/p99, maximum, population
variance, and `sample >= 1.0` counts. Independent recomputation agreed exactly
for percentiles, maxima, and deadline counts; population variances differed at
most about `1.7e-24 s^2`, floating summation roundoff.

Cells below are `p50 / p95 / p99 / maximum` in milliseconds:

| Capture | Protected generic | Authenticated direct | Pre-certified physical | RSS GiB |
| --- | ---: | ---: | ---: | ---: |
| B0 | 3.834 / 3.990 / 4.027 / 4.037 | 4.133 / 4.219 / 4.226 / 4.228 | 3.320 / 3.525 / 3.616 / 3.638 | 2.375 |
| B3 | 4.976 / 5.125 / 5.140 / 5.144 | 4.169 / 4.225 / 4.250 / 4.256 | 3.412 / 3.566 / 3.609 / 3.620 | 3.069 |
| B18 | 10.583 / 10.882 / 10.980 / 11.004 | 4.157 / 4.242 / 4.272 / 4.279 | 3.336 / 3.445 / 3.453 / 3.455 | 2.500 |
| B51 | 25.192 / 25.832 / 25.992 / 26.032 | 4.163 / 4.236 / 4.241 / 4.243 | 3.333 / 3.414 / 3.451 / 3.461 | 2.866 |
| B71 maximum | 41.047 / 41.550 / 41.712 / 41.753 | 3.925 / 4.188 / 4.193 / 4.194 | 3.029 / 3.047 / 3.054 / 3.056 | 2.288 |

Population variance in `generic / authenticated / physical` order, in
seconds squared, is:

```text
B0   6.831457865e-9 / 2.169423964e-9 / 9.967421889e-9
B3   7.675507722e-9 / 1.185075844e-9 / 7.256172756e-9
B18  2.824836247e-8 / 1.703553638e-9 / 2.695230477e-9
B51  1.666886332e-7 / 2.195319420e-9 / 1.995074262e-9
B71  7.202563642e-8 / 1.481764680e-8 / 1.542660823e-10
```

All 15 deadline counts are zero. All five environment objects are byte-for-byte
equal after canonical JSON serialization: macOS arm64, Python 3.11.15,
JAX/jaxlib 0.4.33, CPU, one device, x64 disabled, and the four recorded thread/
XLA environment flags unset; the README identifies the host as Apple M3. All
ten stored equality booleans are true: generic versus authenticated and generic
versus pre-certified for each capture. The README's p50/p99/maximum table and
4.279 ms largest authenticated sample are accurate.

Lowering/compilation/first-call ranges, also recomputed from the five files,
are:

| Path | Lowering ms | Compilation ms | First call ms |
| --- | ---: | ---: | ---: |
| Protected generic | 214.510-232.834 | 593.905-656.964 | 5.452-42.179 |
| Authenticated direct | 224.681-402.777 | 898.686-920.052 | 5.853-6.174 |
| Pre-certified physical | 42.315-46.520 | 226.737-257.458 | 3.648-4.397 |

The results support a narrow observation: authenticated warmed component
medians stayed in 3.925-4.169 ms on these five seed-zero coordinates while the
generic median grew with the captured history. They do not support a universal
speedup: at B0 authenticated direct is about 7.8% slower, and only one seed and
five coordinates were captured.

### Measurement strengths

- Every output leaf is synchronized inside each timed call.
- Lowering, compilation, first execution, warmup, and warmed samples are
  separated.
- Both fieldwise parity checks happen after all timing loops.
- Raw samples and the statistic method are recoverable and internally coherent.
- The authenticated path includes certificate construction; the cheaper
  pre-certified kernel is clearly labeled as excluding it.
- The status and README repeatedly deny complete/qualifying selected-action
  evidence.

### Measurement limitations

- One invocation builds the protected generic, authenticated direct, and
  pre-certified physical executables in that fixed order. Later paths can see
  process, allocator, compiler, code/data-cache, and thermal state left by
  earlier paths. The physical-only path also shares direct-module constants and
  tracing state with the immediately preceding authenticated path.
- Prior results remain live while later paths compile and run. One previous
  roughly 49 KB output is also live across each assignment to the next timed
  result. This is small for latency but makes `ru_maxrss` non-attributable.
- A capture is architecturally one CLI process, but the harness has no launcher,
  worker timeout, failure-result schema, cache policy, PID, command manifest, or
  source-before/source-after verification.
- An exception aborts without a JSON failure row. `deadline_exceedances` is a
  retrospective count, not a deadline or hard timeout.
- The embedded source manifest hashes only five files. It omits the helper
  `benchmark.py` that owns synchronization/statistics/environment collection,
  protected solver/replay owners, `integrated.py`, adapter, accepted writer,
  selected classifier/frame solver, fixture, maximum-history corpus, dependency
  lock, and repository revision. It also has no end-of-run rehash.
- `startup_before_work_seconds` starts after Python and JAX imports, so it is
  module-load time after that point, not complete fresh-process startup.
- Inputs and the certificate are prepared before timing. Preparation itself is
  19.892-22.982 seconds in the five files and is not part of any reported path.
- The saved parity evidence is two booleans, not raw outputs or a semantic
  digest. `_fields_equal` is value/shape field comparison, not pytree-class or
  dtype identity.
- There is no randomization/counterbalancing, repeated process distribution,
  diverse seed, repair/adversarial workload, batch width, throughput, device
  memory, or complete selected-action measurement.

These limitations are compatible with the declared diagnostic status, but any
one-line performance promotion must wait for the integrated fresh-worker batch
contract reviewed separately.

## Integration review

Repository search finds no direct-context import or call in the frozen
`integrated.py` or `batch.py`; references are confined to this component's
test, benchmark, README, and result files. Current integration still builds the
generic context inside
`historical-factorized/adapter.py:_atomic_inputs_from_compilation`, then carries
that context through retained semantics and the streaming classifier.

The source-coherent integration seam is immediately after
`interpret_accepted_actions_with_fit` in that adapter, before the values can be
stored or mutated. It must pass the same boundary, request, chronology
compilation, accepted plan, and accepted-completeness scalar into the direct
constructor. It must also preserve/conjoin the existing chronology
`exact_output`, protocol, coordinate, writer-fit, compaction, and downstream
capacity validity instead of treating this certificate as their replacement.

Before integration approval:

1. Use the owner's exact `DensePhysicalContext` pytree type. If an exact generic
   fallback is retained, make both `lax.cond` branches structurally identical.
2. Resolve the non-`BRANCH` Decision contract by certificate checks or an
   explicit immediate-writer premise and regression.
3. Add full-constructor scalar and heterogeneous `vmap` differentials through
   the adapter seam, including B0, ordinary late history, maximum history,
   born-zero/high-bit domains, writer/capacity failure, repair, and certificate
   failure.
4. Show complete selected-action output parity, not only physical-context
   fields, and keep parity/digest transfer outside timing.
5. Benchmark the integrated scalar and widths 1/2/4/8 in fresh workers with the
   complete selected-action boundary, hard timeout/failure records, transitive
   before/after hashes, compiler memory, process/device memory, and both
   ordinary and mixed-history scenarios.

Until those steps pass independent semantics, JAX, measurement, and integration
review, this remains a strong bounded component—not an integrated HSM result.

## No-run statement

This review did not execute or import JAX and did not run pytest, a benchmark,
the candidate, the protected solver, or any Python module. Test-pass and runtime
statements above are either explicit README/raw-file claims or arithmetic
recomputed from the five already committed JSON files; they are not fresh
execution claims by this reviewer.
