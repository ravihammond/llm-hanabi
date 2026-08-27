# Corrected direct parallel batch v2

Status: **CORE SOURCE PASS / CORRECTED EVIDENCE STATIC PASS / SOURCE CONTRACT
7/7 PASS / WIDTH-ONE B0 BOTH PROFILES 1/1 EACH PASS / WIDTH-ONE B1 PROTECTED
1/1 PASS / WIDTH-TWO B0 SCALAR DIFFERENTIAL 1/1 PASS / WIDTH-TWO B0
PROTECTED BOTH PROFILES 1/1 EACH PASS / N=4 AND N=8 ALL-LIVE B0 SCALAR
DIFFERENTIAL 1/1 EACH PASS / INACTIVE AND REPAIR-ROUTE SEPARATION PASS /
DOWNSTREAM-INVALID NON-ADOPTION PASS / TWO-LANE FOUR-TURN FIXED-SEED
CAMPAIGN BOTH PROFILES 1/1 EACH PASS / SYNTHETIC PAIR-42 AND MIXED AXIS-PAIR
PASS / CURRENT ROUTE MATRIX PASS / N=16 OUTER-SCAN COUNTS PASS / N=16/OFF/B0
COMPILER DIAGNOSTIC PASS / N=16/OFF/B0 OPTIMIZED-HLO STRUCTURE PASS / RUNTIME
MEMORY, OTHER-ROLE COMPILER EVIDENCE, AND DEDICATED PARALLEL PERFORMANCE
UNRUN**.

The import-free source-contract file was executed alone after independent
approval: 7 selected, 7 passed, exit 0, with a tool-observed wall of 0.37 s.
It imported neither JAX nor any candidate/runtime module and produced no raw
artifact. At that point no JAX program, candidate import, lowering, HLO
inspection, or benchmark had been run. This is not runtime correctness,
latency, memory, or useful-concurrency evidence.

The independently approved width-one B0 MCVP-off node was then executed alone:
1 selected, 1 passed, exit 0, with a total tool-observed wall of about
150.01 s and no raw artifact. This establishes correctness only for that one
coordinate. The wall combines import, compilation, synchronized correctness
execution, and pytest/tool overhead; it is not candidate or warmed-turn
latency, memory, lowering, or useful-concurrency evidence.

The independently approved width-one B0 MCVP-on node was subsequently executed
alone: 1 selected, 1 passed, exit 0, with a total tool-observed wall of about
150.01 s and no raw artifact. This establishes correctness only for that
second coordinate. Its wall has the same combined meaning and is not candidate
or warmed-turn latency, memory, lowering, or useful-concurrency evidence.

The independently approved width-one B1 positive-history node was then
executed alone with MCVP off and the protected selected-action evaluator as its
oracle: 1 selected, 1 passed, exit 0, with a total tool-observed wall of about
180.01 s and no raw artifact. This establishes direct protected Follow and
Violation parity only at that one positive-history coordinate. The wall again
includes import, compilation, both synchronized evaluators, pytest, and tool
overhead; it is not warmed latency, memory, or parallel-throughput evidence.

The independently approved width-two B0 core differential was subsequently
executed alone under MCVP off against two independently evaluated frozen scalar
lanes: 1 selected, 1 passed, exit 0, with a total tool-observed wall of about
90.01 s and no raw artifact. This establishes correctness and retained-state
adoption parity only for that two-lane coordinate. The wall combines import,
compilation, synchronized correctness execution, and pytest/tool overhead; it
is not warmed latency, memory, lowering, or useful-concurrency evidence.

The stronger width-two protected per-lane differential then passed once for
each static profile: MCVP-off in about 91.67 s and MCVP-on in about 88.72 s,
each with 1 selected, 1 passed, exit 0, and no raw artifact. These runs establish
exact protected Follow/Violation parity for both simultaneous B0 lanes. Their
walls include compilation, the batch call, two protected scalar oracle calls,
pytest, and tool overhead; they are not warmed-latency, memory, or concurrency
evidence.

The all-live B0 scalar differentials at N=4 and N=8 then passed one isolated
node each under MCVP off: N=4 passed 1/1, exit 0, in about 89.4 s aggregate
tool wall, and N=8 passed 1/1, exit 0, in about 90.0 s, with no raw artifact.
Every lane matched its independently evaluated frozen scalar result and
retained-state adoption. At each width the semantic-lane, literal-plan,
atomic-input, and current-program build counts equaled the live width, while
the no-positive B0 coordinate built zero factor IRs. These are exact parity and
live-work-counter results at two fixed widths; the aggregate walls are not
warmed latency, runtime memory, or useful-concurrency evidence.

The inactive-repair zero-work node then passed 1/1 in about 241.4 s total tool
wall, with no raw artifact. It proved that an execution-inactive repaired lane
scheduled no ordinary/full chronology solve and no semantic compiler work,
while preserving every incoming retained-state leaf. The mixed active case
subsequently passed 1/1 in about 268.1 s total tool wall: one repaired lane
used only the full chronology route while its ordinary peers used only the
ordinary route, with scalar result/state parity and no speculative ordinary
work for the repaired lane. These are scheduling-counter and correctness
results; neither wall is warmed latency or throughput evidence.

The reachable historical rank-42 pair route passed its first isolated node.
The first mixed axis/pair-42 attempt then failed before JAX execution because
the test requested impossible scan cost 511 from a rank-9 descriptor. The
test-only coordinate was corrected to the intended natural low-cost rank-9
fixture (`scan_cost=None`); the mixed node passed 1/1, and the final pair-42
plus mixed-route rerun passed 2/2 in 5.53 s tool wall. Runtime source hashes
were unchanged. This proves the two worklists and exact scalar-streaming
semantics only for these synthetic roots, not real-turn or performance scope.

The maximum repair-suffix node then passed 1/1 for q0, with no raw artifact.
It matched the frozen scalar result and every outgoing retained-state leaf
while exposing exactly one full lane, zero ordinary lanes, 52 full roots, and
seven Kr=8 root chunks. Its several-minute pytest wall includes authority
capture, import, compilation, synchronized execution, and test overhead; it is
not warmed repair latency or a deadline measurement. The qmid and qlate Kr
coordinates were still unrun at that point.

The qlate repair-suffix node subsequently passed 1/1, with no raw artifact,
after roughly five minutes total tool wall. It matched the frozen scalar
result and retained state with exactly six full roots, one Kr chunk, and zero
ordinary work. This closed the two repair extremes; qmid was then the only
unrun Kr-count coordinate. The wall is again compilation/setup/correctness
overhead, not a warmed repair latency sample.

The qmid node then passed 1/1, with no raw artifact, after roughly 276 s total
tool wall. It matched the frozen scalar result and retained state with exactly
27 full roots, four Kr=8 chunks, and zero ordinary work. The declared
q0/qmid/qlate repair-count trio is therefore green. This remains isolated
correctness and schedule-counter evidence, not warmed latency or a repair-tail
distribution.

The B51/off two-pass node then passed 1/1, with no raw artifact, after about
223 s total tool wall. The positive lane reported historical pass count two,
its B0 no-positive peer reported zero, and both `history_second_passes` and
`factor_ir_builds` were exactly one. Both lanes matched the frozen scalar
result and retained state. This is one selected coordinate under MCVP-off;
MCVP-on and a distribution of late turns remain unrun, and the wall is not
warmed latency.

The B71/off maximum-history node then passed 1/1, with no raw artifact, after
roughly 377 s total tool wall. It matched the frozen scalar result and retained
state with one semantic lane, no more than one factor-IR build, no more than
one second Source pass, and no more than five solved roots. This establishes
one maximum-history correctness coordinate under MCVP-off; it is not warmed
B71 latency, a tail distribution, or the on-profile result.

The B71/on companion then passed 1/1, with no raw artifact, after roughly
370 s total tool wall. It reproduced the frozen scalar result/state parity and
the same finite counter bounds under the distinct static profile. Maximum
history is therefore green for both profiles at this one coordinate. Neither
run is warmed latency, a tail distribution, HLO/memory evidence, or useful
parallel-throughput evidence.

The B51/on companion subsequently passed 1/1, with no raw artifact, after
about 210 s total tool wall. It reproduced the exact two-pass/no-peer-
duplication counters and frozen scalar result/state parity under the distinct
static MCVP profile. B51 is therefore green for both profiles at this one
coordinate; it is still not a late-turn distribution or latency measurement.

The one-positive-lane de-duplication node then passed 1/1, with no raw
artifact, after about 117.8 s aggregate pytest/import/compile/correctness tool
wall. Its B1 positive-history lane and B0 no-positive peer both matched the
frozen scalar result and retained state. The schedule reported exactly one
positive lane, one no-positive lane, one factor-IR build, and one historical
Source-assembly scan. This proves that the peer did not duplicate factor or
assembly work at this two-lane coordinate; the aggregate wall is not warmed
latency or useful-concurrency evidence.

The midgame unpaired/rollback node subsequently passed 1/1, with no raw
artifact, after about 113.9 s aggregate pytest/import/compile/correctness tool
wall. Both protocol-invalid lanes were invalid, had nonzero failure bits, and
scheduled zero ordinary chronology lanes, zero full chronology lanes, and
zero semantic lanes. Every outgoing retained-state leaf equaled its incoming
leaf. This establishes fail-closed, zero-physical-work non-adoption for the
specific unpaired B18 and rollback-to-B3 cases, not latency or throughput.

The cross-generation B0 reset node then passed 1/1, with no raw artifact,
after about 272.3 s aggregate pytest/import/compile/correctness tool wall. An
old seed-0 B3 carry presented to a seed-1 B0 request was protocol-valid and
used exactly one full chronology lane and one full root. Its declared semantic
fields and complete outgoing retained carry exactly equaled a clean seed-1 B0
evaluation from empty state. This proves atomic full-route adoption for that
generation-reset coordinate; it is not a workflow-owned terminal reset test,
warmed latency, or useful-concurrency evidence.

The first downstream-invalid qmid repair node failed after about 276.9 s
aggregate pytest/import/compile/correctness tool wall. Its zero-domain fault
was rematerialized into a self-consistent plan, so `direct_context_valid`
correctly remained true. Independent diagnosis classified this as a test-
fixture defect, not a runtime scheduling or scatter gap. The test-only fixture
was corrected to set the outside-identity high bit (bit 25) in one born-card
source domain; that file's final SHA-256 is
`b15179ff0a376cf0c0b77eddb4cedb497794914203d1186097dbc7112d3ee5f5`,
and the delta passed static recheck. The corrected node then passed 1/1, exit
0, in about 291.6 s aggregate tool wall, with no raw artifact. It retained an
authentic scheduled, exact, protocol-valid, repair-changed full route and
accepted completeness, while direct-context, selected semantic, and final
validity were false. The proposed repaired state diverged from the incoming
state, yet every adopted leaf remained equal to its incoming leaf. All six
runtime source hashes were unchanged. This is narrow non-adoption evidence;
neither aggregate wall is warmed latency or useful-concurrency evidence.

The two-lane, four-turn fixed-seed campaign subsequently passed once under
each static profile: MCVP off passed 1/1, exit 0, in about 104.9 s aggregate
tool wall, and MCVP on passed 1/1, exit 0, in about 102.1 s, with no raw
artifact. At every turn, each lane matched its independently evaluated frozen
scalar result and retained-state adoption before both games advanced to the
next boundary. This closes the authored fixed-seed campaign for both profiles,
but only for two seeds and four turns. The aggregate walls include import,
compilation, synchronized batch and scalar correctness calls, game advance,
pytest, and tool overhead; they are not candidate latency, runtime memory, a
turn distribution, or useful-concurrency evidence.

The disjoint current-route node then passed 1/1 in about 60.0 s total tool
wall: one scan-320 axis lane and one pair lane stayed in separate worklists,
the pair lane used one Kcp=1 chunk, and both results matched the frozen private
fold. The complete seven-role edge matrix subsequently passed 7/7 in about
137.8 s total tool wall, covering scalar, scan costs 319/320/321, the distinct
pair fixture, maximum supported rank 180, and fail-closed rank 181. These are
synthetic current-compiler/fold route checks, not legal-turn, HLO, memory, or
latency evidence.

The N=16/C=8/S=2 B0/off outer-scan compiler-count node then passed 1/1 in
about 68 s total tool wall, with no raw artifact. It exercised two C=8 scan
iterations with nine active and seven inactive lanes. Semantic lanes,
literal-plan builds, atomic-input builds, current-program builds, and
downstream slots were all exactly nine; the inactive suffix remained invalid
without failure bits and retained every incoming state leaf. This is one
correctness and schedule-counter coordinate, not warmed latency, memory,
optimized-HLO, or useful-concurrency evidence.

The first authorized compile-only HLO attempt failed before candidate import
because its root-level stdin harness omitted the candidate directory from
`sys.path`. It remains preserved at
`evidence/reviews/integrated-streaming-finalist-parallel-batch-v2-hlo-attempt-review.md`
(`9597c1eb730d8de9845bf1664c787f900b6aec831c1962ad89a3ebb5bf6c9c91`)
and contributes no compiler evidence.

The corrected fresh process compiled that exact N=16/C=8/S=2/off B0
coordinate without executing the candidate. Its verbose independent review is
`evidence/reviews/integrated-streaming-finalist-parallel-batch-v2-hlo-compiler-review.md`
(`dd9a4c2b3a69aa4567eaa4298aea87745b210940525c3da89ccebbde9743e726`).
Lowering took 10.177016 s and compilation took 56.702720 s; both are compiler
diagnostics, not selected-action latency. XLA reported 6,380,896 argument
bytes, 6,382,668 output bytes, zero alias bytes, 164,737,376 temporary bytes
(157.11 MiB), and 19,407,584 generated-code bytes. Process-lifetime RSS
high-water was 4,397 MiB, including the 665.10-MiB optimized-HLO string and
its parsing, so it is not executable runtime peak memory.

The retained optimized-HLO evidence shows the rolled outer while over
`[2,8,...]`, 21 surviving route conditionals, absence of the checked N-wide
history tensors and S-wide historical/current dense pair joins, and retention
of the expected scalar-width pair joins plus S-wide Source/axis storage. The
697,409,662-character console summary was truncated, however, so that verbose
review conservatively recorded an optimized-HLO **PARTIAL PASS**. It remains
part of the evidence chronology and is not retroactively rewritten.

A subsequent compact aggregate recapture closed every field lost to that
console truncation and independently received **PASS** for this same frozen
coordinate. The raw artifact is
`evidence/raw-results/parallel-v2-n16-c8-s2-b0-off-hlo-compact.json`
(`8a6c7906368acb1f633a16e654e2fb4d13ce0c8df8b0ef1762a39be8cf3a282c`),
and its review is
`evidence/reviews/integrated-streaming-finalist-parallel-batch-v2-hlo-compact-review.md`
(`b01fd4a95cb43c9ccde9ce7c85c05e8f1823ddd96fd430fba4e763811137b4d6`).
The 697,409,662-byte optimized HLO has SHA-256
`76bc30d7248ce2e57f6eb1c229dc8831601df229137bae27f1ba1345df18a2d4`
and contains exactly 1,300 `while`, 21 `conditional`, and 23,196 `select`
instructions. Exactly one while contains the rolled `[2,8]` outer signature.
The complete census has zero checked N-wide heavy Source, descriptor, and
historical/current pair tensors and zero legacy-path markers; it retains the
expected S-wide and scalar-width structures. XLA temporary allocation remains
exactly 164,737,376 bytes. The recapture executed no candidate public call and
no compiled candidate executable. This is optimized-HLO and compiler-buffer
evidence only: it is not runtime peak memory, latency, or useful-concurrency
evidence, and it does not qualify another profile or turn role.

The independent static rereview at
`evidence/reviews/integrated-streaming-finalist-parallel-batch-v2-static-rereview.md`
(`1ac4dd00a215ce72220edc778c57b732a1c740961035e31055c962cc9efdb13a`)
passed the six-file runtime graph to begin isolated validation, but required
two evidence-suite corrections. The short independent evidence rereview passed
those corrections and approved the import-free source-contract execution.

## Question

Can the exact five-player selected-action finalist be scheduled as one direct
JAX batch whose heavy transient state is bounded by fixed lane and semantic
chunks, rather than by the outer simultaneous-game width, without duplicating
ordinary/full, no-positive/positive, axis/pair, or one/two-pass work across
heterogeneous peers?

This v2 coordinate replaces the source-rejected `parallel_batch.py` snapshot.
It deliberately leaves the frozen scalar `integrated.py` and frozen serial
reference `batch.py` unchanged.

## Frozen authorities

| Artifact | SHA-256 |
| --- | --- |
| frozen scalar `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| frozen serial `batch.py` | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` |

## New source graph

| File | Role | SHA-256 |
| --- | --- | --- |
| `parallel_batch_v2.py` | public factory, C-chunk scan, final adoption | `c7f4c0787dea4f2693472d84305a6ede33295e95f4a9c3fc5af599d6090f6c79` |
| `parallel_batch_v2_common.py` | frozen loads, public result, counters | `393e6e0fe0c9e21040c16fa51382c3d45ce80c148672045caba46ab79d3d11ed` |
| `parallel_batch_v2_chronology.py` | preclassification and Kr repair chunks | `e782080c37ce1e82528eab6c7527997f15499786711be9e1177f1f56ff8f7ad7` |
| `parallel_batch_v2_history.py` | positive-only factors, root buckets, Source | `48eff3b0e740361e18c1e87ed1ae7a8010fe95449b845c93788c3c0d850559bc` |
| `parallel_batch_v2_current.py` | live current compiler, scalar/axis/pair lists | `23dc8b1238d5f78789c5420171177841ea97f35d431178e3c10e22223630d4ae` |
| `parallel_batch_v2_semantics.py` | S groups and live-only plan/atomic builds | `f45cd64500fcc610d2d8cf7cff03286e09415897cd4bf5351400ff7adfc22769` |

The public module verifies every helper before import. The test support
verifies the complete runtime graph plus its authority fixtures. The six
runtime hashes above remain byte-for-byte identical to the reviewed source
coordinate.

## Corrected evidence-suite coordinate

| File | SHA-256 |
| --- | --- |
| `parallel_batch_v2_test_support.py` | `0a052dfcf5063939f7131fa5a834580be3aea6c316943f17c8035e2ee6d1c369` |
| `test_parallel_batch_v2_core.py` | `1fbedcef7ef21a1edefaae77149e5eb77831d5eb97c61914587ef17ed3638257` |
| `test_parallel_batch_v2_routes.py` | `852b06d074f33418764b23ab81f244ade50fdc71805fbd6d63cbb0f44a8afb54` |
| `test_parallel_batch_v2_deep.py` | `b15179ff0a376cf0c0b77eddb4cedb497794914203d1186097dbc7112d3ee5f5` |
| `test_parallel_batch_v2_protected.py` | `4314680cb421a50a541892ef03ada3c1df6236ca4fddf33f4a3fb454dd940270` |
| `test_parallel_batch_v2_source_contract.py` | `5d1b4dece1300ae2f4e169b90bf1f1dbdc1d7b4a2c63204eef5084791f6d149a` |

Only the routes, deep-test, and source-contract files changed after the
independent rereview. The deep-test delta is the downstream-invalid fixture
correction recorded above. No runtime, support, core, or protected file
changed.

## Source schedule

For static outer width `N`, `make_parallel_batch_program` chooses or receives:

```text
N   outer simultaneous games: 1,2,4,8,16,32,64
C   lane chunk:                1,2,4,8 and divides N
S   semantic capacity:         <= C
Kr  repair root chunk:         exactly 8
Ka  historical axis width:     1,2,4,8
Kp  historical pair width:     1 or 2; default 1
Kca current axis width:        <= S
Kcp current pair width:        <= S and <=2; default 1
```

One outer `lax.scan` consumes `[N/C, C, ...]`. Its per-iteration output is only
lane result/state leaves and compact counters. Literal plans, accepted-history
IR, factor values, Source relations, and current programs remain inside an S
group and never become scan carry or output.

### Chronology

The C-wide preparation stage computes requests, replay boundaries, retained
state validation/invalidation, and cheap source/frontier certificates. The
audited mask `execution_active & boundary.active & action_in_range` participates
before subset solving.

The scheduler forms four disjoint classes:

- ready: cache already covers the target, zero subset work;
- ordinary: one dynamic lane loop, one five-root homogeneous solve per lane;
- full: one dynamic lane loop, then a Kr=8 dynamic root-chunk loop; and
- invalid/inactive: zero subset solves and zero semantic compiler calls.

A full lane never enters `_fast_update`. An inactive repaired lane can still pay
the permitted cheap state/source classification, but it cannot increment an
ordinary/full/root/compiler counter. Full final-chunk root padding is sent to
the chronology component's one-past-end dropped scatter.

The large literal compilation is absent from the chronology batch result. It
is constructed later, exactly once for each chronology-exact semantic lane.

### Semantic and positive compaction

Each nonempty S group builds its first live plan/atomic value once, broadcasts
that already-built value only as static storage, and fills the remaining live
prefix through a dynamic `while_loop`. The loop bound is the live count, not S.
No plan, accepted-history interpreter, direct-context compiler, current writer,
current compactor, or current-program compiler is called for S padding.

The stored-row positive predicate is evaluated before factor construction. An
all-no-positive group enters no factor branch. A partially positive group:

1. compacts positive IDs;
2. builds factor IR exactly `positive_count` times;
3. routes only `factor_valid & root_evaluable` roots;
4. builds a 72-transition Source assembly only for each factor-valid live slot;
5. compacts an optional second Source query to its exact dynamic count; and
6. scatters only live results to original semantic slots.

The work masks are explicitly:

```text
empty = factor_valid & root_evaluable & rank == 0
axis  = factor_valid & root_evaluable & rank > 0 & scan_cost <= 512
pair  = factor_valid & root_evaluable & rank > 0 & scan_cost > 512
```

Pair roots retain fixed capacities 2, 8, 16, and 42. Axis and pair chunks are
homogeneous. Kp defaults to one; width two exists only as an unmeasured source
profile. Query-before-add Source order and stable-cut two-pass finalization are
unchanged from the frozen scalar algebra.

At the fixed axis threshold 512, pair-capacity 2 and 8 are not reachable
production routes: one descriptor contributes at most 48 scan units, so ranks
through 10 cannot exceed the threshold. Reachable pair-capacity evidence uses
rank 12/cost 513 for pair-16 and rank 42/cost 513 for pair-42. The corrected
route suite also places a low-cost rank-9 axis root beside the pair-42 root and
asserts distinct worklists and exact counters. Pair-2 and pair-8 remain
source-inspected kernel capacities, not claimed runtime-route executions.

### Current selected fold

Current compiler values are constructed in the same live-count loop. Valid
programs are partitioned into disjoint scalar, axis (`scan_cost<=320`), and pair
worklists. Scalar and pair work never enter an axis vmap. Axis and pair chunks
are homogeneous and drop final padding. Kcp defaults to one because its dense
pair workspace has not been measured safely at width two.

### Adoption and evidence

Every retained-state leaf is selected only under the final lane-valid bit.
Inactive and invalid lanes retain all incoming leaves. Failure bits use the
frozen serial ordering and catch-all rule.

`ParallelBatchResult.schedule_counts` exposes:

- ready, ordinary, full, ordinary-root, full-root, and full-Kr-chunk counts;
- semantic lanes/groups and plan/atomic/current compiler invocation counts;
- no-positive, positive, factor-IR, and Source-assembly counts;
- evaluable empty/axis and pair-rank root counts plus physical chunks;
- second Source passes; and
- current scalar/axis/pair lanes and physical chunks.

These are semantic schedule counters, not timing or proof that XLA eliminated
rejected branch workspaces.

## Authored evidence nodes

The smallest meaningful first node after independent source approval was:

```bash
uv run pytest prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_batch_v2_core.py::test_width_one_b0_matches_frozen_scalar[off] -q
```

The independently approved companion node was:

```bash
uv run pytest prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_batch_v2_core.py::test_width_one_b0_matches_frozen_scalar[on] -q
```

Do not run another JAX/pytest process concurrently. The source-only structural
file passed 7/7 in isolation without importing JAX or the candidate. The
two width-one B0 nodes, the width-one B1 protected node, and the width-two B0
independent-scalar node passed 1/1 each as recorded above. The additional
isolated scheduler nodes that have run are enumerated immediately below;
unmentioned runtime-memory, other-role compiler, and benchmark/timing gates
remain unrun.

The width-two B0 direct protected differentials under both static profiles,
the inactive-repair zero-work node, the mixed repaired/ordinary node, the
reachable pair-42/mixed-axis route nodes, the q0/qlate Kr-suffix extremes, the
current route matrix, all three Kr-suffix counts, both static B51/B71 profile
nodes, the positive-lane de-duplication node, the unpaired/rollback zero-work
node, the B0 generation-reset node, the corrected downstream-invalid
non-adoption node, the N=4 and N=8 all-live B0 differentials, both fixed-seed
campaign profiles, and the N=16 outer-scan compiler-count node have now run as
recorded above. The executed N=16 command was:

```bash
uv run pytest 'prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_batch_v2_core.py::test_width_sixteen_outer_scan_keeps_compiler_counts_equal_to_live_lanes' -q
```

It passed 1/1 and proves source-executed outer rolling and exact live-work
counters at this one larger width, not latency, runtime peak memory, or useful
concurrency. The separate corrected compile-only process adds the qualified
compiler-memory evidence recorded above; its compact recapture upgrades the
optimized-HLO structure verdict to pass for this coordinate. Neither process
executed the candidate.

| File | Authored gates |
| --- | --- |
| `test_parallel_batch_v2_source_contract.py` | outer scan, no retained batch, Kr loop, AST-checked absence of factor/assembly padding vmap, root_evaluable, public counters, size limits |
| `test_parallel_batch_v2_core.py` | N factories through 64, width-one scalar, both MCVP profiles, inactive repair, mixed repair/ordinary, N=2/4/8, rolled N=16 counts |
| `test_parallel_batch_v2_routes.py` | low-cost axis ranks 1/2/3/8/9/16/17/41/42, rank-12 costs 511/512/513 with reachable pair-16, reachable rank-42/cost-513 pair-42, mixed historical axis/pair-42, root_evaluable, assembly padding, current scalar/319/320/321/pair/180/181, current pair among axis |
| `test_parallel_batch_v2_deep.py` | one positive among no-positive, B51 one second pass, B71, q0/q25/q46, unpaired/rollback no-work, generation reset, downstream-invalid non-adoption, two-lane four-turn fixed-seed campaign |
| `test_parallel_batch_v2_protected.py` | direct protected B0 under both profiles and positive-history B1 |

Tests are deliberately split so each expensive authority/deep node can run in
its own process and comply with the repository's H-Group guardrail. A hash pin
does not count as executing an imported helper's other tests.

## Remaining gates

The pre-JAX source gates are complete:

1. the corrected routes, source contract, and document received an independent
   evidence rereview against the source-passing frozen runtime coordinate;
2. the hashes and deliberately narrowed pair-2/pair-8 claims matched; and
3. the import-free source contract passed 7/7, exit 0, in 0.37 s tool wall.

After source approval, but before performance claims:

1. execute any still-unrun authored correctness nodes one process at a time,
   smallest first, and broaden beyond the completed two-seed, four-turn
   fixed-seed campaign only when a wider correctness distribution is needed;
2. extend the aggregate N=16/off/B0 compiler-byte evidence to conditional
   branch buffer assignments and the remaining profiles/turn roles;
3. measure process/device peak and synchronization explicitly;
4. run whole-step warmed latency distributions at N and S separately; and
5. demonstrate useful simultaneous-game speedup, not merely batch parity.

The compact optimized-HLO recapture for N=16/C=8/S=2/off B0 is complete and
passed as recorded above. Its exact digest, instruction/site counts, complete
leading-shape census, legacy-marker checks, and dynamic-loop placement evidence
do not discharge any of the remaining runtime or other-coordinate gates.

The workflow-owned terminal authority/archive/reset operation remains outside
this semantic Module. A later integration test must prove atomic terminal reset
at that seam. The current checked-in production topology remains two-player,
five-card and is not supported by this five-player specialization.

## Disposition

This v2 graph closes the four decisive source counterexamples in the rejected
snapshot by construction, has an independent core-source pass, passed its
import-free source contract 7/7, and now has isolated scalar/protected B0,
positive B1, inactive/repair separation, synthetic pair-42 route evidence,
the recorded deep invariants—including the independently diagnosed and
corrected downstream-invalid non-adoption node—the fixed-seed four-turn
campaign under both profiles, N=4 and N=8 all-live scalar parity, and one N=16
rolled outer-scan count pass. The corrected compile-only N=16/off B0
diagnostic passed compiler memory, and its compact aggregate recapture passed
optimized-HLO structure at that coordinate. It has not yet shown a wider
randomized campaign distribution, other-profile and turn-role compiler
structure, runtime peak bounds, useful concurrency, or any dedicated warmed
parallel timing. Its disposition is
**CORE SOURCE PASS /
CORRECTED EVIDENCE STATIC PASS / ISOLATED JAX CORRECTNESS IN PROGRESS /
FIXED-SEED FOUR-TURN CAMPAIGN BOTH PROFILES PASS / N=16 COMPILER DIAGNOSTIC
PASS / N=16/OFF/B0 OPTIMIZED-HLO STRUCTURE PASS / RUNTIME MEMORY, OTHER-ROLE
COMPILER EVIDENCE, AND DEDICATED PARALLEL PERFORMANCE UNRUN**.
