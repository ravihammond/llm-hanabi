# Independent static rereview: integrated finalist parallel batch v2

Date: 2026-08-27 (Europe/London)

Review mode: source, shape, control-flow, complexity, standards, and authored-test
inspection only. I did not import a reviewed module and did not run Python,
JAX, pytest, lowering, HLO generation, the changed-size script, or a benchmark.

## 1. Decision

**Core source verdict: PASS TO BEGIN ISOLATED VALIDATION.**

**Evidence-suite verdict: REVISE before treating the complete authored test set
as architecture evidence.**

The corrected runtime graph closes all four decisive source counterexamples in
the prior review:

1. it classifies inactive, invalid, ready, ordinary, and full chronology lanes
   before subset solving;
2. it processes full suffixes in dynamic `Kr=8` chunks and never sends 73
   roots through one vmap;
3. it executes plan/atomic/current compilers and factor/Source assembly only
   for dynamic live counts, rather than for clipped semantic padding; and
4. it rolls outer games through one `C`-wide `lax.scan`, with plans and other
   large compiler values absent from scan carry and output.

I found no static counterexample to selected-result exactness, atomic retained
state adoption, unique live scatter, the intended `O(C) + O(S)` transient
source schedule, or the declared `N=1..64` shape construction. Historical and
current physical work is separated into homogeneous route-specific vmaps; no
ordinary/full, axis/pair, no-positive/positive, or one/two-pass conditional is
under a heterogeneous vmap.

This is permission to attempt the smallest validation node, not correctness or
performance evidence. Runtime JAX acceptance, protected differentials,
optimized HLO, branch buffer behavior, memory, useful concurrency, and warmed
latency all remain unproved.

Two authored-evidence defects should be corrected:

- a lexical source-contract assertion contains a literal patch-marker `+` and
  therefore cannot detect the prohibited spelling it purports to forbid; and
- the historical rank-edge tests exercise the axis route for every listed
  rank, not all four pair buckets claimed by the v2 document. At the fixed
  threshold 512, the rank-two and rank-eight pair routes are mathematically
  unreachable, so kernel-capacity evidence and reachable route evidence must
  be labelled separately.

Neither defect changes the frozen runtime source verdict. Both prevent an
unqualified claim that the current authored tests cover every architecture
gate.

## 2. Frozen coordinate

Every assigned artifact matched its requested SHA-256 before and after source
inspection.

### Runtime graph

| Artifact | SHA-256 |
| --- | --- |
| `parallel_batch_v2.py` | `c7f4c0787dea4f2693472d84305a6ede33295e95f4a9c3fc5af599d6090f6c79` |
| `parallel_batch_v2_common.py` | `393e6e0fe0c9e21040c16fa51382c3d45ce80c148672045caba46ab79d3d11ed` |
| `parallel_batch_v2_chronology.py` | `e782080c37ce1e82528eab6c7527997f15499786711be9e1177f1f56ff8f7ad7` |
| `parallel_batch_v2_history.py` | `48eff3b0e740361e18c1e87ed1ae7a8010fe95449b845c93788c3c0d850559bc` |
| `parallel_batch_v2_current.py` | `23dc8b1238d5f78789c5420171177841ea97f35d431178e3c10e22223630d4ae` |
| `parallel_batch_v2_semantics.py` | `f45cd64500fcc610d2d8cf7cff03286e09415897cd4bf5351400ff7adfc22769` |

The public module verifies this entire helper graph before loading it
(`parallel_batch_v2.py:22-81`). The common module separately binds the graph to
the frozen scalar and serial authorities (`parallel_batch_v2_common.py:20-70`):

| Authority | SHA-256 |
| --- | --- |
| frozen scalar `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| frozen serial `batch.py` | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` |

### Support, tests, and document

| Artifact | SHA-256 |
| --- | --- |
| `parallel_batch_v2_test_support.py` | `0a052dfcf5063939f7131fa5a834580be3aea6c316943f17c8035e2ee6d1c369` |
| `test_parallel_batch_v2_core.py` | `1fbedcef7ef21a1edefaae77149e5eb77831d5eb97c61914587ef17ed3638257` |
| `test_parallel_batch_v2_routes.py` | `af0ed92690bbc06bc0e42db2c4d61522eda2bb77d5666c29652e25446e758e46` |
| `test_parallel_batch_v2_deep.py` | `2c7e122c848ef0ae56e54337c38e0e8460642b45cbcf1387d4ebe389eb78fa80` |
| `test_parallel_batch_v2_protected.py` | `4314680cb421a50a541892ef03ada3c1df6236ca4fddf33f4a3fb454dd940270` |
| `test_parallel_batch_v2_source_contract.py` | `4a54c956d797cd0b3d29e4b3c3d8b55545e1fd3bfc9d3c0bcfaaf29e0f28c45f` |
| `PARALLEL_BATCH_V2.md` | `66173a57640b37303a7d0edb13b077703b51f3b65c4f4641a1ee3ef6696ffd65` |

The test support's transitive fixture hashes also matched: trusted fixture
`0c27a604...`, authority fixture `d5753b82...`, repair fixture `ac98d37e...`,
and backend-edge helper `5dfea131...`.

The comparison sources were the prior review
`0d7b235fa187e2cadd2d85c66bd8fa93aef382d6f6988cd167ecf54a147d4afe`
and batch architecture
`d8bf2cf0751b3cba0597324d45c1c84c858f1fc137d14d426a12932bc73c847a`.

## 3. Closure of the prior blocking findings

| Prior blocker | Corrected source | Disposition |
| --- | --- | --- |
| Retained batch ran ordinary work for all lanes, then 73-root replacement work | `schedule_chronology` preclassifies; `_run_ordinary` and `_run_full` have separate dynamic lane loops | **Closed** |
| Full repair vmapped all 73 roots | `_full_chunked` uses a dynamic root loop with a static eight-root slice | **Closed** |
| Factor IR and 72-transition assembly ran for all `S` padding slots | `_factor_values` and `_compile_assemblies` build the first known-live slot once and loop only to dynamic count | **Closed** |
| Plan/atomic/current compilers ran for semantic padding | `_materialize_group` and `prepare_current_batch` loop only to `live_count` | **Closed** |
| No outer `C` scan or width above eight | one `lax.scan` over `[N/C,C,...]`; factories declare 1,2,4,8,16,32,64 | **Closed by source** |
| Historical masks omitted `root_evaluable` | `_route_metadata` forms `evaluable = valid[:,None] & root_evaluable` before empty/axis/pair masks | **Closed** |
| Route/compiler counters were discarded | `ScheduleCounts` is emitted and summed over semantic groups, chronology, chunks, and scan iterations | **Closed** |
| Architecture tests were too narrow | broad new core/route/deep/protected suites exist | **Partially closed; gaps in section 9** |

## 4. Static shape and outer-scan trace

For public width `N`, the factory permits `N in {1,2,4,8,16,32,64}`. `C` is
one of 1,2,4,8 and must divide `N`; `S<=C`; `Kr=8`; axis widths are fixed small
values; and pair widths are one or two (`parallel_batch_v2.py:329-390`). The
default wider profile is `C=8,S=2`, so `N=16/32/64` produces 2/4/8 scan
iterations rather than widening a heavy kernel.

`_chunk_tree` reshapes every persistent input leaf to `[N/C,C,...]`
(`parallel_batch_v2.py:184-190`). `_evaluate_parallel_batch` passes those
arrays to exactly one `jax.lax.scan` at lines 258-284. Its carry is a scalar
token. The per-iteration output is `_ChunkOutput`, which contains only:

- compact lane result and stage fields;
- the proposed/adopted retained state;
- one downstream-slot count; and
- scalar schedule counters.

Literal plans, accepted-history values, factor IR, reduced relation words,
Source accumulators, current plans, and fold programs are local to the scan
body and are not scan carry or output. The output retained state and original
archives still scale with `N`, as the architecture permits. The source
transient envelope is therefore `O(C)` for preparation/chronology plus `O(S)`
for semantic compiler values and fixed route workspaces, independent of outer
`N`.

`_flatten_tree` restores `[N,...]`; route counters are summed along the scan
axis; and `next_carry.lanes` deliberately keeps the pre-transition archive
(`parallel_batch_v2.py:285-325`). There is no surrounding vmap of the frozen
scalar selected callable.

This trace does not prove that XLA preserves a rolled scan or desired buffer
reuse. Optimized HLO and buffer assignment remain mandatory.

## 5. Chronology trace

### 5.1 Classification before physical work

The C-wide vectorized phase prepares retained state, validates action range and
boundary activity, applies `execution_active`, checks topology and cached-row
certificates, computes backlog/rebuild reasons, and checks ordinary/full source
certificates (`parallel_batch_v2_chronology.py:38-117`). Its masks are:

```text
requested = execution_active & boundary.active & action_in_range
ready     = requested & base_valid & ~force_full & backlog <= 0
ordinary  = requested & base_valid & ~force_full & backlog > 0 & fast_source
full      = requested & base_valid &  force_full & full_source
scheduled = ready | ordinary | full
```

`force_full` is generation reset, an authenticated rebuild marker, or backlog
greater than five. These classes are disjoint. An inactive, action-invalid,
protocol-invalid, unsupported-topology, malformed-source, or malformed-cache
lane performs no subset solve and never reaches semantic compilation. A ready
lane performs no subset solve.

This deliberately differs from the rejected retained batch's speculative
schedule. It preserves fail-closed selected semantics; invalid-lane schedule
diagnostics need not pretend that a rejected full solve ran.

### 5.2 Ordinary and full worklists

`_run_ordinary` compacts ordinary IDs with fixed-capacity `nonzero`, iterates
only to their dynamic count, and invokes the reviewed `_fast_update` once per
live lane (`parallel_batch_v2_chronology.py:126-152`). `_fast_update` is the
homogeneous five-root subset-DP route; a lane already classified full cannot
enter it.

`_run_full` separately compacts full IDs and visits them sequentially
(`parallel_batch_v2_chronology.py:206-232`). For one lane, `_full_chunked`:

- computes the exact missing suffix `[cached_through+1,target]`;
- advances a dynamic offset by eight;
- invokes one width-eight homogeneous subset solver per iteration;
- counts only selected live roots;
- sends final-chunk padding through retained `_store_rows`, whose target for
  false-selected roots is the one-past-end root with `mode="drop"`; and
- clears the rebuild marker only in the proposed state.

The largest suffix therefore uses ten `Kr=8` iterations, never one 73-root
vmap. Ordinary and full routes cannot both run for one lane.

Exact scheduled lanes alone refresh global witnesses. Cache completeness and
scheduled exactness are reconjoined before downstream selection
(`parallel_batch_v2_chronology.py:235-325`). The large literal compilation is
not part of `ChronologyBatch`; `materialize_lane` builds it only later for one
live semantic lane.

### 5.3 Chronology counters

Ready, ordinary, and full lanes; live ordinary/full roots; and full root chunks
are all emitted (`parallel_batch_v2_chronology.py:310-322`). For performance
interpretation, `chronology_ordinary_roots` and `chronology_full_roots` are live
rows, while physical padded capacity is inferable as `5 * ordinary_lanes` and
`8 * full_root_chunks`. The v2 document should keep that distinction explicit.

## 6. Semantic, historical, and Source trace

### 6.1 Live-only plan and atomic construction

`run_compacted_semantics` compacts chronology-exact lane IDs, rolls S-wide
groups with a dynamic while loop, and drops final-group padding on scatter
(`parallel_batch_v2_semantics.py:171-228`). Every entered group has at least one
live slot.

`_materialize_group` builds the first known-live literal plan/atomic value once,
broadcasts that already-built value only as static storage, and fills slots
1..`live_count-1` in a dynamic loop (`parallel_batch_v2_semantics.py:42-83`).
It never calls the plan compiler, accepted interpreter, or direct-context
compiler for semantic padding. Plans remain bounded by S-shaped storage.

### 6.2 No-positive and positive work

`resolve_history_batch` constructs exact cheap empty-history guards for live
semantic slots and computes the reviewed stored-row positive predicate before
factor construction (`parallel_batch_v2_history.py:475-530`). One scalar
`lax.cond(any(positive))` owns the entire factor branch. An all-no-positive
group has no runtime factor build, physical backend worklist, or Source
assembly scan at source control-flow level.

Inside a positive group:

1. positive IDs are compacted;
2. `_factor_values` invokes the factor adapter exactly `positive_count` times;
3. factor status and root routes are derived;
4. `_compile_assemblies` invokes a scalar conditional for exactly the compact
   positive prefix, and the 72-transition assembly runs only for factor-valid
   slots; and
5. results scatter only to unique live positive IDs.

Clipped padding supplies only static storage. It is not visited by the dynamic
factor or assembly loops. A factor-invalid positive lane enters neither
physical backend; its assembly conditional selects the canonical empty invalid
compilation.

### 6.3 Root masks and homogeneous physical buckets

For `S` semantic slots, descriptor arrays remain `[S,72,42]` and masks
`[S,72,42,4]`. Flattened work capacity is exactly `S*72`. `_route_metadata`
derives rank and four-axis smaller-side scan cost, then forms:

```text
evaluable = factor_valid & slot_live & root_evaluable
empty     = evaluable & rank == 0
axis      = evaluable & rank > 0 & scan_cost <= 512
pair      = evaluable & rank > 0 & scan_cost > 512
```

These masks are disjoint and exhaustive over factor-valid evaluable roots
(`parallel_batch_v2_history.py:165-187`). `factorized_history_status` supplies
the capacity, canonical descriptor, Source metadata, root-prefix, and private
producer certificates before `valid` becomes true. `_evaluate_root` retains a
second semantic `root_evaluable` gate during Source assembly.

Axis IDs are processed in dynamic Ka chunks. Pair IDs are split into fixed
rank-capacity masks 2, 8, 16, and 42 and processed in dynamic Kp chunks
(`parallel_batch_v2_history.py:212-252`). Every vmap contains one homogeneous
kernel. Live work IDs come from one Boolean mask and are unique. Padding is
computed at most `K-1` times and scatters to `(lane=S,root=72)` with
`mode="drop"`.

There is an important reachability qualification at the frozen threshold. One
descriptor contributes at most `4*12=48` scan units, so ranks 1-10 have maximum
scan cost 480 and can never satisfy `scan_cost>512`. Therefore:

- pair-capacity 2 and 8 are unreachable in this fixed profile;
- pair-capacity 16 is reachable only for ranks 11-16; and
- pair-capacity 42 is reachable for ranks 17-42.

The four masks are still source-correct and exhaustive. Tests must not describe
axis-routed low-rank examples as executions of all four pair routes.

### 6.4 Source chronology and fixed point

`_assemble` visits exactly 72 transitions. At each transition it queries the
played-card response and evaluates the root before adding that transition's
Source (`parallel_batch_v2_history.py:255-296`). The reduced relations are
exactly:

```text
focus = FOCUSED & ~(FINESSE | TWO_SAVE)
good  = GOOD_TOUCH
source = TWO_SAVE | SOURCE_ORDINARY
```

Pass zero is the empty-cut result assembled in that scan. The optional second
pass is selected by `valid & fit0 & any(disabled1)`, compacted, and visited by a
dynamic scalar loop (`parallel_batch_v2_history.py:345-371`). Finalization
requires both fit bits, unchanged capacity, and exact disabled-cut stability.
There is no third pass. A zero-second-pass group has zero query-loop iterations
at source level; HLO is still required to inspect branch workspace.

## 7. Current route trace

`prepare_current_batch` builds current writers, selected compaction, and the
private current program for exactly the dynamic live semantic count
(`parallel_batch_v2_current.py:63-129`). The program is derived from the
same-call literal plan, direct context, final Mistaken cut, selected action, and
ONTIC frame. Its validity includes context canonicality, exact frame identity,
the integrated complete-capacity certificate, and the private program
certificate.

`classify_current` forms:

```text
valid  = slot_live & program_valid
scalar = valid & rectangle_count == 0
axis   = valid & rectangle_count > 0 & scan_cost <= 320
pair   = valid & rectangle_count > 0 & scan_cost > 320
```

The masks are disjoint and exhaustive over valid programs. Count 181 fails the
private program certificate and enters no route. Scalar lanes run through a
dynamic lane loop; axis and pair IDs run through separate homogeneous chunk
vmaps. Kcp defaults to one; optional width-two padding is bounded to one peer
and drops through the one-past-end sentinel. No scalar/axis/pair conditional is
inside a vmap (`parallel_batch_v2_current.py:132-275`).

## 8. Adoption, failure propagation, and counters

The final lane-valid bit is chronology scheduled/exact conjoined with the
complete downstream fold validity. The integrated current `complete` premise
already includes chronology protocol/exactness, accepted completeness,
Mistaken capacity/validity, current completeness, selected compaction, action
range, and the all-false certificate. The private current program and fold add
context/frame/program/backend validity.

Every retained-state leaf is selected only under this final valid bit via the
frozen serial atomic selector (`parallel_batch_v2.py:139-155`). Invalid and
inactive lanes retain every incoming state leaf. Their proof outputs are false;
inactive failure bits remain zero. The frozen ordered failure-bit routine adds
a catch-all for every active invalid lane that lacks a named earlier failure
(`parallel_batch_v2.py:143-176`).

All requested public schedule evidence is retained in `ScheduleCounts`:

- chronology ready/ordinary/full lanes, live roots, and Kr chunks;
- semantic groups, lanes, and literal/atomic/current compiler calls;
- no-positive/positive lanes, factor builds, and Source assemblies;
- evaluable empty/axis roots and every fixed pair-rank bucket;
- axis/pair chunks and second Source passes; and
- current scalar/axis/pair lanes and chunks.

Counts are added per semantic group, combined with chronology per lane chunk,
and summed across the outer scan. I found no declared counter left at its zero
identity accidentally.

## 9. Authored test review

### 9.1 Useful coverage already authored

The unrun suite contains meaningful gates:

- width-one scalar equality under both MCVP profiles;
- inactive repair with zero chronology/compiler counts;
- one q46 repair beside an ordinary lane, with no speculative ordinary work;
- live widths 2/4/8 and a direct rolled N=16 call;
- historical ranks and scan thresholds, root-evaluable masking, and assembly
  padding counts;
- current scalar/319/320/321/pair/180/181 cases and pair beside axis;
- one positive lane beside a no-positive lane;
- B51 two-pass and B71 maximum-history scalar comparisons under both profiles;
- q0/q25/q46 repairs, unpaired state, rollback, generation reset, downstream
  invalid non-adoption, and a four-turn two-game retained-state campaign; and
- direct protected B0 comparison under both profiles plus B1 MCVP-off.

### 9.2 Finding A: historical pair-bucket claim is overstated

`test_historical_rank_edges_match_scalar_streaming` constructs ranks
1/2/3/8/9/16/17/41/42 with `scan_cost=None`, then explicitly requires
`history_axis_roots == 1` for every case
(`test_parallel_batch_v2_routes.py:37-52`). Those fixtures have scan cost
`2 + 4*(rank-1)`, at most 166, so none enters a pair route.

Only the rank-12/cost-513 threshold case reaches pair-capacity 16
(`test_parallel_batch_v2_routes.py:54-68`). There is no reachable
pair-capacity-42 route test and no historical pair lane beside an axis peer.
Pair-capacity 2 and 8 cannot be route-tested at threshold 512 because they are
unreachable by the exact 48-per-rank bound.

Required correction:

- add reachable pair16 and pair42 route cases, including one mixed axis/pair
  semantic group and exact counter assertions;
- if capacities 2 and 8 are tested directly, label them fixed-kernel algebra
  tests rather than production route tests; and
- revise `PARALLEL_BATCH_V2.md:157` so it does not claim all rank values are
  pair-bucket executions.

This is an evidence-labelling defect, not a runtime route counterexample.

### 9.3 Finding B: one source-contract assertion cannot match

`test_parallel_batch_v2_source_contract.py:70` looks for this literal text:

```text
jax.vmap(\n+        integrated.historical_adapter._factorized
```

The `+` is a patch marker accidentally embedded in the string. A prohibited
direct vmap without that plus would not fail the assertion. Manual inspection
confirmed that no such vmap exists in the frozen history source, so the runtime
passes; the test itself must remove the plus or, preferably, inspect the AST
call target rather than rely on formatting-sensitive text.

The source-contract file is intentionally lexical elsewhere too. It proves
hashes, selected spellings, and size limits; it cannot prove call-graph or
runtime work exclusion by itself.

### 9.4 Remaining architecture gates

The following are still absent or partial and must remain future gates rather
than inferred from imported helper hashes:

- N=32 and N=64 only construct a lazy jitted callable; `jax.jit(...)` does not
  trace until call. N=16 is the only executed wider authored node.
- There is no explicit backlog-greater-than-five or Source-prefix-change batch
  differential distinct from Grounded Repair.
- There is no historical pair42 route or mixed historical pair/axis group.
- The two-pass B51 lane is paired with a no-positive lane, not a positive
  one-pass peer.
- The v2-specific current tests do not execute all nine classifiers and both
  Source-off/on variants; importing and hash-pinning the backend-edge helper
  does not execute its other test nodes.
- Direct protected positive-history comparison is only MCVP-off; deeper
  MCVP-on cases compare to the frozen scalar authority.
- The sequential campaign covers four calls and does not reach terminal reset.
  Workflow-owned atomic terminal authority/archive/retained reset remains
  outside this Module and needs later integration evidence.
- No optimized HLO, compiler memory, process/device peak, synchronization,
  warmed latency distribution, or useful-concurrency test has run.

These gaps do not make the width-one B0 validation unsafe. They block final
architecture, performance, and promotion claims.

## 10. JAX control-flow audit

| Site | Static source behavior | Disposition |
| --- | --- | --- |
| outer games | one `lax.scan` over `[N/C,C,...]` | **Pass by source; inspect optimized HLO** |
| request/preparation | homogeneous C-wide vmap | **Pass** |
| chronology ordinary/full | separate dynamic lane loops | **Pass** |
| ordinary roots | one fixed five-root homogeneous solve per ordinary lane | **Pass** |
| full roots | one dynamic Kr=8 chunk loop per full lane | **Pass** |
| semantic groups | dynamic S-group loop; plans local to body | **Pass** |
| plan/atomic/current build | first live build plus loop to live count | **Pass** |
| all-no-positive | scalar `cond(any(positive))` guards factor branch | **Pass by source; inspect branch buffers** |
| factor IR | loop to exact positive count | **Pass** |
| Source assembly | per-positive scalar cond; scan only factor-valid | **Pass by source; inspect branch buffers** |
| historical axis | homogeneous Ka vmap with at most Ka-1 padding | **Pass** |
| historical pair | separate fixed-rank homogeneous Kp vmaps | **Pass** |
| Source pass one | dynamic compact lane loop | **Pass** |
| current scalar | dynamic live lane loop | **Pass** |
| current axis/pair | separate homogeneous Kca/Kcp vmaps | **Pass** |
| all padded scatter | one-past-end destination with `mode="drop"` | **Pass** |
| final state | tree-wide select under final valid bit | **Pass** |

Every `lax.cond` branch is still traced into the executable. Static source can
prove the intended runtime predicate and loop count, but not that XLA avoids
reserving both branch workspaces or transforming the loops undesirably.

## 11. Standards and size axis

No hard repository-standard violation was found in the frozen runtime graph.
The code is research-only and remains outside protected production paths. New
functions have descriptive names and docstrings, and non-obvious worklist,
padding, and certificate logic is documented. The split into chronology,
history, current, semantics, and common modules avoids a new monolith.

Static physical line counts are:

| File | Lines | Largest callable by inspected source span |
| --- | ---: | ---: |
| `parallel_batch_v2.py` | 408 | 93 (`_evaluate_parallel_batch`) |
| `parallel_batch_v2_common.py` | 286 | under 20 |
| `parallel_batch_v2_chronology.py` | 338 | 64 (`schedule_chronology`) |
| `parallel_batch_v2_history.py` | 530 | 46 (`_resolve_positive`) |
| `parallel_batch_v2_current.py` | 275 | 54 (`classify_current`) |
| `parallel_batch_v2_semantics.py` | 228 | 55 (`group_semantics`) |

The support/test files are 197, 136, 186, 289, 55, and 139 lines. Every file
is below 1,000 physical lines. Every inspected callable is below 100 physical
lines; nested callables are contained inside already sub-100-line parents.
The official Python changed-size checker was not run because this assignment
was explicitly static-only.

The repeated hash-loader shape in the public module, common module, and test
support is a possible duplicated-code smell, but here it protects three
different ownership boundaries and is not a hard standards finding.

## 12. Smallest safe next nodes

The import-free candidate-source gate is resource-safe:

```text
uv run pytest prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_batch_v2_source_contract.py -q
```

It imports only standard-library source-inspection modules (the root pytest
bootstrap also imports only `pathlib` and `sys`), not the candidate or JAX.
Fix the literal `+` first; otherwise a pass would leave a known blind spot.
This gate is structural evidence only.

After that test-only correction and hash refreeze, the smallest meaningful JAX
node is statically safe to attempt in one isolated process:

```text
uv run pytest prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_batch_v2_core.py::test_width_one_b0_matches_frozen_scalar[off] -q
```

It uses `N=C=S=Ka=Kca=Kp=Kcp=1`, MCVP off, one B0 authority lane, and compares
the complete shared semantic/stage/state surface to the frozen scalar. It is
the minimum-memory complete schedule and does not involve protected evaluation.
Use no concurrent JAX process and supervise it with an external timeout and
resource collection. A successful run would establish only this one
coordinate; it would not validate width two, MCVP on, repair, pair routes, HLO,
memory, or latency.

## 13. Final disposition

The corrected runtime is a credible implementation of the source-exact static
batch architecture and is no longer blocked from execution by the four source
counterexamples in the prior review. Its disposition is:

**SOURCE PASS / VALIDATION CANDIDATE / NO PERFORMANCE CLAIM.**

Correct the two evidence-suite defects, refreeze their hashes, then begin with
the import-free source contract and width-one B0 MCVP-off node. Final approval
still requires the full semantic campaigns, reachable bucket mixtures,
protected differentials, HLO/buffer audit, memory evidence, and whole-step
warmed concurrency/latency results.
