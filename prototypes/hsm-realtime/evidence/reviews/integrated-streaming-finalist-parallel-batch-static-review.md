# Independent static review: integrated finalist parallel batch

Date: 2026-08-27 (Europe/London)

Review mode: source, shape, control-flow, and complexity inspection only. I did
not import either reviewed file and did not run Python, JAX, pytest, lowering,
HLO generation, or a benchmark while producing this review.

## 1. Decision

**Overall verdict: REVISE. Do not use this snapshot as implementation evidence
for the source-exact batch architecture or as parallel-performance evidence.**

The historical and current *semantic algebra* is promising and conditionally
passes static comparison with the frozen scalar authorities. In particular:

- the four historical pair-rank buckets have the right inclusive boundaries;
- the axis and pair kernels are homogeneous at their `vmap` sites;
- the historical Source scan queries a play before adding that transition's
  Source;
- the optional second Source query uses a dynamic scalar device loop and checks
  the stable cut;
- the current scalar, axis, pair, and invalid masks are disjoint and exhaustive
  over current-program-valid lanes;
- every padded result scatter uses an out-of-range destination; and
- final validity atomically controls every retained-state leaf.

Those properties do not close the batch design. Four source counterexamples are
blocking:

1. The candidate delegates chronology to the old retained batch. That batch
   unconditionally vmaps the five-root ordinary solver across every lane,
   including exceptional, invalid-action, and execution-inactive lanes, before
   running a full replacement. Its full replacement vmaps all 73 roots at once,
   not `Kr=8`, and an exceptional lane therefore pays both ordinary and full
   work.
2. The candidate compacts positive indexes but not positive computation. When a
   semantic group is partially full, the sentinel is clipped to a real lane and
   `_factorized_from_atomic_inputs` is vmapped across the complete static group.
   Padded slots duplicate factor-IR construction and a 72-transition compilation
   scan. This directly violates the architecture's positive-only IR gate.
3. The same partial-group issue exists before that branch: `_atomic_inputs`,
   current writer/compaction, and current-program construction are vmapped over
   every static semantic slot, including padding. Output masking prevents a
   result collision, but it does not suppress this work.
4. There is no outer lane-chunk `lax.scan`, no `C` configuration, no `Kr`
   chronology root chunk, and no width beyond eight. The large literal
   compilation is still produced across the complete outer width by retained
   chronology before semantic compaction. The required `O(C) + O(S)` schedule
   independent of outer `N` is therefore not implemented.

The existing tests compare useful narrow outputs, but they cannot detect these
source-level work counterexamples and omit most architecture evidence gates.
No warmed latency, memory, useful concurrency, or rejected-branch claim follows
from this snapshot.

## 2. Frozen review coordinate

The assigned files matched their requested hashes before inspection:

| Artifact | SHA-256 |
| --- | --- |
| `integrated-streaming-finalist/parallel_batch.py` | `1623d9884a80b6724b3a3dbf4c54b8d4ae62cf0da528809419d712c385b049e2` |
| `integrated-streaming-finalist/test_parallel_batch.py` | `663a17f6720beb6bfc8c166c476992ea4ad9c1f31586b4b837cb9befec74bb88` |
| `evidence/design/integrated-batch-architecture.md` | `d8bf2cf0751b3cba0597324d45c1c84c858f1fc137d14d426a12932bc73c847a` |
| frozen scalar `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| frozen serial-reference `batch.py` | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` |

The following independent reviews were used as conditional component
authorities, not as approval of this new composition:

| Review | SHA-256 |
| --- | --- |
| integrated finalist static review | `2d4dc50bd5947ce5504fe9a280599ea84861873761e9cd3afb8b6601f3463be3` |
| retained chronology rereview | `4c500dee61b5184730f1746486e644b42668253bc7f0c9a6dfa58cb90f655148` |
| historical derived streaming review | `4574fca0f9915f4106db65eafd870c017e91d179f4e956937d862f836574590e` |
| final streaming classifier rereview | `cf99f6d97dba955d9a83e0fcd7f9c6c0cc5ebfca89bfb739f4bdedc5ddd18435` |

The runtime module directly verifies the serial and scalar hashes at
`parallel_batch.py:23-47`. The serial module in turn owns the scalar load, and
the scalar module verifies its transitive component hashes. The test also pins
the parallel, serial, scalar, trusted-fixture, and backend-edge helper files at
`test_parallel_batch.py:15-48`. This is an adequate accidental-drift chain for
the isolated prototype. It is not adversarial module authentication, which is
outside the declared internal contract.

## 3. Public seam and static profiles

The public factory has several sound properties:

- `mcvp_enabled` is one static Python Boolean and is closed over by the returned
  JIT program (`parallel_batch.py:926-957`).
- The dynamic call accepts only carry, selected-action IDs, and an active mask;
  it exposes no prepared plan, Source graph, physical base, or certificate.
- The configured and actual outer widths must agree
  (`parallel_batch.py:827-833`).
- Semantic, historical-axis, and current-axis widths are statically validated
  and cannot exceed outer or semantic width (`parallel_batch.py:901-923`).
- The selected Module is called directly; it does not wrap the frozen scalar
  selected callable in a new outer `vmap`.

The profile is nevertheless incomplete relative to architecture sections 3,
5, and 14. `_SUPPORTED_WIDTHS` is only `(1, 2, 4, 8)`
(`parallel_batch.py:32`), and the factory has no lane chunk `C`, repair root
width `Kr`, historical pair width `Kp`, or current pair width `Kcp`. Pair widths
of one are a valid initial choice, but the absent `C` and `Kr` correspond to
missing mechanisms rather than merely fixed defaults. There is also no compiled
path for the architecture's `N=16+` profile.

For `N<=8`, choosing `C=N` could make the missing outer scan a one-iteration
optimization in principle. This implementation does not establish that
equivalence because retained chronology still materializes outer-width plans
and a full repair still batches 73 roots. It must not be described as the
general rolled architecture.

## 4. Stage-by-stage trace

### 4.1 Request, chronology, and selection

Requests and prepared boundaries are vmapped across the complete outer width at
`parallel_batch.py:835-840`. The call then invokes
`compile_chronological_knowledge_retained_batch` for every lane at lines
841-843. Only *after it returns* are `action_valid` and `scheduled` formed at
lines 844-854.

The frozen retained batch does the following:

1. vmaps state preparation and fast eligibility;
2. computes the exceptional mask;
3. unconditionally vmaps `_fast_update` over every lane;
4. if any lane is exceptional, scalar-maps full replacement slots; and
5. vmaps `_finish_update`, which builds every lane's literal compilation.

Those operations are visible at
`chronology_retained.py:823-855`. `_fast_update` solves five roots at
`chronology_retained.py:625-645`. `_full_subset_update` forms all 73 roots and
passes them together to `_solve_subset_batch` at lines 664-685; that solver
vmaps the width-eight physical kernel over the complete supplied root axis at
lines 229-247.

This preserves the retained component's conditional semantic theorem, but it
does not implement architecture sections 6.1-6.3:

- inactive is not a pre-chronology class;
- an invalid selected action is not a pre-chronology class;
- full lanes run speculative ordinary work;
- a full lane has a 73-root homogeneous vmap rather than ten `Kr=8` chunks; and
- plans are materialized for all `N`, not only compact semantic groups of `S`.

An inactive malformed or repaired lane can therefore trigger full chronology
even though `valid` will later be false and its proposed state will be dropped.
This is a source counterexample; no HLO inference is needed.

### 4.2 Semantic compaction and padded groups

`_run_compacted_semantics` correctly obtains unique selected IDs and ultimately
scatters with the out-of-range sentinel (`parallel_batch.py:763-811`). It rolls
groups with a dynamic `while_loop`, so it does not run extra whole groups after
`count` is exhausted.

The last partially full group is not computationally masked. `_tree_gather`
clips its out-of-range ID to a real lane (`parallel_batch.py:108-114`).
`_group_semantics` then unconditionally vmaps `_atomic_inputs` across all `S`
slots at lines 699-701. `_atomic_inputs` constructs accepted history, the direct
ONTIC context, played-card evidence, and the coordinate certificate. Thus a
single live lane at `S=8` performs that compilation eight times, with seven
copies sourced from the clipped padding lane.

The same group calls `_current_stage` over all slots. That function vmaps the
current writer and selected compaction at lines 669-671, then vmaps capacity
gates and `_compile_private_current_program` at lines 675-684. `live` makes the
result invalid for padding, but those computations have already happened.

This does not create a result or scatter error. It is a work and memory defect.
Architecture section 5 says semantic groups construct the plan and current
values for semantic lanes, and section 11 permits small homogeneous vmaps; it
does not authorize duplicating large compiler work for padding. At minimum,
padding needs a scalar per-slot condition or a schedule whose measured static
padding cost is explicitly accepted. The positive-only factor gate below is
stricter and must not execute padding at all.

### 4.3 No-positive gate and positive compaction

The top-level no-positive control is source-correct. `_resolve_history_batch`
first constructs the exact cheap empty result and computes the reviewed
stored-row positive predicate at `parallel_batch.py:507-513`. A scalar
`lax.cond(any(positive))` owns the whole positive branch at lines 519-526. An
all-no-positive group therefore has no runtime factor-IR or backend call at
source control-flow level.

The positive branch is not actually compact in computation:

```text
slots          = nonzero(positive, size=S, fill_value=S)
compact_atomic = gather-with-clip(atomic, slots)
values         = vmap(_factorized_from_atomic_inputs)(compact_atomic)
```

This is `parallel_batch.py:480-503`. Every padded sentinel becomes lane `S-1`
in `_tree_gather`, and the factor adapter is executed for all `S` gathered
values. `_compile_historical` then vmaps `_assemble_compilation` over all `S`
slots (`parallel_batch.py:397-406`); `_assemble_compilation` always performs a
72-transition Source scan (`parallel_batch.py:352-394`), even when its
`valid_input` is false. Only its returned fields are zeroed.

Consequently one positive lane in an eight-slot group constructs eight factor
IRs and runs eight assembly scans. This contradicts architecture section 7:
"Factor IR construction is run only for [positive lane] IDs." It also weakens
the intended causal remedy for the previously measured heterogeneous-vmap
failure. This is the specific counterexample:

```text
S = 8
positive = [true, false, false, false, false, false, false, false]

factor IR builds       = 8, required 1
assembly scans         = 8, required 1
live backend worklists = 1 lane (correctly masked later)
```

### 4.4 Historical work masks, counts, and rank buckets

Within a factor-valid live lane, rank and scan cost are computed exactly as the
frozen hybrid component: descriptor count and the four-axis smaller-side
population sum (`parallel_batch.py:279-298`). The backend masks are:

```text
live = factor_status_valid & lane_live & rank > 0
axis = live & scan_cost <= 512
pair = live & scan_cost > 512
```

These masks are disjoint. Ranks are bounded by the static 42-row descriptor
shape, and pair work is divided as follows:

| Mask | Static pair kernel |
| --- | ---: |
| `pair & rank <= 2` | 2 |
| `pair & 2 < rank <= 8` | 8 |
| `pair & 8 < rank <= 16` | 16 |
| `pair & rank > 16` | 42 |

Because `pair` already requires `rank>0`, these are exactly 1-2, 3-8, 9-16,
and 17-42 (`parallel_batch.py:325-349`). Each pair bucket is visited by a
dynamic scalar `while_loop`, so a rank-two item is not vmapped through the
8/16/42 joins. This **passes** the rank-dispatch source requirement.

Axis IDs are compacted and visited in chunks of static `history_axis_width`
(`parallel_batch.py:213-241`). At most the final chunk's `Ka-1` padding items
execute an axis kernel, and `_scatter_root_updates` maps every false-live item
to `(lane=S, root=72)` with `mode="drop"`. Live work IDs are unique. Pair work
is sequential and has no padding execution. These scatter properties pass.

The architecture's masks also include `root_evaluable`; this implementation's
backend masks do not. Authentic same-call adapter output appears to place
descriptors only on valid historical roots, and `_evaluate_root` separately
gates final proof by `root_evaluable`, so I found no Follow/Violation
counterexample under the trusted private producer. Nevertheless, the scheduler
does not express the architecture's declared disjoint/exhaustive masks:

```text
required live = lane_positive_valid & root_evaluable & rank > 0
actual live   = lane_positive_valid & rank > 0
```

`factorized_history_status` does not itself state the missing implication
`descriptor_valid -> root_evaluable`. Add `values.root_evaluable` to the empty,
axis, and pair route masks, or add and independently review an explicit producer
certificate. Otherwise malformed internal IR can consume backend work for a
non-evaluable root, and route counters do not mean what the architecture says.

Rank-zero roots correctly skip both physical backends. Their scalar channels
and Source chronology are still evaluated during assembly, which is necessary.
`axis_backend_selected` deliberately retains the frozen component's rank-zero
metadata convention and is not used as a work mask.

The internal `_RouteCounts` aggregates total history axis and pair roots, but it
does not retain per-rank-bucket counts, and `_evaluate_parallel_batch` discards
the entire count value at line 855. The public result therefore cannot audit
historical route occupancy, rank buckets, or second-pass count during an
end-to-end run. Per-lane current backend IDs remain visible, but they are not a
substitute for historical schedule evidence.

### 4.5 Source query, insertion, and optional second pass

`_assemble_compilation` preserves the reviewed chronological order. For each
transition it calls `_play_response`, evaluates the root using that response,
and only then calls `_add_source_after_query`
(`parallel_batch.py:360-377`). The empty cut has the required leading cut axis.
The three retained relations are exactly:

- `Focused & ~(Finesse | TwoSave)`;
- `GoodTouch`; and
- `TwoSave | SourceOrdinary`.

This matches the frozen streaming reduction (`parallel_batch.py:160-172`).

Pass zero comes from the assembled compilation. `_finalize` derives
`disabled1`; `run_second = valid & fit0 & any(disabled1)`; and
`_run_second_queries` visits exactly `sum(run_second)` compact lane IDs through
a scalar device loop (`parallel_batch.py:409-477`). A zero-second-pass group has
zero loop iterations. Finalization then requires both fit bits, unchanged
capacity, and exact disabled-cut stability before proving Mistaken Actions. No
third pass is introduced. This source trace conditionally **passes** the frozen
Source and Mistaken semantics.

As with every `lax.cond`/`while_loop` claim here, optimized HLO is still needed
to determine physical branch workspace and realized execution. The source does
establish a zero dynamic second-query iteration count; it does not establish
zero compiled code or reserved buffer space.

### 4.6 Current scalar, axis, and pair buckets

The private current program is compiled from the same compact plan, direct
context, ONTIC frame, selected action, and complete bit
(`parallel_batch.py:529-545`). The masks at lines 604-642 are:

```text
scalar  = valid & rectangle_count == 0
axis    = valid & rectangle_count > 0 & scan_cost <= 320
pair    = valid & rectangle_count > 0 & not axis
invalid = not valid
```

For `valid=true`, pair is exactly `rectangle_count>0 & scan_cost>320`.
The masks are disjoint and exhaustive. A count over 180 makes the compiled
program invalid and does not enter a backend. Scalar work uses no physical mask.
Axis IDs run in static chunks of `current_axis_width`, with only final-chunk
padding and dropped scatter. Pair IDs run sequentially, so the 180-row dense
join is not replicated across peers. No `vmap` contains a current
scalar/axis/pair conditional. This source route conditionally **passes**.

The implementation still vmaps `_scalar_fold` over all semantic slots at lines
615-620. That fold is cheap and its outputs are masked, but it is not a compact
scalar worklist. More importantly, current program construction was already
vmapped over padded slots as described in section 4.2.

### 4.7 Result scatter, failure bits, and retained-state adoption

All candidate-local scatter helpers send false-live padding to a one-past-end
destination with `mode="drop"` (`parallel_batch.py:128-135`, 195-210). Live
lane/root IDs originate in fixed-capacity `nonzero` results and are unique, so I
found no alias to lane zero, root zero, or another live result.

The complete lane result is valid only under:

```text
execution_active
& action_valid
& chronology.protocol_valid
& chronology.exact_output
& final_fold.valid_input
```

The final fold's valid bit already contains direct-context, accepted-history,
historical, current, compact-plan, all-false, and current-program premises.
`_adopt_states` selects every proposed retained leaf only under this final
`valid` bit (`parallel_batch.py:865-875`). Inactive and invalid lanes preserve
all incoming state leaves and return false/false.

Failure bits are delegated unchanged to the serial shell. Its ordered stage
marks and `FAIL_INTERNAL_OTHER` catch-all guarantee a nonzero bit for every
execution-active invalid lane while inactive lanes remain zero. This
conditionally **passes by source**. The workflow-level authority/archive/reset
atomicity remains outside this isolated Module, exactly as stated in the
architecture and earlier finalist review.

## 5. JAX control-flow and rejected-branch audit

| Site | Source behavior | Static disposition |
| --- | --- | --- |
| retained ordinary/full chronology | Ordinary five-root `vmap` always runs; scalar full replacement runs afterward for exceptional lanes | **REVISE**: rejected ordinary work is definitely executed for full/inactive lanes |
| full chronology | One 73-root `vmap` | **REVISE**: not the required `Kr=8` rolled worklist |
| all-no-positive history | Scalar `cond(any(positive))` guards factor branch | Runtime source branch is sound; HLO workspace unknown |
| partially positive group | Full-`S` factor-IR `vmap` and full-`S` assembly scan | **REVISE**: padding work is definitely executed |
| historical axis chunks | Homogeneous axis-only `vmap`; at most `Ka-1` padding | Source schedule passes; padding result drops |
| historical pair buckets | Scalar loop with Python-static rank kernel | Source schedule passes; no lane-varying switch under `vmap` |
| optional second Source pass | Dynamic scalar `while_loop` over compact IDs | Source schedule passes; zero loop iterations when empty |
| current scalar | Full-`S` cheap scalar `vmap` | Correct but not computationally compact |
| current axis chunks | Homogeneous axis-only `vmap`; at most `Kca-1` padding | Source schedule passes; padding result drops |
| current pair | Scalar dynamic loop | Source schedule passes; dense workspace bounded to one lane |
| semantic-group compiler work | `_atomic_inputs`, current writer, and current-program vmaps include padding | **REVISE**: padding work is definitely executed |
| any `lax.cond` branch | Both branches are traced into the executable | HLO/buffer inspection is mandatory before claiming rejected workspace is absent |

The new historical and current backend worklists do solve the precise defect in
which a lane-varying `vmap` predicate could batch axis and pair branches or all
four rank joins together. No such backend-polymorphic conditional remains under
a `vmap`. That is a real source-level improvement. It must not be conflated with
complete work compaction or physical branch elimination.

## 6. Complexity and boundedness

All semantic capacities remain finite for five-player, four-card Hanabi:
`H=72`, 73 chronology roots, 42 historical descriptors, 180 current
nonconstant rectangles, and at most two Source queries. Therefore work does not
grow without bound across later supported turns. This is a **finite-envelope
pass**, not a latency pass.

The implemented dominant source envelopes differ from the architecture:

- chronology ordinary work is `5*N` width-eight root solves even when lanes are
  inactive or exceptional;
- each exceptional lane adds one 73-root simultaneous solve, so a complete
  repair pays 78 scheduled roots rather than only its selected suffix chunks;
- literal plan values are returned for all `N` before semantic compaction;
- atomic/current compiler values are materialized for `S` per semantic group,
  including last-group padding;
- one positive lane can cause `S` factor-IR builds and `S` 72-transition
  assembly scans; and
- pair backend peak is bounded to one historical/current item, while axis
  backend replication is bounded by `Ka`/`Kca`.

Because `N` is capped at eight, this snapshot has a finite local memory bound.
It does not prove the architecture's outer-width-independent transient bound or
support a larger simultaneous-game population. Source alone also cannot show
whether `S=2/4/8` supplies useful parallel speedup, whether branch workspaces are
reserved, or whether any supported warmed turn is below one second.

## 7. Test audit

The frozen test file has useful smoke coverage:

- factories are constructed for widths 1/2/4/8 and both static MCVP profiles;
- one width-two B0 inactive/live mixture is compared leaf-for-leaf with the
  frozen serial reference;
- one width-two B0/B1 no-positive/positive mixture is compared with serial;
- malformed retained-state non-adoption is compared with serial;
- one mixed historical axis/pair compilation is compared with scalar streaming;
- current scalar/axis and pair outputs are compared with the frozen scalar
  current fold; and
- several of those cases incidentally exercise dropped final-chunk scatter.

The suite is not adequate for architecture approval:

1. Factory construction at widths four/eight does not lower or execute those
   widths (`test_parallel_batch.py:138-143`).
2. No end-to-end MCVP-on batch executes.
3. End-to-end authority cases stop at B1. There is no B51/B71, q=0/qmid/q46
   repair, backlog, Source-prefix invalidation, generation reset, rollback,
   unpaired restore, terminal reset, or repair followed by downstream invalidity.
4. The inactive test uses a clean B0 inactive lane. It cannot expose inactive
   exceptional/full chronology work, and exact output equality cannot prove
   skipped execution.
5. Historical synthetic coverage uses only rank 9 at cost 512 and rank 42 at
   cost 513 (`test_parallel_batch.py:219-238`). It omits ranks
   1/2/3/8/16/17/41, cost 511, rank zero, invalid IR, and per-rank bucket counts.
6. The test queries already compiled history but does not exercise the complete
   two-pass Mistaken resolution, one-second-pass-among-peers case, stable-cut
   failure, or explicit query-before-add edge through the new scheduler.
7. Current coverage uses scalar, scan 320, and a pair case. It omits scan
   319/321 in mixed lanes, rectangle 180/181, all nine classifiers, Source
   on/off, invalid program, and a pair lane among axis peers.
8. No test observes factor-IR build count, assembly scan count, atomic/current
   padding work, chronology ordinary/full root work, or rank-bucket occupancy.
   The runtime discards the relevant aggregate counters anyway.
9. No direct protected differential exists for this batch under either MCVP
   profile; comparison is only to the frozen serial prototype.
10. No source-structure assertion or optimized-HLO inspection demonstrates the
    absence of backend-polymorphic vmaps, rolled loops, or branch workspace.
11. There is no sequential fixed-seed multi-turn batch campaign with state
    adoption after every pre-transition call.
12. There is no width-one scalar-to-parallel end-to-end equality test; the
    width-one test is only factory construction.

The synthetic helper file has broader independent backend-edge cases, but this
test imports only its constructors and executes a small subset. A hash pin to
the helper is not execution coverage of the helper's other tests.

## 8. Repository size constraints

Static shell inspection found:

| File | Physical lines | Longest top-level callable span |
| --- | ---: | ---: |
| `parallel_batch.py` | 957 | 87 (`_evaluate_parallel_batch`) |
| `test_parallel_batch.py` | 298 | 26 (`_load`; conservative span to next top-level `def`) |

Both files are below the 1,000-line limit and all top-level callable spans are
below 100 physical lines. Nested callables lie inside already sub-100-line
parents. Google-style docstrings are present on the added callables. This gate
**passes by static inspection**.

## 9. Required correction set

The smallest source correction that could justify execution as architecture
evidence must do all of the following:

1. Replace or extend retained chronology scheduling so an audited
   `execution_active & boundary.active & action_in_range` mask participates
   before physical solving. Compact ordinary and full lanes separately; do not
   execute the five-root route for a full lane.
2. Process a full suffix in fixed `Kr=8` root chunks with a dynamic live chunk
   count and dropped final padding. Do not vmap 73 subset-DP roots together.
3. Move large literal compilation behind chronology-exact lane compaction and
   inside the `S` semantic-group schedule. Proposed retained projections may be
   merged first, but plans must not scale with all outer `N`.
4. Introduce the architecture's lane chunk `C` and one outer `lax.scan`, or
   explicitly narrow the candidate contract to `N<=8` and stop claiming the
   general architecture. A real simultaneous-game integration still needs the
   former.
5. Make positive compaction computational: construct factor IR and assemble
   history for exactly the dynamic positive count. A full-width `vmap` with
   clipped sentinel lanes is not a correction.
6. Prevent `_atomic_inputs`, current writer/compaction, and current-program
   construction from executing for semantic padding, or explicitly introduce
   and measure a tightly bounded per-slot conditional schedule.
7. Add `root_evaluable` to historical empty/axis/pair masks, or add a reviewed
   explicit implication certificate from the same-call factor producer.
8. Preserve per-rank historical counts, positive-lane count, second-pass count,
   and current route counts in compact end-to-end schedule evidence rather than
   discarding `_RouteCounts`.
9. Add the missing protected, repair/lifecycle, bucket-edge, padding-work,
   MCVP-on, width, sequential-state, and mixed-lane tests listed above.
10. Only after source correction, inspect optimized HLO and buffer assignments
    before treating `lax.cond` as physical branch/workspace exclusion.

## 10. Smallest safe first node and disposition

**There is no existing end-to-end pytest node that should be run and retained as
evidence for this frozen architecture snapshot.** The decisive failures are
visible in source, and the current output-parity tests are structurally unable
to detect them. Running a large/deep node first would spend scarce compile and
memory budget on a schedule already known not to satisfy its design.

If a non-evidentiary import/factory smoke is desired after the author has begun
the correction, the smallest existing node is:

```text
test_parallel_batch.py::test_static_factories_cover_declared_widths[1]
```

It performs no compiled semantic call and proves no correctness or performance
property. The smallest *meaningful* new node after correction should be a
width-one, MCVP-off, B0 parallel-versus-frozen-scalar exact equality test,
including all result/state/failure leaves. The next node must be width two with
one execution-inactive full-rebuild/repair lane and one ordinary live lane,
with schedule counters proving zero chronology work for the inactive lane and
no speculative ordinary work for the full lane. Only then should positive
history, second-pass, rank buckets, current pair, repairs, MCVP-on, or wider
profiles run.

Final disposition: the snapshot is a useful **CONCEPTUAL / REVISE** prototype.
It improves backend homogeneity but is not yet the integrated source-exact batch
architecture, not yet qualifying parallel-JAX evidence, and not a sub-second
claim.
