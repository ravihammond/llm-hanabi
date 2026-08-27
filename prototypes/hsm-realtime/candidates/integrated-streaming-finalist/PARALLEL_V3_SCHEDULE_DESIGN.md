# Parallel-v3 exact-game route schedule

Status: **FINAL SUPERSEDING PATCH-READY DESIGN / UNIMPLEMENTED / UNMEASURED**

This note proposes the smallest source redesign of the frozen parallel-v2
selected-action prototype that puts independent games on the same preclassified
JAX route. It makes no latency, memory, CPU-utilization, equivalence, or
production-success claim. In particular, a `vmap` is a vectorized program, not
proof that XLA CPU used multiple cores. The staged falsifiers below decide
whether this design survives.

## Superseding design coordinate

The first design remains frozen at SHA-256
`62490a5d81bbbc448c73edfef8c050f02a89ab646669d278d2cf9dae4560f946`.
That coordinate remains preserved by the independent
`REVISE BEFORE IMPLEMENTATION` review
`7050a405d35ae38b306998b26f407723e72bb1b0156ffb09d187874f18385751`.
The first superseding correction remains frozen at SHA-256
`97e385bf3fd3e20683619f97c84d3c9f897922369603a03740de6da10b83733b`.
Its independent static recheck is frozen at SHA-256
`f93e26dcbe54d0ddb27f5eedef3c962f78abe0953a4b19d020ac7a533650851e`.
That recheck closed R1--R8 in intent and identified one staging-lifetime
blocker plus one arbitrary-count ambiguity. The second superseding correction,
which specified both contracts, remains frozen at SHA-256
`057f60203e11089519ac394448fb79914a05048020e030bc17fb7df72f3c6217`.
Its independent static recheck remains frozen at SHA-256
`ac99e63a4259228fc4685ba33653a8cf09214ae9dd22355156585887d8eff83d`.
That recheck closed the arena-lifetime and arbitrary-count blockers and found
one narrow contradiction around chronology-ready semantic lanes. This revision
supersedes the 057f60 coordinate by correcting that mask contract. All reviews
were static and executed no Python, JAX, lowering, compilation, or candidate
call; none is converted into runtime approval. This revision's own SHA-256 is
recorded externally after freeze because embedding it here would change the
artifact.

## Evidence that constrains the redesign

The design is bound to the negative common-caller diagnosis
`e8e727daef3bc5cc5ae4e8277ca3f61299148dcb49bc96fc6af588f65f042252`
and the frozen v2 graph documented in `PARALLEL_BATCH_V2.md`. The aborted
G=10/N=16/off rollout remained inside the candidate execution for about 48
minutes. A native sample showed one XLA `WhileThunk` worker active and the
general worker pool idle. It emitted no verdict or qualifying timing record.

The source explains that observation. A turn executes two serial C=8 chunks,
up to five serial S=2 groups, and then serial loops in literal/atomic
materialization, empty-history guards, factor construction, Source assembly,
second queries, current compilation, and the common scalar current route.
The historical root worklist is lane-major, so even an axis `vmap` commonly
processes several roots from one game instead of the same root from several
games.

The compact N=16/C=8/S=2 HLO review
`b01fd4a95cb43c9ccde9ce7c85c05e8f1823ddd96fd430fba4e763811137b4d6`
is an important guardrail, not performance evidence. Its 697,409,662-byte HLO
had 164,737,376 temporary bytes, one rolled `[2,8]` outer while, S-leading
Source/axis storage, and only scalar historical/current dense pair joins.
V3 must preserve the last property.

The direct evidence gives useful scale but cannot qualify v3:

- current-hash scalar B0 warmed samples were 0.077852292 and 0.077262167 s;
- predecessor full-game scalar/hybrid diagnostics were roughly 0.36--0.56 s
  at their observed tails, including max-history profiles, but are explicitly
  nonqualifying;
- the private streaming current scalar fold at B53 was 0.000454 s p50 versus
  0.067498 s for its dense predecessor, so widening only `_run_scalar` cannot
  explain or repair the workflow failure; and
- the exact width-eight frontier subset-DP component handled batch 64 at
  0.085728 s p50 on the M3. This supports testing 8 games by 5 ordinary roots
  or 4 games by 8 repair roots, but it is not integrated-turn evidence.

## Deep interface and scheduling seam

The external Module remains one pure selected-action operation:

```text
make_parallel_batch_v3_program(game_width=G, mcvp_enabled=bool)
    (G-wide carry, G actions, G execution mask) -> G-wide result
```

`G` is the exact authentic game count, statically one through ten. The caller
does not choose lane, semantic, history, or pair widths. Those are private
implementation facts reported in compact schedule evidence. This is a deeper
interface than v2's public matrix of `N/C/S/Ka/Kp/Kca/Kcp` choices.

The scheduling seam is an internal `run_masked_route` helper. Given a Boolean
mask, a route cap `K`, width-specific pure kernels, and gather/scatter
functions, it stably compacts unique route IDs and consumes them through an
exact greedy mixed-radix cascade. The cap-eight widths are 8/4/2/1, cap-four
uses 4/2/1, and cap-two uses 2/1. Every selected ID enters exactly one full
group. There is no donor computation and no unbounded scalar remainder.

The contract applies to arbitrary counts, not only game counts up to ten. For
route count `c`, the cap-width branch runs a rolled loop containing exactly
`q = c // K` consecutive full width-K groups. It then decomposes
`r = c % K` once through the descending binary widths below K. Width one is
the same rule with `q = c`. Group and scatter order is compact-ID order. Thus:

| Count identity | Exact schedule at cap K |
| --- | --- |
| `0` | no group and no kernel invocation |
| `K-1` | the binary widths whose sum is `K-1` |
| `K` | one K group |
| `K+1` | one K group, then one width-one group |
| `2K` | two rolled K groups |
| `71` at K=8/4/2/1 | `8x8+4+2+1` / `17x4+2+1` / `35x2+1` / `71x1` |
| `72` at K=8/4/2/1 | `9x8` / `18x4` / `36x2` / `72x1` |
| `P*72` at K=8/4/2/1 | `9P x8` / `18P x4` / `36P x2` / `72P x1` |

Here `nxw` means n full groups of width w, not multiplication inside one
kernel. The identities are mandatory source differentials. For the historical
root-major worklist, valid flattened IDs are `0..P*72-1`; `P*72` is the
exclusive sentinel and must never be gathered or scattered.

The required cap-eight decomposition is:

| Route count | Scheduled widths |
| ---: | --- |
| 10 | 8 + 2 |
| 9 | 8 + 1 |
| 8 | 8 |
| 7 | 4 + 2 + 1 |
| 6 | 4 + 2 |
| 5 | 4 + 1 |
| 4 | 4 |
| 3 | 2 + 1 |
| 2 | 2 |
| 1 | 1 |

The implementation uses one static body per declared width. A rolled loop may
invoke the cap body many times; remainder selection may invoke each smaller
body at most once. The compile gate therefore expects bodies at 8/4/2/1 plus
route-level selection and the rolled cap loop. It rejects accidental body
clones, not repeated dynamic invocations of the same body. Code size and
branch-buffer cost are empirical gates because the v2 optimized HLO was
already 697 MB.

Execution widths remain private and are initially conservative:

| Route | Execution cascade cap | Initial restriction |
| --- | ---: | --- |
| request/boundary and cheap classification | G, at most 10 | no heavy backend |
| ordinary chronology lanes | 8 | 5 roots/lane, at most 40 roots/group |
| full chronology lanes | 4 | at most 32 subset roots per root wave |
| full chronology roots | Kr=8 | reviewed exact suffix chunk |
| literal/atomic materialization | **2 provisional** | nested selectors unproved under vmap |
| empty-history guard | 8 | no factor or pair backend |
| positive factor/Source lanes | 4 | caps relation/Source storage |
| historical axis roots | 8 | exact axis kernel after root routing |
| historical pair roots | 2 | caps dense pair joins |
| current preparation/program build | **2 provisional** | nested Source/Early-Game selectors |
| current scalar/axis lanes | 8 | only after preparation and route split |
| current pair lanes | 2 | caps the approximately 66-MB/lane subtotal |

Materialization and current preparation may widen from two only after their
specific selector buckets, optimized HLO, direct sparse-count timings, and
memory gates pass. Widening one does not widen the other.

### Semantic arena cascade and lifetime

Execution width is not storage width. After chronology refresh, define
`semantic_mask` as exactly the final `ChronologySchedule.scheduled` mask and
stably compact its nonzero game-lane IDs. This is the sole semantic-arena
membership rule; it is not reconstructed from the ordinary/full subset-route
masks. A chronology-ready lane performs no subset-solving work but enters
exactly one semantic arena whenever this final exact mask selects it. Only
inactive, invalid, final-inexact, completed-donor, and mask-padding lanes enter
no semantic arena. That exclusion list is a required invariant of the final
chronology mask, not a second filter that may remove an ID it selected.

Partition `semantic_count = count_nonzero(semantic_mask)` into full storage
arenas with the exact 8/4/2/1 mixed-radix rule. An `A=8` arena is followed by
`A=4`, `A=2`, or `A=1` remainder arenas as required; ten selected semantic
lanes are exactly `A8 + A2`, while a sparse selected count seven is
`A4 + A2 + A1`. Each semantic lane belongs to one arena, and arenas are
consumed in stable compact-lane order. Formally, semantic count c creates
`c // 8` rolled A8 arenas, then at most one arena for each set 4/2/1 bit of
`c % 8`.

Each arena is a bounded semantic transaction with this exact lifecycle:

1. Gather its A unique lane IDs and allocate arena-scoped plan, atomic,
   compact Mistaken, prepared-current/program, result, and proposed-state
   slots. Only the slots whose production stage has completed are readable.
2. Fill plan and atomic slots exactly once through rolled 2/1 producer groups.
   Scatter every producer result into its arena slot and retain all A plans and
   atomic inputs; a downstream group never calls materialization again.
3. Derive positive status from the retained atomic values. Run positive
   factor/Source work locally through rolled 4/2/1 execution groups (bounded by
   A), with historical axis cap eight and every historical pair cap two as
   already specified. A factor/Source group completes the authoritative
   relation, assembly, second-pass, B51/B71 cut, and Mistaken result before its
   dense Source/relation workspace is discarded. Scatter only the compact
   Mistaken value and its exact status into the A arena slots. No-positive and
   factor-invalid fallbacks are written once through their existing exact
   routes.
4. After every arena lane has its Mistaken value, fill prepared-current/program
   slots exactly once through rolled 2/1 producer groups, using the retained
   same-call plan, atomic context, Mistaken cut, action, frame, and capacity
   certificates. Derive current scalar/axis/pair route masks only from these
   stored programs.
5. Run final scalar and axis routes through rolled 8/4/2/1 execution groups
   bounded by A; run every current pair route through 2/1. Scatter only compact
   final result and proposed retained state to the original G-wide lane IDs.
6. Discard the complete arena, including plan, atomic, Mistaken, prepared
   program, and scratch ownership, before gathering the next arena.

The same lifecycle specializes structurally to A=4, A=2, and A=1. It is not a
pipeline that overlaps adjacent arenas. Plan/atomic and current-program
producer counts are exactly one per semantic lane even when an arena contains
several producer groups. Rematerialization, compiler reinvocation for a later
route, donor substitution inside an arena, and scatter into a G-wide heavy
intermediate are forbidden.

The storage cap is A, at most eight. A-leading stored plan, atomic, compact
Mistaken, prepared-current/program, compact result, and proposed-state leaves
are intentional. Compute-only materialization/current-preparation branch
temporaries remain bounded by execution width two; factor, Source assembly,
and reduced relation workspaces by four; historical and current dense pair
workspaces by two; and final scalar/axis tiles by eight. In particular, an
A-leading plan/program is not evidence of width-A compiler execution, and no
A-leading dense pair tensor or dense Source relation is permitted merely
because its owners live in the same arena.

## Source changes

V2 remains frozen. V3 should be a sibling prototype graph with the same scalar
and serial authorities.

### Public schedule

Replace `_evaluate_parallel_batch`'s C-chunk `lax.scan` with one exact-G
request/boundary preparation, the global chronology routes, and the bounded
semantic arena cascade. Persistent lane and retained-state leaves remain
G-wide. Plans, atomic inputs, compact Mistaken values, and current programs are
arena-scoped with storage cap A; factor values and dense Source/relation
workspaces remain local to their smaller execution groups. None becomes outer
carry or public output.

The chronology Module returns refreshed state plus its final exact
`ChronologySchedule.scheduled` mask. Pass that mask unchanged to semantic-arena
compaction. Do not substitute the initial requested mask, `execution_active`,
or the union of ordinary/full subset routes at this seam.

The v3 factory accepts every exact `G in 1..10`; the common caller no longer
maps G=9/10 to N=16. `lane_chunks` is superseded by logical and per-width
scheduled counts.
All existing result, failure-bit, validity, and retained-adoption semantics are
unchanged.

### Chronology

Keep `_classification` G-wide and keep its requested mask before scheduled
subset solving. The ready route seeds the exact retained chronology state and
enters the same refresh/completeness path without calling a subset solver.
Thus chronology-ready lanes contribute zero reconstructed roots, root waves,
selected root slots, and padded root slots. They are not semantically complete
at this seam: every ready lane selected by the final exact
`ChronologySchedule.scheduled` mask proceeds to materialization, history,
current evaluation, result production, and proposed-state selection in exactly
one semantic arena.

Ready, ordinary, and full are disjoint chronology route masks. Ordinary/full
decide subset reconstruction only; their union is not the semantic mask. The
post-refresh exact `ChronologySchedule.scheduled` value is the single authority
for semantic compaction and retained-adoption eligibility.

Replace `_run_ordinary`'s scalar lane loop with the 8/4/2/1 cascade around
`retained._fast_update`. Each group is homogeneous ordinary work with five
roots per scheduled lane, never full work.

Full lanes remain disjoint from ordinary lanes but are not globally serial.
Compute each lane's missing-root count and `ceil(root_count/8)` bucket in
0..10. A single `fori_loop` visits all eleven bucket IDs. Buckets 1..10 use the
4/2/1 lane cascade and advance one Kr=8 root wave at a time. Lanes in one
bucket have the same wave count; per-lane last-wave masks preserve the exact
suffix and dropped root padding. Root order within each lane is never
reordered.

Bucket zero is a required finalize route. It performs no subset call, clears
`requires_full_rebuild` for the selected observer, reports zero solved roots,
zero waves, zero selected root slots, and zero padded root slots, then enters
the same refresh/completeness path as v2. This exactly preserves the opaque
state case where full rebuild is required although the cache already covers
the target.

Replace `_refresh_exact`'s scalar loop with the 8/4/2/1 cascade; the kernel only
refreshes evidence for exact scheduled lanes.

### Semantic front end and history

Replace `_empty_results`, `_factor_values`, `_compile_assemblies`, and
`_run_second_queries` with their declared mixed-radix cascades inside the
current semantic arena.
`_compile_assemblies` first compacts factor-valid lanes and vmaps `_assemble`
directly; it must not vmap `_compile_one`'s heterogeneous conditional. The
72-transition query-before-add Source scan remains sequential inside each lane
and is vmapped only across independent lanes.

Literal/atomic `_materialize_one` fills arena slots through 2/1 producer
groups, not width eight. Each semantic lane is called exactly once. The known
nested-control inventory that must be source-pinned before implementation is:

| Reachable owner | Dynamic control | Selector and pre-bucket rule |
| --- | --- | --- |
| accepted-history `_emit_root` | scan plus `cond(root_valid)` | bucket exact target boundary/root-valid prefix |
| accepted Source graph | target-bounded `fori_loop` plus `cond(active_source)` | bucket target and cheap clue/active-Source bitset; otherwise scalar |
| accepted Early Game | target-bounded `fori_loop` plus discard `cond` | bucket target and replay discard bitset; retained-state-dependent divergence stays width two |
| Source node/rule writers | Source-graph guards seen at four frozen HLO sites | derive the cheap selector before mapping or retain width one/two |

The inventory is a minimum, not an allowlist. Static review must trace every
`cond`, `switch`, dynamic `while`, and data-dependent `fori_loop` reachable
from `_materialize_one`. An unknown selector blocks widening. A selector is
pre-bucketable only when it is computed without executing the heavy branch it
is meant to guard. The frozen HLO sites at accepted-history line 112,
Source-graph line 433, and Early-Game line 115 are explicit source gates.

An all-no-positive group still enters no factor branch. A partially positive
group constructs no factor or Source value for a no-positive lane. Positive
factor, assembly, and second-pass work uses the rolled 4/2/1 cascade over the
arena's compact positive IDs and scatters only compact Mistaken results back to
arena slots. All dense relation/Source storage dies before current-program
production begins.

Historical relation work changes from lane-major to root-major with a
Python-static positive execution-group storage capacity `P <= 4`; P is not the
semantic arena width A. The arena already owns
`arena_lane_ids[A] -> original game lane`. Positive compaction writes a second
map `positive_ids[P] -> arena slot`. It never substitutes the dynamic
factor-valid count for P:

```text
work_id   = root * P + group_slot
group_slot = work_id % P
root       = work_id // P
arena_slot = positive_ids[group_slot]
game_lane  = arena_lane_ids[arena_slot]
```

The route mask has static shape `[P, ROOT_CAPACITY]`; it is transposed to
`[ROOT_CAPACITY, P]` before flattening. Relation updates scatter only to
`(group_slot, root)`. Pair ranks 2/8/16/42 retain separate masks. Axis uses the
8/4/2/1 cascade and every pair bucket uses 2/1.

Factor-valid compaction creates a third inverse map
`factor_ids[assembly_slot] -> group_slot`. One shared `factor_ids` vector
gathers the factor value, all three relation tensors, `axis_selected`,
`within`, and validity. Assembly results scatter first to `group_slot`, then
through `positive_ids` to the arena slot; only final compact result/state uses
`arena_lane_ids` to reach the original game lane. A factor-invalid positive
lane retains its exact `no_family` fallback; it is never treated as a
no-positive lane. Source assembly begins only after every relation route has
completed, then scans roots 0..71 per lane in authoritative query-before-add
order.

Private B51 and B71 differentials, under both MCVP profiles, must compare the
complete focus/good/source relation tensors and `axis_selected` before Source
assembly, the complete stage-0 result, final disabled Source cut, pass count,
and final Mistaken Action result. Follow/Violation-only parity is insufficient.

### Current action

`prepare_current_batch` fills the current arena's program slots through 2/1
producer groups after every Mistaken slot is complete. Each semantic lane is
called exactly once. Preserve the retained same-call plan, context, Mistaken
cut, action, frame, and capacity certificates. Its required nested inventory
is:

| Reachable owner | Dynamic control | Selector and pre-bucket rule |
| --- | --- | --- |
| current Source graph | target-bounded loop plus `cond(active_source)` | bucket target, final disabled-Source cut, and active-Source bitset; otherwise scalar |
| current Early Game | target-bounded loop plus discard `cond` | bucket target, action kind, and replay discard bitset; divergent carry stays width two |
| current clue vs play/discard writers | action-local guarded writers | pre-bucket selected action kind and writer-enabled selectors |
| private program compiler | validity, rectangle count, scan cost | compile first; route scheduled fold afterward |

Static review must extend this table if the call graph exposes another dynamic
site. Optimized HLO must retain route-level selectors without adding width two
to a forbidden pair or Source-branch value before this kernel may widen.

Keep scalar, axis, and pair masks disjoint after every arena program slot is
prepared. `_run_scalar` and `_run_axis` use rolled 8/4/2/1 only after their
route split; `_run_pair` uses rolled 2/1.
Never put the scalar/axis/pair conditional inside a lane `vmap`, because JAX
may turn it into selects and give the dense pair workspace a leading game
axis. Axis loop-trip selectors such as rectangle count are bucketed when cheap;
otherwise width two remains the provisional axis cap too.

## Padding, exactness, and evidence

The public width has no N-G padding. A donor-shaped value may still substitute
for a completed lane before cheap request preparation, as in v2, but the
original completed lane is execution-inactive and final-unscheduled; neither
it nor the donor placeholder enters `arena_lane_ids`. Arena membership is not
the pre-chronology `execution_active` bit alone: it is exactly the nonzero IDs
of final `ChronologySchedule.scheduled`. Consequently a chronology-ready,
execution-active, final-exact lane is included, while only inactive, invalid,
final-inexact, completed-donor, and mask-padding lanes are excluded.

Route groups contain only genuine IDs. The mixed-radix cascade has no route
padding, so no large compiler, factor, Source, or current value is scheduled
for a donor. Semantic arenas are also exactly full: a sparse remainder selects
a smaller A instead of padding A=8. The only padded scheduled slots are the
selected masks in final Kr=8 full-root waves. Their writes use the one-past-end
root and `mode="drop"`.

Counters describe source scheduling, never inferred XLA execution. Storage and
execution have different namespaces. For each A in 8/4/2/1 report
`scheduled_arenas_A` and `scheduled_arena_storage_slots_A`. The mandatory
storage equations are:

```text
scheduled_arena_storage_slots_A = A * scheduled_arenas_A
logical_semantic_lanes = sum_A(scheduled_arena_storage_slots_A)
logical_semantic_lanes = count_nonzero(ChronologySchedule.scheduled)
arena lane IDs are unique and their stable union is exactly the stable nonzero
IDs of ChronologySchedule.scheduled
```

Report `logical_ready_semantic_lanes` separately as
`count_nonzero(ready & ChronologySchedule.scheduled)`. It is a subset of
`logical_semantic_lanes`, not a chronology reconstruction count.

For each arena stage/route and each declared vector execution width `w > 1`,
report `scheduled_groups_w` and `scheduled_vector_lanes_w`; report width-one
work as `scheduled_scalar_lanes`. The mandatory execution equations are:

```text
scheduled_vector_lanes_w = scheduled_groups_w * w
logical_route_lanes = sum_w(scheduled_vector_lanes_w)
                      + scheduled_scalar_lanes
vector IDs and scalar IDs are unique and disjoint
their union equals the compact logical route IDs
```

For every semantic arena, materialize-plan/atomic and prepare-current/program
must additionally satisfy:

```text
sum execution lanes for materialization in the arena = A
sum execution lanes for current preparation in the arena = A
per semantic ID: scheduled_plan_builds = 1
per semantic ID: scheduled_atomic_builds = 1
per semantic ID: scheduled_current_program_builds = 1
per semantic ID: scheduled_final_semantic_scatter_count = 1
no ID occurs in producer groups belonging to two arenas
```

Across all arenas, `scheduled_plan_builds_total`,
`scheduled_atomic_builds_total`, `scheduled_current_program_builds_total`, and
`scheduled_final_semantic_scatters_total` each equal
`logical_semantic_lanes`. For every selected ready ID specifically, the four
per-ID multiplicities are each one.

An A-leading stored program increments an arena storage counter, not a
width-A producer-execution counter. Conversely, repeated cap-K groups increment
execution counters but do not allocate additional arena slots.

This applies independently to ordinary/full lanes, materialization,
empty/positive/factor-valid/assembly/second-pass lanes, historical axis and
each pair rank, current preparation, and current scalar/axis/pair lanes.

Full chronology additionally reports:

```text
logical_full_roots = sum(root_count for every full lane)
scheduled_root_waves = sum(ceil(root_count / Kr) for every full lane)
scheduled_root_wave_slots = Kr * scheduled_root_waves
selected_root_slots = logical_full_roots
padded_root_slots = scheduled_root_wave_slots - selected_root_slots
```

The zero-wave finalize lane contributes no root wave or slot. “Physical” is
reserved for optimized-HLO structure and measured runtime evidence; a
scheduled source counter cannot reveal work introduced when a batched
conditional becomes selection.

Ready chronology additionally reports zero logical/scheduled subset roots,
root waves, selected root slots, and padded root slots. These zeros do not
decrement semantic arena or producer/scatter counts. For an all-ready final-
exact mask of size r, the required identity is:

```text
logical_ready_semantic_lanes = logical_semantic_lanes = r
logical_full_roots = scheduled_root_waves = 0
selected_root_slots = padded_root_slots = 0
scheduled_plan_builds_total = scheduled_atomic_builds_total = r
scheduled_current_program_builds_total = r
scheduled_final_semantic_scatters_total = r
```

Stable compaction and unique scatter preserve lane order. Final Follow,
Violation, failure bits, and retained state still select under the complete
lane-valid bit. Ready, ordinary, and full chronology masks never overlap, but
every final-exact member of all three flows through the same semantic-mask
authority. In particular, ready means zero subset reconstruction, not zero
semantics. No-positive and positive history never overlap; scalar, axis, and
pair current routes never overlap; and pair rank buckets never overlap. These
are the semantic proof obligations for static review and scalar/protected
differentials. Prototype schedule counters remain private research evidence
and do not extend the ADR-0024 training semantic interface.

## Common-caller interaction

Keep one scalar rollout `while_loop`, one ordered start callback, one v3 call,
one all-retained-leaf completion dependency, one ordered stop callback, and the
existing shared commit mask for authority, archive, RNG, and retained state.
Do not add callbacks inside route groups and do not put plans or route worklists
in the rollout carry.

The caller closes over exact G rather than a padded N. Compact schedule counts
may be attached to the stop record, but the timed stop must remain dependent on
all proposed retained leaves. Transition and atomic commit remain after the
stop. HSM-off remains a separate specialization with no v3 call.

## Executable identity and lifecycle

The semantic factory defines exactly twenty possible direct program identities:
`G in 1..10` crossed with MCVP off/on. It must validate
`type(game_width) is int` and `1 <= game_width <= 10`; Boolean `True` is not
G=1. It must separately require `type(mcvp_enabled) is bool`.

Every identity has a canonical compile manifest containing the complete source
manifest digest, schedule-design version, G, the Boolean profile with its exact
type, backend/platform/device identity, JAX/jaxlib versions, dtype/shape
contract, the arena-storage cascade and lifecycle version, every per-stage
execution cap, the final-chronology semantic-mask authority, and the
no-rematerialization invariant. Storage caps and
execution caps occupy distinct manifest fields. The supervisor owns a 20-row
ledger whose state is one of `uncompiled`, `captured`, or `rejected`, with per-row
lowering wall, compilation wall, buffer assignment, generated code, clean
compile-process RSS, and HLO-census artifact hashes when captured.

Qualification uses one isolated worker per manifest row, persistent JAX cache
disabled, and exactly one resident v3 executable in that worker. A worker
refuses a second `(G, profile)` identity. Process exit is the authoritative
eviction and memory-reclamation event; the supervisor retains only immutable
records, not executable objects. Thus the design does not claim that all twenty
programs are resident, cheap, or reusable. Repeating a row recompiles in a new
worker unless a separately designed and reviewed source-bound disk cache is
introduced later.

The outer finite-rollout executable is a separate identity because its closed
action corpus can change HLO constants. Its manifest additionally includes the
corpus/action-array digest and caller source digest. It is not silently counted
as one of the twenty direct semantic programs, and the one-turn caller gate
precedes creation of any full-rollout fleet.

## HLO predictions and empirical rejection thresholds

These are falsifiable predictions, not measurements:

- the rolled `[2,8]` outer while disappears;
- the ready selector bypasses subset reconstruction while the post-refresh
  `ChronologySchedule.scheduled` value, not ordinary/full route union, feeds
  semantic-arena compaction;
- listed scalar lane loops disappear from width-2/4/8 paths, while the explicit
  width-one bodies and per-lane chronological Source scans remain;
- a G=10 call whose final chronology mask selects all ten semantic lanes is
  processed as one A=8 arena followed by one A=2 arena, with no heavy
  leading-10 intermediate; sparse final masks use their exact smaller cascade;
- arena-stored plan, atomic, compact Mistaken, prepared-current/program,
  compact result, and proposed-state leaves may lead with A, never above 8;
- compute-only materialization and current-preparation branch values lead with
  at most their execution cap two, even while scattering into A-wide storage;
- ordinary subset shapes lead with at most 8 games and 5 roots;
- full subset shapes lead with at most 4 games and 8 roots;
- factor and dense Source/relation workspace leads with at most four and is not
  retained into current-program production;
- current axis tiles lead with at most 8;
- historical and current dense pair joins lead with at most 2 and are never
  widened merely to A or G; equality with A=2 is allowed;
- each declared execution width has one reusable body plus the rolled cap loop,
  rather than one cloned body per full group; and
- root-major ordering and the three maps (`arena_lane_ids`, `positive_ids`,
  and `factor_ids`) are visible at historical
  axis/pair gather/scatter sites.

The buffer report must account for this complete arena liveness, phase by
phase; source prose may not assume donation, early release, or compiler
rematerialization:

| Arena phase | Required arena-resident values | Maximum local execution scratch |
| --- | --- | --- |
| plan/atomic fill | partial-to-complete plan and atomic slots at A | one materialization producer group at 2 |
| history/Mistaken | all plan+atomic at A and partial-to-complete compact Mistaken at A | one factor/Source group at 4, including one historical pair subgroup at 2 |
| current-program fill | all plan+atomic+Mistaken at A and partial-to-complete prepared programs at A | one current producer group at 2 |
| final current routes | all plan+atomic+Mistaken+programs at A and partial-to-complete compact result/proposed state at A | one scalar/axis group at 8 or one pair group at 2 |
| scatter/discard | compact result/proposed state until G-lane scatter completes | no prior arena may overlap the next arena |

Plan and atomic storage remains live through the final arena route by contract,
so qualification cannot make an optimistic early-death assumption. Dense
factor/Source relations die before current-program production, and adjacent
arenas never overlap. The optimized buffer assignment and HLO use/alias census
must report every owner and the maximum simultaneous byte total for these
phases. An implementation that rebuilds a plan, atomic value, Mistaken value,
or current program to reduce storage is a semantic-schedule rejection, even if
its peak is lower.

The source-level payload facts remain useful warnings: an eight-lane plan
payload is about 65.7 MB, three reduced relations at width four are about
42.2 MB, historical pair width two is about 15.6 MB, and the current pair
source subtotal is about 132 MB at width two. The v2 S=2 compiler reported
157.11 MiB of temporaries; a prior atomic historical review described roughly
949 MiB as a naive width-eight multiplication before other owners. None of
these numbers proves simultaneous liveness or predicts v3 memory.

`temporary allocation < 1.5 GiB` and clean compile-process high-water
`< 12 GiB` are empirical rejection thresholds only. They are not a source
envelope, a predicted arena sum, or permission to omit an arena owner. Runtime
peak remains a separate measurement.

Before any G=10 execution, run four fresh compile-only workers: G10/off and
G10/on buffer/RSS workers, and G10/off and G10/on HLO-text workers. The first
pair performs lower, compile, buffer analysis, and compact metadata capture but
never materializes or parses `as_text`; its high-water is the clean compiler
RSS used by the 12-GiB rejection. The second pair captures the HLO digest,
instruction/site census, selector placement, all cascade-width bodies, and
complete leading-shape and arena-liveness census. Its RSS is explicitly
HLO-inspection-contaminated and cannot satisfy the clean RSS gate. None invokes
the compiled candidate.

G=10 is mandatory because G differs from every route cap and exposes an
accidental G-wide temporary that G=8 cannot distinguish from a legitimate
width-eight value. It must expose the intentional A8+A2 storage cascade and
the distinct 2/4/8 execution bodies for an all-selected final mask, while
sparse masks consume only their exact arena branches. Both static profiles
must retain pair joins at leading width at most two and every other heavy value
at its declared execution or arena-storage cap. The shape census examines
temporaries as well as outputs.

## Staged falsifiers

Stop at the first failed stage; do not run another complete 50-minute parity
workflow as a feedback loop.

Every performance worker stores each synchronized candidate wall in integer
nanoseconds and the matching process-tree user-plus-system CPU delta. No
per-lane division is reported as latency. For one matched route/corpus cell,
let Q be its authentic independently scheduled lane count. A semantic screen
uses `Q = count_nonzero(ChronologySchedule.scheduled)`; a route screen uses the
route's compact count. For a fully active, final-exact G cell, Q=G:

```text
median_wall_Q = median(raw synchronized whole-call walls at Q)
throughput_ratio = (Q / median_wall_Q) / (1 / median_wall_1)
                 = Q * median_wall_1 / median_wall_Q
effective_cores_sample = process_tree_cpu_seconds / candidate_wall_seconds
```

Publish every raw wall, CPU delta, active/route count, repetition count, and
the median effective cores. The concurrency gate is both
`throughput_ratio >= 2.0` and median effective cores `>= 1.25`; an HLO batch
axis or an instantaneous CPU sample cannot substitute. Every supported-turn
cell separately requires warmed maximum below one second, preferably below
0.5 seconds.

1. **Static source review.** Prove strict argument types, exact-G width,
   semantic A8/A4/A2/A1 arenas, distinct storage/execution counters, exactly
   one plan/atomic/program build per semantic lane, no rematerialization, and
   8/4/2/1 route decomposition for counts 10 through 1. Prove the arbitrary
   count identities at 0, K-1, K, K+1, 2K, 71, 72, and P*72; all three mapping
   vectors; the exact final-chronology semantic-mask authority; the all-ready
   zero-roots/one-build/one-scatter identity; disjoint masks; selector
   inventory/pre-bucketing; zero-wave full finalization; root order; pair caps;
   and unchanged final adoption.
2. **Compile-only G10/off and G10/on.** Run the four separate clean-RSS and
   HLO-text workers above. Reject on an undeclared leading width, lost selector,
   missing intended cascade body or rolled cap loop, accidental duplicate body,
   incomplete arena-liveness ownership, rematerialized producer, temporary
   allocation >=1.5 GiB, or clean RSS >=12 GiB.
3. **Direct mixed-radix screen.** Run requested, final-exact semantic, and route
   masks of 10,9,8,7,6,5,4,3,2,1 under both profiles. Include K-1 and K+1 for every cap,
   and direct route worklists at 0, K, 2K, 71, 72, and P*72. Put the most
   expensive authentic lane last and permute it first. Require G10 semantic
   arenas A8+A2, the exact sparse arena cascade, identical result/state/counter
   digests across permutations, exact rolled/remainder decomposition, exact
   one-build producer counts, the one-second maximum, and the raw concurrency
   gate.
4. **Nested-control screen.** At materialize/current-prep widths 1 and 2,
   exercise matched and divergent accepted-root, active-Source, Early-Game,
   action-kind, disabled-cut, rectangle-count, and loop-trip selectors. Inspect
   HLO before timing. Verify each producer result is scattered once and reused
   by a wider downstream route. Any forbidden width-two branch value,
   duplicate producer call, slowest-lane loop collapse, absent speedup, or
   deadline miss keeps that kernel scalar. Only a new review may authorize
   width four or eight.
5. **Chronology screen.** Exercise all-ready, all-ordinary, mixed
   ready/ordinary/full, mixed ordinary/q0, all-q0, q46, the zero-wave full
   route, and mixed full-wave buckets populated below cap four. Cover counts
   1..10 and expensive tails. Protected differentials must show that every
   final-exact ready lane contributes zero subset roots/waves/slots but exactly
   one plan build, atomic build, current-program build, final result/state
   scatter, and normal retained-adoption decision. Require exact state and
   semantic mask, selected/padded root-slot equations, disjoint chronology
   routes, the one-second maximum, and the raw concurrency gate.
6. **History/current screen.** Exercise B51 and B71 private relation/stage-0/
   cut/pass/Mistaken differentials, mixed historical axis/pair-42, and mixed
   current scalar/axis/pair under both profiles. Cover sparse counts and place
   pair/second-pass work in every arena and cascade position, including A8+A2.
   Require no dense Source/pair value above its execution cap or widened merely
   to its arena width, declared HLO execution/storage caps, complete
   scalar/protected parity, one-second maxima, and raw concurrency.
7. **One-turn caller seam.** Measure one genuine G=10 turn with callbacks,
   all-leaf completion, transition, and atomic commit, then two turns. Record a
   separate caller/corpus manifest. Candidate timing and parity/oracle work stay
   in separate processes.
8. **Finite workflow.** Only after the one-turn seam passes, run the authentic
   G=10 corpus with durable per-turn route/timing/CPU/RSS records, both profiles,
   hard process-group timeouts, and an independent raw-artifact review.

If route-specific vmap remains one-core or misses the direct screen, do not
widen it. A two-logical-CPU-device `pmap` experiment is the next independent
prototype, not a silent v3 tweak: current evidence exposes only one
`TFRT_CPU_0`, forcing devices changes process configuration, and `jit(pmap)`
inside the present outer rollout can add gather/scatter traffic. It needs its
own direct and one-turn falsifiers before any shard-native caller redesign.

## Claim boundary

This design deliberately preserves the exact scalar algebra and changes only
the physical schedule. It is not yet evidence that the schedule compiles,
uses multiple cores, fits memory, stays below one second, or is equivalent on
the supported corpus. ADR 0024 also forbids promoting a second semantic engine;
if v3 qualifies, its schedule must be incorporated into the canonical HSM
implementation rather than imported as a permanent parallel implementation.
