# Source-exact static batch architecture for retained/factorized selected play

Status: **architecture input only**. This document does not approve the
candidate, report execution evidence, or make a latency claim. No JAX program,
test, lowering, or benchmark was run while producing it.

## 1. Decision

The complete selected-action batch must be one deep Module with one direct
batch Interface. It must replace the existing outer `vmap` of the scalar
selected wrapper; wrapping that scalar wrapper in another `vmap` is expressly
outside the design.

The Module accepts canonical archive lanes, selected actions, a prevalidated
execution-active mask, and workflow-owned opaque retained states. It derives
requests and prepared boundaries internally. Its implementation:

1. rolls the game axis through fixed small lane chunks;
2. builds device worklists for ordinary and full chronology lanes;
3. materializes the large literal plan only after those paths have merged;
4. detects no-positive history before factor IR or physical-mask work;
5. buckets positive `(lane, historical root)` work into exact axis and exact
   pair kernels, with pair work further bucketed by rank;
6. runs the optional second Source cut only for compacted lanes that need it;
7. keeps the current selected fold out of a full-width `vmap`; and
8. adopts a proposed retained state only when the complete lane result is
   exact and valid.

All shapes and maximum worklist capacities are compile-time constants. Counts
and loop trip counts may be device values inside `lax.while_loop`; they never
change an array shape.

## 2. Review fixed point and scope

The design was derived from the following exact read snapshot. The integrated
file was read after its 2026-08-26 22:09:29 Europe/London edit; this is an
architecture coordinate, not a frozen implementation-review point.

| Artifact | SHA-256 |
| --- | --- |
| `integrated-retained-factorized/integrated.py` | `a2b8fc188887797b4e67177cf86826e6512e07cc7ca9316b877cfa7bb57dc465` |
| `chronology-retained/chronology_retained.py` | `517b7a67c8ad00f00cb1736d7164e831a13686c81e6379bdb037a6dc5c293d84` |
| `historical-factorized/factorized.py` | `00e9cd06945afd159f7b3ccb495398bafa0af76117ec1b24b9a1ab5447aaa889` |
| `historical-factorized/adapter.py` | `e7ac979a5f0d0a838a04e4addb99ca68087ddd5cd9748f89e3a9f1f739c3c48b` |
| `historical-factorized/retained_integration.py` | `86a31ab50471887c16299689aee8f9d899da6dcdcdd51be1e6ca83711463541b` |
| `sparse-rectangle-backend/backend.py` | `e9b156885bb761e7995b7bfa87ff8ae16b41ae636b4d318c4cc3196b258cb995` |
| final streaming implementation | `1f389cc608efd59b8d086275e8d92b5aaf762dc81600ef6731b2f62530324bba` |
| final streaming certificates | `eb05019143a2eace8913b332611de7020fea542f52cab4ca4a9ec0f524c0ca67` |
| chronology retained rereview | `4c500dee61b5184730f1746486e644b42668253bc7f0c9a6dfa58cb90f655148` |
| historical factorized final rereview | `468f28fa37f70b3617e5188038d632448c96aa61d87b7fcc024f1dca8d9946d4` |
| final streaming classifier rereview | `cf99f6d97dba955d9a83e0fcd7f9c6c0cc5ebfca89bfb739f4bdedc5ddd18435` |
| runtime complexity audit | `ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c` |

The component rereviews are authorities for their stated frozen points, not
approval of later transitive integration. In particular, the live adapter adds
stronger same-coordinate/current-field checks; the live integrated wrapper
selects old versus proposed retained state after the final fold; and its latest
private seam replaces the dense final fold with the scalar/axis/pair streaming
algebra without exposing the rejected public provenance input. That private
composition and every later edit need independent rereview with any
implementation of this architecture.

The only supported semantic profile is canonical five-player Hanabi with four
live hand slots, `H=72`, `R=73` chronology rows, four identity axes, 25
identities, and 49 canonical actions including No-op. A lane with another
topology fails closed; it does not enter a generic fallback.

The architecture preserves the component theorems already reviewed:

- retained literal projections are exact for the current literal writer;
- an ordinary current-observer call needs at most five new roots;
- a supported repair, source-prefix change, or backlog may need the complete
  73-root worklist;
- the five-player historical frontier is at most eight for chronology;
- historical physical predicates have four current-observer axes and at most
  42 factor primitives per root;
- the factorized Source response uses exact ordered Source equality; and
- Mistaken Action reaches its fixed point in one query plus at most one
  Source-disabled query.

This document changes scheduling and private representation, not those
semantic definitions.

## 3. The Module Interface

The caller-facing shape should be equivalent to:

```text
BatchSelectedCarry[N]     # workflow-owned, opaque pairing
    lanes                 HGroupLaneState[N]
    retained              RetainedChronologyState[N]

BatchSelectedInput[N]
    carry                 BatchSelectedCarry[N]
    selected_action_id    int8[N]
    execution_active      bool[N]

BatchSelectedOutput[N]
    follows               bool[N]
    violates              bool[N]
    valid_input           bool[N]
    next_carry            BatchSelectedCarry[N]
    failure_bits          uint16[N]       # engine-private diagnostics
    schedule_evidence     compact counters, not plans or physical masks
```

The runtime Interface has no prepared boundary, raw plan, physical base,
Source graph, disabled cut, or provenance argument. Those are implementation
details constructed from the same archive/request coordinate inside the
Module. This preserves locality and prevents a caller from mixing those
compiler intermediates across lanes, generations, observers, roots, or MCVP
profiles. The archive/retained pairing itself remains a workflow trust
contract; a mechanically forged or separately permuted carry cannot be
authenticated by this semantic kernel.

`execution_active` is the audited caller's
`workflow_active & authority_prevalid`. Raw Hanabi authority state is not in
`HGroupLaneState`, so the semantic Module cannot independently prove raw
authority legality. It still checks its own archive/action range and semantic
coordinates. Treating an authority-unvalidated action as execution-active is a
caller contract violation, not a state the Module can authenticate.

The executable is created from one static configuration:

```text
SelectedBatchProgram
    topology              FIVE_PLAYER_FOUR_CARD
    mcvp_enabled          false | true
    outer_width           N
    lane_chunk_width      C
    semantic_width        S, with 1 <= S <= C
    repair_root_width     Kr
    history_axis_width    Ka
    history_pair_width    Kp
    history_axis_limit    tau
    current_axis_width    Kca
    current_pair_width    Kcp
    current_axis_limit    tau_current
```

These fields belong to a program factory or closed-over static configuration,
not to each call. The resulting callable has only the batch input as a dynamic
argument. This avoids accidental recompilation and keeps scheduling policy out
of semantic callers.

## 4. Static MCVP profiles

`mcvp_enabled` is executable-wide and static. There are two named compiled
programs, MCVP-off and MCVP-on. A dynamic per-lane MCVP Boolean is forbidden:
it would either batch both writer profiles or require a second semantic
worklist whose provenance is easy to mix.

The same retained state may move between the two programs because it contains
only literal physical projection data; MCVP-dependent accepted and current
plans are rebuilt on every call. A caller needing both profiles partitions its
lanes outside the timed batch operation and invokes the two programs
separately. Ordinary production or profiler batches should choose one global
profile.

## 5. One compiled batch step

For static outer width `N`, pad only to a multiple of `C` with canonical
boundary-zero inactive lanes. Reshape to `[ceil(N/C), C, ...]` and use one
rolled `lax.scan` over the leading chunk axis. The scan emits only compact
results and retained state. A literal plan, accepted-history value, factor
families, or current plan must not cross a scan iteration.

Within one lane chunk, the schedule is:

```text
archive/action/state/execution_active [C]
  -> request and observer preparation [C]
  -> retained-state preparation and lane classification [C]
       -> ordinary worklist: <=5 roots/lane
       -> supported full worklist: <=73 roots/exceptional lane
       -> unsupported/invalid: no semantic answer
  -> merge proposed exact projection states [C]
  -> compact chronology-exact lanes
  -> device loop over semantic groups of static width S
       -> construct protected-compatible literal plan once/lane
       -> construct accepted history and shared physical context
       -> no-positive exact route, or positive factor route
            -> exact axis-root buckets
            -> exact pair-root rank buckets
            -> Source query 0; compact optional query 1
       -> prepare current action and exact selected fold
  -> scatter compact results to original lane order
  -> conjoin every validity bit
  -> select old/proposed retained state lane by lane
```

The scan is the only composition over large `N`. A surrounding environment or
profiler must call this batch Interface directly. It must not `vmap` it or call
the scalar `evaluate_selected_action` inside its existing environment `vmap`.

## 6. Heterogeneous chronology lanes

### 6.1 Classification before physical solving

Vectorize only request construction, canonical replay preparation, exact state
comparison, invalidation-cutoff discovery, and root-source certificates over
the small lane chunk `C`. These operations classify each active lane as:

1. `ordinary`: trusted paired state, supported topology/source, no repair or
   forced rebuild, and backlog at most five;
2. `full`: a supported boundary-zero generation reset, Grounded Repair,
   exact source/birth suffix invalidation, or backlog greater than five;
3. `invalid`: malformed or unpaired state, rollback protocol failure,
   unsupported topology, malformed source/hand geometry, or frontier above
   eight; or
4. `inactive`: caller padding or a completed game.

The full class is not an error. It is the exact repair/restore schedule for a
trusted archive/state pair. The invalid class has no adaptive or protected
generic fallback in the selected profile.

### 6.2 Ordinary work

Compact ordinary lane IDs on device. Iterate only to the ordinary count with
`lax.while_loop` or dynamic-bound `lax.fori_loop`. For one lane, gather exactly
five consecutive roots and apply one homogeneous five-item `vmap` of the
reviewed width-eight subset kernel. Mask roots after the target and scatter
only unique live roots. Thus peak subset-DP replication is five roots, not
`5*C` or `5*N`.

### 6.3 Full repair work

Compact full lane IDs separately and visit them sequentially. For each full
lane, form the complete fixed 73-root worklist, select the invalidated/missing
suffix, and process it in root chunks of static width `Kr` (initially eight).
Each root chunk uses a homogeneous `vmap` of the same exact width-eight subset
kernel. The last chunk scatters padding to an out-of-range dummy row with
`mode="drop"`; it never aliases root zero or root 72.

The full chronology stress envelope `q=0, target=72` executes ten root chunks
at `Kr=8` and solves all 73 roots. Authority-legal selected actions currently
end at boundary 71, so target 72 is a chronology/repair envelope rather than a
promise of a terminal selected action. One repair lane does not cause a
73-root solve in ordinary lanes. Unlike the current chronology batch, this
schedule also need not run a speculative five-root ordinary solve for a lane
already classified full.

Only after all selected roots pass their source/frontier certificates may the
lane clear its rebuild marker. The literal plan is constructed after ordinary
and full results have merged, exactly once for each semantic lane.

## 7. No-positive and positive historical lanes

Accepted-history construction remains fresh and coordinate-local. For every
chronology-exact lane it must retain the reviewed accepted-complete, Source,
root/frame, and all-false certificates.

The positive predicate is evaluated before factor IR construction:

```text
exists licenses.valid
       & licenses.positive
       & (licenses.kind == VIOLATION)
       & (0 <= licenses.root_boundary < target)
```

This is stored-row validity, not a later Source-activation predicate. It is the
reviewed prejoin theorem used by the current adapter.

A no-positive lane still runs the cheap complete-plan/root/Source guards. If
they pass, it returns the exact empty Mistaken Action resolution with
`pass_count=0`. It performs no factor rectangle packing, axis kernel, pair
join, or Source response scan.

Positive lane IDs are compacted. Factor IR construction is run only for those
IDs, with a scalar `any(positive)` guard around the whole branch. Invalid IR
does not enter either physical backend and invalidates only its own lane.

## 8. Hybrid historical root scheduling

### 8.1 Worklist and route

For one semantic group, flatten the static coordinates
`work_id = lane * 72 + root`. A positive-valid lane must compile every
`root_evaluable[root]`, not only roots with a locally positive license: Source
words can consume families at other Source transitions. For each such root,
compute:

```text
rank      = count(descriptor_valid)
scan_cost = sum over live rectangles and four axes of
            min(popcount(mask), 25 - popcount(mask))
```

The work masks are disjoint and exhaustive:

```text
empty = lane_positive_valid & root_evaluable & rank == 0
axis  = lane_positive_valid & root_evaluable & rank > 0 & scan_cost <= tau
pair  = lane_positive_valid & root_evaluable & rank > 0 & scan_cost > tau
```

`tau` is a static performance choice, not a semantic approximation. Both
backends implement the same exact five-family union. Backend validity is
conjoined with the lane certificate.

### 8.2 Axis roots

Compact axis work IDs and run only the dynamic live chunk count. Each chunk
has static width `Ka`; only this homogeneous axis kernel is vmapped. Padding is
computed at most `Ka-1` times in the last chunk and its scatter target is the
out-of-range sentinel.

The axis kernel may contain different live ranks inside one small chunk; its
device loop then runs to the chunk maximum. This divergence is bounded by
`Ka`, not by `N*72`. No axis call contains a pair conditional.

### 8.3 Pair roots

Split pair work by capacity bucket: ranks 1--2 use the rank-two kernel, 3--8
use rank eight, 9--16 use rank 16, and 17--42 use rank 42. Compact each bucket
and process only its live device chunks of width `Kp`. Each vmap invokes one
fixed-capacity pair kernel. It never vmaps the current scalar `lax.switch`, so
a rank-two item cannot execute rank 8/16/42 joins through batching.

Set `Kp=1` in the first executable. Width two is a later measured profile, not
an assumed default. The pair result for one historical root is
`uint32[5,12208]`; its dense join is `int32[5,625,625]`.

### 8.4 Exact streaming reduction

The current factorized value retains all five family masks for every root.
The complete integrated selected operation does not observe those diagnostic
masks. It can reduce each exact root result immediately.

Let the five compiled families be `F0..F4` in the current factorized order.
The existing query uses them only as:

```text
focus       = F0 & ~(F1 | F2)
good        = F3
source_word = F2 | F4
base_union  = focus | good
```

It then needs `base subset focus`, `base subset good`, the Source response,
and `base subset (base_union | response)`. Therefore the private integrated
IR need retain only:

- `base_union_words[72,12208]`;
- canonical `source_words[72,12208]` gathered through the exact Source map;
- two Boolean universal results per root; and
- scalar rules and Source/root metadata.

This is algebraically identical to the current `_query`; it does not discard a
semantic distinction. `TWO_SAVE` remains both the reviewed Violation family
and the reviewed Source family, and ordered Source equality remains unchanged.
The five-family root output is released after this reduction.

### 8.5 Two Source passes without a batched conditional

Run pass zero for compacted positive-valid lanes. Derive `disabled1`, then
compact only lanes with `fit0 & any(disabled1)`. Visit exactly that dynamic
count with a device `lax.while_loop`, run one scalar pass-one query per
iteration, and scatter it over pass zero. Finally require the reviewed
stable-cut equality. At source control-flow level an all-one-pass group enters
zero pass-one iterations, and a mixed group does not query ordinary peers;
optimized-HLO inspection must still confirm the physical schedule.

Empty physical bases retain protected empty-fold behavior: all semantic proof
outputs are false while validity remains a separate certificate.

## 9. Current action and selected fold

Current preparation consumes the same accepted history, physical context, and
final disabled-Source cut. It rebuilds the Source view, compiles current
writers, compacts the selected action, and conjoins current-complete, compact,
all-false, coordinate, Source, and classifier certificates.

The live integrated read snapshot now builds a private streaming program from
compiler-owned current rows and uses exact scalar, tiled-axis, or pair fold
algebra. The batch Module must preserve that private ownership while replacing
its scalar backend conditional with explicit lane buckets:

1. build the compact current program and all certificates for at most `S`
   lanes;
2. classify disjoint `scalar`, `axis`, `pair`, and `invalid` lane masks;
3. fold scalar lanes without physical masks;
4. compact axis lanes and visit only their dynamic chunk count at static width
   `Kca`; and
5. compact pair lanes and visit only their dynamic chunk count at static width
   `Kcp`, initially one.

Only homogeneous current kernels are vmapped. In particular, one current pair
lane must not batch the pair branch into axis or scalar peers, and one current
axis lane must not execute an axis fold for every padded outer lane. Padding
scatters through the same out-of-range sentinel rule as historical roots.
The read snapshot uses `tau_current=320`; as with historical `tau`, this is a
static route choice between exact kernels, not a semantic approximation.

The current program separates exact full-universe scalar groups and compacts
at most 180 nonconstant rectangles. A count above 180 fails its program
certificate; it cannot be truncated. Because the independent streaming
rereview rejected its former public caller-supplied provenance seam, the new
compiler-owned private composition still requires review that the integrated
writer/capacity certificates make this bound complete for every supported
current action. This architecture treats that as an exactness gate, not an
assumed optimization.

## 10. Exact failure propagation and state adoption

Every stage returns a value plus a Boolean certificate. Suggested failure bits
are topology/request, state/protocol, chronology source/frontier, accepted
capacity/Source, historical IR/backend/fixed point, current compilation,
selected compaction, final classifier, and a reserved `INTERNAL_OTHER` bit.
The catch-all bit is set whenever the conjunction fails without a more specific
bit, preserving the invariant that every execution-active invalid lane has a
nonzero diagnostic. Bits are diagnostic only; validity is the conjunction of
the actual stage certificates.

For each execution-active lane, first form the complete semantic certificate:

```text
semantic_valid = protocol_valid
             & chronology_exact
             & accepted_complete
             & historical_valid
             & current_complete
             & compact_complete
             & final_fold_valid

adopt          = execution_active & semantic_valid
follows        = where(adopt, final_follow, false)
violates       = where(adopt, final_violation, false)
next_retained  = tree_where(adopt, proposed_retained, old_retained)
next_carry     = BatchSelectedCarry(old_lanes, next_retained)
```

An inactive lane has zero failure bits, false semantic outputs, and unchanged
state. An execution-active semantically invalid lane has a nonzero failure bit,
false semantic outputs, and unchanged state. `valid_input` is
`execution_active & semantic_valid`; callers must consume it. False/false
without `valid_input` is not a valid neutral classification.

Grounded Repair is adopted only if its entire rebuilt suffix and all
downstream semantics validate. A valid projection update followed by a failed
historical or current certificate is not partially adopted.

The semantic result's `next_carry` deliberately keeps the pre-transition
archive. The workflow Adapter either pairs its retained field with the
accepted advanced archive, replaces both fields on terminal reset, or keeps
the entire old carry on failure.

At the workflow seam, archive, retained state, raw authority state, and the
failure latch must advance atomically. Authority and replay advancement may be
computed speculatively as pure values, but a lane adopts them only under the
workflow's accepted-action and semantic-valid predicate. A terminal lane
adopts the freshly reset authority/archive and a boundary-zero retained state
for the new Generation together. An invalid lane is frozen or surfaced as an
engine failure; advancing only its archive would make the next retained call
unpaired.

Archive advancement remains outside the audit's selected-action timing
bracket. The profiler may time the batch semantic Module and apply the cheap
atomic carry selection afterward, provided the same selection rule is used in
the actual workflow.

## 11. Transform rules

The implementation must follow these mechanical rules:

- `vmap` only homogeneous, fixed-small kernels: request/preparation at width
  `C`, five ordinary chronology roots, `Kr` repair roots, `Ka` axis roots, or
  one fixed-rank historical pair bucket of width `Kp`, one current axis bucket
  of width `Kca`, or one current pair bucket of width `Kcp`.
- Never `vmap` a scalar axis/pair, ordinary/full, no-positive/positive, or
  one-pass/two-pass conditional.
- Use scalar `lax.cond(any(mask))` around an entire optional bucket.
- Use fixed-capacity `nonzero(size=...)`, dynamic live counts, and rolled
  device loops. No host bucket, callback, Python turn loop, or dynamic array
  shape is allowed in the compiled step.
- Use `lax.map` only when every mapped slot is genuinely live, or put a scalar
  `cond` around each padded slot. A bare fixed-size `lax.map` does not compact
  work. Dynamic-count bucket execution should use `lax.while_loop`; the outer
  game-chunk composition remains `lax.scan`.
- Give padded work an out-of-range scatter target with `mode="drop"`; never
  map padding to lane or root zero.
- Keep plans, contexts, factor masks, and Source response tensors inside one
  semantic-group iteration. Scan outputs are compact Booleans, state, and
  counters only.
- Do not expose compiler IR through the Module Interface. Internal Adapters
  translate retained chronology, historical factors, and current plans.

These are source-level schedule guarantees. Optimized HLO and buffer analysis
are still required to learn whether XLA reserves both branch workspaces,
fuses loops, aliases state, or changes realized concurrency.

## 12. Logical byte envelopes

The following are exact logical payloads for named arrays, not a claim that
they are simultaneously materialized or a complete physical peak:

| Value | Bytes |
| --- | ---: |
| canonical archive, one lane | 254,500 |
| retained chronology state, one lane | 144,304 |
| call-local literal plan output, measured logical payload | 8,208,713 |
| historical descriptor validity plus masks `[72,42]`, `[72,42,4]` | 51,408 |
| existing historical full family words `[72,5,12208]` | 17,579,520 |
| existing historical Source words `[72,12208]` | 3,515,904 |
| proposed reduced base-union plus Source words | 7,031,808 |
| proposed focus/good universal bits | 144 |
| one historical pair join `[5,625,625] int32` | 7,812,500 |
| one historical root result `[5,12208] uint32` | 244,160 |
| historical axis/identity packed words | 4,883,200 |
| historical all-world packed words | 48,832 |
| current padded axis/identity words `[4,25,12288] uint32` | 4,915,200 |
| current padded all-world words `[12288] uint32` | 49,152 |
| one current grouped axis tile `[36,128] uint32` | 18,432 |
| one current base tile `[128] uint32` | 512 |
| one-cut Source card accumulator `[50,12208] uint32` | 2,441,600 |
| one-cut Source response `[72,12208] uint32` | 3,515,904 |
| shared physical base `[12208] uint32`, one lane | 48,832 |

The current streaming pair fallback compacts to its declared fail-closed
capacity of 180 nonconstant rectangles and has these source-shaped values:

| Value | Bytes |
| --- | ---: |
| left plus right `[36,180,625] int8` | 8,100,000 |
| joined `[36,625,625] int32` | 56,250,000 |
| grouped packed words `[36,12208] uint32` | 1,757,952 |
| named pair-fallback subtotal | 66,107,952 |

The current axis route streams 128-word tiles and need not retain the full
36-group packed output. With historical pair width one, current pair width one,
one Source query at a time, and shared axis constants, this illustrative
partial subtotal includes the named plan, descriptor, reduced-history, base,
root-result, query, and pair values:

```text
90,037,444 + S * (8,208,713 + 7,031,952 + 51,408 + 48,832) bytes
```

| Semantic width `S` | Illustrative partial subtotal | MiB |
| ---: | ---: | ---: |
| 1 | 105,378,349 | 100.497 |
| 2 | 120,719,254 | 115.127 |
| 4 | 151,401,064 | 144.387 |
| 8 | 212,764,684 | 202.908 |

This subtotal over-adds some sequential values but still omits prepared
replay arrays, accepted/current plan intermediates, chronology DP workspace,
compiler workspace, alignment, and raw authority state. It is a sizing
coordinate for known dominant values, not a conservative total or physical
peak bound. The formal source
bound is `O(C)` for prepared replay/chronology values plus `O(S)` for plans and
semantic transients plus the fixed kernel workspaces, independent of outer
`N` when `C` and `S` are capped.

Persistent inputs and outputs still scale with `N`. At `N=1024`:

```text
archive input                              260,608,000 bytes = 248.535 MiB
one retained-state batch                   147,767,296 bytes = 140.922 MiB
archive + input state + output state       556,142,592 bytes = 530.379 MiB
two archives + two states, if all distinct 816,750,592 bytes = 778.914 MiB
```

Input donation or aliasing may reduce realized storage but is not part of the
proof. The architecture prevents the 8,208,713-byte plan from scaling with
`N`: a naive width-1024 plan value is 8,405,722,112 bytes, about 7.828 GiB,
whereas this design retains at most `O(S)` lane-local literal, accepted,
current, and compact plan sets, never `O(N)` plan sets. Multiple plan-shaped
SSA values may overlap within each lane.

## 13. Work envelopes

Chronology uses the reviewed width-eight subset solver:

```text
one root       3 * 25 * 3^8 =    492,075 pair visits
ordinary lane 5 * 492,075   =  2,460,375 pair visits
full lane    73 * 492,075   = 35,921,475 pair visits
```

The design performs no ordinary five-root solve for a lane already classified
full. At batch width `N`, exact chronology work is the sum of five-root
ordinary lanes and 73-root-capacity exceptional suffixes, not `73*N`.

For one historical axis root of rank `r`, the explicit packed-word work is:

```text
5*W + W*(5*r + scan_cost), where W=12,208.
```

At `r<=42` and `scan_cost<=512`, this is at most 8,875,216 packed-word
operations. For one fixed pair bucket of rank `q`, the current five-group
matmul has:

```text
5 * 625 * 625 * q MAC slots
q=2:   3,906,250
q=8:  15,625,000
q=16: 31,250,000
q=42: 82,031,250.
```

Total historical backend work is the sum over actual axis and pair root
worklists. `Ka` and `Kp` change peak/makespan, not semantic work.

The current pair fallback has
`36*625*625*180 = 2,531,250,000` int8 MAC slots per pair-routed selected lane.
For the current axis route at rank `r<=180`, padded word width 12,288, and its
static scan limit 320, the analogous word-work ceiling before fold overhead is
`12,288*(36 + 5*r + scan_cost) <= 15,433,728`. These are still serious
throughput coordinates, not semantic defects. The batch design must report
current backend occupancy and work rather than hiding it behind a small
historical root benchmark.

Accepted-history compilation still has its fixed `H` scan and full writer
tables. The integrated streaming route pack is linear in its canonical
rectangle prefix rather than a root-by-full-license scatter. Source aggregation
has at most two 72-transition scans. All remaining loops retain their audited
five-player fixed capacities.

## 14. Meaningful widths

Report two widths for every run: outer simultaneous games `N` and semantic
concurrency `S`. Do not call `S` the batch size.

Suggested first static profiles are:

| Purpose | `N` | `C` | `S` | `Kr` | `Ka` | `Kp` | `Kca` | `Kcp` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scalar/reference | 1 | 1 | 1 | 8 | 1 | 1 | 1 | 1 |
| first concurrency | 2 | 2 | 1, 2 | 8 | 2 | 1 | 1, 2 | 1 |
| small batch | 4 | 4 | 1, 2, 4 | 8 | 4 | 1 | 1, 2, 4 | 1 |
| saturation probe | 8 | 8 | 1, 2, 4, 8 | 8 | 4, 8 | 1, 2 | 4, 8 | 1, 2 |
| wider games | 16+ | <=8 | measured <=8 | 8 | <=8 | 1, 2 | <=8 | 1, 2 |

Width one proves the complete schedule and minimizes memory. Width two is the
first useful parallel comparison. Width four tests modest plan concurrency.
Width eight is a stress/saturation coordinate, not the default. For `N>8`,
increase rolled chunk count rather than widening every heavy kernel.

Every width needs all-no-positive, all-positive-axis, all-positive-pair,
ordinary-only, repair-only, one-repair-among-ordinary, one-pair-among-axis,
one-second-pass, invalid-lane, inactive-padding, and terminal/reset cases. A
single aggregate p50 does not choose a schedule.

## 15. Semantic and integration blockers

### 15.1 Hard topology blocker

The audited checked-in production route is two-player, five-card, `H=89`,
21-action Hanabi at 1,024 lanes per device. This candidate is proved only for
five-player, four-card, `H=72`, 49-action Hanabi. The retained frontier theorem,
state schema, root capacities, action capacities, and factor geometry do not
generalize by changing one static integer.

Therefore this architecture can serve heterogeneous games only within the
five-player profile. It cannot be installed as the current checked-in
two-player production engine. Promotion requires either a five-player
production workload or a separately proved two-player specialization.

### 15.2 Batch-seam blocker

Both audited profiler and production paths currently place scalar selected
evaluation under an outer game `vmap`. The proposed worklists cannot affect
that composition unless action selection/prevalidation is hoisted, the batch
Module is called once on pre-transition lanes, and authority/replay advancement
is then applied lane-wise. Keeping the scalar wrapper in the environment
`vmap` recreates the exact memory/divergence problem this design addresses.

This refactor is semantically possible because all selected evaluations use
pre-transition lane/action values, but terminal reset and atomic archive/state
adoption must be preserved and re-reviewed.

### 15.3 Trust and failure blockers

The retained state is workflow-opaque, not cryptographically authenticated.
An untrusted or adversarially forged serialized state remains unsupported.
Checkpoint/restore must preserve the complete archive/state pair or force an
explicit trusted reconstruction protocol.

A lane-invalid bit also needs an owning workflow policy. The narrow public
`FollowViolation` schema cannot distinguish invalid false/false from a valid
neutral result. Until the wrapper latches or surfaces engine failure and makes
authority/archive/retained adoption atomic, fail-closed component results are
not a complete batch integration.

Mixed MCVP lanes are outside one executable by design. They require two static
program invocations, not a dynamic workaround.

### 15.4 Live private-seam proof blocker

The live adapter and private current streaming composition postdate the cited
component fixed points. In particular, `rectangle_count>180` currently fails
closed, but exact coverage of supported semantics requires a source theorem
that every compiler-owned current writer stays within 180 and that the private
gate carries the same current-coordinate, Source, all-false, and capacity
premises. Failing closed is not permission to reject a reachable supported
action. Until independent rereview closes this point, the architecture is
source-exact only conditionally on that private-seam theorem.

### 15.5 Performance blocker, not a semantic blocker

The private current scalar/axis/pair seam removes the former unconditional
905-row dense fold, but its pair fallback still has 2.53 billion MAC slots and
its axis route still scans the compact live rectangles across every word tile.
Neither current backend, the historical hybrid, nor the complete explicit
batch schedule has qualifying makespan or memory evidence. The latest
streaming-classifier rereview and the historical rereview require real
optimized-HLO, compiler-memory, process/device-peak, and whole-batch evidence.
Static architecture cannot settle those questions.

## 16. Evidence gates

Before implementation promotion, require:

1. scalar and batch protected differentials for both static MCVP profiles;
2. sequential fixed-seed games with state adoption at every pre-transition
   call;
3. same-generation Grounded Repair at `q=0`, late repair, backlog, generation
   reset, malformed state, unpaired restore, and Source-prefix change;
4. forced no-positive, axis, pair bucket edges 1/2/3/8/9/16/17/41/42,
   one-pass, and two-pass historical cases with exact family/query parity;
5. current scalar, threshold-neighbor axis/pair, Source-on/off, rank 180/181,
   every classifier, and both MCVP-profile differentials;
6. heterogeneous chronology/history/current buckets and padded scatter
   collision tests;
7. terminal authority/archive/retained reset and invalid non-adoption tests;
8. successful JIT, scan, and direct batch entrypoint tests without an outer
   scalar `vmap`;
9. optimized HLO inspection for bucket conditionals and rolled loops;
10. compiler argument/output/temp/code memory, process RSS, available device
   peak, transfers, first postcompile call, p50/p95/p99/max, failures and
   timeouts; and
11. whole-step makespan and throughput at `N=1,2,4,8,...`, including one
    repair, historical-pair, and current-pair lane among ordinary/axis peers.

The benchmark must time request preparation, chronology update, plan build,
historical resolution, current compilation, final fold, and state selection in
the same compiled step. Kernel-only timings cannot qualify the architecture.

## 17. Disposition

There is no source-level obstacle to exact device scheduling of heterogeneous
five-player lanes: ordinary/full chronology, no-positive/positive history,
axis/pair roots, and one/two Source passes can all be expressed with static
worklists and lane-local certificates.

There are, however, three unresolved integration conditions: the batch Module
must replace the scalar outer-vmap seam, state/archive/authority adoption must
be owned atomically, and the checked-in two-player production topology is not
supported. The new private current hybrid is additionally unreviewed in this
composition and remains a material measurement/throughput risk.

Accordingly this remains a **CONCEPTUAL batch architecture**, not a candidate
approval, finalist decision, or sub-second claim.
