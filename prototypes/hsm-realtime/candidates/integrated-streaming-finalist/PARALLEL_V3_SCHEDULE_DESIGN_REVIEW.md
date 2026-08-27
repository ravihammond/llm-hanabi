# Independent review: parallel-v3 exact-game route schedule

Date: 2026-08-27 (Europe/London)

## Verdict

**REVISE BEFORE IMPLEMENTATION.**

The proposal is honest about its claim boundary and has several good seams, but
the specified schedule is not yet a patch-ready route to the latency goal. The
main defect is not exact-G compilation itself. It is the rule that every route
has one vector width and serializes every sub-width route count. With `G=10`
and `Kgame=8`, the authentic corpus reaches six, then three, then one active
game near completion; the six- and three-lane turns therefore execute wholly
through scalar tails. Heterogeneous turns make the same degeneration happen
earlier, route by route. The all-live G=8 screen cannot falsify this failure.

The second blocker is that “homogeneous” is proved only at the outer route
name. The proposed Kgame-wide materialization and current-preparation maps wrap
data-dependent conditionals inside accepted-history, Source-graph, early-game,
and current compilation. Under `vmap`, JAX converts a batched `lax.cond`
predicate to selection; it does not preserve one scalar branch per lane. The
frozen HLO already identifies these nested conditional sites. Consequently the
design can both widen heavy branch work and remain one CPU `WhileThunk`.

There is also one concrete semantic hole: full-rebuild buckets numbered 1--10
omit the zero-root full route that v2 handles. Root-major historical scheduling
can be exact, but its mapping and Source-order proof need to be made explicit.
The memory numbers are useful scale facts, not a derived envelope, and the
compile gate must include G=10 and both static profiles.

This was a static, read-only review. No Python/JAX import, lowering, compilation,
candidate execution, or test was performed. The sole write is this review.

## Reviewed coordinate

| Artifact | SHA-256 |
| --- | --- |
| `PARALLEL_V3_SCHEDULE_DESIGN.md` | `62490a5d81bbbc448c73edfef8c050f02a89ab646669d278d2cf9dae4560f946` |
| negative common-caller diagnosis | `e8e727daef3bc5cc5ae4e8277ca3f61299148dcb49bc96fc6af588f65f042252` |
| compact v2 HLO review | `b01fd4a95cb43c9ccde9ce7c85c05e8f1823ddd96fd430fba4e763811137b4d6` |
| `parallel_batch_v2.py` | `c7f4c0787dea4f2693472d84305a6ede33295e95f4a9c3fc5af599d6090f6c79` |
| `parallel_batch_v2_common.py` | `393e6e0fe0c9e21040c16fa51382c3d45ce80c148672045caba46ab79d3d11ed` |
| `parallel_batch_v2_chronology.py` | `e782080c37ce1e82528eab6c7527997f15499786711be9e1177f1f56ff8f7ad7` |
| `parallel_batch_v2_history.py` | `48eff3b0e740361e18c1e87ed1ae7a8010fe95449b845c93788c3c0d850559bc` |
| `parallel_batch_v2_current.py` | `23dc8b1238d5f78789c5420171177841ea97f35d431178e3c10e22223630d4ae` |
| `parallel_batch_v2_semantics.py` | `f45cd64500fcc610d2d8cf7cff03286e09415897cd4bf5351400ff7adfc22769` |
| frozen scalar `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| frozen serial `batch.py` | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` |

The v2 compact HLO coordinate is JAX/jaxlib 0.4.33 on Darwin arm64,
`TFRT_CPU_0` (`integrated-streaming-finalist-parallel-batch-v2-hlo-compact-review.md:219-229`).
JAX 0.4.33 is the patch release immediately after 0.4.32 switched the CPU
backend to the thunk runtime. The relevant transformation contract is also
explicit in the official [`lax.cond` documentation](https://docs.jax.dev/en/latest/_autosummary/jax.lax.cond.html):
a batched predicate under `vmap` becomes selection. The official
[`pmap` documentation](https://docs.jax.dev/en/latest/_autosummary/jax.pmap.html)
distinguishes that vectorization from replica execution on separate XLA
devices.

## Blocking findings

### R1. One-width routing degenerates to serial work on supported turns

The interface selects K as one power of two (`PARALLEL_V3_SCHEDULE_DESIGN.md:63-80`),
and any route with fewer than K members becomes wholly scalar
(`PARALLEL_V3_SCHEDULE_DESIGN.md:94-98`). This is not just a rare remainder.
The documented G=10 action counts are
`53,51,55,56,55,54,52,53,54,54`
(`PARALLEL_V2_COMMON_CALLER_PERFORMANCE_DIAGNOSIS.md:57-62`). At global turns
53, 54, and 55, respectively six, three, and one games remain active. If those
lanes share an ordinary/materialize/current-scalar route, Kgame=8 produces
zero vector groups and six, three, and one serial kernel calls. Any route split
can create still more sub-eight scalar worklists.

Full-rebuild bucketing amplifies the issue: lanes must share one of ten wave
counts before Kfull=4 applies (`PARALLEL_V3_SCHEDULE_DESIGN.md:127-133`). A mixed
repair turn can therefore be entirely scalar even when several games are
active. Stable compaction also makes cost lane-order-sensitive: expensive
members in the remainder are serialized.

The proposed G=8 B0 screen (`PARALLEL_V3_SCHEDULE_DESIGN.md:255-259`) exercises
the easiest full-width case and cannot reject this topology. It can report an
excellent throughput ratio while the supported G=10 tail still misses one
second.

**Required correction:** make sparse and remainder behavior a first-class
design decision before implementation. Either:

1. use an exact mixed-radix route cascade (`8/4/2/1`, clamped by the route cap)
   so six lanes execute as 4+2 and seven as 4+2+1; or
2. specify a route-local donor policy with dropped writes and count its extra
   physical work, accepting that semantic exactness no longer means exact
   physical work.

The first choice adds compiled bodies and must pass a code-size/memory gate; the
second adds computation and must pass donor-independence and runtime gates. A
single K body plus an arbitrary-length scalar tail is not acceptable as the
default candidate for an every-turn deadline.

Add mandatory direct masks for counts `K-1`, `K+1`, and the G=10 active-count
sequence `10,9,8,6,3,1`, with the expensive lanes deliberately placed last.
The chronology screen must include mixed full-wave buckets whose populations
are below Kfull. Each such coordinate needs a synchronized maximum below one
second, not only parity and counters.

### R2. The proposed Kgame vmaps are not route-homogeneous

The design sends materialization, empty guards, factor building, Source
assembly, second queries, and current preparation through widened maps
(`PARALLEL_V3_SCHEDULE_DESIGN.md:140-151,168-178`). The outer labels are
homogeneous, but two critical kernels are not:

- `_materialize_one` calls literal compilation and `_atomic_inputs`
  (`parallel_batch_v2_semantics.py:42-49`). The frozen optimized HLO contains
  accepted-history, Source-graph, and early-game conditionals
  (`integrated-streaming-finalist-parallel-batch-v2-hlo-compact-review.md:98-110`).
- `_prepare_one` runs `_compile_current` and private-program compilation
  (`parallel_batch_v2_current.py:63-83`). Its inputs differ in history, final
  Source cut, action, capacity certificates, rectangle count, and scan cost.
  `prepare_current_action` rebuilds the Source graph and Early Game state
  (`src/obl/obl_train/conventions/h_group/history/interpretation.py:439-483`);
  those implementations contain the exact conditional/loop sites reported by
  the frozen HLO (`history/source_graph.py:433-477` and
  `rules/play_discard/early_game.py:115-122`).

`vmap` over a per-lane conditional preserves mathematical selection, but it can
evaluate both branches and add the game axis to branch intermediates. A
vmapped per-lane loop can likewise remain one batched loop whose trip count is
set by the slowest live lane. Separating only the final scalar/axis/pair fold
(`PARALLEL_V3_SCHEDULE_DESIGN.md:174-178`) does not remove these upstream
risks.

**Required correction:** call these widths provisional, not homogeneous.
Enumerate every dynamic `cond`/`switch` and data-dependent loop reachable from
each proposed vmap. Bucket a heavy branch on its selector before mapping, or
retain the scalar/Kh schedule when no cheap selector exists. Begin with width
two, as the negative diagnosis recommends
(`PARALLEL_V2_COMMON_CALLER_PERFORMANCE_DIAGNOSIS.md:208-222`), and widen a
specific kernel only after optimized HLO proves that no forbidden branch value
acquired Kgame and direct timing proves useful concurrency.

The static gate must inspect nested source sites, not merely assert that the
outer scalar/axis/pair masks are disjoint.

### R3. Full-rebuild bucket zero is missing

The design buckets full lanes only in 1--10 waves
(`PARALLEL_V3_SCHEDULE_DESIGN.md:127-133`). V2 permits a full route with zero
missing roots. Its `force_full` includes the retained
`requires_full_rebuild` flag (`parallel_batch_v2_chronology.py:94-97`), while
canonical-state validation does not require that flag to imply a positive
backlog (`chronology-retained/chronology_retained.py:250-382`). An otherwise
valid opaque state with `cached_through[observer] == target` and that flag true
therefore enters the full route with `root_count == 0`.

V2's `_full_chunked` performs no root wave, clears the rebuild flag, returns an
exact zero-solved update, and then refreshes evidence
(`parallel_batch_v2_chronology.py:155-203,281-324`). Omitting bucket zero either
loses that update or changes validity/state adoption. The fact that ordinary
owned-output histories may not generate this state is insufficient: the v3
interface claims unchanged validation and retained-adoption semantics for its
opaque carry.

**Required correction:** add a zero-wave full finalize route that exactly
matches v2—no subset call, clear the selected observer's rebuild flag, zero
solved roots/chunks, then the normal refresh/completeness path. Alternatively,
make positive backlog an explicit validated interface invariant and document
the intentional semantic change; that is not the current proposal.

### R4. Root-major scheduling needs a two-level identity map and a Source proof

Changing relation-kernel execution order is semantically safe only because
each root relation is pure and `_assemble` later performs the authoritative
per-lane query-before-add scan in chronological transition order
(`parallel_batch_v2_history.py:255-296`). The proposal retains that scan
(`PARALLEL_V3_SCHEDULE_DESIGN.md:140-146`) and waits for all relations
(`PARALLEL_V3_SCHEDULE_DESIGN.md:162-166`), which is sound in principle.

The mapping as written is underspecified. `live_lane_capacity` in
`work_id = root * live_lane_capacity + lane`
(`PARALLEL_V3_SCHEDULE_DESIGN.md:153-160`) must be the Python-static storage
capacity of the current positive group, never the dynamic factor-valid count.
Otherwise invalid lanes make division/modulo alias the wrong relation rows.
There are also two compactions to invert: original semantic lane -> positive
group slot, then positive group slot -> factor-valid assembly slot. The latter
must gather and scatter `value`, all three relations, `within`, and validity
together. A factor-invalid positive lane must retain the exact `no_family`
fallback; it is not a no-positive lane.

Line 232 says “game-major root ordering,” contradicting the root-major change
at lines 153--166. That is a patch-blocking typo in an HLO proof obligation.

**Required correction:** define the identities exactly as:

```text
group_slot = work_id % static_group_capacity
root       = work_id // static_group_capacity
game_lane  = positive_ids[group_slot]
```

Mask factor-invalid slots without changing `static_group_capacity`; scatter
relations to `(group_slot, root)`, then gather factor-valid assembly inputs with
one shared ID vector and scatter results back through both maps. Replace
“game-major” with “root-major.” Add a private differential that compares the
complete relation tensors before Source assembly, the stage-0 result, the final
disabled Source cut, pass count, and final Mistaken Action result at B51 and
B71. Follow/Violation parity alone is too late to localize a chronology error.

## High-risk claims and missing gates

### R5. “Physical work” counters cannot prove physical execution

The design says non-root physical lanes equal logical lanes exactly
(`PARALLEL_V3_SCHEDULE_DESIGN.md:180-196`). Source scheduling can prove that no
padding ID is passed to a route kernel. It cannot prove which operations XLA
executes after a vmapped conditional becomes selection. These counters are
scheduled-invocation evidence, not physical-work evidence.

Rename them `scheduled_vector_lanes`, `scheduled_scalar_lanes`, and
`scheduled_groups`, and require:

```text
logical = scheduled_vector_lanes + scheduled_scalar_lanes
scheduled_vector_lanes = scheduled_groups * static_width
vector_ids and scalar_ids are unique, disjoint, and their union is the route
```

For full chronology also report logical roots, root-wave slots, selected root
slots, and padded root slots; a wave count alone hides up to seven physically
evaluated root slots. Reserve “physical” for optimized-HLO and measured runtime
evidence. Clarify that one K-wide body plus one scalar body is expected; the
current “duplicated width variants” rejection at lines 252--254 is otherwise
ambiguous enough to reject the intended scalar tail.

### R6. The 1.5-GiB number is a rejection threshold, not an envelope

The arithmetic at `PARALLEL_V3_SCHEDULE_DESIGN.md:234-242` lists useful lower
level payloads, but it does not establish simultaneous liveness. Kgame=8
materialization retains plans plus accepted history and direct context while
Kh=4 factor values/relations/assemblies and current programs are consumed.
Nested vmapped conditionals can add Kgame to both branches. Full chronology has
a distinct Kfull-by-Kr subset workload. Vector and scalar variants also both
exist in the executable. None of those overlaps is bounded by adding the four
listed payloads.

The v2 `164,737,376` temporary bytes and 4.21-GiB process high-water belong only
to N=16/C=8/S=2/off/B0 and the latter includes a 665-MiB HLO string and parsing
(`integrated-streaming-finalist-parallel-batch-v2-hlo-compact-review.md:199-217`).
The earlier 949-MiB value is explicitly a naive scalar multiplication before
other owners and allocator overhead
(`historical-factorized-rereview.md:478-485`). It cannot justify the v3 guard.

Keep `<1.5 GiB temporary` and `<12 GiB process high-water` as empirical stop
conditions, but remove any implication that the source arithmetic predicts
them. Capture compilation/RSS before materializing or parsing the optimized-HLO
text, or use separate processes, so evidence collection does not become the
measured peak.

Compile-only G=8 is insufficient. At G=8, `G == Kgame`, so a shape census
cannot distinguish an expected Kgame temporary from an accidentally G-wide
heavy carry/output. G=10, where `G != Kgame`, is the necessary structural
coordinate. Add compile-only G=10 for both MCVP profiles before executing G=10.
Reject any plan, factor, relation, Source, or pair buffer whose leading axes
exceed its declared route cap, whether it is an output or a temporary. The
current output-only wording at lines 230--231 and 252--254 is nearly vacuous
because the public result never intentionally exposes these values.

### R7. Exact G creates a finite but material executable fleet

Closing over every `G in 1..10` and both MCVP values
(`PARALLEL_V3_SCHEDULE_DESIGN.md:54-61,113-116`) creates at least twenty v3
program shapes. It is linear, not combinatorial, but each frozen v2 coordinate
already produced a 697-MB optimized-HLO string, 19.4 MB of generated code, and
roughly 66 seconds of lower-plus-compile wall. V3 cannot assume those numbers,
but they show why twenty identities are operationally material.

The common caller currently creates new program and rollout closures inside
each execution (`parallel_v2_common_caller.py:606-622,684-743`). Without a
long-lived cache keyed by exact source manifest, G, profile, backend, and shape,
even repeated use of one coordinate can compile again. Corpus-shaped outer
rollout closures can multiply identities further.

**Required correction:** specify whether the installed profiler intentionally
compiles one isolated executable per process or maintains a bounded cache. Add
a compile-manifest identity, per-coordinate lower/compile/RSS/code-size record,
and an eviction/residency policy. Validate `type(game_width) is int` (so
`True` is not accepted as G=1) and `type(mcvp_enabled) is bool`. Do not call all
twenty programs resident or cheap until measured.

### R8. `vmap` does not establish multi-core CPU execution

The design correctly disclaims this at lines 7--10 and correctly makes one-core
execution a rejection at lines 255--259. The stronger static conclusion is:
the proposed vmaps cannot *guarantee* escape from one-core execution. `vmap`
pushes a batch axis into primitives; unlike `pmap`, it does not assign replicas
to devices. On the observed single `TFRT_CPU_0`, XLA may use intra-operation
threads or SIMD, but a control-flow-heavy batched program can still execute as
one thunk. The 48-minute v2 sample is direct evidence that this can happen, not
proof that v3 will do so.

Define useful concurrency mechanically:

```text
throughput_ratio = (G / median_wall_G) / (1 / median_wall_1)
effective_cores  = process_cpu_seconds / candidate_wall_seconds
```

Measure process-tree CPU time over the synchronized candidate interval, not one
instantaneous sample, and publish the sample count and every raw wall. Require
both `throughput_ratio >= 2` and a predeclared effective-core margin above 1.0.
An HLO batch dimension is not this evidence.

Pair memory can remain capped while other routes widen only if optimized HLO
retains historical/current pair joins at leading width two and buffer assignment
contains no Kgame/G pair equivalent. That is plausible from the route separation,
but it remains a compiler fact at each static profile. If vmap fails the direct
screen, the proposed separate logical-CPU-device experiment is the right next
prototype (`PARALLEL_V3_SCHEDULE_DESIGN.md:274-279`); forcing CPU devices must
happen before any JAX import, and the experiment must measure aggregate RSS and
shard gather/scatter rather than assuming free parallelism.

## Interface and ADR note

The `run_masked_route` seam has good locality if it owns compaction, exact ID
partitioning, scatter, and counters. It should not expose per-route widths to
callers. Exact G also removes N-G public padding, and keeping plans/relations out
of the rollout carry is the right depth.

For the research prototype, compact schedule evidence may remain in the private
result. Promotion must still obey ADR 0024: selected-action training exposes
only `FollowViolation`, and Selected Rollout Timing owns its process result.
Route counters cannot silently become a new training sidecar or a second
semantic operation. The design's final ADR warning
(`PARALLEL_V3_SCHEDULE_DESIGN.md:281-288`) is correct; make the prototype-only
status of schedule counters explicit as well.

## What survives review

Subject to the corrections above, these choices are sound:

- one exact-G public carry and no N-G heavy semantic padding;
- disjoint ordinary/full, no-positive/positive, historical axis/pair-rank, and
  current scalar/axis/pair worklists;
- pair caps Kp/Kcp=2 pending HLO and runtime-memory confirmation;
- Kr=8 full-root waves with dropped final-wave writes;
- per-lane sequential query-before-add Source assembly after all root relations;
- final retained-state adoption only under the complete lane-valid bit;
- one ordered start/stop bracket with all-retained-leaf completion and commit
  after stop; and
- stopping at the first failed direct falsifier instead of running another
  complete long workflow.

## Patch-ready disposition

Revise the design in this order:

1. replace the one-width-plus-unbounded-scalar-tail rule or explicitly demote it
   to a falsifier, and add shrinking/sparse/worst-tail masks;
2. inventory and bucket nested conditionals before widening materialization and
   current preparation; start those kernels at width two;
3. add the zero-wave full route;
4. define static root-major identities, both inverse compaction maps, and private
   relation/Source-cut differentials;
5. rename source counters from physical to scheduled and add exact equations and
   full-root padding counts;
6. add G=10/off and G=10/on compile-only HLO/buffer/RSS gates, separated from HLO
   text collection;
7. define the executable-cache/manifest lifecycle for the twenty exact-G/profile
   identities; and
8. define raw throughput/effective-core calculations before any performance run.

After those changes the design is safe to implement as an isolated prototype.
It is not currently evidence that route vmap will use more than one CPU core,
and its present scalar-tail rule makes sub-second performance on every supported
turn unlikely even if the full-width G=8 screen passes.

---

## Superseding recheck of design `97e385bf`

Recheck coordinate: `PARALLEL_V3_SCHEDULE_DESIGN.md` SHA-256
`97e385bf3fd3e20683619f97c84d3c9f897922369603a03740de6da10b83733b`.
This short recheck supersedes the disposition above for that new design only.
It was again static: no Python/JAX import, test, lowering, compilation, or
candidate execution was performed.

### Verdict: **REVISE REMAINS**

The revision closes the requested R1--R8 obligations at the individual-route
level:

- R1: 8/4/2/1, 4/2/1, and 2/1 exact mixed-radix groups replace unbounded scalar
  tails, with sparse counts, permutations, and G=10 shrinking masks required
  (`PARALLEL_V3_SCHEDULE_DESIGN.md:75-102,420-449`).
- R2: materialization and current preparation start provisionally at 2/1; their
  nested selector inventories are minimum sets, unknown selectors block
  widening, and divergent width-one/two HLO screens are mandatory
  (`PARALLEL_V3_SCHEDULE_DESIGN.md:112-123,180-195,235-255,434-439`).
- R3: bucket zero now exactly clears the rebuild flag without subset work and
  rejoins v2 refresh/completeness (`PARALLEL_V3_SCHEDULE_DESIGN.md:153-166`).
- R4: root-major storage uses static P, names both inverse maps, preserves the
  factor-invalid fallback, orders Source assembly after all relations, and adds
  private B51/B71 differentials (`PARALLEL_V3_SCHEDULE_DESIGN.md:201-231`).
- R5: counters are correctly limited to scheduled source work, have exact
  partition equations, and separately expose selected/padded root-wave slots
  (`PARALLEL_V3_SCHEDULE_DESIGN.md:257-307`).
- R6: G10/off and G10/on each have separate clean-RSS and HLO-text workers;
  temporary as well as output shapes are checked, and the numerical memory
  bounds are explicitly rejection thresholds rather than predictions
  (`PARALLEL_V3_SCHEDULE_DESIGN.md:352-395,425-428`).
- R7: the twenty direct `(G, profile)` coordinates have strict types, manifests,
  one-executable isolated workers, process-exit eviction, and a separately
  identified corpus-closing rollout executable
  (`PARALLEL_V3_SCHEDULE_DESIGN.md:322-350`).
- R8: throughput and effective-core equations, raw CPU/wall records, thresholds,
  and the independent logical-device fallback are explicit
  (`PARALLEL_V3_SCHEDULE_DESIGN.md:402-418,458-463`).

One implementation-blocking dataflow contradiction remains. Literal/atomic
materialization and current preparation/program build have execution cap two,
while positive factor/Source lanes claim cap four and current scalar/axis folds
claim cap eight (`PARALLEL_V3_SCHEDULE_DESIGN.md:104-123`). Those later route
masks do not exist until their upstream values have been built: positive status
reads `atomic.history` (`parallel_batch_v2_history.py:498-512`), and current
scalar/axis/pair status reads the prepared program
(`parallel_batch_v2_current.py:222-242`). To combine four positive lanes or
eight current lanes from several 2/1 producer groups, v3 must do one of three
things:

1. retain plans/atomic inputs/programs in a wider bounded staging arena;
2. scatter them into G-wide intermediates; or
3. recompute upstream compilation for the downstream grouping.

The design permits none. It says those values remain local to their declared
cascade width (`PARALLEL_V3_SCHEDULE_DESIGN.md:132-136`) and rejects any
temporary above its declared cap (`PARALLEL_V3_SCHEDULE_DESIGN.md:352-365`).
Running the whole semantic pipeline inside each width-two materialization group
would be exact, but then the advertised factor-width-four and fold-width-eight
groups cannot form. Recomputing would change compiler invocation counts and
the intended one-build-per-lane schedule.

**Required correction:** define a bounded semantic staging arena and distinguish
producer execution width from stored arena width. For example, an arena A may
be filled through 2/1 materialization groups, retain each lane exactly once,
run positive routes at `min(4,A)`, fill current programs through 2/1 groups,
then run final routes at `min(8,A)` before the arena is discarded. State whether
A is 2, 4, or 8; process larger G through exact arenas; expose both execution
and storage caps in counters/manifests/HLO gates; and include the arena's plan,
atomic, Mistaken, and program liveness in the memory rejection. If A=2 is
chosen to avoid wider storage, cap every downstream lane route at two and do
not claim four/eight game concurrency. No semantic lane may be rematerialized.

A smaller ambiguity also needs one sentence before implementation. Historical
axis/pair route counts can be far greater than ten, but the decomposition table
and static count gate cover only 1--10 (`PARALLEL_V3_SCHEDULE_DESIGN.md:83-102,420-424`).
Specify that the cap-width branch contains a rolled loop with
`groups_K = count // K`, followed by the binary decomposition of `count % K`;
otherwise “one static branch per width” can be read as at most one group of each
width and cannot consume a 72P-root worklist. Add static identities at 0, K-1,
K, K+1, 2K, 71, 72, and `P*72`.

All eight original review corrections are therefore closed in intent, but the
cross-stage lifetime/seam is not yet implementable without violating a stated
memory cap or changing work counts. Resolve that arena contract and the
arbitrary-count loop wording; a subsequent static recheck can then mark the
design **READY TO IMPLEMENT AS AN ISOLATED PROTOTYPE**. Runtime qualification
would, correctly, remain entirely unclaimed.

## Final superseding recheck: design SHA-256 `057f6020...6217`

### Verdict

**REVISE: THE ARENA AND ARBITRARY-COUNT BLOCKERS ARE CLOSED, BUT ONE FROZEN-V2
SEMANTIC CONTRADICTION REMAINS.**

This final pass reviewed exact design SHA-256
`057f60203e11089519ac394448fb79914a05048020e030bc17fb7df72f3c6217`
against the two blockers in review SHA-256
`f93e26dcbe54d0ddb27f5eedef3c962f78abe0953a4b19d020ac7a533650851e`.
It was static only: no Python/JAX import, lowering, compilation, execution, or
test was performed. The only write was this appended verdict.

### The requested lifetime and count corrections now pass static review

The A8/A4/A2/A1 arena is now a coherent internal seam. Semantic IDs are
uniquely partitioned, including G=10 as A8+A2, with no padded semantic arena
(`PARALLEL_V3_SCHEDULE_DESIGN.md:154-165,358-370`). Each arena fills plan and
atomic slots once through 2/1 producers, retains those values, computes and
discards cap-four history workspace, fills current programs once through 2/1
producers, runs cap-eight scalar/axis or cap-two pair routes, scatters compact
outputs, and dies before the next arena starts
(`PARALLEL_V3_SCHEDULE_DESIGN.md:167-210`). This closes the prior
rematerialization-versus-downstream-width contradiction.

The storage/execution distinction is also explicit and conservative. Stored
arena values may lead with A <= 8; producer scratch is capped at two,
factor/Source workspace at four, pair workspace at two, and scalar/axis work at
eight (`PARALLEL_V3_SCHEDULE_DESIGN.md:202-210`). Per-arena counters require
exactly one plan, atomic, and current-program build per semantic ID
(`PARALLEL_V3_SCHEDULE_DESIGN.md:372-409`); the manifest records storage caps,
execution caps, lifecycle, and no-rematerialization separately
(`PARALLEL_V3_SCHEDULE_DESIGN.md:452-476`). The phase table names all retained
owners, partial outputs, scratch, and non-overlap, and explicitly forbids
qualification from assuming early death or rematerialization
(`PARALLEL_V3_SCHEDULE_DESIGN.md:484-529`). The isolated 20-program lifecycle
and four-way G10/off/on clean-RSS-versus-HLO separation remain explicit
(`PARALLEL_V3_SCHEDULE_DESIGN.md:454-482,544-559`). No undeclared A-leading
dense pair or Source relation is licensed by this contract.

The arbitrary-count rule is now exact. For every cap K it rolls exactly
`q = floor(c/K)` full K groups, then consumes the binary remainder once, in
compact-ID order (`PARALLEL_V3_SCHEDULE_DESIGN.md:81-92`). The identities at
0, K-1, K, K+1, 2K, 71, 72, and P*72 are correct, including P*72 as the
exclusive root-major sentinel rather than a work item
(`PARALLEL_V3_SCHEDULE_DESIGN.md:94-108`). One static cap body is dynamically
reused; smaller remainder bodies occur at most once
(`PARALLEL_V3_SCHEDULE_DESIGN.md:125-129`). Thus a 72P historical worklist is
fully consumed without cloned bodies or an unbounded scalar tail.

### Remaining blocker: chronology-ready lanes are semantic lanes

The design first says arenas contain the execution-active lanes that v2 sends
through semantic materialization, but then says “Ready ... lanes enter no
arena” (`PARALLEL_V3_SCHEDULE_DESIGN.md:156-163`). In this document “ready” is
the chronology-ready route: it is also said to perform no *subset* work
(`PARALLEL_V3_SCHEDULE_DESIGN.md:233-236`). Frozen v2 does not omit those lanes
from semantics:

- `_classification` includes `ready` in `scheduled`
  (`parallel_batch_v2_chronology.py:107-117`).
- `schedule_chronology` seeds ready lanes with exact retained state, refreshes
  them, and returns the final exact mask as `ChronologySchedule.scheduled`
  (`parallel_batch_v2_chronology.py:273-297,323-325`).
- `parallel_batch_v2.py` passes that exact mask directly to
  `run_compacted_semantics` and uses its semantic validity for adoption
  (`parallel_batch_v2.py:127-142`).

Therefore a chronology-ready, execution-active, final-exact lane does zero
chronology subset work but still requires one semantic materialization,
history/current evaluation, result, and proposed-state decision. Excluding it
from every arena changes outputs, retained adoption, and producer/route
counters. It also contradicts the arena's own stated stable union of compact
semantic IDs (`PARALLEL_V3_SCHEDULE_DESIGN.md:377-381`).

**Patch-ready correction:** replace the last sentence at design line 163 with:

> Chronology-ready lanes perform no subset-solving work but enter exactly one
> semantic arena whenever the final chronology exact mask selects them. Only
> inactive/invalid/inexact, completed-donor, and mask-padding lanes enter no
> semantic arena.

Define the arena compact-ID set as exactly the nonzero IDs of final
`ChronologySchedule.scheduled`, not as only ordinary/full chronology routes.
Add a static identity and protected differential for all-ready and mixed
ready/ordinary/full inputs: ready lanes must contribute zero chronology roots
but exactly one plan, atomic, and current-program build and exactly one final
semantic scatter.

With that narrow correction, the prior arena-lifetime and arbitrary-count
objections remain closed and the design can be marked **READY TO IMPLEMENT AS
AN ISOLATED PROTOTYPE**. At the reviewed hash, however, exact frozen-v2
semantics require **REVISE**.

## Final closure recheck: design SHA-256 `6087c44b...981ba`

### Superseding verdict

**READY TO IMPLEMENT AS AN ISOLATED PROTOTYPE.**

This short static-only pass reviewed exact design SHA-256
`6087c44b27b68d4011ce8eb45946555a5aa69c911d0aeffb57078f6c250981ba`
against the sole remaining blocker in review SHA-256
`ac99e63a4259228fc4685ba33653a8cf09214ae9dd22355156585887d8eff83d`.
No Python/JAX import, lowering, compilation, execution, or test was performed.
The only write was this appended verdict.

The blocker is closed at the chronology/semantics seam:

- The final post-refresh `ChronologySchedule.scheduled` mask is now the sole
  authority for semantic-arena membership, and it is passed unchanged to
  compaction. Ordinary/full subset masks, the initial requested mask, and
  `execution_active` cannot replace it
  (`PARALLEL_V3_SCHEDULE_DESIGN.md:163-171,242-245,265-268`).
- A chronology-ready lane explicitly performs zero subset solving, roots,
  waves, and root slots, yet every ready lane selected by that final-exact mask
  proceeds through materialization, history, current evaluation, result, and
  proposed-state selection in exactly one semantic arena
  (`PARALLEL_V3_SCHEDULE_DESIGN.md:255-263`).
- The exclusion set is exactly inactive, invalid, final-inexact,
  completed-donor, and mask-padding lanes. It is declared to be an invariant
  already represented by the final mask, not a second post-mask filter
  (`PARALLEL_V3_SCHEDULE_DESIGN.md:163-171,390-406`).
- Arena identities are the stable nonzero IDs of the final mask. Per selected
  ID, plan, atomic, current-program, and final semantic scatter multiplicities
  are each exactly one, including ready IDs
  (`PARALLEL_V3_SCHEDULE_DESIGN.md:413-454`).
- The all-ready identity requires zero chronology subset work but r semantic
  arena lanes and r plan/atomic/program builds and scatters. Final result,
  failure, validity, and retained state still use the normal complete
  lane-valid adoption decision
  (`PARALLEL_V3_SCHEDULE_DESIGN.md:479-500`).
- Static and protected gates now require the final-mask authority, the all-ready
  zero-root/one-build/one-scatter identity, all-ready and mixed
  ready/ordinary/full cases, exact result/state/semantic-mask parity, and the
  normal retained-adoption decision
  (`PARALLEL_V3_SCHEDULE_DESIGN.md:659-667,689-697`).

This wording matches frozen v2's rule that chronology-ready lanes bypass
subset reconstruction but remain selected for compacted semantics and normal
adoption. It also supplies source-counter identities and falsifiers that would
catch the prior omission. The `ac99e63a...` REVISE verdict is therefore
superseded; no static design blocker remains.

This is implementation readiness only. The design remains explicitly
unimplemented and unmeasured, and makes no claim that it compiles, fits the
memory/RSS gates, escapes one-core CPU execution, meets latency, or passes
protected equivalence (`PARALLEL_V3_SCHEDULE_DESIGN.md:720-727`).
