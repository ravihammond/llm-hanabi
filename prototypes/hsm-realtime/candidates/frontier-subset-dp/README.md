# P1: exact frontier residual-capacity subset DP

Run the hand-driven logic inspector:

```bash
uv run python prototypes/hsm-realtime/candidates/frontier-subset-dp/inspect_demo.py
```

Status: component prototype pending independent review. It is not an
end-to-end selected-action implementation, a finalist, a qualifying candidate,
or evidence that complete HSM is sub-second.

## Question and exact seam

Can the current emitted physical-copy feasibility layer be replaced by a
small, exact, statically shaped subset DP once all semantic narrowing has
finished, while returning every supported card--identity edge rather than only
a satisfiability bit?

This prototype answers that narrow question for Standard Hanabi under the
independently source-reviewed frontier/cardinality preconditions in
`../../evidence/current/frontier-cardinality-lemma.md` and
`../../evidence/reviews/frontier-cardinality-proof-review.md`:

- 25 identities have copy counts `(3,2,2,2,1) * 5`;
- valid singleton rows outside the frontier consume fixed copies;
- all remaining nonsingleton rows fit a compact frontier of at most four cards
  for current emitted ONTIC frames and at most eight for current emitted
  non-ONTIC frames;
- current emitted Cardinality rows add only these standard-copy upper bounds;
- all valid card domains are nonempty low-25-bit masks after semantic
  propagation.

`solve_frame_4` and `solve_frame_8` take the complete source-shaped fixed shapes
`identity_domains[50]: uint32` and `card_valid[50]: bool`. They count singleton
copies, derive residual capacities, compact nonsingletons, run the DP, and
scatter exact support back to all 50 rows. This full component path—not just a
microkernel—is the benchmark boundary. `card_valid` owns row membership:
invalid rows may retain the protected preparer's full 25-identity mask (or any
other payload) and are canonicalized to zero inside the compiled boundary.
Only valid rows are checked for bits outside the low 25 identities.

The compact APIs accept `[4]` or `[8]` padded domains, a prefix count, and
`residual_counts[25]`. An empty active domain is structurally valid but
unsatisfiable. High identity bits, nonzero padding, an out-of-range count, or a
caller-supplied residual outside the Standard-deck range returns
`valid_input=False`, `satisfiable=False`, and zero support. A negative residual
derived by the full-frame wrapper from too many singleton copies is a valid but
physically unsatisfiable frame.

`frontier_within_bound=False` is an explicit unsupported-seam result, never a
heuristic answer. The reviewed source theorem says supported current-emitted
frames do not reach it. If later source writers violate that theorem, an
integrated design must invalidate this specialization and use another exact
route; it must not treat the returned false satisfiability as an HSM answer.

## Algorithm

Let `A` be the compact active-card set and `r[q]` the copies of identity `q`
remaining after fixed singleton rows. The DP state is:

```text
F[q,S] = identities 0..q-1 can assign exactly card subset S
F[0,empty] = true
F[q+1,S union T] |= F[q,S]
  for T disjoint from S,
      every card in T permits q,
      |T| <= r[q]
```

The implementation precomputes the `3^W` disjoint `(S,T)` pairs using a
ternary digit per padded card: unused, in `S`, or in `T`. Thus its static JAX
work does not materialize the dense `4^W` Cartesian matrix. A reverse table
`R[q,U]` records whether identities `q..24` can assign exactly `U`. Edge
`(card c, identity q)` is supported iff some disjoint pair has:

```text
F[q,S]
c in T
T allowed for q and |T| <= r[q]
R[q+1, A - (S union T)]
```

The output ORs all such identity bits for each card. If no path reaches `A`,
all support is zero.

Correctness follows by a two-way witness map. A DP path partitions frontier
cards by assigned identity and respects the residual count of every identity;
labeling identical physical copies constructs a card-to-copy matching. Any
complete matching groups its cards by copy identity and gives one DP path.
The forward/reverse support condition holds exactly when an eligible edge
occurs on at least one such full path. Singleton rows are fixed assignments,
so subtracting them before the DP and restoring them after a satisfiable solve
preserves precisely the current matcher's identity-level output.

For frontier size `n`, the logical recurrence takes `O(25 * 3^n)` transitions
for each of the forward, reverse, and support passes, and
`O(25 * 2^n + 3^n)` storage. Static padded execution is therefore bounded by
`3 * 25 * 3^W`: 6,075 pair visits at `W=4` and 492,075 at `W=8`, plus fixed
preprocessing/reconstruction. These are operation counts, not wall-clock or
complete-HSM bounds.

## JAX and batching

`frontier_dp.py` exposes independently compiled width-4 and width-8 functions
and `vmap` batch entry points. Every loop on the executed path is `lax.scan` or
a vector primitive; shapes are fixed, no Python loop or host callback occurs
inside JIT execution, and the implementation does not enable 64-bit mode.
Different declared batch widths compile ahead of gameplay as distinct fixed
shapes. The benchmark reports whole-batch makespan and throughput; it never
divides makespan by batch width and relabels that quotient as measured turn
latency.

Only topology constants (`2^W` subsets and `3^W` disjoint pairs) are captured
in each compiled executable. There is no semantic result cache, persistent
state, hash, or cross-turn reuse. Every domain/card-valid change recomputes the
full component, so cache construction and invalidation cost are both zero.
Changing the deck, identity count, frontier-width theorem, or canonical input
contract requires a new specialization and compilation.

## Modelled and unmodelled semantics

Modelled exactly within the seam:

- Standard-deck identity multiplicities and residual singleton consumption;
- global correlated physical witnesses (including Hall conflicts);
- satisfiability and the union of all exactly supported identity edges;
- empty domains, exhausted copies, duplicate identities, source-shaped padding,
  and explicit malformed/bound status;
- full 50-row preprocessing/reconstruction, static JIT, and batched `vmap`.

Not modelled:

- replay, observer projections, chronology, convention compilation, priority,
  Action Licenses, Follow/Violation masks, Sources, Mistaken Action,
  three-valued Applications, Decisions, Guards, Semantic Cells, or Knowledge
  fixed points;
- proof that every reachable current frame satisfies the 4/8 frontier bound
  (the source-reviewed lemma remains separate and still needs reachable-game
  differential falsification);
- general representable Cardinality rows such as lower bounds, multi-identity
  masks, proper member subsets, Guards, or Sources;
- current `FrameSolution` diagnostic counters, which are not physical semantic
  outputs;
- end-to-end selected-action timing, state retention, or training integration.

Accordingly, passing this component cannot establish HSM semantic parity or a
hard sub-second selected-action gate.

## Correctness reproduction

Run the complete suite in one pytest process. This keeps all read-only protected
oracle use inside one bounded invocation:

```bash
uv run pytest prototypes/hsm-realtime/candidates/frontier-subset-dp/test_frontier_dp.py -q
```

`MEASURED`: all 15 collected tests passed on the environment below. The suite
includes an independent augmenting-path oracle, a brute-force oracle,
2,304 exhaustive reduced two-card/three-identity instances, 128 fixed-seed
heterogeneous compact instances, 16 fixed-seed full-frame comparisons with the
protected matcher, exact support filtering, empty/exhausted/negative copy
cases, duplicate identities, padding, `n=0/4/8`, bound overflow, and malformed
rejection. A separate protected differential covers one valid singleton plus
49 invalid full-mask rows and a five-player initial-deal-shaped frame with 16
visible singletons, four hidden ambiguous rows, and 30 invalid full-mask rows.
The suite also constructs a real seed-0 Turn-0 frame through protected replay,
plan compilation, domain preparation, and Cardinality propagation; its unused
rows remain full-mask and its complete output matches the protected matcher.

## Benchmark reproduction and evidence

Generate fresh synchronized evidence:

```bash
uv run python prototypes/hsm-realtime/candidates/frontier-subset-dp/benchmark.py \
  --batch-widths 1,2,4,8,16,32,64,128,256,512,1024 \
  --warmups 5 --repetitions 30
```

The harness records a fresh-process import probe, host-to-device transfer,
lowering, compilation, first post-compilation execution, synchronized warmed
samples, output transfer, p50/p95/p99/maximum/variance, deadline exceedances,
whole-batch throughput, XLA executable memory analysis, a separate logical
array estimate, process peak RSS, and failures. Each four-lane pattern contains
three capacity-filled maximum-frontier frames (including one Hall failure) and
one sparse, source-padded half-frontier frame whose invalid rows retain the
full mask. Preprocessing, source canonicalization, compaction, DP, support
reconstruction, and scattering are inside the compiled boundary.

- Raw results: `raw-results.json`
- Environment: `environment.json`

### Committed component measurement

`MEASURED` on 2026-08-26: Apple M3 (`Mac15,3`), 16 GiB RAM, eight logical
CPUs, one JAX CPU device, macOS 26.3.1 arm64, Python from the repository `uv`
environment, JAX/jaxlib 0.4.33, 64-bit mode disabled. Each row used five
warmups and 30 synchronized repetitions. Times below are whole-batch seconds.

| Frontier | Batch | First after compile | Warm p50 | Warm p99 | Warm max | p50 throughput |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 0.000687 | 0.000220 | 0.000224 | 0.000224 | 4,550 lanes/s |
| 4 | 64 | 0.002038 | 0.001510 | 0.001548 | 0.001551 | 42,389 lanes/s |
| 4 | 1,024 | 0.011656 | 0.011009 | 0.011260 | 0.011277 | 93,016 lanes/s |
| 8 | 1 | 0.024845 | 0.024404 | 0.024714 | 0.024782 | 41.0 lanes/s |
| 8 | 64 | 0.085436 | 0.085274 | 0.086600 | 0.086664 | 750.5 lanes/s |
| 8 | 512 | 0.320601 | 0.322202 | 0.354503 | 0.362329 | 1,589.1 lanes/s |
| 8 | 1,024 | 0.716936 | 0.690293 | 0.987997 | 1.054347 | 1,483.4 lanes/s |

There were zero harness failures. One of 660 synchronized samples exceeded the
one-second deadline: width 8, batch 1,024 reached 1.054347 seconds. The harness
counts deadline exceedances but does not impose a timeout. Width-8 throughput
peaked at batch 512 and declined at 1,024, which supplies saturation evidence.
Batch 64 is the declared representative simultaneous-game component width: its
width-8 whole-batch maximum was 0.086664 seconds. This is a declared research
workload, not an assertion that 64 is the repository's production topology.

The fresh-process import-to-ready probe was 0.364396 seconds. Width-8 batch-1
lowering and compilation were 0.052545 and 0.116386 seconds; they are excluded
from warmed execution but recorded separately. XLA reported 6,754,384 bytes
of temporary memory for width-8 batch 64, 54,133,216 at batch 512, and
108,061,168 at batch 1,024. Process peak RSS after the full sweep was
608,256,000 bytes. The raw file also preserves every sample, p95, variance,
transfers, generated-code/output/argument memory, and analytical memory
estimates.

`INFERENCE`: the fixed `3^W` topology removes physical-layer growth with turn
number once the reviewed 4/8 frontier precondition holds. The measurements do
not establish the latency of replay, semantic compilation, exact classifier
evaluation, Sources, Mistaken Action, or any integrated HSM candidate.
Synthetic component inputs—even the included Hall failures—are not a
substitute for complete reachable games or adversarial semantic states.

## Provenance

The implementation is original prototype code derived from the local reviewed
lemma and the elementary subset-partition recurrence above. No third-party
implementation was copied. The protected production matcher and H-Group source
remain read-only and are used only as a differential oracle.
