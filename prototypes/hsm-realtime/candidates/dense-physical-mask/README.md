# Dense physical-mask prototype

Status: `VIABLE` component prototype in progress. This directory is an
isolated research artifact; it is not production HSM code and is not an
end-to-end latency result.

## Question

Can the independently reviewed physical-only quotient and four-card ONTIC
frontier be represented as one fixed, exact JAX bit relation without the
current Decision, Semantic Cell, witness, and matching traversals?

The prototype enumerates the hard five-player universe of `25^4 = 390,625`
padded identity tuples. It constructs the exact current-observer physical base
from four frontier domains and residual standard-copy capacities, packs it into
`12,208` `uint32` words, recovers exact supported domains, compiles bounded
four-axis rectangle unions, and performs historical universal-Violation
queries. Padding axes are forced to identity zero and are not charged against
copy capacities.

## Exact seam and assumptions

Modeled:

- at most four ambiguous ONTIC Stable Cards, compacted to a validity prefix;
- arbitrary nonempty 25-bit domains on those cards;
- exact residual identity-copy upper bounds after grounded singleton cards;
- empty/inconsistent evidence;
- complete correlated physical-model masks and exact supported domains;
- exact union of normalized four-axis rectangles by group;
- positive-minus-negative per-classifier Violation semantics;
- empty-world and universal per-rule/final historical reductions; and
- exact query-before-add chronological Source aggregation for supplied fixed
  disabled-Source cuts, with bidirectional Source-map validation; and
- fixed shapes, `jit`, and leading-axis `vmap` compatibility.

Not yet modeled:

- replay projection, chronological Knowledge, clue/play/discard rule emission,
  the fixed-point controller, Follow masks, or retained state;
- the scope/capacity validator required by the reviewed quotient;
- conversion from Stable Card predicates and signed predicate-set DNF into the
  normalized four-axis rectangle input;
- complete selected-action integration or any convention-parity claim.

The semantic authority and proof boundary are:

- `evidence/current/frontier-cardinality-lemma.md`;
- `evidence/current/all-false-decision-quotient-lemma.md`;
- `evidence/current/shared-ontic-base-lemma.md`; and
- their independent reviews under `evidence/reviews/`.

The current schemas are more general. Any generalized Cardinality row,
non-ONTIC frame, widening low-level assumption, fifth ambiguous card, or failed
capacity certificate is outside this specialization.

## Representation and invalidation

`frontier_valid`, `frontier_domains`, and `residual_counts` fully key the base
mask within one selected request. No hash cache is used. A future retained
implementation must rebuild or collision-free compare those exact values after
observer rotation, draw/reveal, clue evidence, Grounded Repair, generation
reset, or copy-count change.

Normalized rectangles use one 25-bit allowed mask per padded frontier axis.
An unconstrained axis uses `(1<<25)-1`; zero is an empty rectangle. Groups are
exact ORs. Row polarity and classifier reduction remain explicit rather than
being encoded by lossy hashes.

## Reproduction

From the repository root:

```bash
uv sync
uv run python -c "import jax; print('JAX:', jax.__version__)"
uv run pytest prototypes/hsm-realtime/candidates/dense-physical-mask/test_dense_mask.py -q
uv run python prototypes/hsm-realtime/candidates/dense-physical-mask/benchmark.py
uv run python prototypes/hsm-realtime/candidates/dense-physical-mask/benchmark_rectangles.py
uv run python prototypes/hsm-realtime/candidates/dense-physical-mask/benchmark_matmul.py
uv run python prototypes/hsm-realtime/candidates/dense-physical-mask/benchmark_grouped.py
```

The benchmark prints machine-readable JSON. The first three checked-in files
are synchronized summary evidence but predate the required individual-sample
retention; they must not be described as raw results. Compilation, first call,
warmed summaries, batch makespan, and throughput are separate fields; no
quotient of batch makespan is reported as measured per-turn latency.

Current component summaries:

- `results/m3-cpu-base-2026-08-26.json` — one fresh CPU process, JAX/jaxlib
  0.4.33, batch widths 1 through 32. Width-one warmed maximum was 4.151 ms;
  width-32 whole-batch warmed maximum was 99.911 ms. These are only physical
  base construction measurements, not complete HSM turns.
- `results/m3-cpu-rectangles-2026-08-26.json` — normalized width-one rectangle
  compiler stress. Warmed maxima were 10.252 ms for 32 rectangles, 84.147 ms
  for 181, and 275.475 ms for 905. Repeating the 905-rectangle route per
  historical root would plainly miss the hard gate; the integrated design must
  exploit retained clue IR, real writer structure, shared predicate atoms, or a
  materially better exact compiler. This negative result blocks promotion of
  the current rectangle loop.
- `results/m3-cpu-pair-join-2026-08-26.json` — exact Boolean rectangle union
  re-expressed as two 25² membership tables and an `int8` matrix product with
  `int32` accumulation. Warmed maxima were 0.311 ms for 32 rectangles,
  1.027 ms for 181, and 2.559 ms for 905. That kernel produced one union while
  the naive result produced six groups, so their ratio is not a like-for-like
  speedup claim. The implementation now also contains an exact six-group
  batched pair join; its output is differentially tested against the row loop
  above the int8-count range but is not yet benchmarked. The optimized CPU HLO
  uses int32 dot operands/accumulation. Per-channel rank bounds, full-history
  construction, raw samples, and batch memory still require evidence.
- `results/m3-cpu-grouped-pair-join-2026-08-26.json` — the first like-for-like
  comparison: both algorithms returned the same six packed group masks on
  identical resident inputs, and every one of the 180 output comparisons was
  exact. At 905 rectangles, 30 synchronized warmed samples gave row-loop
  p99/max 275.945/276.099 ms and grouped pair-join p99/max 14.454/14.456 ms.
  The file retains every sample, failures, lowering/compilation/first-call
  timing, transfers, executable buffer analysis, environment flags, and
  process RSS. This is still one width-one classifier component, not a
  full-history or selected-action result.

The independent component review is
`../../evidence/reviews/dense-physical-mask-prototype-review.md`. Its concrete
invalid-Source, reverse-map, root-geometry, and padding-world counterexamples
are now regression tests. The larger validator, Stable-Card/DNF normalizer,
captured-plan oracle differential, raw benchmark contract, and integrated
batch-memory work remain open, so the review verdict stays `REVISE`.

## Present verdict

`VIABLE` as an isolated exact physical/query component because the universe is
hard bounded and the underlying quotient/frontier proofs passed independent
source review. It cannot become `FINALIST` until the complete replay-to-result
path is integrated and every semantic and latency gate is tested.
