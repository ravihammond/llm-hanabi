# Historical Derived-Relation Streaming Prototype

Status: `VIABLE` for isolated prototyping; not independently reviewed, not
integrated, and not a qualifying selected-action implementation.

This directory investigates whether historical rule resolution can avoid
materializing every intermediate violation family for every root.  The
candidate is deliberately isolated from production and from the frozen
factorized-history candidate.

## Research question

Can the exact chronological historical resolver compile one root at a time,
immediately reduce its physical violation families to three sufficient packed
relations, and retain only those relations for the disabled-Source pass?

The proposed retained relations for root/transition `r` are:

```text
focus[r]  = FOCUSED[r] & ~(FINESSE[r] | TWO_SAVE[r])
good[r]   = GOOD_TOUCH[r]
source[r] = TWO_SAVE[r] | SOURCE_ORDINARY[r]
```

All arrays use the standard `25^4` assignment universe packed into 12,208
little-endian `uint32` words.  The final word is always tail-masked.

## Sources and authority boundary

`SOURCE FACT`: the governing semantic and implementation sources are read-only:

- `docs/h-group/*.md` is the convention authority.
- `docs/reference/hsm-runtime-complexity-audit.md` sections 7.5, 7.8, 8.5,
  8.8, 9.3, 10--12, and its section-14 source map are the canonical fixed-point,
  exact-witness, capacity, state-retention, and JAX audit anchors.
- `src/obl/obl_train/conventions/h_group/history/fixed_point.py` functions
  `_proven_historical_roots`, `_mistaken_actions_from_proofs`,
  `_disable_proven_sources`, `_evaluate_historical_roots`, and
  `resolve_mistaken_actions` own the two-stage Mistaken Action and Source
  retraction contract.
- `src/obl/obl_train/conventions/h_group/solver/solve.py` function
  `solve_historical_action_plan` owns each protected historical exact solve.
- `src/obl/obl_train/conventions/h_group/solver/plan_compilation.py` function
  `_compile_copy_cardinalities`,
  `src/obl/obl_train/conventions/h_group/solver/knowledge.py` function
  `has_feasible_frame_candidate`,
  `src/obl/obl_train/conventions/h_group/solver/cardinality.py` function
  `propagate_cardinalities`, and
  `src/obl/obl_train/conventions/h_group/solver/matching.py` function
  `enforce_copy_feasibility` own the production exact physical-witness and
  deck-copy constraints summarized in `AUDIT` sections 7.8 and 8.8.
- `prototypes/hsm-realtime/evidence/current/violation-mask-factorization-lemma.md`
  sections 2--5 derive the exact historical physical-channel factorization.
- `prototypes/hsm-realtime/candidates/dense-physical-mask/dense_mask.py`
  functions `build_physical_base` and `chronological_source_masks` establish
  the captured exact base relation and chronological Source accumulator used
  by the frozen factorized implementation.
- `prototypes/hsm-realtime/candidates/historical-factorized/factorized.py` and
  `adapter.py`, specifically `compile_factorized_history_bucketed`,
  `query_compiled_history`, `_build_factorized_history`, and
  `_resolve_positive_compiled`, are the frozen compiled-factorized
  differential oracle.
- `prototypes/hsm-realtime/candidates/sparse-rectangle-backend/README.md`
  sections "Alternative 1: axis-bitset stream", "Correctness argument", and
  "Clean corrected run and verdict", plus `backend.py` functions
  `_axis_allowed_words` and `compile_axis_bitset_stream`, are prior internal
  research for the exact smaller-side axis-bitset idea.  This candidate
  reimplements that algebra inside its fused scan and retains an independent
  pair fallback; it does not treat the earlier component as a semantic oracle.
- `prototypes/hsm-realtime/candidates/integrated-retained-factorized/integrated.py`
  function `_compile_one_root_hybrid` supplies the already-reviewed 512 scan-cost
  routing policy used for an identical-input performance comparison.

This prototype may import protected and frozen code read-only.  It does not
claim that those imports are an acceptable production module boundary.

## Exact input boundary

The component consumes the frozen factorized adapter's authenticated,
same-coordinate `FactorizedHistory` intermediate representation.  That value
contains:

- the exact global physical base relation, including deck-copy feasibility;
- at most 72 ordered roots and at most 42 rectangle descriptors per root;
- per-family rectangle membership, signs, and masks;
- scalar historical violation channels;
- root evaluability and plan metadata;
- canonical Source-by-transition, Source-card, Source-availability, and
  Source-focus metadata;
- fit, base, coordinate-order, source-response, MCVP, and other certificates;
- a fail-closed `valid` bit.

`SOURCE FACT`: `factorized_history_status` rechecks every certificate needed by
the frozen factorized evaluator, including guarded ordinary Source rows, card
and availability bounds, canonical Source-writer uniqueness, descriptor fit,
rank bounds, assignment-order identity, and scalar-channel agreement.

The component is therefore not a generic boundary-only shortcut.  It accepts
only compiler-owned, authenticated data in the coordinate system for which its
literal rows and cardinalities were compiled.  Any invalid or non-standard
input returns the canonical empty result.

## Observable output

For each root and requested disabled-Source cut, the core evaluator returns:

- `universal_rule_violation[root, rule]` for all nine rule channels;
- `universal_final_violation[root]` after pointwise channel disjunction;
- `valid` and `within_capacity`.

The full component additionally reproduces the frozen two-stage resolver's:

- disabled Source mask;
- Mistaken Action mask;
- universal rule and final arrays;
- fixed-point pass count;
- valid/within-capacity result.

No byte-for-byte promise is made for private temporary storage.  Observable
boolean arrays and scalar status fields must be byte equal to the frozen
factorized oracle.

## Sufficiency proof

### Physical-channel reduction

For root `r`, let `B` be the exact base assignment relation and let `Q_r` be the
chronologically available Source response relation for the played card.  The
factorization lemma gives the only assignment-dependent historical channels:

```text
V_focused(r)      = FOCUSED(r) & ~(FINESSE(r) | TWO_SAVE(r))
V_good_touch(r)   = GOOD_TOUCH(r)
V_play_response(r)= Q_r
```

All remaining rule channels are scalar, assignment-independent booleans.
Consequently the three retained relations `focus`, `good`, and the transition
Source relation are sufficient.  `FINESSE`, `TWO_SAVE`, `FOCUSED`, and
`SOURCE_ORDINARY` need not survive independently after reduction.

`PROVED BOUND`: reduction is pointwise and lossless.  Every bit of every
assignment-dependent channel used by the frozen query is recoverable exactly;
no heuristic pruning, hashing, or approximation occurs.

### Pointwise final semantics

For scalar-channel disjunction `C_r`, the final violation relation is:

```text
F_r = (C_r ? B : empty) | (focus[r] | good[r] | Q_r)
```

The universal result is true exactly when `B` is non-empty and `B` is a subset
of `F_r`.  The OR is performed before the subset test.  Testing each channel
for universality separately would be incorrect and is not used.

### Chronological Source invariant

For disabled cut `D`, maintain packed accumulator `A[c]` for every card
identity `c`.  Immediately before evaluating transition/root `r`:

```text
A[c] = union(source[t]
             for t < r
             if transition t canonically writes Source s
             and source_card[s] == c
             and source_available_from[s] <= r
             and not D[s])
```

The frozen plan's canonical Source metadata gives one transition writer for
each valid Source, and the status certificate rejects all competing writers.

At transition `r`, the scan performs operations in this exact order:

1. Query `A[played_card[r]]` for PlayResponse.
2. Compute the root's universal rule and final booleans.
3. Add `source[r]` to the accumulator only if transition `r` is the certified
   writer of an enabled Source.

Base case: before root zero, every accumulator word is zero, matching the empty
set of prior sources.

Inductive step: querying before insertion excludes the current and all future
Sources.  The certified add contributes exactly the current enabled Source to
its focus card and no other relation.  Thus the invariant holds for `r + 1`.

`PROVED BOUND`: by induction, the streaming query is bit-for-bit equal to the
frozen `chronological_source_masks` result for every root and every disabled
cut.  This explicitly preserves query-before-add and Source availability.

### Two-stage fixed point

The full resolver follows the protected/frozen sequence exactly:

```text
if no positive historical clue:
    return canonical empty resolution with pass_count = 0

stage0 = streaming_scan(disabled = empty)
disabled1 = disable_proven_sources(stage0.final, request, history)

if disabled1 is empty:
    final_stage = stage0
    pass_count = 1
else:
    stage1 = retained_scan(disabled1)
    disabled2 = disable_proven_sources(stage1.final, request, history)
    require disabled2 == disabled1
    final_stage = stage1
    pass_count = 2

mistaken = mistaken_action_mask(final_stage.final, request, history)
```

Stage zero compiles each root once and stores only the three derived relations.
Stage one scans the stored relations and scalar channels; it does not recompile
rectangles.

`SOURCE FACT`: Source responses are positive PlayResponse evidence and removing
Sources is antitone in that evidence.  The protected algorithm nevertheless
checks fixed-point stability after the second pass.  This candidate retains
that equality check and fails closed if it does not hold.

`PROVED BOUND`: because both stages return the same universal arrays as the
frozen factorized queries for their respective cuts, calling the same protected
proof, Source-disable, and Mistaken transfer functions yields the same
observable fixed-point result.

## Streaming algorithm

### Stage zero: compile, reduce, query, retain

```text
validate authenticated FactorizedHistory
if invalid: return empty

source_acc[50, W] = 0
for root r in chronological order 0..71:
    family[5, W] = exact_hybrid_rectangle_compile(root r)
    focus[r]  = family[FOCUSED] & ~(family[FINESSE] | family[TWO_SAVE])
    good[r]   = family[GOOD_TOUCH]
    source[r] = family[TWO_SAVE] | family[SOURCE_ORDINARY]

    response = query(source_acc, played_card[r])
    universal_rule[r], universal_final[r] =
        exact_query(base, scalar[r], focus[r], good[r], response)

    source_acc = add_certified_source_after_query(
        source_acc, source[r], transition=r, disabled=empty)
return retained relations and stage-zero results
```

The exact hybrid compiler compacts the authenticated live rows and computes
`scan_cost = sum(min(popcount(mask), 25-popcount(mask)))` across their four
axes.  At scan cost at most 512 it constructs each rectangle from immutable
axis/identity packed bitsets.  Otherwise it uses the frozen-shaped exact pair
join with rank branches `2`, `8`, `16`, and `42`.  Counts zero and one use rank
two on the pair path.  Rank 42 remains the exact dense fallback.  The outer
certificate gate fails closed for every malformed rank or mask.

### Stage one: retained scan

```text
source_acc[50, W] = 0
for root r in chronological order 0..71:
    response = query(source_acc, played_card[r])
    universal_rule[r], universal_final[r] =
        exact_query(base, scalar[r], focus[r], good[r], response)
    source_acc = add_certified_source_after_query(
        source_acc, source[r], transition=r, disabled=disabled1)
return stage-one results
```

Both loops lower to `jax.lax.scan` with static shapes.  There is no Python loop,
host callback, dynamic allocation, or data-dependent recompilation on the
timed path.

## Exactness boundaries and fail-closed behavior

The implementation must preserve all of the following:

- Standard five-player physical universe: four hidden cards, 25 identities,
  and standard Hanabi copy counts `[3, 2, 2, 2, 1]` by rank.
- Exact deck-copy feasibility in `base_words`; no per-card-only relaxation.
- Canonical assignment ordering and tail mask.
- Root evaluability and non-empty-base satisfiability gating.
- All-false descriptors and their fit certificate.
- Rank `0/1/2/8/16/42` behavior and exact rank-42 fallback.
- Scalar PlayResponse, MCVP, Early Game, trash, and every other scalar channel.
- Canonical guarded Source writer, card, focus, and availability metadata.
- Query-before-add chronology.
- Source disabling in the second pass.
- Pointwise final-channel union before universal quantification.
- No-positive shortcut with `pass_count = 0`.
- Two-pass equality/stability certificate.
- Protected Mistaken proof transfer and exact output masks.

Malformed copies, coordinates, descriptors, ranks, scalar channels, Source
metadata, canonical writers, or certificates set `valid = false` and return
canonical zero output.  The component never repairs or guesses malformed data.

## JAX representation

All relations are `uint32[12_208]` packed words.  The proposed persistent
component state is:

```text
focus_words  uint32[72, 12_208]
good_words   uint32[72, 12_208]
source_words uint32[72, 12_208]
scalar       bool[72, 9]
metadata     fixed-capacity integer/bool arrays
```

The root compiler uses a scalar `lax.cond` between the axis-bitset path and pair
fallback; the pair path contains a `lax.switch` across static rank buckets.
This runs inside the chronological `lax.scan`.  The scan returns the three
derived rows as its fixed-shape output.  The disabled pass is a second
`lax.scan` over those rows.  A pair-only entry point is retained solely for
controlled A/B timing on identical inputs.

The pure component can be transformed by `jit` and `vmap`; batching adds a
leading lane dimension with no host control.  Widths 1, 2, 4, and 8 will be
measured as whole-batch makespan and throughput, never as a fictitious divided
latency.

The benchmark intentionally limits the dense pair and frozen-factorized A/B to
scalar width one.  The prior sparse-backend study records an approximately
2.025-GiB logical joined intermediate for pair `vmap`; recreating that known
unsafe allocation is not required to validate this candidate.  Widths 2, 4,
and 8 time only the hybrid streaming executable.  Every batched lane is still
checked after timing against the frozen oracle executed sequentially at scalar
width.  Thus no semantic comparison is omitted, while no divided batch latency
or unsafe pair-vmap number is reported.

## Complexity and memory

Let:

- `H = 72` roots/transitions;
- `L = 42` maximum rectangle descriptors per root;
- `I = 25` identities;
- `K = 4` hidden cards;
- `A = I^K = 390,625` assignments;
- `W = ceil(A / 32) = 12,208` packed words;
- `S = 72` Sources;
- `R_r` be root `r`'s exact bucket rank in `{2, 8, 16, 42}`.

On an axis-routed root with `L_r` live rectangles and scan cost `Q_r <= 512`,
`PROVED BOUND`: compilation performs `O((4*L_r + Q_r)*W)` packed operations.
Each scanned identity unions/excludes one immutable packed axis row, and each
rectangle intersects four packed axis unions.  On a pair-routed root, work is
the frozen exact rank-bucket pair join for `R_r in {2,8,16,42}`.  Streaming
changes storage/lifetime and the exact compiler selected for sparse masks; it
does not claim a better asymptotic bound for adversarial rank-42 pair roots.

The two chronological scans cost `O(H * (W + C*W))` packed operations under the
fixed per-card Source accumulator representation, where `C = 50` Stable Cards.
The `C*W` term is primarily
the fixed carry/update representation; the selected query itself is `O(W)`.

Retained derived payload:

```text
3 * H * W * 4 = 10,547,712 bytes = 10.06 MiB per lane
```

The frozen five-family plus Source payload is:

```text
(5 * H + S) * W * 4 = 21,095,424 bytes = 20.12 MiB per lane
```

The older nine-family framing is about 30.18 MiB before Source storage.  This
candidate's comparison will use the actual frozen oracle layout rather than
mixing those two accounting conventions.

The Source accumulator has one row per Stable Card, not per identity:

```text
C * W * 4 = 2,441,600 bytes = 2.33 MiB per scan carry
```

The immutable axis/identity geometry is `4*25*W*4 = 4,883,200` bytes (4.66 MiB)
and is shared by the executable rather than retained per game.  Pair-join
temporaries remain material on fallback roots and both branches exist in the
compiled program.  Compiler memory analysis must establish their actual live
ranges.  `INFERENCE`: scan-local temporaries and half the retained relation
payload may improve JAX/XLA memory and latency, but allocation or fusion
behavior is not proved by source algebra.  Only synchronized component A/B
measurements can support that claim.

History dependence is statically capped by `H=72`; neither pass searches a
history-dependent tree.  Runtime remains dependent on fixed rank bucket and
accelerator compilation behavior, not unbounded turn number.

## Planned validation

### Differential tests

The frozen compiled-factorized evaluator is the differential oracle.  Tests
will compare every observable field for:

- captured boundaries `B0`, `B3`, `B18`, `B51`, and maximum-history `B71`;
- fixed-seed legal and synthetic histories;
- synthetic ranks `0`, `2`, `8`, `16`, and `42`;
- scalar-only and physical-channel combinations;
- exact-copy collisions and non-empty/empty base relations;
- MCVP scalar cases;
- ordinary Source and Two's Save Source unions;
- Source correlation counterexamples where unioning independently derived
  properties would be unsound;
- Source disabled-cut changes;
- same-transition query-before-add and next-transition availability;
- multiple Sources for one card and Sources for different cards;
- malformed copy counts, coordinates, rank metadata, descriptor fit,
  source-response metadata, and competing Source writers;
- exhaustive reduced packed-word/component cases where tractable.

The full two-stage result will additionally compare disabled Source, Mistaken,
universal rule/final, pass count, valid, and within-capacity outputs.

### Benchmarks

After correctness gates and serialized JAX permission, a fresh-process harness
will report for scalar and `vmap` widths `1/2/4/8`:

- environment, JAX/jaxlib/backend/device and precision configuration;
- lowering and compilation time;
- compiler memory analysis;
- hybrid-versus-pair-only A/B results on identical captures;
- scalar-only pair/frozen A/B and hybrid-only `vmap` widths 2/4/8, with every
  batched lane authenticated against a sequential scalar frozen result;
- first synchronized execution;
- synchronized warmed samples with p50/p95/p99/max/variance;
- whole-batch makespan and throughput;
- failures and timeouts;
- frozen-oracle comparison on identical inputs;
- machine-readable raw samples and reproduction commands.

The benchmark is a component diagnostic, not selected-action evidence.  It
cannot qualify the integrated HSM path by itself.

## Current measured evidence

`MEASURED` on 2026-08-27, Apple arm64 CPU (`TFRT_CPU_0`), JAX/jaxlib 0.4.33,
Python 3.11.15: the fresh-process B0 width-one diagnostic completed with 20
synchronized warmed repetitions and no failures or one-second deadline
exceedances.

| Executable | p50 | p99 | maximum | first | compile | XLA temporary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| derived hybrid | 9.617 ms | 10.306 ms | 10.431 ms | 9.628 ms | 280.341 ms | 11,306,040 B |
| derived forced-pair A/B | 210.509 ms | 225.653 ms | 226.489 ms | 210.377 ms | 129.961 ms | 11,305,768 B |
| frozen factorized | 207.080 ms | 214.282 ms | 215.367 ms | 211.754 ms | 140.240 ms | 8,399,392 B |

The hybrid returned 10,599,594 output bytes; the frozen compile-plus-query A/B
returned 42,242,676 bytes because its retained compilation and pass both expose
family/Source payloads.  Process peak RSS was 2,552,823,808 bytes.  Immutable
axis geometry occupied 4,932,032 bytes and was constructed once in 35.808 ms.
Captured-input preprocessing took 19.678 seconds and is reported outside the
component boundary.

The raw record is
[`raw-streaming-b0-w1.json`](raw-streaming-b0-w1.json), SHA-256
`d279d4ff13f0480bf2326efb6a1fbcbd934108c9626ba0ef2536fa8bb0af21fa`.
It is compact one-line JSON containing every sample, environment and flag
fields, compiler memory, hashes, and deadline/failure counts.

Important scope: B0 has no historical positive work, so the complete fixed-point
resolver takes the authenticated no-positive `pass_count=0` branch and does not
run this compiler.  This forced stage-zero measurement answers a component
cost question; it is not selected-action or end-to-end B0 latency.

Reproduce only after obtaining serialized JAX access:

```bash
uv run python prototypes/hsm-realtime/candidates/historical-derived-streaming/benchmark_streaming.py \
  --boundaries 0 --widths 1 --repetitions 20 --warmups 3 \
  --output prototypes/hsm-realtime/candidates/historical-derived-streaming/raw-streaming-b0-w1.json
```

## Viability decision

`VIABLE`: the three relations are an exact sufficient statistic for historical
physical violations, and the Source chronology admits a direct scan invariant.
Stage one can be evaluated from retained derived rows without recompilation.
The fixed-point proof composes with the frozen transfer functions, provided all
input certificates and the second-pass stability check remain enforced.

The candidate therefore warrants an isolated implementation and differential
prototype.

Unresolved risks to test rather than assume:

- XLA may preserve both axis and pair branch temporaries despite shorter
  logical lifetimes.
- `vmap` over rank-switch scans may execute costly branches or have unfavorable
  memory scaling.
- Whole-component compilation may be slower even if warmed execution improves.
- Retaining three rows per root is still about 10 MiB per lane before other
  state and compiler temporaries.
- Any overlooked adapter certificate or special no-positive behavior would
  invalidate the equivalence claim.

No candidate author approval is possible.  Independent semantic, complexity,
JAX, benchmark, and adversarial review is required before integration.

## Reproduction commands

Commands will be added only after implementation.  Every JAX/pytest invocation
is serialized through the coordinator under the repository resource guardrail.
