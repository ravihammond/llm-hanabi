# Certified final selected-action streaming classifier

Status: revised isolated candidate component. The current revision passed its
26-case prototype-local correctness file. It has not been benchmarked or
independently rereviewed and is not integrated, a finalist, or an end-to-end
HSM result. This throwaway research code does not modify production HSM
sources.

## Question and revision boundary

Can the final five-player current selected-action fold avoid the previous
`181 * 5 = 905` padded rectangle join, return only compact Follow/Violation
evidence, and batch simultaneous games without vmapping every backend branch?

The first frozen revision conditionally proved the rectangle/fold algebra but
was rejected for integration by the
[independent review](../../evidence/reviews/final-streaming-classifier-review.md).
The blockers were an inexact generic Decision/Guard path, an unauthenticated
context/Source/capacity seam, and a polymorphic `vmap` that replicated every
large branch. This revision changes the contract instead of weakening those
findings:

- only the current emitted writer profile is accepted;
- any Decision, Guard, required Source, or Formula input fails closed;
- the context, ONTIC frame, observer, request, Source preparation, fixed-point
  cut, and capacity stages share one collision-free provenance coordinate;
- the packed base is rebuilt from its declared supported domains and exact
  standard-copy residuals, then compared bit-for-bit;
- scalar, axis, and pair lanes are bucketed on device before backend kernels;
  and
- the pair branch remains provisional until a synchronized rank-180 axis
  comparison determines whether it should be deleted.

The prior revision's reported `8 passed` and approximately 5.14 GiB whole
pytest-process peak do not apply to this revised source. That peak was never an
executable-memory or runtime-memory result. No current latency or memory claim
exists.

## Narrow exact contract

Input is one capacity-fit compact current Action License table, one exact
shared ONTIC physical context, the selected action, and a structured
`CurrentWriterProvenance`. The physical relation has four padded identity axes:

```text
A = 25^4 = 390625 assignments
W = ceil(A / 32) = 12208 uint32 words
```

The output retains only:

- input validity and physical satisfiability;
- universal per-classifier Violation;
- final universal Follow;
- final existential Violation;
- final universal Violation; and
- rectangle rank, scan cost, and selected backend evidence.

No `[classifier, assignment]` mask is returned.

For kind `k`, polarity `p`, classifier `c`, and physical world `w`:

```text
group[k,p,c](w) = OR(active row predicates in that group)
rule[k,c](w)     = group[k,positive,c](w)
                   AND NOT group[k,negative,c](w)
rule_follow[c]   = rule[Follow,c] AND NOT rule[Violation,c]
violation(w)     = OR_c rule[Violation,c](w)
follow(w)        = OR_c rule_follow[c](w) AND NOT violation(w)
```

The collision-free group ID is
`(kind * 2 + negative) * 9 + classifier`. Empty relations produce no Follow or
Violation, preventing vacuous universal truth.

## Fail-closed current-writer certificate

`certificates.py` owns the public specialization boundary. Four complete
request coordinates are compared field by field, never by hash:

```text
(generation, target, evidence, perspective, ONTIC frame,
 num players, hand size, action count, NOOP, static MCVP profile)
```

They represent the request, context producer, final Source/fixed-point stage,
and capacity/compaction stage. The certificate requires five players, hand
width four, target equal to evidence, action count 49, NOOP 48, selected action
in range, and the exact frame row to be valid ONTIC at the target boundary for
the selected outer observer.

Context authentication does not trust a tail bit or nonempty flag alone. It:

1. birth-masks the prepared projection's evidence domains (its fixed-capacity
   unborn padding intentionally retains full literal masks);
2. validates low-25-bit domains, card validity, a canonical at-most-four
   ambiguous frontier, and containment in the same-request evidence domains;
3. subtracts every fixed singleton from standard identity copy counts;
4. requires the provenance-carried frontier domains and residual copy counts
   to equal those independent derivations;
5. rebuilds the exact `12208`-word relation from the checked values; and
6. requires bit-for-bit equality with `context.base_words` and matching
   satisfiability.

The component does not rerun accepted-history or Mistaken Action compilation.
Instead it consumes their structured stage evidence from the same integrated
device call. The upstream owner remains responsible for constructing those
fields; this component checks coordinate equality and content it can
independently recompute.

Source preparation is content checked. Provenance carries the raw canonical
pre-compaction Source table, `source_by_transition`, final disabled mask, and
graph-built-through boundary. The validator requires one unique nonliteral
Source per mapped clue transition, `available = transition + 1`, canonical
padding, and no disabled invalid row. It recomputes:

```text
prepared_valid = raw_valid
  AND (literal OR (0 <= transition < root AND NOT final_disabled))
```

Every prepared Source field must equal the raw table except for that exact
validity vector. This detects cross-root destructive preparation and a stale or
unrelated fixed-point cut.

Capacity evidence is no longer one free Boolean. Accepted-plan, first Source
graph, Mistaken fixed point, final Source graph, current compiler, context, and
compaction fits must all hold at the same coordinate. The compact license count
must equal the recorded raw selected count, be at most 181, and its observed
direct width must equal the recorded width and be at most four.

The imported reviewed all-false plan certificate validates canonical table
prefixes, true-only guarded relationship packages, Source-independent
all-false feasibility, null selected Decision/Guard/required-Source/Formula
fields, and current Source-license shape. Formula count and every Formula-valid
cell must additionally be canonically empty. Signed physical DNF storage is
validated down to every count, atom, polarity, card, mask, and padding cell.

## Current writer routes and all classifiers

Unknown Action License routes are rejected. Recognized rows are:

| Current action | Classifier IDs | Accepted shape |
| --- | --- | --- |
| Clue | 0, 4, 5, 6 | Focused Clue, Good Touch, Save Principle, and optional static MCVP; Source-free |
| Play | 1, 2, 3 | resolved scalar Play/Prompt/Finesse plus positive Source-gated Play-response Violations |
| Discard | 7, 8 | positive scalar Early Game and Trash Before Chop |

Negative rows are restricted to the Focused-Clue Violation retraction route.
All nine stable classifier IDs remain explicit. An MCVP row is rejected when
the static request profile is disabled; at most one scalar MCVP row is accepted
when enabled.

Current Predicate Formulas have no writer. The revised executable contains no
Formula evaluator and no all-false Decision shortcut. A live or stale Formula,
non-null Decision/Guard, required Source, unknown writer route, malformed
Source, false stage fit, forged base, or rank above 180 returns
`valid_input=false` and all semantic facts false. A future general exact solver
must be a separate executable profile.

## Scalar, axis, and provisional pair kernels

World-constant rectangles become one Boolean group bit. If every live row is
constant, the complete hierarchy folds without constructing an assignment
mask.

Nonconstant rectangles are compacted to capacity 180. The axis kernel streams
128 packed words at a time. For each rectangle axis it unions the smaller of
the allowed or excluded identity sets, intersects four axes, ORs into one of 36
groups, and immediately updates compact existential/universal witnesses.

```text
scan_cost = SUM_r SUM_axis min(popcount(mask), 25 - popcount(mask))
axis work = Theta((rank + scan_cost) * W), rank <= 180, W = 12208
```

For `scan_cost > 320`, the current revision calls the existing exact grouped
pair join on only 180 descriptors rather than 905 opportunities. The threshold
is inherited hypothesis, not performance evidence. A forced-axis profile is
provided for the rank-180, four-balanced-12-bit envelope:

```text
rank = 180
scan_cost = 180 * 4 * 12 = 8640
```

If synchronized complete-component measurements show that this fixed current
root remains comfortably cheap, the intended simplification is to delete the
pair branch, its join transient, and pair bucketing. Until that comparison, the
pair path remains an exact but provisional fallback.

## Device batch bucketing

The rejected API vmapped the polymorphic scalar callable, converting inner
conditionals into selects and replicating scalar, axis, pair, and Formula
programs. The revised batch surface first vmaps only validation and rectangle
normalization. It then forms disjoint device masks:

```text
scalar = valid AND rank == 0
axis   = valid AND rank > 0 AND scan_cost <= threshold
pair   = valid AND rank > 0 AND NOT axis
```

Fixed-size `nonzero` compacts collision-free lane IDs. A scalar `any(axis)`
guards one axis-only branch, whose compact lanes run through a homogeneous
axis-kernel `vmap`. A scalar `any(pair)` guards pair-only processing in static
chunks of two; a device `while_loop` runs only the dynamic live chunk count,
and only each chunk receives a pair-kernel `vmap`. Padded IDs scatter with
out-of-range `mode="drop"`, so they cannot overwrite lane zero. Results scatter
back to original game order.

There is no host bucket, callback, timed Python loop, data-dependent shape,
Formula branch, or vmap of backend conditionals. Pair peak join memory is
bounded by the declared chunk width, not full game width. Whether chunk two is
the right throughput/memory point is unmeasured.

## Correctness tests

Reproduction command:

```bash
uv run pytest \
  prototypes/hsm-realtime/candidates/final-streaming-classifier/test_streaming_classifier.py \
  -q
```

The isolated file now covers:

- protected B0/B1 capacity-fit current differentials;
- MCVP disabled/enabled profiles;
- all nine classifier IDs across clue, play, and discard writer routes;
- enabled and disabled direct Source-gated Play rows;
- exact provisional pair comparison;
- the forced-axis rank-180 balanced envelope;
- omitted Decision and Guard counterexamples;
- live and stale Formula rejection;
- out-of-range Source rejection;
- forged base, wrong frame/observer, stale prepared Source, and false capacity
  provenance;
- contradictory derived frontier domains or residual copy counts;
- rank-181 fail-closed behavior; and
- mixed scalar/axis/pair/invalid device bucket compaction and scatter order;
- odd pair-chunk padding that must not overwrite lane zero; and
- complete all-false/backend-minus-one unsupported scalar and batch results.

`MEASURED` on the declared local CPU JAX environment: all 26 collected cases
passed in one isolated pytest process. The tool-observed whole-process wall was
approximately 491 seconds and includes imports, lowering, compilation, and all
cases; it is not a candidate latency benchmark. Process peak RSS was not
available. No protected H-Group test directory or aggregate command ran.

The first four-case post-review gate produced three passes and one failure: the
synthetic pair fixture had copied the projection's intentional full-mask unborn
padding into a provenance field that requires birth-masked domains. A reordered
single-node diagnostic proved the scalar fixture failed before batching. After
adding explicit birth masking at the provenance boundary, that single padding
node passed and the complete 26-case file passed. The initial failure is
preserved here rather than suppressed.

## Complexity and limitations

For the accepted profile, every loop is bounded by 181 selected rows, 180
rectangles, four axes, 25 identities, 36 groups, 12,208 packed words, and fixed
batch/chunk widths. This component cannot grow with history after it receives
the current compact plan. It does not perform observer preparation,
chronological Knowledge, accepted-history compilation, Source-graph building,
Mistaken Action fixed point, current rule compilation, retained-state update,
or complete selected-action evaluation.

No benchmark, compiler-memory report, warmed latency, first-call latency,
batch makespan, throughput, or end-to-end result exists for this revision. The
candidate author cannot approve its own semantic, complexity, JAX, benchmark,
or source claims. Independent rereview is mandatory before any integration or
performance promotion.

## Provenance

The revised certificate, streaming fold, device bucketing, and tests are
original research code. They import reviewed repository prototypes and
protected HSM schemas read-only. No third-party implementation was copied.
