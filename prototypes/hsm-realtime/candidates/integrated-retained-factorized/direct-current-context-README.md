# Direct current ONTIC context component

Status: `VIABLE COMPONENT`, not an integrated or qualifying candidate.

This isolated component replaces only the generic current physical-context
solve used by the integrated research candidate. It does not modify production
HSM code and it does not establish complete selected-action latency.

## Exact source-scoped seam

The private entry point in `direct_current_context.py` consumes all of:

- the prepared observer boundary;
- its exact selected request;
- the same-coordinate compiler-owned chronological compilation;
- the accepted plan derived from that compilation; and
- the accepted-writer completeness result from that same invocation.

It is deliberately not a boundary-only public shortcut. Inside the device
call, it authenticates the five-player current-actor coordinate, deterministic
current ONTIC Frame row, literal Restriction slice, all 25 standard-copy
Cardinality rows, duplicate current-frame row census, valid table prefixes, and
the existing reviewed all-false writer certificate. The trusted seam fails
closed if an extra unguarded current restriction, unguarded relationship,
nonstandard copy row, truncated writer, or malformed coordinate is injected.

For a certified call it computes the exact world relation from birth-masked
observer domains. Singleton cards consume standard deck copies. At most the
outer observer's four live cards remain ambiguous, so the component uses the
reviewed forward/backward residual subset DP (`O(25 * 3^4)` transitions) to
return every supported card/identity edge. It then recomputes the canonical
post-support frontier and residual counts and invokes the identical `25^4`
dense relation packer used by the comparison path.

The returned tuple has all eight `DensePhysicalContext` fields:
`valid_input`, `base_words`, `identity_domains`, `card_valid`,
`frontier_valid`, `frontier_cards`, `satisfiable`, and `frame_id`.

## Modeled semantics

- Observer-relative outer evidence and Grounded Repair domains already present
  in the canonical projection.
- Evidence-bounded Stable Card births, including born zero domains.
- Standard 50-card identity-copy multiplicities.
- Exact global satisfiability and supported marginal domains.
- Canonical Stable Card frontier order and exact correlated packed relation.
- Current selected `(B, current_actor(B), ONTIC)` frame only.
- All-false convention quotient only after guarded-writer authentication.
- Static JAX shapes and compatibility with `jit` and `vmap`.

## Intentionally not modeled

- Historical or alternate-observer ONTIC coordinates.
- `CURRENT_ACTOR`, `PRE_ACTION`, or counterfactual Knowledge Frames.
- Arbitrary user-authored `ActionLocalPlan` schemas.
- Chronological Knowledge, convention compilation, Sources, Mistaken Action,
  license normalization, or final Follow/Violation reduction.
- Any topology other than standard five-player, four-card hands.

There is no retained cache. Every call reads the current projection and
compiler-owned plan, so a new birth, clue, play/discard, Grounded Repair,
generation, or target request is reflected immediately. No hash or collision
assumption is used.

## Reproduction

Run the one prototype test file by itself, respecting the repository's
one-process H-Group resource guardrail:

```bash
uv run pytest prototypes/hsm-realtime/candidates/integrated-retained-factorized/test_direct_current_context.py -q
```

The file includes exact fieldwise differentials at B0, B3, B18, B51, and a
72-turn maximum-history corpus B71; negative writer/cardinality mutations; and
972 exhaustive reduced residual-support instances.

Run an ordinary late-turn component diagnostic:

```bash
uv run python prototypes/hsm-realtime/candidates/integrated-retained-factorized/benchmark_direct_current_context.py \
  --boundary 51 --repetitions 20 \
  --output prototypes/hsm-realtime/candidates/integrated-retained-factorized/raw-direct-context-b51.json
```

Run the maximum-history coordinate:

```bash
uv run python prototypes/hsm-realtime/candidates/integrated-retained-factorized/benchmark_direct_current_context.py \
  --boundary 71 --maximum-history --repetitions 20 \
  --output prototypes/hsm-realtime/candidates/integrated-retained-factorized/raw-direct-context-b71.json
```

The harness synchronizes every sample and reports lowering, compilation, first
post-compilation execution, warmed p50/p95/p99/maximum/variance, compiler memory,
environment, raw samples, and source hashes. It labels the result as a component
diagnostic, not evidence that the complete selected-action gate passed.

## Recorded validation

On 2026-08-26, the component passed these serialized CPU-only gates on the
Apple M3 reference host with JAX/jaxlib 0.4.33:

- 972 exhaustive reduced residual-support cases in one test node; this ran
  before later certificate-only hardening, which did not change the exercised
  residual-support function or its frontier-DP dependency;
- exact eight-field B0/B3/B18/B51 captured differentials plus three malformed
  writer/copy mutations (`4 passed` in the selected pytest process);
- an unreferenced malformed Branch regression (`1 passed`); and
- the maximum-history B71 exact eight-field differential (`1 passed`).

The first attempted B0 benchmark exited after timing but before writing JSON.
The harness tried to compare two field-compatible `NamedTuple` values as JAX
pytrees, whose distinct Python class names make their tree definitions unequal.
No raw file was produced. The harness-only check was changed to compare the
eight fields in order; neither algorithm nor correctness test changed.

The successful rerun is
[`raw-direct-context-b0.json`](raw-direct-context-b0.json). All eight fields
matched. Across 20 synchronized warmed samples, the generic context had p50
3.834 ms, p99 4.027 ms, and maximum 4.037 ms. The authenticated direct context
had p50 4.133 ms, p99 4.226 ms, and maximum 4.228 ms. The separately labeled
pre-certified physical kernel had p50 3.320 ms, p99 3.616 ms, and maximum
3.638 ms. This B0 component measurement does not show an authenticated speedup
and is not a complete selected-action benchmark.

The remaining frozen-source component results are linked below. Each row is a
separate fresh process with 20 warmed synchronized samples; units are
milliseconds and cells show p50 / p99 / maximum.

| Capture | Generic context | Authenticated direct | Pre-certified physical |
| --- | ---: | ---: | ---: |
| [B0](raw-direct-context-b0.json) | 3.834 / 4.027 / 4.037 | 4.133 / 4.226 / 4.228 | 3.320 / 3.616 / 3.638 |
| [B3](raw-direct-context-b3.json) | 4.976 / 5.140 / 5.144 | 4.169 / 4.250 / 4.256 | 3.412 / 3.609 / 3.620 |
| [B18](raw-direct-context-b18.json) | 10.583 / 10.980 / 11.004 | 4.157 / 4.272 / 4.279 | 3.336 / 3.453 / 3.455 |
| [B51](raw-direct-context-b51.json) | 25.192 / 25.992 / 26.032 | 4.163 / 4.241 / 4.243 | 3.333 / 3.451 / 3.461 |
| [B71 maximum history](raw-direct-context-b71.json) | 41.047 / 41.712 / 41.753 | 3.925 / 4.193 / 4.194 | 3.029 / 3.054 / 3.056 |

All ten exact field-equality checks in these files are true and no sample
crossed one second. The authenticated path includes coordinate, literal/copy,
all-false writer, completeness, residual support, and dense packing work. Its
largest observed component sample was 4.279 ms at B18. The generic path grew
from a 3.834 ms B0 median to 41.047 ms at maximum-history B71; the authenticated
direct medians remained between 3.925 and 4.169 ms. This is evidence for the
component's history-independent work model, not a universal latency proof.

Frozen SHA-256 source coordinates for these raw results are:

- `direct_current_context.py`:
  `204109a43e021dfccc8384cd0e56f58656a5831f8c6ee402608960e5b708f399`
- `benchmark_direct_current_context.py`:
  `4872933cf79f4706c9a3fed5194580ef66f537e4efc2e99c81fe48f0de6d148b`

The fresh-process results do not time accepted-plan construction, retained
chronology, Mistaken Action, current convention compilation, final
Follow/Violation reduction, archive advance, batch execution, or the complete
selected-action candidate. They therefore cannot qualify the integrated HSM.
