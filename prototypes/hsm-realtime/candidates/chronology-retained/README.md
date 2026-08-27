# Retained direct chronology prototype

Status: **CONCEPTUAL**. The independent review verdict is **REVISE**. Its
source theorem passed conditionally, but neither the review-remediation tests
nor this revision's benchmarks have run. This isolated prototype is not an
approved runtime path and must not be described as `VIABLE`, `FINALIST`, or
`QUALIFYING` without separate review.

## Question and supported profile

Can literal `CURRENT_ACTOR` hand projections be retained per outer observer so
an ordinary canonical five-player selected call solves only the roots appended
since that observer last acted?

The executable profile is deliberately narrow:

- exactly five players with four live hand slots;
- the current literal-writer and Observer Replay Projection snapshot;
- a compiler-produced, atomically paired archive/state carry;
- a statically compiled `mcvp_enabled` profile; and
- only the reviewed exact width-eight subset solver on the supported path.

The retained payload is literal/physical and does not depend on MCVP. The
selected scalar, explicit-batch, and atomic-carry entrypoints therefore accept
`mcvp_enabled` as a static keyword. Switching that static profile rebuilds the
current convention plan but may reuse the same exact literal carry. Each
profile and batch width is a distinct compilation.

There is no adaptive direct branch in the supported executable. A failed
topology, source, hand-geometry, or frontier-`<=8` certificate returns
`exact_output=false`; the selected result is invalid. `used_adaptive_fallback`
is retained only as compatibility/evidence and is always false. Diagnostic
experimentation with generic direct matching belongs outside this timed
profile.

The plan remains call-local. Every call rebuilds the protected-compatible
literal `ActionLocalPlan` and `SolverState`. An isolated boundary-51
decomposition measured plan construction at 0.007781 seconds p50 and actor
projections at 0.625228 seconds p50. The plan output was 8,208,713 bytes. Those
are component diagnostics, not retained turn measurements.

## Opaque state model

`RetainedChronologyState` is an opaque compiler-produced JAX pytree. The only
supported initial value is `empty_retained_chronology_state` at boundary zero;
later values must be returned by this compiler and kept atomically paired with
their archive, or restored as an unchanged paired pytree checkpoint.

The state contains:

- schema, specialization, five-player topology, and root-count coordinates;
- exact generation, greatest observed boundary, five prefix cursors, and five
  rebuild flags;
- `[P,R,K]` exact supported masks plus an equal diagnostic mirror;
- `[P,R,C]` actor-domain/card-valid snapshots and `[P,R,K]` hand geometry;
- recomputable source-valid, frontier-count, and frontier-`<=8` evidence;
- exact Stable Card birth facts; and
- exact `[R,C]` Grounded Repair valid/allowed/excluded snapshots.

The validator checks version/profile/root coordinates, cursor ranges including
`cached_through<=observed_boundary`, exact row prefixes, birth ranges, stored
card membership, hand ID range/uniqueness/birth/prefix/padding, low identity
bits, mask-to-source containment, recomputed source/frontier evidence, repair
padding, and canonical empty-row padding.

These checks detect accidental damage and incompatible restores. They do not
authenticate adversarial state. In particular, a coordinated replacement of
both candidate-mask copies can remain self-consistent without changing stored
source witnesses. The mirror is a one-copy corruption sentinel, not a proof
of provenance. Accepting untrusted serialized state would require an
authenticated archive/cache envelope outside this semantic kernel or full
recomputation.

The selected `RetainedSelectedCarry` pairs archive and state. Its scan-friendly
evaluate-and-advance operation adopts both only when the selected result's
exact/protocol/capacity gate is valid; otherwise it returns the unchanged
carry.

### Logical bytes

For `P=5`, `R=73`, `C=50`, and fixed physical hand axis `K=5`:

```text
schema/specialization/topology/root coordinates                 8
generation/observed scalars                                 4 + 2
cached-through int16 + rebuild bool                       5*2 + 5
row validity                                                   5*73
cached masks + diagnostic mirror                       2*5*73*5*4
prepared actor-domain inputs                            5*73*50*4
hand IDs + hand validity                         5*73*5 + 5*73*5
card validity                                            5*73*50
input/bound certificates                                  2*5*73
frontier counts int16                                     5*73*2
Stable Card birth boundaries int16                          50*2
repair validity                                            73*50
repair allowed/excluded uint32                        2*73*50*4
                                                        = 144,304 bytes/lane
```

That is exactly 140.921875 KiB per lane and 140.921875 MiB at 1,024
lanes. It excludes archive state, authority state, the 8.21 MB call-local plan,
semantic intermediates, compiler temporaries, alignment, aliasing, and device
replication. It is not a peak-memory claim.

## Conditional exactness theorem

Fix one canonical five-player generation, outer observer `o`, and historical
root `r`.

1. The protected literal writer emits the same born-card identity domains as
   `prepared.actors.identity_domains[r]`; direct chronology solves only the
   resulting standard-deck copy CSP and gathers the historical actor hand.
   The independent direct proof establishes equality with protected literal
   `CURRENT_ACTOR` Knowledge under the frozen writer premises.
2. An ordinary append writes only a new archive checkpoint/transition. For
   fixed `o`, old prepared actor domains, births, hand IDs, and hand validity at
   `r` are unchanged. Exact supported masks are therefore append-stable.
3. In five players, every ambiguous born card in a historical actor frame lies
   in the union of that actor's four-card hand and `o`'s four-card hand. The
   semantic frontier is at most eight. The reviewed width-eight residual-copy
   subset DP is exactly equivalent to copy-slot matching for this CSP.
4. Starting from boundary zero and adopting every pre-transition selected
   carry, actors rotate round-robin. Consecutive visits by `o` are five roots
   apart. A contiguous cursor therefore has at most five new roots.
5. The compiler reads old rows only after exact source comparison, fills every
   missing current-observer row, and freshly builds the literal plan, solver
   state, current hand metadata, accepted history, Sources, current meanings,
   and final hierarchy.

This proves the retained chronology seam, not complete HSM parity or a
sub-second selected turn. Writer/projection changes still require renewed
source review; no finite device certificate can prove that future code retained
the same literal semantics.

### Work and memory bounds

One width-eight kernel performs three ternary scans of
`I*3^8 = 25*6,561` topology pairs. Thus the reviewed source-level counts are:

```text
ordinary scalar: 5 * 3 * 25 * 3^8  =  2,460,375 pair visits
full scalar:    73 * 3 * 25 * 3^8  = 35,921,475 pair visits
```

Ordinary chronology solving is `5*O(I*3^8)` independent of the selected
boundary. Full invalidation is bounded by `73*O(I*3^8)`. State validation is
fixed `O(P*R*C + R*C)`. One exceptional batch lane executes the speculative
five-root ordinary batch plus the 73-root replacement; ordinary peers do not
source-level execute the full replacement. `solved_root_count` reports rows
installed, not physical kernel slots.

The explicit batch route prepares all lanes, runs one five-root `vmap`, uses a
single `any(exceptional)` guard, compacts exceptional indexes, performs scalar
full replacements under `lax.map`, scatters them, and constructs each final
lane's large plan exactly once. Optimized HLO behavior and physical peak memory
remain unmeasured.

## Exact invalidation

- **Generation/reset:** a generation mismatch resets to boundary-zero empty
  state. A nonzero unpaired construction may recompute exact rows, but its
  protocol certificate is false and the selected result cannot be adopted.
- **Rollback:** a target below `observed_boundary` resets and fails the pairing
  protocol. Supported rollback requires restoring an unchanged archive/state
  checkpoint together.
- **Grounded Repair:** all valid/allowed/excluded rows through the observed
  prefix are compared exactly. The earliest changed root `q` truncates every
  observer. The current observer recomputes its entire `q..B` suffix in the
  same call; other observers remain marked and truncated until their complete
  suffix is lazily rebuilt before their next possible consumption.
- **Stable Card birth:** ordinary new births after the observed boundary are
  append-only. Every other birth change invalidates globally at the minimum
  nonnegative old/new birth boundary.
- **Same-generation source branch:** the current observer's cached domain,
  card-valid, hand-ID, and hand-valid rows are compared exactly. The first
  mismatch truncates and fully reconstructs that suffix. Other observers are
  checked lazily before consumption, so stale storage is never served.
- **Skip/cache loss:** backlog greater than five uses the static 73-slot full
  suffix and installs the complete current-observer prefix in one call.
- **Malformed source:** duplicate/out-of-range/unborn hand IDs, invalid-slot
  payload, non-prefix/fifth-slot geometry, high identity bits, frontier above
  eight, and non-five-player topology fail the exact certificate. There is no
  adaptive branch that can relabel that result exact.

## Test evidence

Before independent review, the then-frozen 15-node file passed in one approved
prototype-local process. The revised file adds the reviewer's four
malformed-hand counterexamples,
failed topology/frontier cases, schema/profile/cursor/birth/hand/source
self-consistency negatives, the explicit dual-output non-authentication
example, earlier-birth cutoff, static MCVP-off/on canonical parity, an atomic
`lax.scan` carry, and invalid-evaluation non-adoption. These additions are
now green: the final approved complete-file run produced 26 passing nodes,
zero failures, and exit code zero (`.......................... [100%]`). The
runner's accumulated whole-process wait was 291.589 seconds; peak RSS was not
available from the exact unwrapped pytest command. No benchmark ran. Broader
maximum-history and convention-family semantic differentials remain future
work.

The eventual narrow file command is:

```bash
uv run pytest \
  prototypes/hsm-realtime/candidates/chronology-retained/test_chronology_retained.py \
  -q
```

JAX execution remains serialized; do not run it without an approved window.

## Fresh-process benchmark contract (authored, not run)

`run_benchmark.py` is a lightweight parent that records launch time, starts a
fresh JAX worker, enforces a real whole-worker timeout, captures the worker exit
and child high-water RSS, and writes timeout/failure evidence even if the
worker is killed. `benchmark.py` is the worker.

For each selected boundary, the worker:

- uses the authority-validated 72-action corpus and the exact same pre-turn
  lane/state for first execution, warmups, and repetitions;
- times the complete explicit-batch selected path including retained-cache
  validation/update and synchronizes every output leaf;
- adopts one completed state only after repetitions, then synchronously
  advances the archive outside the timed boundary;
- separately records startup/import, input construction, initial/action H2D,
  lowering, compilation, first coordinate execution, warm p50/p95/p99/max/
  variance, output D2H, and throughput samples/p50/minimum;
- compares every lane's complete Follow/Violation and valid gate against a
  separately compiled protected `evaluate_selected_action` at every ordinary
  and repair coordinate;
- records stable full-output SHA-256 values across repeated identical inputs;
- reports five ordinary physical root slots, 73 additional slots per full
  lane, and installed roots separately;
- records deadline exceedances separately from actual launcher timeouts and
  retains Python/process failures;
- records XLA buffer assignment, observed process/child RSS, and backend device
  memory peaks where available; it explicitly says simultaneous process-tree
  peak is unavailable rather than presenting buffer analysis as observed peak;
  and
- freezes commit, full dirty snapshot, candidate/transitive prototype trees,
  the protected H-Group Python tree, corpus, plan decomposition, audit, ADR,
  context, `pyproject.toml`, and `uv.lock` before and after execution.

Raw JSON is sorted and compact on one physical line, so a 72-turn result stays
under the 1,000-line guardrail. Whole-batch makespan is never divided and called
lane latency. Cross-width saturation requires separate fresh-process results.

Ordinary corpus seed zero, default-off profile:

```bash
uv run python \
  prototypes/hsm-realtime/candidates/chronology-retained/run_benchmark.py \
  --timeout-seconds 3600 --seed 0 --batch-size 1 --turns 72 \
  --warmups 2 --repetitions 7 \
  --output prototypes/hsm-realtime/candidates/chronology-retained/results/corpus-s0-b1.json
```

Adversarial `q=0`, selected boundary 71 repair:

```bash
uv run python \
  prototypes/hsm-realtime/candidates/chronology-retained/run_benchmark.py \
  --timeout-seconds 3600 --seed 0 --batch-size 1 --turns 72 \
  --repair-at 71 --repair-available-from 0 --repair-lanes 1 \
  --warmups 2 --repetitions 7 \
  --output prototypes/hsm-realtime/candidates/chronology-retained/results/repair-s0-b1.json
```

Heterogeneous one-repair batch uses `--batch-size 8 --repair-lanes 1`.
MCVP-on is a separate static-profile process with `--mcvp-enabled`. Seeds
`0,1,2,3` and batch widths must each be separate launcher calls for a
qualification sweep. No benchmark command has been run.

## Negative findings and remaining gates

- The nonretained exact direct selected path previously had a 1.08464-second
  maximum at boundary 51. This candidate has no end-to-end latency result.
- A `q=0` repair performs the full 73-slot width-eight replacement in addition
  to five speculative slots. Its complete latency is unknown.
- Retained state is 144,304 bytes/lane. The plan is still about 8.21 MB/lane;
  naive 1,024-lane materialization is about 7.828 GiB before other state.
- The explicit batch dataflow holds ordinary and replacement pytrees. HLO
  branch elimination, nested environment composition, `pmap`, and physical
  memory are unproved.
- The maximum-history corpus has clues/discards but no plays. It does not cover
  failed plays, fireworks, all convention families, or all priority
  interactions.
- Full selected parity against canonical HSM across all supported histories,
  late repairs, multiple repairs, frontier maxima, and meaningful batch widths
  remains unestablished.
- Opaque state self-checks are not authentication. Untrusted restore remains
  outside the semantic API.

The source theorem is promising, but tests, benchmarks, optimized-HLO/memory
inspection, and independent re-review are still required. Status remains
**CONCEPTUAL**.
