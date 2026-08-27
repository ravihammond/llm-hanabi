# Parallel-v2 component evidence harness

Status: **import-light fake/mutation suite PASS at the corrected source/test
freeze**. The corrected coordinate received independent delta review in
`PARALLEL_V2_EVIDENCE_STATIC_REREVIEW.md` at
`66ba1bbf1be88ded2efa0ec90c739df4d3339dcb96d8f07b2daa97ce93f2a61a`,
then the two authorized import-light files passed separately. Evidence `run`,
the screen, qualification, and every JAX gate remain explicitly `NO-GO`.

## Interface

`ParallelV2Evidence` is a deep module with only two public operations:

```text
parallel_v2_evidence.py run --campaign screen --output /absolute/path/result.json
parallel_v2_evidence.py run --campaign qualification --output /absolute/path/result.json
parallel_v2_evidence.py verify /absolute/path/result.json
```

The campaign name selects an immutable plan. Callers cannot select widths,
seeds, cases, schedules, repetitions, thresholds, timeouts, or memory limits.
Internal worker entry points are capability-authenticated and are not public.

Successful verification requires an inseparable pair:

- the requested JSON aggregate; and
- the absolute sibling `<stem>.raw.tar` named and digest-bound by that JSON.

Moving the pair together is permitted only if the JSON's absolute archive path
is updated through a separately reviewed repackaging process. A standalone JSON
is intentionally unverifiable. The tar contains each retained worker JSON,
authenticated operational-progress stream, and numeric fixture file. The
aggregate embeds the complete fixture manifest, authority certificates, and raw
archive member manifest so the evidence remains reviewable after attempt-local
temporary files disappear.

`verify` is import-light. It imports no JAX, NumPy, JAXMARL, candidate runtime,
or dynamically loaded prototype source. Exact JSON bindings recursively require
identical container and scalar types, so Boolean integers and integer/float
substitutions cannot exploit Python equality. Canonical bytes separately bind
retained raw artifacts. Verification also rejects extra or missing keys,
non-finite numbers, wrong ordering, incomplete rows, digest mismatches, missing
archives, and altered archive members.

## Scope and non-claims

This harness measures a frozen parallel-v2 module call for five-player,
hand-size-four Hanabi, boundaries B0 through B71, both MCVP profiles, and
logical game count `G <= 10` through compiled outer width `N <= 16`.

Every direct latency is labeled exactly:

```text
synchronized selected-action whole-call makespan
```

It is not project `Timed Turn` and is not Selected Rollout Timing. Host-driven
fixture and authority/archive progression sit outside the measured call. Even
the `qualification` campaign is component qualification only. It may inform a
go/no-go promotion decision, but a later compiled common-caller and Selected
Rollout Timing integration measurement remains mandatory. Every plan and final
artifact therefore fixes both claims to false:

```text
compiled_common_caller_qualified=false
project_selected_rollout_timing_qualified=false
```

Widths N32 and N64 are experimental and unqualified. Finite samples are not a
finite-latency guarantee. The harness never self-approves its hardware identity,
measurements, promotion decision, or broader workflow suitability.

## Fixed schedules

Each profile has one fresh worker for each `(G, N)` pair:

| G | N | lane chunk C | semantic S |
|---:|---:|---:|---:|
| 1 | 1 | 1 | 1 |
| 2 | 2 | 2 | 2 |
| 4 | 4 | 4 | 2 |
| 8 | 8 | 8 | 2 |
| 10 | 16 | 8 | 2 |

Every schedule also fixes `Kr=8`, `Kp=1`, and `Kcp=1`. Throughput and useful
concurrency use active logical lanes `G`, never padded width `N`. Every row keeps
`G`, `N`, active lane count, distinct authority-game count, synthetic peer
count, and semantic width separate.

The candidate is lowered and compiled exactly once per `(profile, N)` inside a
timing worker and reused for all cases. Adapter and audit compilations are
separate and excluded. A first synchronized post-compile call is recorded before
route warmups and excluded from both warmups and samples. Each distinct route is
warmed, every result leaf is synchronized, no `device_get` occurs inside the
timer, raw positive integer `duration_ns` values are retained, and outputs are
dropped between samples.

## Screen campaign

The screen uses both profiles and all five `(G, N)` schedules. Each worker has
seven fixed snapshots:

1. authentic preset B0;
2. authentic preset B18;
3. authentic preset B42/action-axis route;
4. authentic preset B46;
5. preset B51 with only authority-available live lanes;
6. max-history B71 with up to four certified seeds; and
7. B51 repair peers cycling q0, q25, q46, and ordinary.

Inactive N16 pads remain six fixed slots. No unavailable authority row is
synthesized: impossible anchors fail source-first or use an explicitly narrower
authentic mask.

Each selected coordinate has two warmups and five synchronized samples. Exact
screen totals are:

| Quantity | Count |
|---|---:|
| Workers | 10 |
| Selected-call coordinates | 70 |
| Warmup calls | 140 |
| Measured calls | 350 |
| Paired Adapter probe coordinates | 70 |
| AB/BA pairs | 350 |

The screen always emits `SCREEN_COMPLETE_NONQUALIFYING`, even if every observed
gate passes. It sets all qualification and complete-campaign promotion claims
false or null, cannot be resumed, and cannot be upgraded into qualification.

## Qualification campaign

Qualification retains the campaign-first G/N mapping and uses the complete
declared preset, max-history, and repair coverage. Per profile:

| G/N | Fixed coverage | Coordinates |
|---|---|---:|
| 1/1 | 53 preset + 72 max seed0 + 3 isolated repairs | 128 |
| 2/2 | 53 two-game preset rollout | 53 |
| 4/4 | 56 preset + 72 max-history + 4 cyclic repairs + 1 q0 burst | 133 |
| 8/8 | 56 preset + one eight-live B71 peer stress | 57 |
| 10/16 | 56 preset + repair mix + q0 burst + ten-live B71 peer stress | 59 |

The B71 G8 and G10 rows cycle the four certified max-history seeds. They are
explicit `synthetic_peer_stress` rows: G8 has four synthetic peers and G10 has
six. They participate in component latency and memory gates, but not the
distinct-game useful-concurrency gate.

Each selected coordinate has two warmups and nine measured calls. Exact overall
totals are:

| Quantity | Count |
|---|---:|
| Workers | 10 |
| Coordinates/profile | 430 |
| Selected-call coordinates | 860 |
| Warmup calls | 1,720 |
| Measured calls | 7,740 |
| Paired Adapter probe coordinates | 136 |
| AB/BA pairs at seven pairs/probe | 952 |

Rollout probe anchors are sorted/deduplicated
`{0,1,3,18,25,46,51,last}`. Every repair snapshot is probed. The success status
is `MEASURED_COMPONENT_QUALIFICATION_PENDING_INDEPENDENT_REVIEW`; it is never an
approval.

## Authority fixtures and parity

Authority fixtures are built in isolated fresh processes because their source
helpers execute scalar prefixes. Workers serialize only fixed-schema numeric
host arrays and projections, never dynamic-module NamedTuples or environments.
Downstream roles re-open and rehash the outer fixture bytes and bind their byte
length, fixture SHA, and embedded manifest SHA.

Rollout game-to-lane indices never compact. Completed lanes and pads receive one
valid representative active lane/state/action at the same slot for candidate
preparation; the original public inactive carry is restored afterward. Active
masks may therefore be noncontiguous. The representative is the first active
lane, never unconditionally lane zero. Every fixture has at least one active
lane.

The candidate's `next_carry.lanes` remains pre-transition. After validation,
the authority/archive advances externally, and its advanced lanes are paired
with the candidate-adopted retained state. No candidate output is adopted after
a provenance, prevalidation, semantic, state, or schedule mismatch.

Every selected coordinate binds:

- full 49-entry raw authority-mask digest and ordered legal action IDs;
- actor, selected action, boundary, corpus, seed, and fixed lane index;
- authority-owned active mask and exact action vector;
- two deterministic excluded candidate calls with identical output digests;
- active validity, request-action validity, failure bits, and final-complete;
- inactive raw/substituted and restored/original retained-tree digest pairs;
- exact PyTree structure/path/dtype/shape domains in state/output digests; and
- every turn, scalar field (including `action_valid`), retained-state leaf,
  and schedule projection against the source scalar implementation.

The later audit candidate digest must equal the earlier excluded timing digest
for the same `(profile, G, case, position)`.

Schedule evidence separates workload-owned facts, candidate conservation, and
diagnostic-only counters. The harness does not claim that every emitted counter
is independently qualified. The independently recomputed equations include:

```text
ready + ordinary + full = active
literal plans = atomic inputs = current builds = semantic lanes
positive + no-positive = semantic lanes
factor builds = positive lanes
```

Repair roots/chunks are fixed to q0 `52/7`, q25 `27/4`, q46 `6/1`; the N4
heterogeneous mix has full roots/chunks `85/12` plus ordinary roots `5`.

## Useful concurrency

The comparator is a separately compiled static source-serial Adapter using
`lax.map` with an inactive `lax.cond` skip. It performs one synchronized dispatch
on the identical N-wide input and active mask. It is warmed and parity-checked
before timing. A Python host-dispatch loop cannot satisfy the useful-concurrency
gate.

AB/BA pairs run only after primary timing, in fresh audit workers, with five
pairs for screen and seven for qualification. The qualification gate uses only
authentic distinct-game probes and is recomputed independently for each of the
eight `(profile, G)` cells where `G in {2,4,8,10}`:

```text
median speedup > 1
at least 90% of raw pairs have speedup > 1
overall geometric mean across the eight cells >= 1.10
```

Each cell first derives its own geometric mean from raw eligible pairs. The
overall value is the equal-weight geometric mean of those eight cell means; it
is never weighted by the unequal number of pairs or probe coordinates in a
cell.

Repair duplicate peers and B71 repeated-peer stress may be reported, but cannot
satisfy distinct-game concurrency coverage.

## Memory and provenance

RSS polling occurs only in separate memory workers. It never runs concurrently
with primary latency sampling. The supervisor polls the entire process group,
records raw RSS samples, recomputes their maximum, and kills the group after two
consecutive samples exceed 12 GiB. Such a resource termination is invalid,
incomplete evidence and exits one; it is not a post-hoc performance gate miss.
Compiler memory analysis is diagnostic and explicitly not an observed runtime
peak.

A zero process-group RSS sum is a typed poll/process-exit observation, never a
successful zero-byte sample. If polling was enabled but a worker exits before
one successful positive sample, the failure schema retains `samples_bytes=[]`
and a null maximum; all failed polls remain explicit strings. These forms can
only support invalid-evidence failure publication. Complete evidence still
requires at least one positive sample, an exact maximum, and no poll failures.

The complete manifested source closure is hashed before and after the launcher
and every worker. It includes the harness/tests/docs, frozen parallel-v2 files,
H-Group authority code and corpora, JAXMARL sources, and all 18 files dynamically
loaded by `integrated.py`. Source drift invalidates the campaign.

Reference-host matching requires exactly Apple M3, 16 GiB installed memory,
8 physical and 8 logical CPUs, JAX/JAXLIB 0.4.33, x64 disabled, CPU backend, and
one `TFRT_CPU_0` device in every fixture, timing, audit, and memory worker. Each
runtime record is deeply typed and bound to that worker's dependency
provenance. Generic arm64 and portable CPU/memory facts are context only. Host
identity remains self-reported pending independent review.

## Completion and exit semantics

A complete campaign is valid negative evidence when latency samples miss 0.5 s
or 1 s, useful speedup is absent, or a completed memory worker is above the
post-measurement gate. Those outcomes retain false gates and exit zero.

Incomplete workers, invalid schemas, source drift, authority/prevalidation
failure, parity/state/schedule mismatch, timeout, signal, OOM/resource kill, or
raw-publication failure emit `FAILED_INVALID_EVIDENCE` and exit one. Operational
JSONL checkpoints preserve a bounded authenticated prefix on failure, but are
explicitly unable to satisfy the success schema. Final JSON, progress JSON, and
raw tar publication is atomic and no-overwrite.

Raw worker/progress/fixture names are first projected into private staging
records. Live wrapper `durable_artifacts` fields and the aggregate raw manifest
are committed only after the tar hard link and parent-directory fsync succeed.
Any exception before that boundary leaves every live projection null; an
exception during the commit path rolls back projections and the new tar link.
The failure aggregate can therefore publish a valid absent-archive form after a
partial staging copy instead of losing its final invalid-evidence envelope.

Successful wrappers recompute the exact newline-terminated worker JSON bytes
from their embedded parsed payload and the exact JSONL bytes from all embedded
validated checkpoints. Failure wrappers distinguish canonical worker output,
canonical supervisor-rejected output, retained unparseable output, and absent
output; progress streams likewise distinguish canonical, rejected, and absent
bytes. Raw archive hashes must match these variants. Failure aggregates also
carry one derived top-level variant: before any worker return, an incomplete
worker prefix, or a launcher failure after all worker returns. None can satisfy
the success schema.

Every wrapper identity is independently tied to one aggregate attempt ID,
campaign, immutable plan and controls, launcher source manifest, capability
digest, global phase/coordinate order, coordinate ID, attempt root, and exact
output/progress/cache/fixture path family. Warmup, measured-call, probe, and
pair totals are then recomputed from raw nested rows, not only accepted from
the plan or worker summaries.

## Import-light execution ledger

This ledger records every reported import-light test attempt in chronological
order. Passing rows establish only the source-shaped fake/mutation contract.

| Coordinate | Result | Scope |
|---|---|---|
| Contract test `03335db1ecac48c50f72abf7767a5163b7a53fd5bd4ae9f77f189b775fe3c9ff` | collection red; exit 2; 0.428 s | `SyntaxError` at line 210 from the invalid `_same-path_` function identifier; no tests collected |
| Contract test `8551fb786235589261a1bf44bdb0ae09f50006f103b71f32c71527fc75ede34a` | 13/13 green; exit 0; 0.372 s | sole `_same_path_` identifier correction, independently reviewed at `c6c0c35e38e55f1c69cea57d0d634130f72489a51fd61afa5e64288939e2c551`; import-light only |
| Supervision test `56c21a2b1ddfc920ea87782644878dd1686cfe99beab630833a340207c6cb027` | 10/11 green, one red; exit 1; 0.119 s | line 217 expected the rejected nested operational-row label; validator emitted only its generic parent label |
| Contract test `8551fb786235589261a1bf44bdb0ae09f50006f103b71f32c71527fc75ede34a` after correction review | 13/13 green; exit 0; 0.404 s | isolated import-light rerun after review artifact `66ba1bbf1be88ded2efa0ec90c739df4d3339dcb96d8f07b2daa97ce93f2a61a` |
| Supervision test `b228c37636da74709f6aa76be75e5df59878396184618fd9f6d27923cb1887f8` after correction review | 14/14 green; exit 0; 0.119 s | isolated import-light run after the same review; includes nested-error, raw-transaction, and RSS failure-durability mutations |

The supervision failure was diagnostic, not an acceptance hole: the mutation
was rejected. This correction preserves the namespaced
`operational_progress.row.N` error as well as the parent contract error and adds
mutations for transactional raw publication and empty, zero, and
all-poll-failure RSS states. Those corrected mutations now pass, so the current
import-light suite status is PASS: 13/13 contract tests and 14/14 supervision
tests in separate processes.

This PASS does not authorize or report evidence execution. No harness `run`,
screen, qualification, JAX import, lowering, compilation, or benchmark was run.
They remain `NO-GO` because the independently bound performance diagnosis
`e8e727daef3bc5cc5ae4e8277ca3f61299148dcb49bc96fc6af588f65f042252`
still reports the long-running genuine G10/N16/off workflow, and the proposed
tiny real-clock diagnostic has not been implemented, independently reviewed,
or run. The public import-light `verify` path was not exercised by this suite
and establishes no empirical claim.

## Static review gate

Before any evidence or JAX execution, an independent reviewer must inspect the
exact source hashes and confirm:

- no frozen parallel-v2 runtime or serial benchmark file changed;
- every file is at most 1,000 physical lines;
- every added or modified Python callable is at most 100 physical lines;
- public interface, immutable catalogue, counts, and status labels match this
  document;
- validation recomputes decisive fields from raw rows rather than trusting
  emitted `matches` flags;
- success verification requires the JSON/raw-tar pair; and
- import-light tests cover positive fakes plus authority/action swaps,
  field/state digest mutations, timing/audit digest mismatch, RSS bindings,
  fixture manifest/identity mismatch, strict Boolean/integer mutations,
  raw-payload/progress substitutions, failure variants and prefixes, equal-cell
  concurrency weighting, and raw archive name/absence/tampering.

The corrected source/test freeze passed its authorized import-light suite after
independent review. This documentation-only ledger update changes no source or
test pin. Evidence `run`, the screen, qualification, JAX import, lowering,
compilation, and benchmark execution remain separate `NO-GO` decisions pending
the missing tiny diagnostic and a new explicit review authorization.
