# Parallel-v2 authentic-B0 tiny triage

Status: `A1_INVALID_EVIDENCE_DIAGNOSED_PATCH_PENDING_INDEPENDENT_REVIEW`

This is a throwaway, candidate-only triage deep module. Its question is:

> Do two authentic MCVP-off B0 component calls, G1/N1 first and G10/N16
> second, produce a trustworthy early latency signal worth deeper work?

The answer is always labeled `NONQUALIFYING_TRIAGE`. Even a complete result
with all four real samples below one second establishes only those four observed
component calls. It does not establish semantic parity, simultaneous-game
concurrency, full Selected Rollout Timing latency, a tail distribution, a
synchronized candidate memory peak, qualification, or a subsecond guarantee.

This prototype does not promote a second HSM engine or add a package
interface. Production promotion would contradict ADR 0024 unless the candidate
were absorbed into the one canonical HSM engine and evaluated through the
existing selected-action operation.

## Preserved a1 diagnosis and retry gate

The immutable a1 artifact is
`evidence/raw-results/parallel-v2-tiny-triage-a1.json`, SHA-256
`a36c60c585e920326aa3dddb95c48a33e62e5ae6ebc7859aa37efa3db8f85ddf`.
It records G1 worker exit zero and all ten phases through `worker_complete`,
followed by supervisor classification as `InvalidWorkerEvidence`. It must not
be rewritten or replaced.

An import-light producer-shaped reproduction isolated the exact verifier
error: `ContractError('authentic B0 route counts changed')`. Clean initialized
B0 state is an ordinary chronology lane: the candidate reports the disjoint
partition `chronology_ready_lanes == 0` and
`chronology_ordinary_lanes == logical_games`. The original verifier incorrectly
required both counters to equal `logical_games`. The corrected contract accepts
the producer partition and continues to require zero full chronology lanes.

Future invalid complete-worker evidence retains only a bounded verifier error,
the canonical payload SHA-256, and canonical file byte size. It does not retain
the untrusted worker payload. No candidate/JAX retry is allowed until an
independent static review passes the exact patched hashes and the single
import-light producer-to-verifier regression passes.

## Fixed public interface

The launcher exposes exactly two operations:

```text
run --output ABS
verify ABS
```

There are no public controls for profile, boundary, seeds, game count, outer
width, schedule widths, warmups, samples, threshold, timeout, or output mode.
The output must be a new absolute `.json` path whose parent already exists.
Publication uses a same-directory temporary file, flush and `fsync`, then a
hard-link create; an existing target is never replaced.

`verify ABS` is import-light. It hashes sources and reads package metadata but
does not import JAX, JAXMARL, NumPy, the candidate, or the private worker.

## Immutable coordinates

| Order | Coordinate | Authentic lanes | Static width | Profile | Boundary | Timeout |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| 1 | `mcvp_off_authentic_b0_g1_n1` | preset seed 0 | 1 | MCVP off | B0 | 600 s |
| 2 | `mcvp_off_authentic_b0_g10_n16` | preset seeds 0–9 | 16 (six inactive pads) | MCVP off | B0 | 900 s |

Each coordinate runs in a separate fresh Python process and process group. The
supervisor owns the absolute timeout. On timeout it signals that exact process
group with `SIGTERM`, waits two seconds, then uses `SIGKILL` if required.

For every active lane the worker resets the raw five-player JAXMARL authority
from its Game Seed, creates B0 `HSM Archive State` through `CanonicalReplay`,
loads the first Canonical Action ID from the pinned Preset Game Corpus, and
requires raw authority legality, actor/roster agreement, chronology agreement,
action-space validity, and a false NOOP entry. Padding lanes use a structurally
valid representative but are execution-inactive.

The exact B0 action IDs for seeds 0 through 9 are pinned as:

```text
28, 28, 9, 43, 43, 28, 43, 28, 12, 43
```

After launcher provenance is captured, G1 source-byte drift, raw-authority
ownership, candidate self-consistency, timeout, or evidence failure is
published and stops before G10. A missing or unreadable source that prevents
outer provenance capture is a pre-worker setup error: the command returns
nonzero before creating an artifact. A complete call whose real sample is over
one second is valid negative evidence and G10 still runs.

## One coordinate lifecycle

The fixed lifecycle is:

```text
fresh worker
  -> verify exact candidate and authentic-fixture pins
  -> build and prevalidate authentic B0 inputs
  -> lower (separate wall)
  -> compile (separate wall)
  -> first postcompile call; synchronize every result leaf
  -> one discarded warmup call; synchronize every result leaf
  -> real sample 0 with perf_counter_ns; synchronize every result leaf
  -> real sample 1 with perf_counter_ns; synchronize every result leaf
  -> compact, validate, and publish worker evidence
```

Only the last two calls are real samples. The one-second deadline is derived
from their maximum. Lowering, compilation, the first postcompile call, and the
discarded warmup have separate fields and cannot be folded into the real
sample list.

After every call, outside its timing bracket, the worker requires all active
candidate validity/completeness bits, zero failure bits, unchanged inactive
retained state, and unchanged input archives. These are candidate
self-consistency checks, not semantic parity. It separately digests compact
outputs and the complete next retained state and requires the output, state,
and combined digests to agree across all four calls.

A fourth digest binds the reported compact output, static schedule, and route
counts; the combined digest is derived from full output, complete next retained state, and
that exact compact projection.

The result also retains the exact static schedule configuration and all compact
route counters. At B0 it requires ordinary chronology for every authentic
lane, no full rebuild lanes, no positive-history lanes, and no factor IR
builds.

## Progress, failure, and resource evidence

The worker appends and `fsync`s a monotonic JSONL phase record after each
unmeasured phase or synchronized call. The expected complete sequence is:

```text
worker_started
pins_verified
fixture_ready
lower_complete
compile_complete
first_postcompile_complete
discarded_warmup_complete
sample_0_complete
sample_1_complete
worker_complete
```

The supervisor retains the complete prefix on failure or timeout, along with a
bounded failure message, bounded worker-log suffix, return code, timeout flag,
and an explicit `progress_available` flag. A rejected complete result is
identified by its canonical digest and size, not embedded in failure evidence.
Worker result/failure files and the final result all use atomic no-overwrite
publication.

There is no RSS poll in or around a latency call. After all calls, a worker may
record only the OS-reported `ru_maxrss` value, its platform-specific units, and
the explicit scope `whole_worker_process_lifetime`. The schema states that this
is not synchronized candidate memory-peak evidence.

## Exact candidate pins

| File | SHA-256 |
| --- | --- |
| `parallel_batch_v2.py` | `c7f4c0787dea4f2693472d84305a6ede33295e95f4a9c3fc5af599d6090f6c79` |
| `parallel_batch_v2_common.py` | `393e6e0fe0c9e21040c16fa51382c3d45ce80c148672045caba46ab79d3d11ed` |
| `parallel_batch_v2_chronology.py` | `e782080c37ce1e82528eab6c7527997f15499786711be9e1177f1f56ff8f7ad7` |
| `parallel_batch_v2_history.py` | `48eff3b0e740361e18c1e87ed1ae7a8010fe95449b845c93788c3c0d850559bc` |
| `parallel_batch_v2_current.py` | `23dc8b1238d5f78789c5420171177841ea97f35d431178e3c10e22223630d4ae` |
| `parallel_batch_v2_semantics.py` | `f45cd64500fcc610d2d8cf7cff03286e09415897cd4bf5351400ff7adfc22769` |
| `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| `batch.py` | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` |

The contract additionally pins the Preset Game Corpus, its loader, raw
authority validation seams, Game Seed construction, and every CanonicalReplay
source file. The captured provenance is broader: it hashes the isolated
runtime sources, candidate dependency closure, all H-Group Python/JSON sources,
JAXMARL Python sources, repo environment files, and ADR 0024. Worker and
launcher source-manifest digests must match.

## Prospective commands

No command below may run until an independent static review records `PASS`.
The first command is the single import-light regression for the a1 defect:

```bash
uv run pytest prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_v2_tiny_triage_contract_static.py::test_producer_b0_route_partition_crosses_complete_worker_verifier_seam -q
```

Only after that regression passes and the static reviewer records explicit
`GO` may one fixed a2 triage run start with a new absolute result path:

```bash
uv run python prototypes/hsm-realtime/candidates/integrated-streaming-finalist/parallel_v2_tiny_triage.py run --output /absolute/path/parallel-v2-tiny-triage-a2.json
```

Verification is a separate import-light process:

```bash
uv run python prototypes/hsm-realtime/candidates/integrated-streaming-finalist/parallel_v2_tiny_triage.py verify /absolute/path/parallel-v2-tiny-triage.json
```

These commands are prospective for the patch. Diagnosis did not rerun JAX,
lowering, compilation, or the candidate. The a1 run remains the only candidate
execution represented here.
