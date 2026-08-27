# Parallel-v2 tiny-triage independent static review

Verdict: `PASS`

Review mode: source-only and unexecuted. I did not run Python, `uv`, pytest,
imports, JAX, lowering, compilation, the candidate, the launcher, or the
worker. This verdict authorizes the documented import-light validation as the
next gate; it is not runtime evidence and does not qualify the candidate.

## Frozen reviewed bytes

| File | Physical lines | SHA-256 |
| --- | ---: | --- |
| `parallel_v2_tiny_triage_contract.py` | 992 | `c97ef12b9b2f623dd8c6706c03774931a6737e2eed8c76b26656230b7b925287` |
| `parallel_v2_tiny_triage_worker.py` | 578 | `846cca1cf475771d433d6d6e2a81fce0e001559a8fe211e1a3f214bd842a4bc6` |
| `parallel_v2_tiny_triage.py` | 313 | `28b6c05a35b375cdeea04910468f22998c5b037bf5b4d1b008f3c31f0570b829` |
| `parallel_v2_tiny_triage_fakes.py` | 261 | `5f1c164ee943ff10507bac69c1d046067bf2b974ee207dd37931059f72c939f5` |
| `test_parallel_v2_tiny_triage_contract_static.py` | 256 | `81e927203b2d6807ccb148ff2de54047cb077c0b6529c2ce8508258813b7a6e0` |
| `PARALLEL_V2_TINY_TRIAGE.md` | 180 | `5d82baa0260c82f273659a853f2fc13627f1e400f4d378bc5657111258052c49` |

The verdict applies only to those exact bytes. Any change requires re-review.

## Findings

No blocking static defect remains.

- The public parser admits only the fixed `run --output ABS` and `verify ABS`
  operations, disables abbreviated long options in public and private parsers,
  and exposes no workload or threshold controls.
- The coordinates are fixed in mandatory order: authentic raw-authority B0
  MCVP-off G1/N1, then G10/N16 with six inactive structural pads and fresh
  worker processes. G1 failure stops before G10; a measured deadline miss is a
  retained negative observation and does not stop G10.
- Each worker lowers and compiles separately, invokes one first-postcompile
  call, one discarded synchronized warmup, and exactly two
  `perf_counter_ns` samples. Every result leaf is synchronized before each
  call bracket ends. Digestion and validation occur outside those brackets.
- Authentic fixture construction fixes seeds, B0 actions, boundary, raw actor
  and roster validation, action legality, chronology, and false NOOP. The
  verifier derives the 49-entry raw-authority mask digest from the exact legal
  IDs and rejects candidate, fixture, or manifest drift.
- All four calls must agree in full component-output, complete next-retained-
  state, compact-projection, and combined digest domains. The compact output,
  schedule, and every route counter are bound to the projection digest; the
  combined digest is derived from the other three summaries. B0 route checks
  also forbid full lanes/roots/chunks, positive lanes, factor IR builds, and
  per-lane full rebuild use.
- The supervisor uses a fresh process group, fixed absolute timeouts,
  `SIGTERM` then `SIGKILL`, a flushed progress prefix, and bounded log suffix.
  Result and failure publication use atomic no-overwrite hard-link creation.
- `ru_maxrss` is collected only after calls and is explicitly labeled as a
  whole-worker lifetime fact, with no latency RSS polling and no synchronized
  candidate-memory-peak claim.
- The artifact and worker claim envelopes are mandatorily
  `NONQUALIFYING_TRIAGE`: no semantic parity, simultaneous-game concurrency,
  workflow latency, tail distribution, memory peak, qualification, or
  subsecond guarantee is claimed.
- Strict verification rejects extra/missing fields, Boolean-as-integer values,
  inconsistent derived timing/digests, duplicate or noncanonical JSON, and
  nonfinite exponent overflow. The mutation tests cover the decisive contract
  seams and remain import-light by construction.

The reviewed files satisfy the repository size limits: every file is below
1,000 physical lines, and the largest reviewed Python callable is 85 physical
lines (limit 100).

## Static-review boundary

This review establishes that the isolated prototype and evidence schema are
coherent enough to execute. It does not establish that imports succeed, that
the candidate compiles, that either coordinate finishes within its supervisor
timeout, that emitted counters match the statically expected B0 route, or that
either real sample meets one second. Those are intentionally deferred to the
prospective commands in `PARALLEL_V2_TINY_TRIAGE.md`.
