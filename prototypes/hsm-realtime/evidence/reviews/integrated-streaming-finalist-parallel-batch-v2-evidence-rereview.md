# Independent static rereview: parallel batch v2 evidence corrections

Date: 2026-08-27 (Europe/London)

Review basis: `integrated-streaming-finalist-parallel-batch-v2-static-rereview.md`
at SHA-256
`1ac4dd00a215ce72220edc778c57b732a1c740961035e31055c962cc9efdb13a`.
I inspected only the three corrected evidence files and their statically read
fixtures/pins. I did not import Python modules or run Python, JAX, pytest,
lowering, HLO inspection, or benchmarks.

## Decision

**PASS. The two evidence-suite findings are closed, and the import-free
source-contract test is safe to execute as the next structural-only node.**

This does not add runtime correctness, architecture, memory, concurrency, or
latency evidence.

## Checked coordinate

| Artifact | SHA-256 | Result |
| --- | --- | --- |
| `test_parallel_batch_v2_routes.py` | `3867a266f5b51c2b9e46d452e24fe1ab83521a2600332aa40b51be6324556f4b` | match |
| `test_parallel_batch_v2_source_contract.py` | `5d1b4dece1300ae2f4e169b90bf1f1dbdc1d7b4a2c63204eef5084791f6d149a` | match |
| `PARALLEL_BATCH_V2.md` | `9d8d7a537641a514e8cb3f2aeab2f664a9d9f37c955a557543b5f5f9d5bb4829` | match |

All six runtime files also still match the hashes frozen in the basis review:
`c7f4c078...`, `393e6e0f...`, `e782080c...`, `48eff3b0...`,
`23dc8b12...`, and `f45cd645...`.

## Findings

- The stray patch-marker defect is closed. The source contract now parses the
  frozen source with `ast`, extracts direct `jax.vmap` targets, and rejects
  direct factorized-adapter or `_assemble` vmaps without depending on source
  whitespace (`test_parallel_batch_v2_source_contract.py:38-59,87-97`).
- Pair-capacity 2 and 8 are now accurately labelled as unreachable production
  routes at threshold 512 and only source-inspected kernel capacities
  (`PARALLEL_BATCH_V2.md:140-146`). The low-rank tests explicitly require axis
  routing and zero counts for every pair bucket
  (`test_parallel_batch_v2_routes.py:37-57`).
- Reachable pair-16 evidence is accurately limited to rank 12/cost 513, with
  511/512 remaining on the axis route and exact route/chunk counters
  (`test_parallel_batch_v2_routes.py:60-80`).
- The new pair-42 case is source-shaped through the pinned reviewed
  `_historical_value` fixture, compares the v2 result against the frozen scalar
  streaming compiler, and asserts validity plus exclusive pair-42 occupancy
  (`test_parallel_batch_v2_routes.py:83-102`). The mixed test independently
  compares both lane results against scalar streaming and proves one axis and
  one pair-42 worklist/chunk with two assemblies
  (`test_parallel_batch_v2_routes.py:105-127`).
- The document's corrected hashes agree with the files. All three files are
  below 1,000 lines (245, 164, and 231); every Python callable is below 100
  lines. No leading patch marker, trailing whitespace, or `git diff --check`
  defect was found.

The source-contract node imports only `ast`, `hashlib`, and `pathlib`; the root
`conftest.py` imports only `pathlib` and `sys`. Its tests read and hash the six
frozen runtime files and parse their text. It therefore does not import the
candidate or JAX and is safe to run alone. A pass would be structural evidence
only.
