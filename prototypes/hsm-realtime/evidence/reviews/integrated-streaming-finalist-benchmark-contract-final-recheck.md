# Integrated streaming finalist benchmark contract final recheck

Date: 2026-08-27  
Review type: independent narrow static/source-only recheck  
Execution: no import, Python, JAX, pytest, fixture, benchmark, or candidate
execution  
Mutation: no candidate or benchmark-source edits; this review file only  
Reference review: `integrated-streaming-finalist-benchmark-final-rereview.md =
80b9f25f8b9a37352eb4367dc79d4f85faea7534194c0bb1b4bbf506fe938af6`

Verdict: **PASS for F1--F5 at the exact coordinate below.** The two
import-light test modules may now be run separately in the stated order. If
both pass and the changed-size check passes, one fresh `off`, smoke,
zero-warmup, two-repetition B0 diagnostic is authorized. This is not
performance qualification or parallel-execution evidence.

## Exact 13-file coordinate

| File | Lines | SHA-256 |
| --- | ---: | --- |
| `benchmark.py` | 901 | `9760b75b87499352b4501baad5586b98e993725542d762060d44a3919fcfccb3` |
| `benchmark_contract.py` | 998 | `335ab59f05d7abce8e7f47885ac9654c828ed5977cf927f008c4a9a48aee79f4` |
| `benchmark_common.py` | 927 | `3c8878d7f37e6452c00c4020eeebc6eeccb7969c7b4a29bd9bc902822cb22e30` |
| `benchmark_authority.py` | 591 | `a0a42f32be12dcb6535a1063cd5b0ed280f0c4dcb86271b8eeda58cf7676ff31` |
| `benchmark_envelopes.py` | 354 | `d752a8307c91fa60ca3e6a04750b366cd7f6eedc671dcad61159f6545acc9002` |
| `benchmark_fixtures.py` | 330 | `664cef65b386d41e0427cf3b2a59f0b61e7c7bd751bd4d9086c2eeafba6b8de7` |
| `benchmark_workers.py` | 768 | `3d3dd61db45fb93da8f41e82810227ac98efb50ccba3b02755095ff0e4e290e7` |
| `benchmark_schema.py` | 1,000 | `f1959c4455b6190aae798198a07f6930b91270e0fc5bdecd6cfdb63e8d6fc9ef` |
| `benchmark_security.py` | 274 | `0be8c2ed3bde6bbf2092e70743764107ec2b6ecf0253df9b916ad3468d6207ad` |
| `benchmark_test_fakes.py` | 403 | `a7861ae802edf3388569e70a948e6b9f3f1258070a9beb845f094ab17c264f2a` |
| `test_benchmark_contract_static.py` | 674 | `7e674d823546a55ea0aaa9aa9953d2cc2b714d2bf3dd3c920aae468581df2003` |
| `test_benchmark_supervision_static.py` | 330 | `5dea695661c350a092df9cab063657329c8018027634163d3b4ed79ef875d9b8` |
| `BENCHMARK.md` | 215 | `77a438881a6fc2ac56f22ce334ed8698f1db3b969fbdb1b6bb3e3cab77d5d458` |

The finalist scalar/batch/fixture inputs, both corpora, and both protected
profiler inputs also retain the eight hashes frozen in the reference review.

## F1--F5 disposition

- **F1 PASS.** `benchmark_schema.py:483-493` now requires the raw accepted
  prefix to be a list of exact integers before comparing it and the digest to
  the authority-derived prefix. The import-light mutations cover `{}`, null,
  string, tuple, and a nonempty exact-integer boundary
  (`test_benchmark_contract_static.py:284-340`).
- **F2 PASS.** `benchmark_schema.py:688-700` validates the raw warmup container
  as a list independently of requested cardinality. The proposed zero-warmup
  payload is first shown valid, then rejects mapping, null, string, scalar, and
  wrong-element/nonempty replacements (`:440-446`).
- **F3 PASS.** The supervisor-owned exact field tuple is the five names at
  `benchmark_contract.py:47-50`. `benchmark_schema.py:634-650` requires exact
  key equality, all-true values, and recomputes the `stage_zero_exact`
  conjunction. False, missing, extra, subset, and summary mutations are present
  at `test_benchmark_contract_static.py:463-487`.
- **F4 PASS.** `benchmark_schema.py:240-270` requires both post actors to be
  exact integers, equal, and in `[0, 5)`, in addition to the true summary.
  Negative, 5, 99, unequal, boolean, and float mutations are present at
  `test_benchmark_contract_static.py:359-373`.
- **F5 PASS.** `benchmark_contract.py:72-118` owns exact per-scenario current
  and historical workload facts. `benchmark_schema.py:779-800` resolves them
  from the bound interface/scenario, requires the exact field set, exact types,
  and exact values. The catalogue independently agrees with the producer cases
  and the current 320/321 and historical 512/513 route boundaries. Tests cover
  every workload field, missing/extra fields, and both threshold triplets at
  `test_benchmark_contract_static.py:490-547`.

## Preserved gates and limits

The source hashes owning worker authorization/output confinement, atomic
no-overwrite publication, subprocess supervision, and immediate returned-row
checkpointing are unchanged. The total public worker/aggregate schema wrappers
remain at `benchmark_schema.py:850-857,992-1000`, and the durable conversion and
checkpoint paths remain at `benchmark_common.py:803-840` and
`benchmark.py:446-450`.

Raw timing/statistic recomputation remains at `benchmark_schema.py:664-748`.
Aggregate raw-statistic projection, retained-worker revalidation, exact plan
and ordering, nonvacuous completion, both-profile canonical completion, and
null protected-not-requested semantics remain jointly enforced by
`benchmark_schema.py:860-989` and `benchmark_contract.py:731-929`.

Every coordinate file is at most 1,000 physical lines. Static callable
delimiting finds a maximum of exactly 100 physical lines in
`benchmark_contract.py:588` (`_validate_timing_success`) and the unchanged
`benchmark_test_fakes.py:132` (`fixture_success`); no callable exceeds 100.
`benchmark_schema.py` has no file-line headroom and those two callables have no
callable-line headroom.

## Authorized next sequence

Run one process at a time:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run pytest \
  prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_benchmark_contract_static.py \
  -q
```

```bash
PYTHONDONTWRITEBYTECODE=1 uv run pytest \
  prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_benchmark_supervision_static.py \
  -q
```

Then run the repository changed-size check against
`b8cc6b2d1081167dc1232bfc49f4b9442cd52981`. If all three checks pass, run one
fresh B0 smoke attempt with `--profiles off --warmups 0 --repetitions 2` and a
new output path. Add `--protected-comparator` if it will be retained as semantic
evidence; without that flag it is only a harness/timing smoke.

The smoke coordinate remains the serial scalar plus width-one `lax.map`
reference. Its aggregate must continue to report the subsecond, semantic, and
parallel qualification gates as false.
