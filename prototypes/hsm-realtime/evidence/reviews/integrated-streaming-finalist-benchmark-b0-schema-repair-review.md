# Integrated streaming finalist B0 schema-repair review

Date: 2026-08-27  
Review type: independent narrow static/source-only review  
Execution: no import, Python, JAX, pytest, fixture, candidate, or benchmark
execution  
Mutation: no candidate or benchmark-source edits; this review file only

Verdict: **PASS for the B0 route-evidence repair at the exact hashes below.**
The focused test, both full import-light contract test files, the changed-size
check, and then one fresh uniquely named smoke retry are safe in that order.
This is harness authorization only, not timing, semantic-qualification, or
parallel-execution evidence.

## Frozen repair coordinate

| File | SHA-256 | Lines | Largest callable |
| --- | --- | ---: | ---: |
| `benchmark_schema.py` | `e96e34a80c53ab19f64ca8d87f84e1ce55defc28d8beb14b7f256202e0850478` | 1,000 | 85 |
| `benchmark_test_fakes.py` | `82b96d1e106c7ec0d9d7eb247b81d08e7b7348493efd198a2e706483aa273d81` | 403 | 100 |
| `test_benchmark_contract_static.py` | `5a1d0a50d0f267c88470732dd83fddbb0969cfc05ad9951006b31f7513dcf71c` | 706 | 45 |
| `BENCHMARK.md` | `974dabea61e65f65f9f99635b6c8f3371782e3e1a1b4d68d589fa7117af4eb72` | 269 | n/a |

The literal catalogue remains frozen at `benchmark_contract.py =
335ab59f05d7abce8e7f47885ac9654c828ed5977cf927f008c4a9a48aee79f4`.
The producer remains frozen at `benchmark_workers.py =
3d3dd61db45fb93da8f41e82810227ac98efb50ccba3b02755095ff0e4e290e7`.
All files and callables remain within the 1,000/100 physical-line limits.

## Static findings

- `SELECTED_ROLE_CONTRACTS` assigns `used_full_rebuild=false` to
  B0/B1/B3/B18/B51/B71 and `true` to q0/qmid/q46 repairs.
- `_validate_coordinate_evidence` exact-type/value checks both
  `incremental_used_full_rebuild` and `full_rebuild_used` against that literal.
  Boolean/integer substitution cannot pass the type check.
- The repair did not relax equivalence: archive immutability, incremental vs.
  empty-state semantic/state equality, exact semantic fields, exact retained
  state, state-digest equality, and semantic-state-projection-digest equality
  are still required.
- The focused regression uses a complete valid smoke/B0 fixture shaped with
  both route observations false. Under the retained failure behavior it reaches
  the exact failing path; under the repaired facts loop that source shape is
  accepted. Its q0 case proves a true/true repair route is accepted and then
  proves `full_rebuild_used=false` is rejected at the exact repair path.
- Relative to the failed attempt's manifested finalist Python set, only the
  three intended Python files above changed. Contract, worker, authority,
  fixture, security, launcher, common, candidate, and all other manifested
  sibling Python hashes match. No adjacent gate was weakened.

The failed aggregate remains byte-identical at
`ddb498841d70cbee77cc3bf9948233839e27c0c8e4174cec99f4bddc2ae0ddfd`.
The retained fixture worker remains byte-identical at
`eff96416a68801037b929ccfa0862282987f8173e9ecd0fd90d6174417647f5e`.
It records both route booleans false, all four semantic/state/archive claims
true, equal state/projection digests, and the literal B0 workload match; the
aggregate rejects it only at
`selected_role_evidence.b0.coordinate_evidence.full_rebuild_used`.

## Authorized sequence

Run one process at a time and stop on any failure or hash drift:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run pytest \
  prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_benchmark_contract_static.py::test_fixture_schema_accepts_source_shaped_b0_without_rebuild_route \
  -q
```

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

Then run `uv run python scripts/check_changed_size.py
b8cc6b2d1081167dc1232bfc49f4b9442cd52981`. If all checks pass, the absent
path `finalist-smoke-off-protected-a2.json` is a safe unique target for a fresh
`smoke`, profile `off`, zero-warmup, two-repetition retry with the protected
comparator. Preserve `a1` and its attempt directory as failed evidence.
