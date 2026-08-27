# Integrated streaming finalist benchmark contract

Status: the first B0/off smoke attempt failed safely during disposable-fixture
schema validation, before any timing worker ran. Its aggregate and worker are
retained. The route-evidence repair passed independent static review; the
focused regression ran red then green, the full import-light contract and
supervision files passed, and a fresh uniquely named `a2` smoke completed. An
independent raw-artifact review accepts `a2` only as nonqualifying B0/off smoke
and protected public-semantic evidence. It is not an all-turn, tail,
both-profile, sub-second-guarantee, or parallel-execution result.

## Retained failed attempt and schema repair

On 2026-08-27, smoke attempt `1787803538368915000-86403a3038ac` failed with
`selected_role_evidence.b0.coordinate_evidence.full_rebuild_used`. The compact
aggregate is preserved at
`prototypes/hsm-realtime/evidence/raw-results/finalist-smoke-off-protected-a1.json`
with SHA-256
`ddb498841d70cbee77cc3bf9948233839e27c0c8e4174cec99f4bddc2ae0ddfd`.
Its retained worker JSON remains at
`/private/var/folders/b4/90y8n7vj4vj7wzrp_kkqyy180000gn/T/hsm-finalist-1787803538368915000-86403a3038ac-cu_a4mc2/0000-fixture-off.json`
with SHA-256
`eff96416a68801037b929ccfa0862282987f8173e9ecd0fd90d6174417647f5e`.
Neither artifact was edited or replaced.

The B0 worker evidence was internally consistent: the archive was unchanged,
incremental and empty-state-oracle semantics/state were exact, both route
observations were false, and the literal B0 workload expected
`used_full_rebuild=false`. The schema nevertheless listed
`full_rebuild_used` among fields that must unconditionally be true. The repair
now type- and value-binds both `incremental_used_full_rebuild` and
`full_rebuild_used` to each role's literal `used_full_rebuild` fact. Ordinary
B0/B1/B3/B18/B51/B71 roles therefore require false; q0/qmid/q46 repair roles
still require true.

The focused import-light command was run before the patch and failed with the
retained artifact's exact schema path, then was run unchanged after the patch
and passed:

```bash
uv run pytest \
  prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_benchmark_contract_static.py::test_fixture_schema_accepts_source_shaped_b0_without_rebuild_route \
  -q
```

Red result: `1 failed`; green result: `1 passed`. The same regression also
checks that changing a repair role's full-rebuild route to false is rejected.
No JAX import, fixture generation, benchmark worker, or protected comparator
was run during this diagnosis.

Reviewed B0 repair coordinate:

| File | SHA-256 | Physical lines | Largest callable |
| --- | --- | ---: | ---: |
| `benchmark_contract.py` | `335ab59f05d7abce8e7f47885ac9654c828ed5977cf927f008c4a9a48aee79f4` | 998 | 100 |
| `benchmark_schema.py` | `e96e34a80c53ab19f64ca8d87f84e1ce55defc28d8beb14b7f256202e0850478` | 1,000 | 85 |
| `benchmark_test_fakes.py` | `82b96d1e106c7ec0d9d7eb247b81d08e7b7348493efd198a2e706483aa273d81` | 403 | 100 |
| `test_benchmark_contract_static.py` | `5a1d0a50d0f267c88470732dd83fddbb0969cfc05ad9951006b31f7513dcf71c` | 706 | 45 |

The final contract recheck is preserved at
`prototypes/hsm-realtime/evidence/reviews/integrated-streaming-finalist-benchmark-contract-final-recheck.md`
with SHA-256
`2dc1afe0101f0a7302ae875859b25eaf53159505112430dcf4eb5b7c03b0343c`.
The narrower route repair passed the independent review at
`prototypes/hsm-realtime/evidence/reviews/integrated-streaming-finalist-benchmark-b0-schema-repair-review.md`
with SHA-256
`0aa2fafbe4f1424c225bdfff0e9c88c15617ca7fd38d34bd8fee77ab79d883bb`.

The post-review import-light executions were:

- focused B0 route regression: `1 passed`;
- complete `test_benchmark_contract_static.py`: `170 passed`; and
- complete `test_benchmark_supervision_static.py`: `8 passed`.

The repository changed-size command did not return clean because of known
worktree-wide inputs outside this benchmark coordinate, including the
4,595-line `docs/reference/hsm-runtime-complexity-audit.md` and JSONL file-type
classification. It did not flag a finalist benchmark file. This ledger does
not restate that check as a pass.

## Reviewed B0/off smoke attempt `a2`

The fresh diagnostic used the reviewed repair coordinate and this command:

```bash
uv run python \
  prototypes/hsm-realtime/candidates/integrated-streaming-finalist/benchmark.py \
  --campaign smoke \
  --profiles off \
  --protected-comparator \
  --warmups 0 \
  --repetitions 2 \
  --deadline-seconds 1.0 \
  --timeout-seconds 1800 \
  --output prototypes/hsm-realtime/evidence/raw-results/finalist-smoke-off-protected-a2.json
```

The frozen aggregate is one line and 5,045,252 bytes at
`prototypes/hsm-realtime/evidence/raw-results/finalist-smoke-off-protected-a2.json`.
Its SHA-256 before and after independent review is
`44c39541d8d249be8ac1bc8fa48b1ed2a74918baa1f18cb80447208d6288c89b`.
It reports
`MEASURED_NONQUALIFYING_SERIAL_REFERENCE_PENDING_INDEPENDENT_REVIEW`;
the immutable status text is interpreted together with the external review,
not edited in place.

| Coordinate | First postcompile (s) | Two warmed samples (s) | Compilation (s) | XLA temporary bytes | Final timing-worker lifetime RSS bytes |
| --- | ---: | --- | ---: | ---: | ---: |
| scalar B0 | 0.082939334 | 0.077852292, 0.077262167 | 16.195143416 | 127,853,800 | 3,077,029,888 |
| serial homogeneous B0 batch, width 1 | 0.088847542 | 0.083139792, 0.083497625 | 16.888114292 | 129,312,808 | 3,295,395,840 |

The independently recomputed warmed maxima are 0.077852292 and 0.083497625
seconds. All six observed candidate calls—the first postcompile call and two
warmed samples for each coordinate—were below both 0.5 and 1.0 seconds, with
zero candidate failures and zero deadline exceedances. Two samples provide no
tail estimate or confidence bound. Compilation, lowering, transfer, validation,
parity, and protected comparison are excluded from candidate latency.

The aggregate child-process lifetime high-water RSS is 4,545,036,288 bytes,
from the protected batch worker. It is not a phase delta or a simultaneous
host/device peak. The XLA values above are compiler buffer-assignment estimates,
not observed peak memory, and backend allocator/device-RSS evidence was
unavailable. At review time the live host reported Apple M3, 16 GB, and eight
cores; the JSON itself binds only the generic arm64 macOS/eight-logical-CPU
runtime record, not the chip model or installed RAM.

The B0 authority fixture records action 28 as legal in both authority and
protected-validator masks. Its archive is unchanged; ordinary-route booleans
are both false; incremental and empty-state-oracle semantic/state digests are
exact; and the retained fixture still matches its recorded 551,491-byte length
and SHA-256
`6440f923a5a054795669be785288d00bc241d493b2cbab43291e73e582cd31bc`.
Timing-side and fresh parity-side exact field maps and retained state pass for
both coordinates. The batch path also has exact B0 lane/scatter order,
downstream slot count, and unchanged archive lanes. Both protected workers run
and digest-bind the candidate first, then report exact public Follow/Violation
parity. The bound validation digests are
`cd8c1bc25fc43307de8cef0b1c095756606dd5c90c7b08df4accd538abaf120b`
for scalar and
`3f7ee60f49ecc3c3c5a368be22ff45e1a6b72a17ad3f7ffe8d80fd0e5ff08d40`
for batch. Protected evidence is public-semantic only; retained-state evidence
comes from timing and ordinary parity.

All seven roles completed in the exact serial order fixture, two timing, two
parity, then two protected workers. Every role has zero failures/timeouts, and
all candidate timing completed before any comparator. Before/after provenance
is unchanged. All 414 manifested files matched the run, the manifest digest
recomputed to
`9a995b51a95edda94133db50b3d4d6e2d3b3aff844f8d1510bfe3a6ab5d7092c`,
and all retained worker payloads matched their aggregate rows after removing
only supervisor-added launcher metadata.

The independent artifact review is
`prototypes/hsm-realtime/evidence/reviews/integrated-streaming-finalist-benchmark-smoke-a2-independent-review.md`
with SHA-256
`3c327c3ad24bc6e97e6644f6a245bdfc92a589d708660034730a34f77cf4610b`.
Its exact disposition is PASS only as intact two-coordinate, two-sample,
MCVP-off B0 smoke with protected B0 public-semantic evidence. It explicitly
rejects performance qualification, tail, all-supported-turn, both-profile,
canonical, memory-qualification, and parallel-execution interpretations.

The run manifested this document's pre-ledger hash
`974dabea61e65f65f9f99635b6c8f3371782e3e1a1b4d68d589fa7117af4eb72`.
This post-review ledger update intentionally changes only `BENCHMARK.md`; it
does not retroactively alter the frozen run or its independent review.

## What the harness measures

`benchmark.py` times one complete compiled call at the interface named by each
coordinate. Scalar and batch coordinates include retained chronology,
selected-action semantics, the current fold, and retained-state selection.
Private current and historical coordinates time only their explicitly named
backend seam. Lowering, compilation, fixture construction, transfers, two
post-timing validation calls, parity, and protected comparison are excluded.

Every timing sample is synchronized whole-call latency. Batch makespan is never
divided by width. `semantic_width` describes the number of lanes represented by
the call; `parallel_width` is always null. The current batch source compacts
heavy downstream lanes and visits them with serial `jax.lax.map`. That avoids a
naive outer `vmap` of the heavy conditional body, but it is not parallel lane
execution and cannot support a parallel-training claim.

## Four fresh process roles

The launcher uses this fixed, fail-fast order:

1. A disposable fixture worker owns JAXMARL authority, validates every consumed
   prefix action against the raw 49-entry authority mask and protected
   transition validator, records every accepted transition, checks archive and
   actor coordinates, evaluates retained prefixes, proves selected-coordinate
   semantic/state equality to empty-state catchup, writes a SHA-bound private
   pickle, and exits. Repaired B51 lanes are re-certified against the same
   authority state and must prove the exact singleton suffix, unchanged prefix
   and non-repair archive leaves, same generation, B51 target, selected-action
   legality, and unchanged raw authority mask.
2. One fresh timing worker per coordinate loads only that host fixture, transfers
   it, lowers and compiles one candidate executable, measures and releases each
   timed output, then performs two excluded full-output validations.
3. Only after every candidate timing worker succeeds, one fresh parity worker
   per coordinate recomputes the candidate first. It compares every named
   result field, retained-state leaf, archive lane, scheduling field, and work
   counter against scalar or component evidence.
4. If `--protected-comparator` is requested, fresh protected workers begin only
   after the entire parity phase. Each recomputes and digest-binds the named
   candidate output before lowering, compiling, and running the protected
   public Follow/Violation oracle. Protected time is never candidate timing.

Persistent compilation caching and bytecode writes are disabled for children.
Each child receives a unique per-attempt compilation-cache directory and a hard
whole-process-group timeout. The attempt directory is retained after success,
failure, or interruption. A timeout is failed evidence, not a skipped row.

## Campaigns and coordinates

All requested profiles are separate static executables. The default profile
order is MCVP off, then on.

- `smoke`: scalar B0 and width-one homogeneous B0. Its fixture traverses only
  the consumed B0 action; it does not build late or synthetic coordinates.
- `selected`: scalar B0, B1, B3, B18, B51, B71, and B51 repairs available from
  q0=B0, qmid=B25, and q46=B46; homogeneous B0 and B71 at widths 1/2/4/8;
  width-one B51 and q0/qmid/q46 scalar-to-batch probes; divergent, alternating
  B0/B51, and repair mixtures at widths 2/4/8; and all eight cyclic rotations
  of the B0/B3/B18/B51/B71/q0/qmid/q46 adversarial scatter order.
- `canonical`: the complete selected campaign plus private current scalar,
  scan-cost 319/320/321, pair, rank-180, and fail-closed rank-181 cases; and
  private historical forced-pair ranks 1/2/3/8/9/16/17/41/42 plus hybrid scan
  costs 511/512/513.

The selected roles enforce literal corpus/seed/boundary, pass-count,
rebuild-route, and root-count contracts before serialization and again during
input assembly. B0/B1/B3/B18/B51/B71 require 0/1/2/2/2/2 passes and
1/2/4/5/5/5 solved roots. Repairs require full rebuilds with 52/27/6 roots at
q0/qmid/q46. B0 additionally requires current work (rectangles, scan, backend)
to be `(0, 0, 0)`. Expected and observed facts remain separate in JSON.
Synthetic private
backend envelopes are explicitly labeled as component work envelopes, not
reachable Hanabi turns. All selected lanes in this harness are active and
authority legal; inactive, malformed, lifecycle, fork, and all-legal-action
coverage belongs to the separate adversarial tests and legal-action scanner.

Outer widths 16/32/64 and logical width 1,024 are intentionally absent. They
must not be added until a reviewed outer chunk/scan and genuinely parallel
batch source exists. Widths 1/2/4/8 here remain scalar-consistency and memory
references.

## Evidence and failure contract

The aggregate output is one compact JSON object. Its first publication uses an
atomic no-overwrite link after flush and `fsync`; later checkpoints replace
only that launcher-owned file. Existing output is rejected. A
repository-local output is allowed only below
`prototypes/hsm-realtime/evidence/raw-results/`; an outside-repository JSON path
is also allowed. The launcher first writes an explicit `RUNNING_INCOMPLETE`
envelope so interruption cannot leave a prior success at the target path.
After launcher provenance is bound, it also checkpoints the frozen plan and
every completed, rejected, failed, or timed-out supervisor return immediately.
The worker JSON, private fixture pickle, and compilation-cache directories live
in the persistent attempt directory named by every checkpoint. Restart never
resumes an old target: the existing aggregate path is rejected.

Every worker identity binds the attempt root, exact output/cache/fixture paths,
per-attempt capability digest and exact-next-worker marker, attempt, sequence, role, static profile, campaign,
actual fixture-contract bytes, fixture digest and byte length, timing controls,
coordinate bytes, interface, scenario, semantic width, and null parallel width.
The hidden worker interface is launcher-only: it requires a mode-0600 marker
and secret environment capability for the exact next identity. Every path must
be a normalized, symlink-free direct child of the external attempt root; JSON
and pickle targets must be absent, and the fixture input is length- and
SHA-checked before any candidate import or `pickle.load`. Worker JSON and
pickle publication use atomic no-overwrite links.

Role-specific success schemas are total over arbitrary JSON and validated
deeply by the supervisor. The fixture contract is rehashed from the actual
payload against the supervisor plan. Fixture bytes are independently rehashed
and sized. Corpus files are bound to their source-manifest paths and bytes;
game kind/seed/count/terminal, complete transition field sets, raw masks,
actor/roster/chronology equations, action legality, accepted prefixes, and all
represented repair numeric/list equations are recomputed. Timing schemas
recompute every statistic, throughput value, warmup/repetition/deadline count,
and detailed field-map conjunction from raw samples. Comparator summaries are
likewise derived from their detailed equality maps.
Schema version 5 also makes every zero-cardinality container type-strict:
accepted prefixes and warmup samples must be lists, and prefix items must be
exact integers. A valid post-transition actor must be an exact integer in
`[0, 5)` and equal in the physical and archive views. Historical stage-zero
parity is the exact all-true map over `satisfiable`,
`universal_final_violation`, `universal_rule_violation`, `within_capacity`, and
`valid_input`; the summary is recomputed from that map. Current and historical
private-envelope workload rows must exactly equal supervisor-owned per-scenario
literals, including the 320/321 current backend and 512/513 historical axis
route thresholds. Extra, missing, mistyped, or contradictory workload fields
are rejected.
Rejected, partial, timed-out, nonzero-exit, and
worker-side payloads remain nested negative evidence. Successful timing rows
retain first-call, warmup, raw warmed samples, p50/p95/p99/max, mean, variance,
deadline counts, attempted/success/failed call counts, output digests, logical
transfer volume, compiler buffer analysis, lifetime RSS by phase, and labeled
allocator counters. These are not simultaneous host/device peak measurements.

Launcher and every child record full before/after per-file SHA maps, aggregate
manifest digests, Git commit/branch/dirty state, command, working directory,
Python executable, relevant environment flags, runtime device/software facts,
and JAXMARL source/version coordinates. The imported JAXMARL origin must itself
be in the external source manifest. The conservative manifest covers every
finalist sibling Python file (including `validation_fixtures.py` and
`repair_fixtures.py`), benchmark source, transitive prototype components, protected HSM
Python/JSON, the consumed preset and maximum-history corpora, game-seed code,
governing design/review documents, project metadata, the lockfile, and the
installed JAXMARL Python package. Corpus records state whether each corpus was
actually consumed by the campaign.

`MEASURED_NONQUALIFYING_SERIAL_REFERENCE_PENDING_INDEPENDENT_REVIEW` means only
that every requested role completed with unchanged provenance. It does not mean
the deadline was met. The aggregate always reports the sub-second and parallel
gates as false because this finite serial-reference campaign cannot satisfy the
project's complete-turn, all-supported-turn, tail, or parallel-training gates.
Seven default repetitions yield descriptive interpolated p95/p99 values, not a
tail guarantee or confidence bound. Attempt `a2` explicitly used only two
repetitions; its interpolated p95/p99 values are still weaker descriptive
summaries, even though its independently checked deadline-exceedance count is
zero.

Canonical completion additionally requires the exact canonical coordinate set
and both static profiles in off/on order. If protected comparison is omitted,
its scope is `NOT_REQUESTED` and its completion value is null, never true. If
requested, every selected scalar/batch protected worker must complete. A
supervisor-owned aggregate validator rejects duplicate, extra, missing, or
out-of-order role identities and internally contradictory completion/count
fields before measured status can be assigned. Empty profile/coordinate plans
and zero-work measured completion are rejected. Aggregate timing summaries,
worker timing controls, retained detailed claims, and attached coordinate
records are recomputed from `worker_progress`.

`test_benchmark_contract_static.py` and
`test_benchmark_supervision_static.py` contain import-light catalogue,
mutation, statistic, total-validator, path, no-overwrite, failure-envelope, and
durable-checkpoint tests. Their fakes do not import JAX, unpickle a fixture, or
execute candidate/protected code. At the `a2` source coordinate, the complete
files passed 170 and 8 tests respectively after independent static approval;
the focused B0 route regression separately passed once after its required red
run against the retained `a1` behavior.

The rank-181 current envelope is checked against literal independent
fail-closed semantics: all semantic booleans are false and work/backend values
are `-1`. Its same-source full-tree repeat remains an additional determinism
check, not the semantic oracle.

## Future canonical campaign

A future canonical campaign must use a newly reviewed source freeze and a new
output filename. The intended command shape is:

```bash
uv run python \
  prototypes/hsm-realtime/candidates/integrated-streaming-finalist/benchmark.py \
  --campaign canonical \
  --profiles off on \
  --protected-comparator \
  --warmups 2 \
  --repetitions 7 \
  --deadline-seconds 1.0 \
  --timeout-seconds 1800 \
  --output prototypes/hsm-realtime/evidence/raw-results/finalist-canonical.json
```

Protected B51/B71 calls may be very slow. A protected timeout remains an unmet
semantic gate and must be preserved as failure evidence; it must not be sampled
around or omitted from a claimed complete protected campaign.
