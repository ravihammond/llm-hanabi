# Parallel-v2 evidence static review

Verdict: **REVISE_BEFORE_EXECUTION**

Review date: 2026-08-27

## Execution statement

Nothing was executed. I did not run Python, import any Python module, run
pytest, import or query JAX, lower or compile a program, generate a fixture, or
run a benchmark. This review used only shell text/metadata inspection with
`rg`, `sed`, `awk`, `wc`, `od`, `git status`, `git diff --check`, and
`shasum -a 256`. The only file created by this review is this Markdown report.

The verdict is a static pre-execution rejection. No test or measurement is
authorized at this source coordinate.

## Frozen coordinate

Every supplied evidence-file SHA-256 matched exactly at the beginning and end
of the review:

| File | SHA-256 |
| --- | --- |
| `parallel_v2_evidence_contract.py` | `822d555c48ce77924fc53d7635def28de9c2fca62224e080a7f854eaf9da67d2` |
| `parallel_v2_evidence_environment.py` | `41ab2f889031deabc34f206b393c9928bab769436a5021d15fd5c10deb27bf10` |
| `parallel_v2_evidence_fixtures.py` | `c8f20022ebf9d47a4360abeedbcab3b53fe3497eff1bce6e0939af3b341eab2d` |
| `parallel_v2_evidence_provenance.py` | `2d2769470ad6a927b94d155554ff52d89c19debd698ea1fa4b8bd47dbc848944` |
| `parallel_v2_evidence_roles.py` | `f6554a0f592ebe6c72be5a3b8b036714f826f930707e3494386b2dfdc32948e7` |
| `parallel_v2_evidence_runtime.py` | `afb86da8dc35445b4cb688744365149a40db6defbffa271b4ac144689cec55d3` |
| `parallel_v2_evidence_schema_archive.py` | `716e998c26bbcd451e05108de45a74cd45f4f69ad14a724c7c97b9560216be8a` |
| `parallel_v2_evidence_schema_failure.py` | `66c7af8d004b23d28a84cdf19ec107919a3c12908add5f5b49e5984cc51d21d2` |
| `parallel_v2_evidence_schema_fixture.py` | `15b8bd7c0be0328d0001263f1dd49f6b3eefb571dbb90a55863c0b0d4cdfaafc` |
| `parallel_v2_evidence_schema_progress.py` | `92da89df210d9d84bb0d04e2e87fffb36cc6a7359b656107e17af4e4172fb979` |
| `parallel_v2_evidence_schema_runtime.py` | `c4d8dbfa5c797aef82b3018e706c559abc2a47dd9b122e28cd6fa8f0f977767d` |
| `parallel_v2_evidence_schema.py` | `68c37cfd2e9fa925f491d983a536317998830ca0882239c329f776c46254b651` |
| `parallel_v2_evidence_security.py` | `2bd33cbcc13ec244733c2462bf78cf53505cee18c4ce3329180b44f8de4dbb0a` |
| `parallel_v2_evidence_statistics.py` | `22db7f26ffeed6c347b7b087bf43d697bde16570c80816ff9e21882f766cd6d7` |
| `parallel_v2_evidence_test_fakes.py` | `d8378d81bdb87a7da6c792cf85b57f3576c80f6bed76a89d6bbabaabd0049e36` |
| `parallel_v2_evidence_worker.py` | `9328061de9482c00d3ff594cda5ff65f3529e5a277acad640ae431a24a279e13` |
| `parallel_v2_evidence.py` | `a7f948bbc0d1df8efeac88787628713e8e44f2bc13d32016204d8d06eadda24a` |
| `test_parallel_v2_evidence_contract_static.py` | `7f6efade0baee9a1dc48802c388b80afa80e4b3f227df63ef8fcff76ea5c5754` |
| `test_parallel_v2_evidence_supervision_static.py` | `33baf5a0801bb98e2940894b925e06e3acc713d858d0b28955603787ddc76cec` |
| `PARALLEL_V2_EVIDENCE.md` | `78f0f8492447afa85f180133891ae5246e4a4c88197f59c96f1dca87439811c9` |

The six frozen parallel-v2 runtime hashes also matched exactly:

| File | SHA-256 |
| --- | --- |
| `parallel_batch_v2.py` | `c7f4c0787dea4f2693472d84305a6ede33295e95f4a9c3fc5af599d6090f6c79` |
| `parallel_batch_v2_common.py` | `393e6e0fe0c9e21040c16fa51382c3d45ce80c148672045caba46ab79d3d11ed` |
| `parallel_batch_v2_chronology.py` | `e782080c37ce1e82528eab6c7527997f15499786711be9e1177f1f56ff8f7ad7` |
| `parallel_batch_v2_history.py` | `48eff3b0e740361e18c1e87ed1ae7a8010fe95449b845c93788c3c0d850559bc` |
| `parallel_batch_v2_current.py` | `23dc8b1238d5f78789c5420171177841ea97f35d431178e3c10e22223630d4ae` |
| `parallel_batch_v2_semantics.py` | `f45cd64500fcc610d2d8cf7cff03286e09415897cd4bf5351400ff7adfc22769` |

The documented frozen scalar and serial authorities were likewise unchanged:
`integrated.py` is
`4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088`
and `batch.py` is
`5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b`.
The four serial-benchmark files with hashes recorded in `BENCHMARK.md` also
matched those recorded hashes. The repository reports all of `prototypes/` as
untracked, so Git cannot independently prove a before/after delta for serial
benchmark files lacking a separately supplied hash. This limitation does not
affect the exact hash comparisons above.

All reviewed evidence Python files, tests, and the evidence document are at
most 1,000 physical lines. The largest is
`parallel_v2_evidence_schema.py` at 942 lines. A shell indentation scan of all
callables found a maximum of exactly 100 physical lines in
`parallel_v2_evidence_runtime.py::_schedule_validation`; the next largest is
99 lines. No trailing whitespace, tab indentation, missing final newline, or
other whitespace error was found.

## Confirmed design alignment

The following static design points are present and internally coherent, but do
not override the verifier blockers below:

- The public parser exposes only `run --campaign screen|qualification
  --output PATH` and `verify PATH`. Hidden worker entry points require the
  launcher capability and bound paths.
- The immutable G/N catalogue is `1/1, 2/2, 4/4, 8/8, 10/16`, in both profiles,
  with C/S schedules `1/1, 2/2, 4/2, 8/2, 8/2` and Kr/Kp/Kcp `8/1/1`.
- Screen has the seven required snapshots including B42 and derives exactly
  70 coordinates, 140 warmups, 350 samples, 70 probe coordinates, and 350
  pairs. Its status remains `SCREEN_COMPLETE_NONQUALIFYING`.
- Qualification derives 128, 53, 133, 57, and 59 coordinates per profile for
  430/profile and 860 total, with 1,720 warmups, 7,740 samples, 136 probe
  coordinates, and 952 pairs. G8/G10 B71 peer stresses cycle four certified
  seeds, carry explicit synthetic-peer labels, and are filtered out of the
  authentic distinct-game gate.
- N32/N64 are explicitly experimental and unqualified. Plan and aggregate
  gates keep both compiled-common-caller and project Selected Rollout Timing
  claims false.
- Fixture construction uses authority RNG helpers, complete pre-transition
  certificates, raw 49-mask/legal-action evidence, fixed rollout lane indices,
  noncontiguous active masks, first-active substitution, exact q0/q25/q46
  repair suffixes, and external authority/archive lane progression. Candidate
  `next_carry.lanes` is checked but never fed into the next turn.
- The primary timer surrounds one candidate call plus complete result
  synchronization, retains raw positive integer nanoseconds, performs one
  separately recorded first postcompile call, has two excluded deterministic
  validation calls, does no `device_get` in the timer, and drops timed outputs.
  Candidate adoption happens only after excluded semantic/schedule checks.
- Audit source parity records digest pairs for every scalar field, retained
  state, and incoming state. Schedule evidence separates independently derived
  workload facts, candidate conservation, and diagnostic-only counters. The
  timing/audit candidate-output digest cross-join is present.
- The comparator is a separately compiled `lax.map` plus inactive `lax.cond`
  Adapter, not a Python dispatch loop. AB/BA pairs alternate, and only full,
  authentic, distinct-game rows enter the eight profile-by-G gate cells.
- Workers run as serialized fresh fixture, timing, audit, and memory phases.
  Only memory workers are process-group RSS-polled. The launcher implementation
  does kill after its second consecutive over-budget sample.
- Source provenance includes the harness Python files, evidence docs, frozen
  v2 files, H-Group source/corpora, JAXMARL sources, game-seed sources, and the
  18 paths dynamically loaded by `integrated.py`. Before/after source checks
  and downstream fixture SHA/length/manifest bindings are present.
- Publication uses no-overwrite final output and tar targets, a private
  capability-bound attempt root, fsync, and atomic link/replace operations.
  Successful verification requires a present, digest-bound raw tar and checks
  the exact regular member set and every member's raw bytes.
- The success verifier and its direct imports are import-light. The mutation
  tests cover catalogue totals/B42/stress labels, authority/action swaps,
  field/state digest-pair changes, timing/audit output mismatch, fixture
  bindings, memory-analysis and ru-maxrss bindings, failure prefixes, source
  closure, and missing/tampered raw archives.

## Blocking findings

### P0 — Python equality defeats the claimed bool-as-int rejection

Several decisive validators use ordinary Python `==`/`!=` against exact JSON
objects. Python considers `True == 1` and `False == 0`. Consequently, replacing
an integer `1` with JSON `true` can survive the exact-plan comparison in
`parallel_v2_evidence_contract.py:431` and
`parallel_v2_evidence_schema.py:139`; the retained expected `plan_sha256`
string does not repair that type confusion. The same class affects identity
and worker-plan equality (`schema.py:203`, `759-763`), schedule/config/check
maps (`schema_runtime.py:226-237`), observations/gates (`schema.py:768-815`),
compilation and Adapter counts (`schema_runtime.py:252-253`, `461-462`), and a
success supervisor `returncode == 0` (`schema.py:670`). This contradicts the
documented global rejection of Boolean integers and can change decisive
evidence while the verifier returns valid.

Required repair: introduce a recursive strict JSON comparator or explicit
type predicates at every exact-binding seam, use exact-int checks for all
counts/indices/return codes, and exact-bool checks for flags. Add mutations for
at least plan schema version/counts, identity sequence/controls, schedule
config/count flags, compilation counts, supervisor return code, observations,
and gates.

### P0 — Raw worker/progress artifacts are not bound to their parsed payloads

`parallel_v2_evidence_schema.py:591-618` validates the embedded worker payload
and only checks that `worker_artifact_sha256` and byte length look plausible.
`parallel_v2_evidence_schema_archive.py:61-112` binds those claims to a tar
manifest and `_verify_tar` rehashes the tar bytes, but no validator parses the
retained worker JSON or recomputes the canonical worker bytes from
`wrapper["payload"]`. A wrapper can therefore carry parsed payload A while its
digest-bound raw worker member contains payload B. The same gap exists for the
operational JSONL: embedded validated rows and raw progress bytes are each
validated separately but never compared.

Required repair: for successful workers, recompute the exact newline-terminated
canonical worker JSON SHA/length from the embedded payload and the exact JSONL
SHA/length from validated rows, and/or parse the corresponding tar members and
require equality. Define and validate explicit failure variants for absent,
unparseable, rejected, or supervisor-replaced worker output. Add same-length
payload/progress substitution mutations for success and failure archives.

### P0 — Worker identities do not bind the immutable controls or one source attempt

The aggregate order check at `parallel_v2_evidence_schema.py:744-764` binds
only sequence indices and `worker_plan`. It does not bind each identity's
`attempt_id`, `campaign`, `plan_sha256`, `worker_plan_controls`, coordinate ID,
or source-manifest SHA to the aggregate and launcher provenance. A worker is
validated against its own identity, so workers with different warmup,
repetition, probe-pair, timeout, or memory controls can pass their local
schemas. Only the aggregate measured-sample grand total is checked; primary
warmup totals and per-worker/probe controls are not independently fixed.
Likewise, each worker can be internally consistent with a different source
manifest because `schema.py:551-554` binds it only to its own identity, while
`772-779` checks launcher provenance separately.

Required repair: cross-bind every worker identity to aggregate attempt ID,
campaign, exact plan SHA, exact plan controls, recomputed coordinate ID,
authorization version, attempt root/path family, and the one launcher source
manifest. Recompute exact per-worker and aggregate warmup/sample/probe totals.
Add mutations that change controls and worker source manifests while preserving
all local flags and grand totals.

### P0 — RSS termination claims are not derived from adjacent raw samples

The launcher algorithm at `parallel_v2_evidence.py:90-130` correctly tracks
consecutive over-budget samples. The success schema at
`parallel_v2_evidence_schema.py:686-700` recomputes only the maximum and merely
requires the termination flag to be false. It accepts two adjacent samples
above 12 GiB with a false flag as completed negative evidence. The failure
schema at `parallel_v2_evidence_schema_failure.py:174-192` accepts either
termination Boolean without deriving it from the sample sequence. The existing
RSS mutation test changes only the reported maximum.

Required repair: independently derive whether an adjacent over-budget pair
exists. Success must require none. A resource-termination failure must require
one and must bind the terminal pair, process return code/signal, worker failure
kind, and invalid-evidence status. Non-resource failures must not claim such a
termination. Add success and failure mutations for false-negative and
false-positive termination flags, including below-budget resets between high
samples.

### P1 — The reference runtime gate checks timing workers only

Both launcher and verifier build the JAX/JAXLIB/backend/device part of the
reference gate from timing workers alone
(`parallel_v2_evidence.py:548-571`,
`parallel_v2_evidence_schema.py:725-740`). Fixture, audit, and memory workers
also import JAX and emit runtime facts, and their work is necessary to parity,
authority, and memory qualification. Their runtime environment is otherwise
only shallowly key/count checked (`schema.py:480-493`). A qualification can
therefore validate while those required phases report a different version,
backend, device, or malformed device fields.

Required repair: require the exact reference runtime record for all four
runtime-bearing roles (or document and justify a narrower claim, which would
not match the current reference-host wording), cross-bind it to dependency
provenance, and deeply type-check every device row. Add one mutation per
non-timing role.

### P1 — The overall useful-concurrency geometric mean is pair-weighted, not cell-weighted

The document requires an overall geometric mean "across the eight cells".
`parallel_v2_evidence_statistics.py:117-163` instead concatenates every raw
eligible pair and computes one mean over that list. Cells have unequal numbers
of authentic probes (notably G4 has both authentic preset and max-history
rollouts), so this weights cells unequally and can change the >=1.10 decision.

Required repair: define the per-cell geometric statistic and combine the eight
cell values with equal cell weight, or revise the frozen contract and document
an independently reviewed raw-pair weighting. Add a mutation where the two
formulas give opposite gate results.

### P1 — Paired Adapter timings lack the mandatory exact timing label

Primary timing results carry
`synchronized selected-action whole-call makespan`, but AB/BA probe rows built
in `parallel_v2_evidence_runtime.py:693-732` retain two direct duration fields
without that boundary label or the explicit Selected Rollout Timing non-claim.
The audit result/schema likewise does not supply one. That falls short of the
stated rule that all direct timings use the exact label and never imply project
Timed Turn/Selected Rollout Timing.

Required repair: place the exact boundary and false project claim in the audit
result and/or every pair, validate them import-light, and mutation-test both.

### P1 — Failure aggregates are not deeply validated at the top level

The failure branch at `parallel_v2_evidence_schema.py:922-938` checks only
`complete_valid_evidence`, `observations`, `gates`, a nonempty list, nested
progress, and an optional archive. It does not type-check failure strings or
require the emitted launcher before/after provenance, unchanged flag,
independent-review flag, negative-evidence flag, artifact/progress paths, and
raw-archive absence/presence state to match the defined failure variant. This
is weaker than the promised deep failure schema.

Required repair: define exact top-level failure variants and validate every
field, including strict failure-string types, source/provenance state, and raw
publication state. Add mutations for every currently unchecked label and
provenance field.

### P2 — `verify` does not enforce the documented sibling archive name

`run` creates `<output-stem>.raw.tar`, but `verify` passes only the payload to
the schema. `parallel_v2_evidence_schema_archive.py:203-208` accepts any
absolute archive path. The JSON and tar are cryptographically paired, but the
documented sibling/name invariant is not verified.

Required repair: pass the resolved JSON path into verification and require the
exact sibling `<stem>.raw.tar` path (or remove the sibling claim and define a
reviewed relocation/repackaging schema). Add wrong-name and non-sibling tests.

## Re-review gate

Do not run even the import-light tests on this coordinate. First repair every
P0 item, resolve the P1 contract mismatches, update the mutation suite and docs,
freeze a new complete hash coordinate, and request a new independent
static-only review. P2 should be resolved before the JSON/raw-tar publication
contract is considered final. Only an `APPROVE_FOR_EXECUTION` verdict on that
new coordinate may authorize the smallest import-light tests; it would not by
itself authorize JAX import, lowering, compilation, fixtures, or benchmarks.
