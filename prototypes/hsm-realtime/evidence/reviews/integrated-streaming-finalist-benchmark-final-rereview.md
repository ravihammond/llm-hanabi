# Integrated streaming finalist benchmark final-freeze rereview

Date: 2026-08-27  
Review type: independent static/source-only final-freeze rereview  
Execution status: no import, Python, JAX, pytest, fixture, benchmark, or
candidate execution was performed  
Candidate mutation status: none; the 13 benchmark inputs were read-only  
Verdict: **REVISE — the final freeze resolves the authorization, file-binding,
raw-statistic, aggregate-nonvacuity, and durable-schema-failure defects from the
corrected-source rereview, but five malformed-positive schema gaps remain. The
two import-light test files are safe to execute in isolation, but their current
coverage cannot clear these defects. Do not run or retain B0 benchmark evidence
at this coordinate.**

## 1. Scope and review boundary

This review supersedes only the run decision in
`integrated-streaming-finalist-benchmark-corrected-rereview.md` for the exact
13-file coordinate below. It rechecked:

1. the five remaining findings R1--R5 in that review;
2. every previously preserved F1--F8 correction;
3. fixture, timing, comparator, and aggregate payload derivations;
4. worker authorization, output confinement, pre-unpickle integrity, and
   no-overwrite publication;
5. malformed nested payload handling and durable rejected-row checkpoints;
6. exact raw-sample/statistic and detailed equality recomputation;
7. nonvacuous completion, profile/coordinate order, and serial-only labels;
8. the newly added import-light tests; and
9. physical file and callable limits.

The review used byte hashing, physical-line counting, static callable
delimiting, source/text inspection, and read-only filesystem metadata. It did
not establish that any module imports, any test passes, any fixture constructs,
any candidate compiles, or any latency/memory bound is met.

The superseded corrected-source review is:

`integrated-streaming-finalist-benchmark-corrected-rereview.md =
0efc4560a78d7c8a3b36951f9accc739ab8e72b4cd622cbc9fe9e1cb9195f9ed`.

## 2. Frozen final source coordinate

| File | Physical lines | SHA-256 |
| --- | ---: | --- |
| `benchmark.py` | 901 | `9760b75b87499352b4501baad5586b98e993725542d762060d44a3919fcfccb3` |
| `benchmark_contract.py` | 1,000 | `633a3551ca9bc27a9d0a77082806b244eee6af81a20a85a2f72e76c63d770a83` |
| `benchmark_common.py` | 927 | `3c8878d7f37e6452c00c4020eeebc6eeccb7969c7b4a29bd9bc902822cb22e30` |
| `benchmark_authority.py` | 591 | `a0a42f32be12dcb6535a1063cd5b0ed280f0c4dcb86271b8eeda58cf7676ff31` |
| `benchmark_envelopes.py` | 354 | `d752a8307c91fa60ca3e6a04750b366cd7f6eedc671dcad61159f6545acc9002` |
| `benchmark_fixtures.py` | 330 | `664cef65b386d41e0427cf3b2a59f0b61e7c7bd751bd4d9086c2eeafba6b8de7` |
| `benchmark_workers.py` | 768 | `3d3dd61db45fb93da8f41e82810227ac98efb50ccba3b02755095ff0e4e290e7` |
| `benchmark_schema.py` | 1,000 | `2d4a2a8e83567920a9eae823905fa69d3920a29a7642343d6dfb2dc83b881406` |
| `benchmark_security.py` | 274 | `0be8c2ed3bde6bbf2092e70743764107ec2b6ecf0253df9b916ad3468d6207ad` |
| `benchmark_test_fakes.py` | 403 | `a7861ae802edf3388569e70a948e6b9f3f1258070a9beb845f094ab17c264f2a` |
| `test_benchmark_contract_static.py` | 470 | `2eb8bf1c3aac487e98f4e060ef4630ae7bc8c5af6180e5e6cc0dc440609fca0a` |
| `test_benchmark_supervision_static.py` | 330 | `5dea695661c350a092df9cab063657329c8018027634163d3b4ed79ef875d9b8` |
| `BENCHMARK.md` | 204 | `352234b2e8c08f4232f4f2a4cc5855974cbcf528e1e2ca48e5449751050fc999` |

Every file satisfies the 1,000-physical-line limit. Static Python callable
delimiting found a maximum complete callable span of exactly 100 physical lines
(`benchmark_test_fakes.py:132`, `fixture_success`). The next largest relevant
spans are below 100. No reviewed callable exceeds the 100-line limit. Both
`benchmark_contract.py` and `benchmark_schema.py` have no physical-line
headroom, and the largest fake helper has no callable-line headroom.

Decisive adjacent inputs remained unchanged:

| Input | SHA-256 |
| --- | --- |
| finalist `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| finalist `batch.py` | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` |
| finalist `validation_fixtures.py` | `d5753b82c69cdd46f8f07cf3f248f6dfb1a9d98cfbbbc979962fda916c437843` |
| finalist `repair_fixtures.py` | `ac98d37ec951ec90495d711c13edfeeff6cfd83ba015041cfe5afcf2ad8b1ea6` |
| maximum-history corpus | `f0a64496c6a22a2f9181db8636e0f9e4126dd326e7986bf08ecd516475b569e1` |
| packaged Preset corpus | `126ffa770c0c5e4435bbde3faf94fb1188236d5cc577ab21732d76d29bf03e3e` |
| protected `profiler/transition.py` | `4be34ee28e43c4759f23244fd067d81850b72660fa0a0db968deb06d67122283` |
| protected `profiler/preset.py` | `27be6f997d997979c6dfc78aad0873dda355d5a7f7234c7058c4bb7c39e522ae` |

## 3. Executive result

The final freeze makes another substantial correction. The deep schema is now
supervisor-owned rather than derived from a worker-supplied fixture contract.
It independently rehashes the fixture bytes, binds both corpora to manifested
files, checks exact transition field sets and action chains, recomputes repair
relations, recomputes raw timing statistics and scalar/batch field-map
conjunctions, rejects empty campaigns, and converts a validator exception into
a typed returned row that the launcher checkpoints. Hidden workers are bound
to an external attempt root, exact paths, a secret capability, and an exact
identity marker before candidate import or pickle load. Those changes should
be preserved.

The remaining issues are not candidate-semantic failures. They are schema
totality/depth failures at zero-cardinality and detailed-comparator boundaries.
Two directly affect the exact proposed `smoke/off/warmups=0` B0 path. Because a
malformed positive can still pass, the benchmark cannot own retained evidence
at these hashes.

## 4. Prior R1--R5 disposition

| Prior finding | Final-freeze verdict | Static basis |
| --- | --- | --- |
| R1: benchmark-specific tests absent | **SUBSTANTIALLY FIXED, coverage gap remains** | Two import-light files now cover catalogue, contract bytes, corpus/transition mutations, repair equations, raw statistics, field maps, totality, path confinement, no overwrite, timeout/exit/malformed output, typed schema exceptions, and durable checkpoints. They omit the malformed positives in section 6. |
| R2: fixture success self-referential | **SUBSTANTIALLY FIXED, two equations remain open** | `benchmark_schema.py:548-598` uses the supervisor identity/canonical campaign and independent fixture observation. Corpus/game/action/authority/prefix/repair chains are derived deeply. A non-list empty B0 prefix is normalized to a valid empty list, and post-transition actors lack the five-player range equation. |
| R3: timing/comparator/aggregate contradictory positives | **SUBSTANTIALLY FIXED, two equations remain open** | Raw samples, p50/p95/p99/max/mean/variance, throughput, deadline counts, controls, scalar/batch exact field sets, aggregate timing projection, coordinates, and nonvacuous completion are recomputed. Zero-warmup container type and historical stage-zero exact field-set validation remain open. |
| R4: direct worker output/pickle bypass | **PASS** | `benchmark_security.py` binds an external narrow root, exact absent JSON/pickle targets, exact existing fixture, empty cache, capability hash, mode-0600 marker, identity digest, suffix, symlink-free direct-child paths, fixture length/SHA, and cache environment. JSON/pickle publication uses no-overwrite hard links. Validation precedes candidate import and is repeated before unpickle. |
| R5: schema exceptions escape and lose the row | **PASS** | `benchmark_common.py:766-779,803-841` makes the public validator total, catches the schema boundary, nests the rejected payload in `WorkerSchemaFailure`, and returns it. `benchmark.py:446-450` appends and checkpoints every returned row immediately. The new supervision test exercises the exception and durable checkpoint path with fakes. |

## 5. Preserved and newly supported properties

The following source properties passed this rereview and should not be
regressed:

- four fresh roles, all candidate timing before any comparator, and candidate
  recomputation/digest binding before each comparator;
- q0=B0, qmid=B25, q46=B46 repairs with exact 52/27/6 root contracts, distinct
  repaired authority certificates, same-generation and singleton-suffix
  evidence;
- literal B0/B1/B3/B18/B51/B71 pass/root/rebuild contracts checked in fixture
  construction and again during selected input assembly;
- scalar roles, homogeneous widths 1/2/4/8, width-one B0/B51/B71/all repairs,
  heterogeneous widths, and all eight adversarial cyclic scatter rotations;
- exact scalar and batch named-field sets, retained state, unchanged archive
  lanes, slot count, and scatter order in implementation and schema;
- current rank-181's independent literal fail-closed oracle;
- complete dynamic finalist-sibling and installed-JAXMARL source closure,
  including both fixture helpers and consumed corpora;
- synchronized whole-call timing, released timed outputs, two excluded full
  output validations, fresh cache directories, process-group timeout, and
  honest exclusion labels;
- raw timing statistic/deadline/control recomputation and rejection of
  nonpositive/nonfinite warmed samples;
- nonempty profiles and coordinates, exact ordered identities and sequences,
  both-profile canonical completion, and null/`NOT_REQUESTED` protected scope;
- retained attempt directory, initial `RUNNING_INCOMPLETE` publication,
  no-resume stale rejection, and per-return durable checkpoints; and
- `parallel_execution_claim=false`, `parallel_width=null`, and false aggregate
  parallel/subsecond/semantic qualification gates for the serial `lax.map`
  reference.

## 6. Remaining blocking findings

### F1 — Empty B0 accepted-prefix values are not type-strict

`benchmark_schema.py:507-512` calls `_sequence` on `accepted_prefix`. `_sequence`
returns `[]` for every non-list value. At B0 the authoritative expected prefix
is also `[]`. A malformed positive can therefore replace the serialized prefix
with `{}`, `null`, or a string while retaining the SHA of `[]`; the validator
compares the normalized sentinel and accepts it.

The existing mutation at
`test_benchmark_contract_static.py:244-249` changes B0 to the nonempty list
`[0]`, and the wrong-nested-type parametrization changes it to another list.
Neither exercises the zero-cardinality type collapse.

Required correction: require `isinstance(accepted_prefix, list)` before
normalization, require every item to be an exact integer, then compare the raw
list and its digest with the authority-derived prefix. Add `{}`, `null`, a
string, and a tuple-equivalent JSON mutation at B0, plus at least one nonempty
boundary.

### F2 — The proposed zero-warmup B0 path accepts a non-list warmup array

`benchmark_schema.py:703-708` normalizes the warmup sample value with
`_sequence`. When the supervisor-owned requested warmup count is zero, any
non-list becomes `[]`; its length and `all(...)` predicate both pass. All other
count and statistic equations can remain internally valid. This is a
malformed-positive acceptance on the exact recommended B0 configuration
`--warmups 0`.

The totality test uses a fake with one requested warmup, so the normalized
empty sentinel fails by length and does not expose the zero-count case.

Required correction: require the raw warmup value to be a list independently
of its requested length. Apply the same explicit-container discipline to every
cardinality-permitted list rather than relying on `_sequence` as both a safety
sentinel and a validity decision. Add zero-warmup mutations for `{}`, `null`,
string, scalar, and wrong-element cases.

### F3 — Historical stage-zero detail does not have an exact field contract

`benchmark_workers.py:580-596` emits one equality entry per
`actual_pass._fields`. The five fields are `satisfiable`,
`universal_final_violation`, `universal_rule_violation`, `within_capacity`, and
`valid_input`. `benchmark_schema.py:655-663` accepts any nonempty mapping whose
present values are true. Thus `{"unrelated": true}` or a one-field subset can
coexist with `stage_zero_exact=true` and `matches=true` and pass.

This is the same summary/detail asymmetry that R3 required the correction to
remove. The scalar/batch maps are now exact, but no historical-map mutation
test exists.

Required correction: place the exact five-field tuple in the import-light
contract, require exact key equality and all-true values, recompute
`stage_zero_exact` from that result, and add false/missing/extra/subset
mutations.

### F4 — `post_actor_valid=true` does not imply a valid five-player actor

`benchmark_schema.py:261-289` requires both post-actor fields to be integers
and equal, but does not require either to lie in `[0, 5)`. Consequently a
transition with `post_physical_actor=99`, `post_archive_actor=99`, and
`post_actor_valid=true` passes that equation. Pre-transition actors and roster
players do have range checks.

The transition-field test removes each field but does not mutate this
relationship. Its name promises inconsistent-field coverage that the cases do
not fully provide.

Required correction: require both post actors to be exact integers in the
five-player range as well as equal, and add negative, 5, 99, unequal, boolean,
and non-integer mutations.

### F5 — Private envelope workload claims are still payload-unbound

Current and historical timing rows serialize literal-looking `workload`
metadata such as synthetic/reachable labels, rank, requested scan cost,
expected validity/backend, backend mode, and axis selection. Fixture
construction checks these facts, but the success schema validates selected
workloads only (`benchmark_schema.py:794-800`). Its current/historical branches
validate result summary booleans and do not bind the serialized workload to
the supervisor-owned scenario catalogue.

A malformed canonical timing payload can therefore retain the exact coordinate
identity while changing, for example, `current_scan_320`'s claimed rank or
marking a synthetic historical envelope as reachable. That does not change the
candidate output, but it leaves contradictory evidence inside an accepted
success row.

Required correction: move the current/historical literal case facts into the
import-light contract, validate an exact workload field set for each scenario,
and add one mutation per field and route threshold. This defect does not occur
on smoke B0, but it blocks approval of the benchmark as the canonical evidence
harness.

## 7. New-test assessment

The two test modules are genuinely import-light by static inspection. Their
top-level module graph loads catalogue, schema, security, launcher, worker
definitions, fixture helpers, authority helpers, and envelope helpers, but JAX,
JAXLIB, NumPy, JAXMARL, candidate, protected HSM, and pickle fixture loading
remain inside uncalled worker functions. The supervision tests replace process
launches with fakes. The narrow tests are therefore safe to execute through
the repository environment, one pytest process at a time.

Their presence is not yet sufficient evidence: F1--F5 are not covered, and no
test has been run at this coordinate. After the source corrections, the
smallest permitted order is:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run pytest \
  prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_benchmark_contract_static.py \
  -q
```

then, in a separate process:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run pytest \
  prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_benchmark_supervision_static.py \
  -q
```

No JAX verification is needed for those two pure files. Freeze every corrected
source/test hash and perform another static rereview before candidate
execution.

## 8. B0 decision

**NO-GO at the hashes in section 2.** Do not retain either profile's smoke
artifact as reviewed benchmark evidence. F1 and F2 are directly reachable in
the B0 fixture and zero-warmup timing schema, and the current tests do not catch
them.

After F1--F5 are corrected, both pure files pass in separate processes, the
changed-size check passes, and a new static freeze is approved, the first
candidate diagnostic should be exactly one `off` profile, smoke campaign, zero
warmups, two repetitions, and a fresh output. Include
`--protected-comparator` if the artifact is to serve as semantic evidence;
without it, the run is only a harness/timing smoke. Inspect and preserve the
complete attempt before considering a separate `on` attempt. Neither result is
qualifying performance or parallel evidence and neither authorizes automatic
broadening.

## 9. Final verdict

**REVISE.** The final freeze fixes most of the previous harness-integrity
findings, including the difficult worker authorization, fixture-byte binding,
raw-statistic recomputation, nonvacuous aggregate, and durable schema-exception
paths. Preserve those corrections. The schema still collapses invalid
zero-cardinality containers into valid empty lists, accepts an incomplete
historical detail map, omits a post-actor range equation, and leaves private
envelope workload claims unbound. The import-light tests are safe to run but
cannot clear these source findings. No B0 benchmark execution was approved or
performed by this rereview.
