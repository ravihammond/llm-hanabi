# Integrated streaming finalist benchmark corrected-source rereview

Date: 2026-08-27  
Review type: independent static/source-only superseding rereview  
Execution status: no import, Python, JAX, pytest, fixture, benchmark, or candidate
execution was performed  
Candidate mutation status: none; all eight benchmark inputs were read-only  
Verdict: **REVISE — the correction resolves F1--F5 and F8 and materially fixes
F6, but F7 remains open and two path/failure-boundary defects were found. Do
not run or retain the B0 micro-diagnostic as reviewed evidence at these
hashes.**

## 1. Scope and review boundary

This review supersedes the run decision in
`integrated-streaming-finalist-benchmark-review.md` for the corrected
eight-file source coordinate. It rereviews:

1. every prior F1--F8 blocker;
2. role separation and ordering;
3. success, failure, and aggregate schemas;
4. fixture, source, corpus, Git, environment, and imported-module provenance;
5. output and private-fixture path safety;
6. interruption, timeout, malformed-output, and launcher-failure behavior;
7. serial/parallel claim labels; and
8. physical file and callable size limits.

The review used only byte hashing, physical-line counting, static function
delimiting, and source/text inspection. In particular, it did not test whether
the source imports, constructs a fixture, compiles, executes, matches, or meets
any latency or memory bound.

The prior review is:

`integrated-streaming-finalist-benchmark-review.md =
31cc90ca7f86bd64c632985e4e75957230bcc3f38d56967eaf94e2cb803f982d`.

## 2. Frozen corrected source coordinate

| File | Physical lines | SHA-256 |
| --- | ---: | --- |
| `benchmark.py` | 818 | `d879fdcaae97c07dfc83de187b529ac3a214512b186b097f02e5786a5ac5909e` |
| `benchmark_contract.py` | 998 | `6c8908d80fb9eba28a2ef77f538f05a7988d49a89f11a8b126b427752cc0a26b` |
| `benchmark_common.py` | 813 | `0f2a93abd91ced637e9f1bebd2167ca419f691272d1d202bc45e6020f864ecc3` |
| `benchmark_authority.py` | 591 | `a0a42f32be12dcb6535a1063cd5b0ed280f0c4dcb86271b8eeda58cf7676ff31` |
| `benchmark_envelopes.py` | 354 | `d752a8307c91fa60ca3e6a04750b366cd7f6eedc671dcad61159f6545acc9002` |
| `benchmark_fixtures.py` | 327 | `5efca01e4fbd119907d60c816d783b5f091b6de492ec0772d9f499b408eda16c` |
| `benchmark_workers.py` | 767 | `376b4e93f145f32a679d2489d80e660af7749c141f3037988db8b684a7b01ac2` |
| `BENCHMARK.md` | 175 | `e63b081661cea52ac1e5627a09aeb97c6323e7ca66695d1bbf312c439806d379` |

Every reviewed file is below 1,000 physical lines. Static top-level function
delimiting found a maximum callable span of 98 physical lines
(`benchmark_envelopes.py:160`, `build_current`). The next largest spans are 96
lines (`benchmark_contract.py:597`, `_validate_timing_success`, and
`benchmark_workers.py:672`, `run_protected`). No reviewed callable exceeds 100
physical lines.

Decisive adjacent inputs at review time were:

| Input | SHA-256 |
| --- | --- |
| finalist `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| finalist `batch.py` | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` |
| finalist `validation_fixtures.py` | `d5753b82c69cdd46f8f07cf3f248f6dfb1a9d98cfbbbc979962fda916c437843` |
| finalist `repair_fixtures.py` | `ac98d37ec951ec90495d711c13edfeeff6cfd83ba015041cfe5afcf2ad8b1ea6` |
| maximum-history corpus | `f0a64496c6a22a2f9181db8636e0f9e4126dd326e7986bf08ecd516475b569e1` |
| protected `profiler/transition.py` | `4be34ee28e43c4759f23244fd067d81850b72660fa0a0db968deb06d67122283` |
| protected `profiler/preset.py` | `27be6f997d997979c6dfc78aad0873dda355d5a7f7234c7058c4bb7c39e522ae` |

The benchmark manifest now dynamically includes every finalist sibling Python
file, so additional sibling source is intentionally part of the runtime
manifest even when it is not one of the eight files reviewed here.

## 3. Executive result

The correction is substantial, not cosmetic. The wrong B50 repair is gone;
the repaired B51 lane is separately authority-certified; literal selected-role
work facts are enforced twice; the missing width-one and cyclic scatter probes
exist; canonical and optional-protected completion no longer self-promote; the
fixture helpers and imported JAXMARL tree are manifested; completed supervisor
rows are checkpointed durably; and rank 181 has a literal fail-closed oracle.

Those properties should be preserved.

The source still cannot be approved for even a retained B0 smoke. The prior
review explicitly required benchmark-specific mutation/failure tests before a
JAX run, but no benchmark test module exists anywhere under
`prototypes/hsm-realtime`. Static inspection also shows why those tests matter:

1. the fixture success schema does not bind the actual fixture contract to its
   digest and accepts self-referential authority/corpus claims;
2. timing and comparator schemas do not recompute several claimed statistics
   or require the detailed equality maps to agree with their summary booleans;
3. an empty-profile aggregate remains schema-valid as a completed measured
   noncanonical campaign, despite the launcher correctly prohibiting it;
4. malformed-positive schema objects can raise from validation rather than
   return typed schema errors, causing the current rejected worker row to be
   absent from durable `worker_progress`; and
5. direct hidden-worker invocation bypasses the launcher's output confinement,
   stale-target checks, and private-pickle trust boundary.

These are harness-integrity and path-safety defects, not evidence that the
candidate semantics are wrong. They nevertheless prevent the harness from
owning a reviewed result.

## 4. Prior F1--F8 disposition

| Prior finding | Corrected verdict | Static basis |
| --- | --- | --- |
| F1: wrong qlate and uncertified repair | **PASS in fixture construction; schema caveat remains under F7** | `benchmark_contract.py:89-101` owns q0=0/qmid=25/q46=46 and roots 52/27/6. `benchmark_authority.py:363-504` chooses a born card, proves exact singleton suffix and non-repair equality, revalidates raw authority/actor/roster/chronology at B51, requires same generation and legal selected action, and emits a distinct repaired certificate. |
| F2: candidate work facts self-confirm | **PASS** | Literal role facts live in `benchmark_contract.py:92-102,293-342`; fixture construction enforces them at `benchmark_authority.py:558-583`; input assembly independently recomputes them at `benchmark_fixtures.py:170-213`; successful selected timing requires workload validation at `benchmark_contract.py:655-662`. Expected and observed JSON remain separate. |
| F3: missing width-one and ordering probes | **PASS** | `benchmark_contract.py:165-251` includes scalar roles, homogeneous B0/B71 widths 1/2/4/8, width-one B51 and all repairs, heterogeneous 2/4/8 rows, and all eight rotations of the required adversarial order. Batch parity compares every field, retained state, lanes, slot count, and role order at `benchmark_workers.py:187-259,496-515`. |
| F4: false-positive completion booleans | **PASS for launcher-reachable plans; zero-profile schema gap below** | `benchmark.py:562-590` and `benchmark_contract.py:822-920` separate canonical set, both profiles, full canonical completion, and protected `NOT_REQUESTED`/null from completion. Exact ordered role plans, unique identities, sequence indices, counts, and comparator ordering are validated. |
| F5: incomplete finalist manifest | **PASS** | `benchmark_common.py:394-446` includes every sibling `*.py`, both fixture helpers by construction, declared component trees, protected HSM Python/JSON, corpora, governing inputs, project metadata, and all installed JAXMARL Python. `benchmark_common.py:482-514,577-608` binds imported JAXMARL origin to that manifest. |
| F6: completed progress lost on interruption/exception | **PASS on ordinary supervisor returns and launcher interruption; malformed-schema escape remains below** | `benchmark.py:351-387` atomically checkpoints after every returned row; `benchmark.py:705-743` includes accumulated progress in unexpected launcher failures; `benchmark.py:746-793` uses a persistent `mkdtemp` attempt directory and never deletes artifacts. Existing aggregate targets remain rejected. |
| F7: shallow schemas and no benchmark tests | **REVISE / still blocking** | Source schemas are deeper, but the remaining acceptance gaps are listed in section 6. Static file search found no `test*benchmark*.py`, `benchmark*test*.py`, or any test importing these benchmark modules. None of the required section-7 tests from the prior review was added. |
| F8: rank-181 same-source oracle | **PASS** | `benchmark_envelopes.py:125-157,202-245` constructs and checks a literal invalid fold; `benchmark_workers.py:262-304` independently reconstructs the literal expectation after timing; timing/parity schemas require `literal_invalid_fold_exact` at `benchmark_contract.py:578-586`. |

## 5. Properties now supported by source

### 5.1 Role and timing boundary

The four roles remain distinct supervised processes. Fixture workers finish
before timing; all timing rows must finish before parity; all parity rows must
finish before optional protected comparison (`benchmark.py:389-481,682-702`).
Each timing coordinate receives a fresh process, unique compilation-cache
directory, disabled persistent cache, synchronized whole-call samples, and two
excluded complete-output validations (`benchmark_common.py:72-218,726-813`).

Lowering, compilation, transfer, fixture construction, validation calls, and
comparators remain outside the timer. Batch latency is not divided by width.
Deadline exceedance is measured, while the hard timeout owns the whole worker
process group. These are appropriate labels for this diagnostic.

### 5.2 Scalar, batch, and private parity

The scalar comparison covers all 19 declared non-state result fields and every
retained-state leaf (`benchmark_workers.py:167-184`). Batch comparison covers
all 25 non-carry fields, exact retained state, unchanged archive lanes,
downstream slot count, and scatter order (`benchmark_workers.py:187-259`).
Fresh parity workers digest-bind their candidate output to the timing worker
before running scalar/component comparison (`benchmark_workers.py:599-653`).

Private current rows cover scalar, scan 319/320/321, pair, rank 180, and
literal-invalid rank 181. Private historical rows cover the requested
forced-pair ranks and hybrid scan 511/512/513. They remain honestly labeled as
synthetic component envelopes rather than reachable turns.

### 5.3 Authority and repair construction

Each consumed transition is checked against the raw 49-entry authority mask,
the protected 0--47 validation surface, actor/roster coordinates, chronology,
and archive acceptance in `benchmark_authority.py:77-145,277-360`. B71 consumes
all 72 maximum-corpus actions and requires matching terminal state;
shorter Preset campaigns accurately remain prefix traversals.

For repair rows, the implementation now mirrors the frozen repair fixture's
substantive invariants. It does not copy the unrepaired certificate as the
repair authority. The exact root-count contract causes a no-op or incorrectly
scoped repair route to fail fixture construction.

### 5.4 Provenance and durable progress

Launcher and workers recompute source maps before/after, bind worker manifest
digests to the launcher's manifest, record Git/environment/argv coordinates,
and require the imported JAXMARL origin to be one of the hashed external files.
The dynamic sibling glob closes the two previously omitted fixture helpers and
also detects later sibling additions/deletions.

The aggregate target is written first as `RUNNING_INCOMPLETE`, then updated
atomically with the plan and accumulated rows. The attempt directory is no
longer a `TemporaryDirectory` context that disappears on exit. Earlier rows
survive an ordinary exception or `KeyboardInterrupt`, and an old aggregate is
never resumed as success.

### 5.5 Serial-only interpretation

Every coordinate retains `parallel_execution_claim=false` and
`parallel_width=null`. The documented batch is a compacted serial `lax.map`
reference. Widths 1/2/4/8 are consistency/memory diagnostics only; the harness
does not claim width 16/32/64/1,024 or true simultaneous-game parallelism. The
aggregate hard-codes semantic, sub-second, and parallel qualification gates to
false. These labels are internally consistent and must remain.

## 6. Remaining blocking findings

### R1 — The required benchmark-specific contract tests do not exist

The prior review made import-light mutation and failure tests a prerequisite to
any JAX run. Static search found no benchmark-specific test module in the
finalist directory or elsewhere below `prototypes/hsm-realtime`. Existing
`test_integrated*.py` and `test_batch.py` files do not import the benchmark
launcher, catalogue, schemas, supervisor, or checkpoint code.

This is independently blocking. The corrected contract module is 998 lines and
contains many nested dictionary schemas; manual reading is not a substitute
for the previously required malformed-positive and failure-path mutations.

Required correction: add a separate import-light test module covering every
minimum test named in section 7 of the prior review, plus the new path and
total-validator cases below. Do not place more code into the 998-line contract
file unless it is first split while preserving the 1,000/100 limits.

### R2 — Fixture success remains self-referential at the supervisor boundary

`validate_worker_payload` compares the fixture payload's
`fixture_contract_sha256` string with the identity string
(`benchmark_common.py:629-645`) but never hashes the payload's actual
`fixture_contract`. `_validate_fixture_success` then derives selected roles,
envelope counts, corpus-consumption requirements, and expected game names from
that unbound payload contract (`benchmark_contract.py:512-554`). A malformed
positive can therefore change the actual contract while retaining the
identity-bound digest field and make the rest of its claims self-consistent.

The authority schema is also materially shallower than the evidence it says it
validates:

- `benchmark_contract.py:362-400` requires only
  `certificate_valid` and `action_set_matches_validator`, mask shapes, and a
  derived legal-ID list. It does not require the recorded topology, physical
  actor, roster mapping, actor equality, chronology, authority/archive turn,
  terminal, or selected transition action relationships.
- Acceptance evidence serializes all 23 protected fields, but the schema
  requires only `accepted` and `archive_consistent`. It neither requires the
  exact field set nor checks boundary/action/pre/post equations.
- A transition row's `action_id` is not required to belong to its certified
  legal-ID set.
- A selected role's `accepted_prefix` is self-hashed but is not required to
  equal the corresponding authority transition action prefix.
- Game kind/seed, exact campaign-specific consumed action count, maximum-game
  full traversal/terminal truth, Preset corpus ID/version/path, and corpus SHA
  relationship to the source manifest are not schema-bound.
- Repair schema booleans are required, but card/birth/cut, identity-bit,
  generation, table, repaired-certificate boundary, and authority equations
  are not recomputed from their numeric/list fields.

The fixture source itself constructs these facts correctly. The defect is that
the supervisor's advertised success schema cannot distinguish a consistent
fixture payload from several malformed-positive mutations.

Required correction:

1. recompute the canonical actual fixture-contract digest and compare it with
   both identity and launcher plan;
2. pass the supervisor-owned expected fixture contract into validation rather
   than deriving expectations from the worker payload;
3. validate exact corpus/game identities, action counts, transition field sets,
   per-boundary equations, action legality, selected-prefix equality, and
   terminal/full-traversal relationships;
4. recompute every repair numeric/list equation represented in JSON; and
5. independently compare the fixture file's digest and byte length with the
   worker payload before accepting `FIXTURE_READY`.

### R3 — Timing, comparator, and aggregate schemas still accept contradictory positives

The timing validator checks repetition counts and output digests, which is an
important improvement. It does not validate or recompute much of the timing
claim generated by `sample_summary`:

- sample elements need not be finite positive durations;
- p50/p95/p99/max/mean/variance and throughput values are not recomputed;
- deadline-exceedance counts are not tied to the sample arrays and requested
  deadline;
- warmup arrays/counts and first-call completion/deadline fields are only
  partially checked; and
- the requested deadline is not identity-bound to the launcher plan.

Likewise, `_validate_result_claims` at `benchmark_contract.py:557-594` checks
summary booleans such as `all_named_fields_exact`, but not the exact key set and
truth of the detailed `field_equality` maps. A payload can set the summary true
while retaining a false or missing named-field detail. The protected schema has
the same summary/detail asymmetry for its nested timing-output relationship.

The aggregate plan validator is strong for launcher-reachable inputs, but
`benchmark_contract.py:798-802` accepts `profiles=[]` because the empty list is
in canonical subset order. Zero planned/attempted fixture, timing, and parity
rows then become vacuously complete in `_aggregate_summary`; a smoke or
selected aggregate can pass measured-completion validation. Argparse correctly
uses `nargs="+"`, but the advertised aggregate schema itself still accepts this
malformed positive.

Required correction:

1. make profile lists nonempty and reject any vacuous measured campaign;
2. recompute every statistic/count/deadline relationship from raw samples;
3. bind warmup/repetition/deadline controls into worker identity and aggregate
   plan;
4. require exact detailed field-map keys and all-true values, with summary
   booleans recomputed rather than trusted; and
5. add one mutation test per truth-bearing success field or relationship.

### R4 — Direct worker mode bypasses output and private-pickle safety

`main` dispatches to a hidden worker whenever any worker-mode flag appears
(`benchmark.py:808-814`). The worker parser accepts arbitrary `--output`,
`--fixture-output`, and `--fixture-input` paths (`benchmark.py:110-172`). Unlike
the launcher parser, it does not resolve/confine paths, reject repository or
`.git` targets, enforce `.json`/`.pkl` suffixes, reject existing files, or bind
the paths to the launcher's persistent attempt directory.

Consequences visible from source:

- `common.atomic_write` uses `os.replace` and can overwrite an existing
  arbitrary worker-output path (`benchmark_common.py:522-545`);
- fixture `_atomic_pickle` likewise replaces an arbitrary existing target
  (`benchmark_fixtures.py:19-32`); and
- coordinate workers call `pickle.load` on the caller-selected fixture path
  after only a caller-supplied SHA check (`benchmark_fixtures.py:134-161`). A
  direct invocation therefore escapes the documented
  `private_pickle_trusted_launcher_only` boundary.

This does not affect a well-formed launcher's chosen paths, but it leaves the
same executable with a materially unsafe bypass and makes the path contract
false for the complete CLI surface.

Required correction: bind an exact resolved attempt root and exact worker paths
into the identity; require every worker JSON/cache/pickle path to be a new child
of that root; reject repository, `.git`, broad, symlink-escape, existing, and
wrong-suffix targets; and require a launcher-created capability/marker before
unpickling. Add direct-mode tests proving arbitrary output overwrite and
arbitrary pickle input are rejected before any candidate or pickle operation.

### R5 — Malformed schema objects can escape supervision and skip the current rejection row

`common.supervise` calls `validate_worker_payload` without a protective schema-
exception boundary (`benchmark_common.py:775-792`). Several validators assume
nested mappings/lists after only partial type checks. For example,
`_validate_authority_games` calls `game.get` for every supplied value, and
repair/source validators similarly call mapping methods or membership tests on
unvalidated nested values.

If a worker emits syntactically valid JSON with a malformed-positive nested
type, validation can raise instead of returning a list of schema errors.
`_record_progress` is then never reached. The outer launcher failure preserves
earlier rows, but the current rejected payload is present only as an artifact
file and is not nested in durable `worker_progress` as the documentation
claims.

Required correction: make every validator total over arbitrary JSON; wrap
schema validation inside `supervise`; convert any validator exception to a
typed `WorkerSchemaFailure` that nests the rejected payload; return that row;
and checkpoint it. Mutation tests must include wrong types at every nested
object/list boundary, not only missing booleans.

## 7. Corrected-source checklist

| Requirement | Verdict |
| --- | --- |
| four fresh process roles and candidate-before-comparator order | **PASS** |
| disposable ordinary authority fixtures | **PASS** |
| repaired q0/qmid/q46 ownership and exact 52/27/6 suffix work | **PASS in construction; schema needs R2** |
| literal B0/B1/B3/B18/B51/B71 work contracts | **PASS** |
| complete scalar result/state comparison | **PASS in implementation; schema detail needs R3** |
| complete batch result/carry/order comparison | **PASS in implementation; schema detail needs R3** |
| width-one B0/B51/repairs/B71 probes | **PASS** |
| all eight adversarial cyclic orders | **PASS** |
| current/historical backend catalogue | **PASS as synthetic diagnostics** |
| literal rank-181 fail-closed oracle | **PASS** |
| off/on separate static executables | **PASS** |
| canonical completion requires exact set and both profiles | **PASS for nonempty launcher inputs** |
| protected omitted is `NOT_REQUESTED`/null | **PASS** |
| every finalist sibling and both fixture helpers manifested | **PASS** |
| imported JAXMARL origin and Python closure manifested | **PASS** |
| source/corpus/Git/environment before/after records | **PASS, subject to schema strengthening** |
| synchronized whole-call timing and repeat digests | **PASS in measurement source** |
| deep truth-bearing timing schema | **REVISE** |
| durable completed-row checkpoints | **PASS on returned rows** |
| typed malformed-payload rejection always checkpointed | **REVISE** |
| aggregate output confinement and stale rejection | **PASS for launcher** |
| complete CLI/worker path and pickle safety | **REVISE** |
| benchmark-specific mutation/failure tests | **FAIL — absent** |
| serial-versus-parallel labels | **PASS** |
| file/callable size limits | **PASS** |

## 8. Minimum additional correction tests (not run)

Retain every test listed in section 7 of the prior review. Add at least:

```text
test_fixture_contract_bytes_are_rehashed_against_supervisor_plan
test_fixture_schema_rejects_wrong_game_seed_kind_count_and_terminal_claim
test_fixture_schema_rejects_action_outside_certified_legal_set
test_fixture_schema_rejects_accepted_prefix_not_equal_to_transition_prefix
test_fixture_schema_rejects_each_missing_or_inconsistent_transition_field
test_fixture_schema_recomputes_every_repair_numeric_equation
test_supervisor_hashes_fixture_file_and_checks_exact_byte_length
test_timing_schema_recomputes_statistics_and_deadline_counts
test_timing_schema_rejects_nonpositive_or_nonfinite_samples
test_result_schema_rejects_false_or_missing_named_field_detail
test_aggregate_schema_rejects_empty_profiles_and_vacuous_completion
test_schema_validation_is_total_over_wrong_nested_json_types
test_schema_exception_is_typed_returned_and_durably_checkpointed
test_direct_worker_rejects_output_outside_bound_attempt_directory
test_direct_worker_rejects_existing_repo_git_and_symlink_escape_targets
test_direct_worker_rejects_unbound_pickle_before_pickle_load
```

These tests should be import-light fakes/mutations. They need not import JAX,
unpickle a real fixture, run a candidate, or touch protected HSM. After they are
green, freeze new hashes and perform another source review before any B0 JAX
diagnostic.

## 9. B0 micro-diagnostic decision

**NO-GO at the hashes in section 2.** Do not run either profile and retain its
output as reviewed benchmark evidence.

The smoke coordinate itself is now correctly scoped: scalar B0 plus width-one
homogeneous B0, literal zero historical passes/current work, a one-action
authority traversal, fresh timing processes, and later parity. It avoids the
late repair and private-envelope paths. It does not avoid R1--R5: it still uses
the untested fixture/timing schemas, direct worker dispatcher, malformed-schema
supervision, and aggregate validator.

After R1--R5 are corrected, tests are statically reviewed and run in the
permitted narrow scope, and a new freeze is approved, the first diagnostic
should remain one profile and B0 only with zero warmups and two repetitions.
Run `off` first to a new output, inspect and preserve the complete attempt, then
run `on` as a distinct new attempt. Include the protected comparator if the
artifact is intended as semantic evidence rather than a harness-only smoke.
Neither attempt is qualifying performance evidence or permission to broaden
automatically.

## 10. Final verdict

**REVISE.** F1--F5 and F8 are substantively corrected, and F6's durable journal
is a real improvement. Preserve those changes. F7 is not complete: no required
benchmark-specific test module exists, fixture/timing/comparator/aggregate
schemas still accept contradictory positives, malformed schema types can
escape typed supervision, and hidden worker mode bypasses path and pickle
safety. The corrected benchmark is therefore not approved for a retained B0
micro-diagnostic, and no execution was performed by this rereview.
