# Independent second-correction rereview: integrated streaming finalist scanner

Date: 2026-08-27 (Europe/London)

Reviewer: `/root/scanner_final_rereview`, independent of the scanner author

This rereview is against both earlier reviews:

- `integrated-streaming-finalist-scanner-review.md`, SHA-256
  `ad00841c34b2fa92b7681e148b02a51501d07cd47341feb6b966354d0accbace`;
- `integrated-streaming-finalist-scanner-corrected-rereview.md`, SHA-256
  `aef54de01c25b8e3be9dbfb27760ea7e19f42607983d5d8ff0bbf6169184c72f`.

Execution boundary: static, source-only inspection. I did not import or run
Python, JAX, JAXMARL, pytest, the scanner, the finalist, or a benchmark. I did
not modify scanner, candidate, protected, corpus, or test files. This review
is the only file I wrote.

## 1. Decision first

**Overall verdict: REVISE. The pure suite is safe to execute but is known-red
at source level; B0 remains NO-GO at this freeze.**

The principal semantic repair is now credible. The jitted retained-state
comparison uses a JAX-native conjunction, with Python branching only on static
pytree structure and the static leaf list. The worker is confined to fresh
child/progress names inside its signed temporary root, including for a
self-issued capability. Only the controller knows public evidence paths, and
public publication uses create-without-replacement after stale quarantine.
Those corrections close the prior trace-conversion and external-progress
overwrite findings at source level.

Four remaining discrepancies prevent the requested execution sequence:

1. an authored pure source-order test still searches for the old
   `atomic_write_json(child_path, result)` call even though the worker now uses
   `atomic_create_json`; that test is guaranteed to fail before making an
   assertion;
2. the failure validator accepts `worker_manifest` and the controller manifest
   without validating their structure or recomputing their coordinate, despite
   the documentation's strict nested-manifest claim;
3. failed partial-progress validation proves an exact copy relationship but
   not the semantic contents of the copied turns/transitions, and timeout,
   signal, or malformed-handoff branches discard the only private checkpoint;
   and
4. the required focused same-call JIT test from the prior rereview was not
   authored. The replacement has only a source-string test.

There is also a frozen-coordinate documentation drift: the scanner README pins
`benchmark.py` to `d879fdca...`, while the candidate file observed throughout
this rereview was `9760b75b...`. The scalar finalist target itself still exactly
matches `4decfb88...`, so this is not a selected-action target substitution.

### 1.1 Correction matrix

| Requested seam | Static result | Qualification |
|---|---|---|
| Exact scanner hashes/full file set | **PASS** | All 14 files match the supplied prefixes; the three omitted unchanged files were also frozen. |
| JAX-native retained-state conjunction | **PASS at source level** | Dynamic equality leaves flow through `jnp.stack` and `jnp.all`; no tracer reaches Python `all`, `bool`, or `tree_all`. |
| Fresh private child/progress confinement | **PASS** | Signed paths must resolve to fresh, distinct names directly below the signed temporary root. |
| Self-issued-capability external sentinel | **PASS at source level** | A forged parent can create only files in its own signed temporary root; no public progress path enters the worker command/spec. |
| Controller-only atomic create/no clobber | **PASS** | Public progress/result and private child handoff use `atomic_create_json`; post-quarantine arrivals cause `FileExistsError`. |
| Transactional stale quarantine | **PASS for the declared ordinary-failure model** | Preflight checks all stale targets and reverse-order rollback restores completed moves. A concurrent stale-sibling race remains a filesystem hardening residual. |
| Strict nested failure/progress/manifest/partial validation | **REVISE** | Attempt, progress digest, failure copy, and partial-copy equality are checked; nested manifest structure and partial semantic contents are not. Timeout/crash partials are lost. |
| Previously passing legal/action/backend/ownership/result invariants | **PASS** | No correction reopened those source-level proofs. |
| Authored pure tests | **FAIL statically** | One exact source-string lookup names a call that no longer exists. No tests were run. |
| Focused same-call trace/JIT test | **MISSING** | The prior rereview explicitly required it before B0. |
| B0 positive-evidence run | **NO-GO** | Fix and pass pure tests, close or narrow the failure claims, and pass one smallest authentic same-call JIT smoke first. |

## 2. Frozen review coordinate

The observed repository coordinate was branch `hgroup-ravi`, commit
`b8cc6b2d1081167dc1232bfc49f4b9442cd52981`. The protected H-Group source and
test diff was empty.

### 2.1 Complete scanner tree

| File | SHA-256 | Lines |
|---|---|---:|
| `failure-schema.json` | `f819c6ca48caeedbf036b4e877e558ee37d56a15bf9bca6e6250ffab98f832fa` | 42 |
| `README.md` | `c31b9654bd16eeced97d41886d7119232c9f2a6420aa5e830eba1ec5a56d2bd0` | 224 |
| `result-schema.json` | `2880b217bc48639ee019bf8121797b4ca093caf36b5f191a3be6a0b9ee2fbff9` | 99 |
| `scan_legal_action_envelope.py` | `0e34fc2eb1f58a94615501b56d56bbbe0c612d24ba2721efc26d355cd72ac269` | 983 |
| `scanner_contract.py` | `3c57f1ddf6af4891f5b1dae83a446a0327878faef6c437cbf467db9326e36b7b` | 697 |
| `scanner_corpus.py` | `f482a9238bb00aeaaec9d2f9861c637da8c8a98a90e54ad250c3c41e4937eeb4` | 76 |
| `scanner_guard.py` | `a161c5dda21e78d51c1e687ce6649a2033120a45d8ac4184515f2cde77ce2c4e` | 142 |
| `scanner_records.py` | `6bcfaee6be9cc013db5c0ec09a06c51ebf1dfacb69f427bab6ac2ad6aaf71a89` | 58 |
| `scanner_supervisor.py` | `114a9c27f6b58ee139ad42751d016f5337e4deae8ba818e23848e5153c269420` | 382 |
| `scanner_validation.py` | `6421562466974b0f07a2dc53c067b444e21a2e1d069f6bd415d6a224f683534c` | 1,000 |
| `schema.md` | `0451c9a3f473bcb1f0dc5c65749833e1f9656ff76b5f476b0cfaa3cdf6c3b9d7` | 204 |
| `test_result_validation.py` | `e1d30caff0ca996fd1da2a22f8307df0aec89b9fc525a23342e329ea8303270f` | 597 |
| `test_scanner_contract.py` | `11029ca84270085e64421d557eaac323f94ab9c679ea641d397e628dd23e4b41` | 333 |
| `test_scanner_safety.py` | `e8c10f31725cb557467301fc2ea4adc1445ffbf7aa5457716f28bde613b06ef6` | 387 |

The result schema, corpus helper, and record helper are the unchanged files
not named in the abbreviated supplied prefix list. Their hashes match the
first corrected freeze.

### 2.2 Governing candidate/JAX observations

| Artifact | Observed SHA-256 |
|---|---|
| finalist `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| finalist `batch.py` | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` |
| finalist `test_integrated.py` | `29453fde810c0937eb806ca56d9a648bb7e4eab26a7fc060dbff168dbb97c0c3` |
| finalist `test_batch.py` | `d30f3fe9c40c0d9f049f6e8ff796e0690e966a2f1c04bbfcb231afb1761b3203` |
| finalist `benchmark.py` | `9760b75b87499352b4501baad5586b98e993725542d762060d44a3919fcfccb3` |
| installed JAX `_src/tree_util.py` | `bb4074545412bf6e77cbe99ae886e8ae260bfecee5abfc939598ef903f89efc1` |

The scanner README's `benchmark.py` hash at lines 38--46 is therefore stale.
The runtime manifest dynamically hashes the actual file, so persistent drift
would be reported rather than silently executing under the documented hash.
Nevertheless, all candidate writers must be idle and the documented freeze
must be reconciled before retained scanner evidence.

## 3. Retained-state correction

### 3.1 Tracer-safe source algebra: PASS

`scan_legal_action_envelope.py:356-370` constructs the private expected state,
computes static pytree-structure equality, maps `jnp.array_equal` over the
leaves, and reduces those scalar device values through:

```text
jnp.all(jnp.stack(state_equality_leaves))
```

The conditional at lines 366--369 consumes only the Python Boolean returned by
`tree_structure(...) == tree_structure(...)` and static list emptiness. It
does not consume a JAX tracer. `state_matches` then enters the bitwise device
projection at lines 377--384. This removes the first corrected freeze's use of
`jax.tree_util.tree_all`, whose installed JAX implementation delegates to
Python `all`.

If the public/private tree structures unexpectedly differ, the preceding
`tree.map` may raise instead of serializing a false flag; that is fail-closed
and cannot create positive evidence. A structure-aware branch before the map
would produce a cleaner diagnostic but is not required for trace safety.

### 3.2 Missing execution gate: REVISE

The only authored coverage remains the source-string test at
`test_scanner_contract.py:240-252`. It proves absence of the previously known
anti-pattern but does not trace the function. The first corrected rereview
required a minimal authentic lane/state JIT test that asserts both private
state flags are device Booleans and true. No such test exists in the complete
tree.

The source repair is credible, but the quality-first order remains: one
smallest authentic same-call JIT node before a complete-game/all-legal B0 scan.

## 4. Worker confinement and publication safety

### 4.1 Private worker paths and self-issued capability: PASS

`scanner_guard.py:101-142` requires the command paths to equal the signed spec,
resolves the temporary root strictly, requires a prefixed directory outside
the repository, requires the spec directly inside it, requires both evidence
paths directly inside it, rejects pre-existing child/progress targets, and
requires all names and corpora to be distinct.

The supervisor constructs only private paths at
`scanner_supervisor.py:262-288`; the public progress path is absent from the
signed worker protocol and command. The worker authenticates capability and
paths before its first create at scanner lines 828--845. Thus a caller that
self-issues a capability can authorize writes only to two fresh paths in the
temporary root it named. It cannot redirect the manifest-failure checkpoint
to an external sentinel.

The authored self-issued-capability case at
`test_scanner_safety.py:208-259` models the decisive failure-before-runtime
path and retains an external sentinel. It was not run here.

### 4.2 Controller-only create-without-replacement: PASS

`scanner_contract.py:521-535` writes a same-directory temporary file, then
uses `os.link(temporary, path)`. An already existing target makes the link
fail; the target is never replaced. The supervisor uses that primitive for
failed progress, completed progress, final result, and supervisor failure at
lines 167--173 and 351--377. The worker also uses it for initial private
progress and its one-shot child handoff. Only subsequent private progress
checkpoints use replace semantics, which is appropriate because that path was
freshly created and remains worker-owned.

### 4.3 Quarantine: PASS with a narrow race qualification

`scanner_contract.py:538-566` preflights all stale paths and destinations,
moves them in order, and reverses completed moves if a later move fails. The
authored injected-second-move case exercises that ordinary rollback shape.

There is a residual adversarial filesystem race: `target.exists()` and
`os.replace(source, target)` are separate operations, so a stale sibling
created between them could be replaced; rollback has analogous external-race
limits. Attempt IDs are random and this does not reopen the documented
post-quarantine public-target clobber, because publication itself uses
create-without-replacement. It should be documented or hardened if the
no-clobber claim is intended to include hostile concurrent filesystem writers.

## 5. Strict failure/progress validation is incomplete

### 5.1 Nested manifest is accepted but not authenticated

Severity: **evidence-protocol revision**.

`scanner_validation.py:920-926` merely lists `worker_manifest` and
`controller_manifest_pre_spawn` as permitted optional fields. It does not
require their types, call `_validate_serialized_manifest`, or recompute their
coordinate. The recursive handoff block at lines 963--983 binds the failed
progress digest to `controller_manifest_pre_spawn.get("coordinate_sha256")`,
but that one value is itself trusted.

The authored supposedly valid failure fixture makes this visible:

- `test_result_validation.py:513` supplies
  `worker_manifest = {"coordinate_sha256": "f" * 64}`;
- line 523 supplies the same one-field shape for the controller manifest; and
- line 545 expects the whole outer failure to validate.

That is not a strict serialized-manifest proof. The actual supervisor inserts
full manifests, but a future truncation or corrupted nested child would still
pass this validator. `_validated_failure_handoff` calls the same incomplete
validator at `scanner_supervisor.py:223-240`, so the controller does not add an
independent check.

Patch-ready direction: when either manifest is non-null, validate its full
serialized shape, partition, role, and recomputed coordinate. A worker
pre-import manifest may legitimately differ from the controller coordinate
when manifest drift caused the failure; preserve that difference, but prove
that the observed manifest is internally authentic. Bind the controller
manifest's recomputed coordinate to the failed progress, then add independent
mutations of both nested manifest objects.

### 5.2 Exact partial copy is not exact partial semantics

Severity: **failure-diagnostic integrity revision**.

The corrected handoff does establish useful relationships:

- the worker failure and `progress.failure` must be byte-equivalent as decoded
  JSON;
- attempt and expected manifest digest must match;
- failed progress minus its failure member must equal the worker's retained
  `partial_progress` after canonical status/sequence projection; and
- recursive positive fields remain null.

However, `validate_progress` at lines 809--873 checks list counts,
coordinate uniqueness, event-tail equality, and the current row partition. It
does not validate the types/ranges of failed coordinates, the complete prior
turn objects, accepted-transition contents, current selected rows, or their
relationships. The authored progress cases at
`test_result_validation.py:442-462` deliberately accept `{}` as prior turns
and accepted transitions. Exact copying therefore authenticates that the same
opaque partial was copied twice, not that its semantic certificate is valid.

Either narrow the README/schema claim from “complete”/“exact partial”
validation to copy-and-counter validation, or introduce a spec-aware failed
checkpoint validator for every completed turn/transition and the current
event prefix.

### 5.3 Timeout/crash partial progress is discarded

Severity: **failure observability regression**.

The worker now correctly checkpoints only inside the temporary root. But
`scanner_supervisor.py:334-348` raises immediately for timeout and rejects a
malformed/nonexistent child handoff without validating or relaying the private
running checkpoint. Exiting `TemporaryDirectory` then deletes that checkpoint.
The same loss occurs for a signal/abrupt crash that cannot author the paired
worker-failure child.

This is fail-closed and cannot create positive evidence. It does contradict
the persistent-progress purpose and the schema's claim that a
post-authentication failure records progress path/hash/status. Before leaving
the private directory, the controller should independently validate any
readable running checkpoint against attempt/manifest and either embed or
create-without-replacement a clearly non-positive partial-progress artifact.
Malformed partials should remain bounded diagnostics only.

## 6. Authored pure suite has a deterministic red test

Severity: **blocking execution-order defect**.

`test_scanner_contract.py:271-292` is intended to prove strict validation
precedes child handoff. At line 277 it evaluates:

```text
scanner_source.index("contract.atomic_write_json(child_path, result)")
```

The current worker handoff is
`contract.atomic_create_json(child_path, result)` at
`scan_legal_action_envelope.py:907`; the old text is absent. Consequently
`str.index` must raise `ValueError`, and the test cannot pass at the frozen
hash. This conclusion needs no test execution.

Update the source pin to `atomic_create_json`, retaining the intended ordering
assertion. Add explicit source/runtime cases proving the child target and both
public targets refuse replacement.

The three pure files remain safe to execute under repository guardrails: they
do not import JAX/JAXMARL/protected/candidate runtime modules, and their worker
subprocess cases reject or inject failure before runtime import. They should
not be represented as green or used to authorize B0 until this deterministic
red is corrected and the smallest relevant nodes pass.

## 7. Previously passing invariants remain intact

Static inspection found no regression in these earlier PASSes:

- the only finalist entry is exact-path `integrated.py`, hard-pinned to
  `4decfb88...`, and every inspected alternative calls the complete public
  scalar selected-action seam;
- raw acting legality and protected validation independently enumerate IDs
  0--47, require exact set equality, and reject NOOP 48;
- every counterfactual starts from the same lane/state; only the corpus action
  advances authority and retained state;
- every public non-state field and the expected adopted state are compared in
  the same compiled call;
- invalid rows are fail-closed/backend -1, valid backends are exactly 0/1/2,
  the actual scalar semantic gate is serialized, and only valid rows enter
  maxima;
- complete corpus replay, contiguous transitions, final terminal ownership,
  and requested-boundary coverage are recomputed by the positive-result
  validator;
- imported finalist/JAXMARL/`llm_hanabi`/H-Group owners are tied to manifested
  paths and hashes before and after scanning; and
- the worker and controller both apply the strict positive-result and
  completed-progress validators before public persistence.

The earlier Python-bootstrap and corpus change-and-revert TOCTOU qualifications
remain qualifications; this correction neither worsens nor eliminates them.

## 8. Standards axis

Static physical limits pass at the frozen hashes:

- largest file: `scanner_validation.py`, exactly 1,000 lines;
- `scan_legal_action_envelope._run_worker`, lines 820--919, exactly 100 lines;
- `_scan_game`, lines 656--754, 99 lines;
- `scanner_validation._validate_certificate`, lines 207--304, 98 lines;
- `test_result_validation._valid_fixture`, lines 137--233, 97 lines; and
- every other observed callable is below those limits.

The scanner uses Google-style docstrings for the changed helpers and comments
the non-obvious protocol operations. No production or protected change was
present. The hard standards/spec issue is not size or style; it is the stale
authored test versus the new create-only handoff.

## 9. Minimum safe execution order

At these hashes:

1. correct the stale `atomic_write_json` source pin and add the nested-manifest
   mutations;
2. either deepen failed-partial validation and timeout/crash relay or narrow
   the corresponding evidence claims precisely;
3. reconcile the documented candidate coordinate after all candidate/scanner
   writers are idle;
4. independently freeze and rereview the resulting hashes;
5. run the smallest affected pure test nodes, then the three pure scanner test
   files in one permitted pytest process;
6. author and run one authentic B0-lane, one-action same-call JIT test in one
   JAX process; and
7. only after those gates pass, run the supervisor-owned preset B0 diagnostic
   to fresh `/tmp` paths with all source writers idle.

A passing B0 scan would still be only the declared finite-corpus, untimed
current-finalist work sample. It would not establish protected selected-action
parity, latency, memory, universal reachable-state coverage, or parallel JAX
execution.

## 10. Disposition

Retain the JAX-native state comparison and private-worker/controller-publication
architecture. They resolve the two decisive runtime/safety defects in the
first corrected freeze. Do not run or cite B0 positive evidence from this
freeze: the advertised pure suite is statically known-red, strict failure
manifest/partial claims remain stronger than their validator, failure
checkpoints are lost on timeout/crash, and the required smallest same-call JIT
gate is absent.
