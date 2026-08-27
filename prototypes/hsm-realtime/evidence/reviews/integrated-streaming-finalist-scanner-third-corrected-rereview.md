# Independent third-correction rereview: integrated streaming finalist scanner

Date: 2026-08-27 (Europe/London)

Reviewer: `/root/scanner_third_rereview`, independent of the scanner author

Prior review: `integrated-streaming-finalist-scanner-second-corrected-rereview.md`,
SHA-256
`3629b337f48bb854bfabb561277ae83f4c685adfd6221912ec1e42307ecf3b0a`.

Execution boundary: static, source-only inspection. I did not import or run
Python, JAX, JAXMARL, pytest, the scanner, the finalist, or a benchmark. I did
not modify scanner, candidate, protected, corpus, or test files. This review is
the only file I wrote.

## 1. Decision first

**Overall verdict: REVISE. The pure files remain safe to execute, but the
authored pure suite is still deterministically known-red. The focused JIT test
and B0 scanner remain NO-GO at this freeze.**

The third correction substantially improves the failure protocol:

- every non-null nested worker/controller manifest now receives exact
  top-level/file-partition/role validation and coordinate recomputation;
- retained current-turn and accepted-boundary partials now validate coordinate
  shapes, rows, certificates, full turns, transitions, and their principal
  copy/projection relationships;
- timeout, signal, and malformed-handoff exits all reach a private-checkpoint
  relay before the temporary directory is removed; and
- a focused authentic B0 same-call JIT node now exercises the finalist's public
  scalar seam and asserts all three retained-state/projection device flags.

Two blocking discrepancies remain:

1. `test_scanner_contract.py:284` searches for the failure-handoff call only
   *after* `def run_controller`, but the call is in `_run_private_attempt`
   before `run_controller`. Its `str.index` therefore must raise `ValueError`.
   This replaces the prior corrected stale lookup with another deterministic
   source-order failure.
2. failed multi-game checkpoint semantics remain incomplete.
   `completed_game_results` is accepted as a list of nonempty dictionaries,
   without `_validate_game`, signed-spec membership, counter reconciliation, or
   projection to the global alternative/boundary coordinate lists. Several
   cross-relations inside the current boundary partial are also weaker than the
   complete-game validator. The documentation's claim of a complete semantic
   failed-progress payload is consequently still stronger than the validator.

No runtime evidence should be retained from this freeze.

### 1.1 Prior-blocker matrix

| Prior blocker / requested seam | Static result | Qualification |
|---|---|---|
| Old `atomic_write_json(child_path, result)` test pin | **PASS** | The test now names `atomic_create_json`, matching the worker handoff. |
| Entire authored pure suite | **FAIL statically** | A different source-order `str.index` is guaranteed to raise before its assertion. |
| Full nested manifest shape/role/recomputed coordinate | **PASS** | Both worker and controller manifests route through `_validated_manifest`, `_validate_serialized_manifest`, and `_manifest_coordinate`; independent shape/digest/role mutations are authored. |
| Exact semantic retained partial | **REVISE** | Current-game rows/turns/transitions are now deep-validated; earlier completed games and their global projections remain opaque. |
| Timeout/signal/malformed-handoff checkpoint retention | **PASS at source level** | The common exception handler attempts validation and relay before temporary cleanup; valid relays are create-only and malformed bytes become bounded diagnostics. |
| Focused same-call trace/JIT source | **PASS at source level** | One authentic preset B0 lane/action calls the exact public finalist seam and checks scalar device booleans after synchronization. It remains unrun. |
| Benchmark coordinate | **PASS** | README and observed candidate both pin `benchmark.py` to `9760b75b...`. |
| Ownership, private-worker confinement, public no-clobber | **PASS** | No correction reopened the earlier source-level proofs. |
| File/callable limits | **PASS statically** | All 16 scanner-tree files are at most 1,000 lines; observed callables remain at most 100 lines. |
| Pure test authorization | **SAFE BUT KNOWN-RED** | The three files remain standard-library/pytest-only and reject subprocesses before runtime import, but execution cannot be green at this hash. |
| JIT then B0 authorization | **NO-GO** | Correct and rereview the pure test plus semantic partial gap, then pass serialized pure and focused JIT gates first. |

## 2. Frozen coordinate

Observed repository coordinate:

- branch `hgroup-ravi`;
- commit `b8cc6b2d1081167dc1232bfc49f4b9442cd52981`;
- protected convention/H-Group source and test diffs: empty.

### 2.1 Complete scanner tree

| File | SHA-256 | Lines |
|---|---|---:|
| `failure-schema.json` | `c64795e32b7abbf7f7bcef4dda17115b10133c126efd96b2260a88b1b205917b` | 43 |
| `README.md` | `757e8f3e4235cc50e006c269d49df937af576cb7533d16fdc6b1e1fb0f046bcc` | 244 |
| `result-schema.json` | `2880b217bc48639ee019bf8121797b4ca093caf36b5f191a3be6a0b9ee2fbff9` | 99 |
| `scan_legal_action_envelope.py` | `0e34fc2eb1f58a94615501b56d56bbbe0c612d24ba2721efc26d355cd72ac269` | 983 |
| `scanner_contract.py` | `3c57f1ddf6af4891f5b1dae83a446a0327878faef6c437cbf467db9326e36b7b` | 697 |
| `scanner_corpus.py` | `f482a9238bb00aeaaec9d2f9861c637da8c8a98a90e54ad250c3c41e4937eeb4` | 76 |
| `scanner_failure_validation.py` | `89bf68897b4f72a69f38c59447b75d3bf03563801db951595b4a8ae6f5b9511a` | 463 |
| `scanner_guard.py` | `a161c5dda21e78d51c1e687ce6649a2033120a45d8ac4184515f2cde77ce2c4e` | 142 |
| `scanner_records.py` | `6bcfaee6be9cc013db5c0ec09a06c51ebf1dfacb69f427bab6ac2ad6aaf71a89` | 58 |
| `scanner_supervisor.py` | `ebf8247b4bfdeb7c91a15c3fd723387d9792529bde05879051e6b058d242bd19` | 491 |
| `scanner_validation.py` | `1c0d0b88a5a8f8fdbf864b5a71430b717696392b1e3c21b2bcb6cc1fc1f754dd` | 964 |
| `schema.md` | `799ae27285ba7cfd7c1231f640f9c6015d8eae9b5a4e16a0314f17f4d2c1e0b9` | 221 |
| `test_result_validation.py` | `d6ed3a029f9babb0078e441b7e8ee9192cb6d1e22ba0a183bf93da4a11d82a57` | 692 |
| `test_same_call_state_jit.py` | `acdc957c3cdbf58ada8ec910aec4e5186645dbd1dbf2f140c247a71ac978a4ef` | 86 |
| `test_scanner_contract.py` | `fe1c70a919e3a8d446a321077ec15d0e72eb91608b1a1a061fd852ce979921e4` | 334 |
| `test_scanner_safety.py` | `e8dca74a5074a97065f116bda9539585b520671303bf090501ae0e1cf3844e08` | 397 |

The unchanged result schema, scanner, contract, corpus helper, guard, and
record helper retain the supplied prior-freeze hashes. The two newly introduced
files are included by the scanner tree inventory and therefore enter the
executable manifest coordinate.

### 2.2 Governing candidate pins

| Artifact | Observed SHA-256 |
|---|---|
| finalist `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| finalist `batch.py` | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` |
| finalist `benchmark.py` | `9760b75b87499352b4501baad5586b98e993725542d762060d44a3919fcfccb3` |

The README benchmark pin is now exact. Runtime inventory dynamically hashes the
complete finalist/component/scanner closure in addition to this narrative pin.

## 3. Deterministic pure-test failure

Severity: **blocking execution-order defect**.

The prior review identified an obsolete search for
`atomic_write_json(child_path, result)`. That exact defect is corrected at
`test_scanner_contract.py:276-278`.

The same test contains a new stale structural assumption at lines 283-286:

```text
supervisor_source.index(
    "_validated_failure_handoff(",
    supervisor_source.index("def run_controller"),
)
```

The only relevant supervisor positions are:

- `_validated_failure_handoff` definition: line 221;
- its guarded call: line 403;
- public `atomic_create_json(progress, failed)`: line 417; and
- `def run_controller`: line 453.

There is no `_validated_failure_handoff(` occurrence at or after line 453.
`str.index` must therefore raise `ValueError`, before comparing the handoff and
publication positions. This conclusion requires no test execution.

Patch-ready direction: slice or parse `_run_private_attempt` and compare the
line-403 call with the line-417 create inside that function. Avoid anchoring the
search at `run_controller`, which delegates the entire private attempt.

## 4. Nested manifest validation

**PASS at source level.**

`scanner_failure_validation.validate_failure` sends every non-null
`worker_manifest` and `controller_manifest_pre_spawn` through
`_validated_manifest` at lines 411-418. That helper requires a dictionary,
invokes `scanner_validation._validate_serialized_manifest` with the exact role,
and invokes `_manifest_coordinate`.

The serialized validator requires the exact outer key set, role, invocation,
positive timestamp, every file record, and the recomputed executable/narrative
partition. `_manifest_coordinate` reconstructs the seven hashed coordinate
fields and compares their canonical digest with `coordinate_sha256`.

The nested handoff then binds failed progress to the independently validated
controller coordinate at failure-validation lines 344-374. A checkpoint
wrapper's own controller manifest must have the same recomputed coordinate.
The authored mutations independently truncate or alter the worker manifest and
truncate, alter, or role-swap the controller manifest.

A worker pre-import manifest is intentionally not forced equal to the
controller coordinate: manifest drift is itself one worker-failure cause. That
is appropriate because this is non-positive diagnostic evidence.

## 5. Semantic partial validation

### 5.1 Current-game evidence: substantial PASS

The prior opaque `{}` acceptance is closed. `validate_json_tree` rejects
non-JSON, recursive, and over-deep structures. Coordinate validation requires
exact key sets, corpus kind, nonnegative seed/boundary, and action IDs 0--47.

For a legal-alternative checkpoint, `_validate_current_partial` now proves:

- accepted transitions form the prefix ending immediately before the current
  boundary and no earlier transition is terminal;
- every retained inspected turn is complete, ordered, unique, and agrees with
  its accepted transition;
- the current authority certificate is complete and its legal mask determines
  the exact completed-row prefix;
- every row passes the complete selected-action validator, state digests/tree
  metadata agree, and the event action is the last completed legal row; and
- current-game alternative and boundary coordinates are projections of the
  retained turns, rows, and transitions.

For an accepted-boundary checkpoint, `_validate_boundary_partial` validates
every transition, every retained turn, action counters, chronological boundary,
and the same current-game coordinate projections. Empty turn/transition and
self-referential mutations are authored.

### 5.2 Earlier completed games remain opaque: REVISE

`validate_checkpoint_semantics` lines 274-280 only requires
`completed_game_results` to be a list of nonempty dictionaries. It does not:

- invoke `_validate_game` for each completed game;
- bind their `(kind, seed)` values to the signed requested-game prefix;
- reconcile their count with `pending_game_count`;
- project their turns/transitions to the global completed coordinate lists; or
- require the current partial, if present, to name the next requested game.

Consequently a private checkpoint after one completed game can replace that
game with `{"opaque": true}`, adjust prior-game global coordinates within the
basic type/range/uniqueness rules, and still satisfy the semantic checkpoint
validator. This matters for preset-plus-maximum or multi-seed scans and can also
affect a one-game post-scan failure because `completed_game_results` is added
before the post-scan manifest check.

Two narrower current-boundary relations are also absent:

- the partial validator does not apply the complete-game check that an
  inspected turn's certificate `acting_roster_player` equals its transition's
  acceptance `acting_roster_player`; and
- an accepted-boundary checkpoint does not require all earlier transitions to
  be nonterminal and the last transition to be terminal exactly when
  `pending_action_count == 0`.

These objects are non-positive diagnostics, so the gap cannot manufacture a
positive scanner result. It nevertheless contradicts README lines 224-229 and
schema lines 209-218, which describe complete semantic validation of any
relayed private checkpoint.

Patch-ready direction: make failed-checkpoint validation spec-aware. Validate
each completed game with `_validate_game`, bind completed/current games to the
signed request order, recompute pending-game count and the complete global
coordinate projection, and reuse the complete-game turn/transition roster and
terminal-position relations. Add isolated mutations for each relationship.
Alternatively, narrow the documentation and persisted failure claims to the
current-game semantic prefix plus opaque completed-game diagnostics; the
current wording cannot pass as written.

## 6. Checkpoint relay

**PASS at source level, conditional on closing the semantic-validator scope.**

`_run_private_attempt` has one `BaseException` handler surrounding supervision,
handoff validation, and success publication. Before propagating the error out
of the `TemporaryDirectory`, it calls `_attempt_private_checkpoint_relay`.
This covers the explicit timeout, signaled/nonzero worker, and malformed child
handoff branches.

The relay:

1. reads only the authenticated private worker progress path;
2. calls the same pure progress validator;
3. binds attempt and controller manifest coordinate;
4. unwraps an already-failed private checkpoint to a nonrecursive partial;
5. creates a controller failure with all positive fields null;
6. validates the resulting failed progress; and
7. create-only publishes it at the public progress path.

Unreadable or invalid private evidence is not embedded. Only bounded
`error_type`/`error` diagnostic metadata enters the process record. The outer
failure validator recursively binds `checkpoint_failure`, public failed
progress, exact partial projection, attempt, manifest coordinate, relay flag,
and canonical public-progress digest.

The authored parametrized test constructs timeout, signal, and malformed
handoff process records and validates the retained wrapper. It calls the relay
helper directly rather than executing the full subprocess branches, so runtime
branch behavior remains unproven; the static wiring is correct.

## 7. Focused same-call JIT gate

**PASS at source level; unrun.**

`test_same_call_state_jit.py` loads the exact scanner and finalist paths, builds
the trusted preset seed-0 B0 five-player lane, selects the first canonical
preset action, initializes the finalist retained state, and constructs
`_make_same_call_executable` with MCVP disabled.

The test invokes the jitted public `evaluate_selected_action` plus private
same-call projection, synchronizes the result/detail pytree, and requires these
three values to be scalar `jnp.bool_` device results and true:

- `result_state_tree_structure_matches_private`;
- `result_state_matches_private_adoption`; and
- `same_call_projection_matches`.

The final `bool(value)` conversions occur after synchronization and outside the
jitted function. This directly exercises the tracer-safety defect that the
source-only test could not. It is intentionally one action, not legal-envelope
coverage, latency evidence, or protected parity.

## 8. Ownership, safety, and standards

No correction reopens the earlier ownership or filesystem findings:

- the candidate target remains exact-path `integrated.py` at `4decfb88...`;
- decisive JAXMARL, `llm_hanabi`, protected HSM, and finalist module owners are
  mapped to executable-manifest labels and hashes before/after the scan;
- the concrete Hanabi class owner is independently checked;
- the worker command carries only fresh child/progress paths under its signed
  temporary root and requires the inherited capability plus parent PID;
- public result/progress publication remains controller-only,
  create-without-replacement, after transactional stale quarantine; and
- repository, `.git`, candidate, protected, JAXMARL, corpus, symlink-alias, and
  post-quarantine sentinel targets remain rejected or preserved.

Physical limits pass at the frozen hashes. The largest file is
`scan_legal_action_envelope.py` at 983 lines. The largest production-like
callables remain `_run_worker` at 100 lines, `_scan_game` at 99,
`scanner_validation._validate_row` and `_validate_certificate` at 98, and the
new failure validator's `validate_failure` below 100. New helpers use
Google-style docstrings and explain the non-obvious validation/relay logic.

## 9. Safe execution order

At the current hashes, the pure files are safe but their result is statically
known-red. Do not spend a test process merely to rediscover that failure, and
do not proceed to JAX or B0.

After a new correction and independent hash freeze:

1. run only
   `test_scanner_contract.py::test_worker_and_controller_both_apply_pure_result_validator`;
2. run the focused nested-manifest, semantic-partial, and checkpoint-relay
   nodes, including new completed-game/counter/roster/terminal mutations;
3. run the three pure scanner files together in one permitted non-JAX pytest
   process;
4. because the next gate is JAX-marked, run the repository's prescribed
   `uv run python -c "import jax; print('JAX:', jax.__version__)"` check;
5. run only
   `test_same_call_state_jit.py::test_authentic_b0_same_call_jit_adopts_exact_private_state`
   in one isolated JAX pytest process;
6. freeze/recheck every scanner, candidate, corpus, Git, and environment
   coordinate with all source writers idle; and
7. only then run the supervisor-owned preset B0 diagnostic to fresh `/tmp`
   result/progress paths in its own process.

A green B0 result would remain finite-corpus, untimed, current-finalist work
evidence. It would not establish latency, memory, protected selected-action
parity, universal reachable-state coverage, or parallel JAX execution.

## 10. Disposition

Retain the nested-manifest validator, current-game semantic validation,
private-checkpoint relay architecture, benchmark pin, and focused same-call JIT
test. Correct the new deterministic source-order test defect and complete (or
honestly narrow) multi-game failed-checkpoint semantics. Until a new freeze is
independently rereviewed and its pure gates pass, do not run or cite the JIT or
B0 scanner as retained evidence.
