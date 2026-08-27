# Independent corrected-scanner rereview: integrated streaming finalist

Date: 2026-08-27 (Europe/London)

Reviewer: `/root/finalist_scanner_rereview`, independent of the scanner author

Supersedes, for the corrected hashes below, the disposition in
`integrated-streaming-finalist-scanner-review.md`. It does not replace that
review's analysis of the earlier hashes.

Execution boundary: static, read-only inspection. I did not run or import
Python, JAX, JAXMARL, pytest, the scanner, the candidate, or a benchmark. I did
not modify scanner, candidate, protected, corpus, test, or pre-existing
evidence files. This review is the only file I wrote.

## 1. Decision first

**Overall verdict: REVISE; NO-GO for a B0 run at this freeze.**

The correction materially improves the scanner and implements the source
shape of all five requested repairs. In particular, it now constructs the
private expected retained state, binds loaded authority modules to manifested
files, rejects every repository output coordinate, records the actual scalar
semantic gate, closes the backend domain, and calls a substantial pure
relational validator in both worker and controller.

It nevertheless must not be executed at the frozen hashes. The newly added
state-adoption proof is not trace-safe:

```text
scan_legal_action_envelope.py:363-366
    jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, result.state, expected_state)
    )
```

This expression is inside the function returned through `jax.jit` at line
387. In the installed JAX 0.4.33 source, `jax.tree_util.tree_all` delegates to
Python `all(tree_leaves(...))`. Its leaves here are scalar JAX tracers produced
by `jnp.array_equal`; Python `all` requests their host Boolean value during
tracing. Because the result and expected state have the same static pytree
structure, the branch containing this expression is the branch that will be
traced. The first scanner compilation should therefore fail with tracer
Boolean conversion rather than produce a B0 result.

This is a source-level causal finding, not a runtime observation. No JAX code
was run to establish it.

Two protocol corrections are also incomplete relative to the literal prior
review requirements:

1. the capability proves possession of values authored by the invoking
   parent, but it does not prove that parent is `scanner_supervisor`; a direct
   parent can mint the capability/spec/PID tuple and reach an external progress
   write; and
2. the success path is strongly revalidated, but the controller does not
   revalidate a worker-failure child or the full failed progress payload before
   embedding their reduced metadata in its own failure envelope.

Neither protocol seam can turn a supervised semantic failure into positive
evidence, and repository/JAXMARL/corpus paths are now protected. They still
mean the stated direct-worker and worker/controller failure-validation
contracts are not fully established.

### 1.1 Correction matrix

| Prior blocker | Static rereview | Qualification |
|---|---|---|
| Exact public/private retained-state adoption equality | **REVISE** | The intended exact comparison is present, including pytree structure and leaves, but its device conjunction is not JIT-trace-safe. |
| Imported owner and full manifest binding | **PASS** | Decisive owners and every loaded JAXMARL/`llm_hanabi`/H-Group module with a file owner are checked against the executable manifest before and after scanning. |
| Capability/path/repository/JAXMARL/quarantine safety | **PASS for protected paths; REVISE for literal direct-worker exclusion** | The whole repository, JAXMARL package, corpora, manifest inputs, aliases, and transactional stale moves are covered. A caller can still self-issue the private capability and select an external progress target. |
| Actual scalar gate and closed backend IDs | **PASS** | The serialized flag is the scalar `semantic_valid`; valid IDs are exactly 0/1/2, invalid is exactly -1, names and exhaustive counts are checked. |
| Strict spec/result/progress/failure recomputation at worker and controller | **PASS on the positive path; REVISE on failure handoff** | Signed spec, result, completed progress, manifests, ownership, games, transitions, and summary are recomputed twice. Nested worker failure and full failed progress are not revalidated by the controller. |
| Machine-readable schema and authored tests | **PASS with gaps** | Versioned result/failure schemas and broad pure mutation tests exist. They remain unexecuted and no test traces the new same-call JIT or forges an otherwise valid direct-worker capability. |
| File/callable limits | **PASS statically** | Largest file is 979 lines; largest callable is exactly 100 physical lines. |
| B0 positive-evidence run | **NO-GO** | The trace-time Boolean reduction must be corrected and rereviewed first. |

## 2. Frozen review coordinate

The observed repository coordinate was branch `hgroup-ravi`, commit
`b8cc6b2d1081167dc1232bfc49f4b9442cd52981`. The research tree is untracked,
so the hashes below, not the commit alone, identify this review.

### 2.1 Corrected scanner freeze

| File | SHA-256 | Lines |
|---|---|---:|
| `failure-schema.json` | `18f9ad867259a864210eb605ae52c37ecbfbc5aa2192a4de73505e71a3607289` | 40 |
| `README.md` | `5a3b286bf9ec85196be1c0030a1fbf12376c6a37b41c83f250de4a5b5f8c6a82` | 213 |
| `result-schema.json` | `2880b217bc48639ee019bf8121797b4ca093caf36b5f191a3be6a0b9ee2fbff9` | 99 |
| `scan_legal_action_envelope.py` | `7f4a1f21724e37cd29b593d1e6e8dc59076a8f574dba695dcc9191570d0a7337` | 979 |
| `scanner_contract.py` | `035cd296bef7c386624d4296d5491bf46241f0dc22a51895482216655c888e47` | 680 |
| `scanner_corpus.py` | `f482a9238bb00aeaaec9d2f9861c637da8c8a98a90e54ad250c3c41e4937eeb4` | 76 |
| `scanner_guard.py` | `05f4382d99a50f3c49c3772ad40e0a6f3e49db45057f4898a397b015abb4af85` | 140 |
| `scanner_records.py` | `6bcfaee6be9cc013db5c0ec09a06c51ebf1dfacb69f427bab6ac2ad6aaf71a89` | 58 |
| `scanner_supervisor.py` | `362a1a72a99d00748df0ca3a0fb66aa218fb4f95cf53b16a70efe418a8a2a80b` | 328 |
| `scanner_validation.py` | `ca47e87eaa559b722edbaea36721c50621db5b1fc9f7a4b6d826b969d68aa8a6` | 928 |
| `schema.md` | `1e504cf5f4d499be9c36eac4a94e35e03aa1a4a1097aafe5153bb69a2cdee3cc` | 200 |
| `test_result_validation.py` | `4a4f6db1077a14644aeb378a66cc6281a043daeec699af1c0c6e8f324f0b9e80` | 528 |
| `test_scanner_contract.py` | `75b86b3996372332a48c27967974970621a05d5fc08a77b0249381d379742237` | 317 |
| `test_scanner_safety.py` | `332cf7c76a447957fa207945d8a84dbdd81aad39c2554782fde170b1b6996d7a` | 323 |

All hashes were recomputed twice during inspection and matched the author
freeze supplied for rereview.

### 2.2 Governing comparison and runtime sources

| Artifact | SHA-256 |
|---|---|
| prior scanner review | `ad00841c34b2fa92b7681e148b02a51501d07cd47341feb6b966354d0accbace` |
| finalist `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| finalist `batch.py` | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` |
| finalist `test_integrated.py` | `29453fde810c0937eb806ca56d9a648bb7e4eab26a7fc060dbff168dbb97c0c3` |
| finalist `test_batch.py` | `d30f3fe9c40c0d9f049f6e8ff796e0690e966a2f1c04bbfcb231afb1761b3203` |
| installed JAX `_src/tree_util.py` | `bb4074545412bf6e77cbe99ae886e8ae260bfecee5abfc939598ef903f89efc1` |

The protected H-Group source/test diff was empty at review. No protected file
was changed by this rereview.

## 3. Retained-state adoption correction

### 3.1 Intended semantic repair: source-level PASS

The same compiled call now reconstructs the private chronology and fold, then
computes:

```text
expected_state = integrated._adopt_state(
    fold.valid_input, chronology.state, state
)
```

It separately derives static pytree-structure equality and intended exact leaf
equality. `_projection_matches` includes `state_matches`, and the serialized
row carries both
`result_state_tree_structure_matches_private` and
`result_state_matches_private_adoption`. Both are members of `STAGE_FLAGS`, so
`summarize_games` cannot make a positive result when either is false.

The host-side alternative-state comparison remains a second, independent
invariant. `_tree_digest` and `_tree_metadata` now include pytree structure,
paths, dtype, shape, and bytes rather than only unlabelled leaves. The pure
validator requires both private-state flags true, checks invalid rows preserve
the incoming digest, and requires all alternative digests and tree metadata to
agree.

This closes the semantic omission identified in the first review at the level
of intended algebra.

### 3.2 Traceability defect: blocking FAIL

`_make_same_call_executable.evaluate` is passed to `jax.jit`. Its exact state
comparison calls `jax.tree_util.tree_all` on tracer leaves. The installed JAX
source at `_src/tree_util.py:450-452` defines that helper by applying Python
`all` to flattened leaves. Python Boolean reduction is not a JAX primitive and
cannot consume abstract scalar tracers during `jit` tracing.

The later host helper `_tree_equal` also uses `tree_all`, but that use is after
synchronization on concrete arrays and is not the blocker. The defect is the
use at scanner lines 363--366 inside `evaluate`.

Patch-ready correction: flatten the equality tree and combine it with JAX
array operations, for example a `jnp.logical_and` tree reduction initialized
with a scalar `jnp.asarray(True)`, or `jnp.all(jnp.stack(...))` over the static
leaf list. Do not use Python `all`, `bool`, or `tree_all` on tracer leaves.

Required new test: construct a minimal authentic lane/state and trace or JIT
the same-call executable once, asserting both state flags are device Booleans
and true. The current source-string test cannot detect trace-host conversion.

## 4. Imported-module and manifest ownership

**Static verdict: PASS, with the bootstrap qualification already documented by
the scanner.**

The correction adds a meaningful ownership chain:

- `manifest_inventory` includes scanner Python/JSON, all finalist/component
  Python/JSON, protected H-Group Python/JSON, selected repository contracts,
  consumed corpora, every installed JAXMARL Python/decisive distribution file,
  and Python resolution files;
- the coordinate binds ordered `sys.path`, meta-path finder identities,
  site/user-site state, relevant Python environment flags, `.pth` inputs, and
  same-stem editable-loader sources;
- `expected_module_owners` pins the exact finalist, JAXMARL package/registration
  and Hanabi owners, `llm_hanabi` seed owners, protected profiler transition
  owners, replay, limits, plan compilation, and vocabulary;
- after import, `imported_module_owners` enumerates every loaded module under
  the JAXMARL, `llm_hanabi`, and H-Group prefixes plus the finalist, requires
  each file and hash in the executable manifest, and requires every decisive
  name at its expected label;
- `verify_environment_class_owner` independently pins the concrete
  `HanabiEnv` class owner; and
- owner maps are collected before and after scanning, digested, structurally
  revalidated, and required not to lose or change any pre-scan owner.

The worker still checks the controller manifest before runtime imports, and
the controller rechecks coordinate equality after the worker and before final
replacement. This repairs the earlier unused-inventory problem: a shadow
JAXMARL or `llm_hanabi` package can no longer execute while the result merely
reports hashes for the real package.

Residual qualification: arbitrary helper modules executed by a `.pth` file
are not recursively inventoried unless they are the same-stem paired source or
fall under an owned runtime prefix. In this environment the editable source
path is directly bound and the decisive imported owners are checked. As the
README acknowledges, the Python bootstrap is not an immutable-launcher
attestation. This residual does not reopen the earlier decisive module-owner
finding.

## 5. Output, worker, and quarantine safety

### 5.1 Protected path correction: PASS

`forbidden_output_roots` now rejects the entire repository, including `.git`
and unrelated paths, plus the installed JAXMARL package root. Exact manifest
inputs and corpora are also rejected. Validation resolves nonexistent parent
aliases and rejects file symlinks/non-regular targets.

The public controller validates both result and progress paths before stale
handling. `quarantine_existing_many` rejects aliases and uses a reverse-order
rollback if a later move fails. The worker validates its signed spec, child,
progress, corpus distinctness, temp-root placement, and public path policy
before setting `safe_writes=True`. Consequently the earlier ability to point a
plain `--worker` invocation at scanner, candidate, protected, corpus, or `.git`
bytes is closed.

### 5.2 Direct-worker authentication: partial

The one-use pipe prevents an ordinary invocation with an absent or invalid file
descriptor, and the authored tests establish that case. It is not an
unforgeable supervisor identity:

- the expected capability digest is supplied by the caller in the caller's
  spec;
- the expected parent PID is also supplied by that spec;
- the expected spec digest and private paths are supplied on the caller's
  command line; and
- a prefixed temporary directory is accepted based on its name/location, not
  on an OS object owned exclusively by `scanner_supervisor`.

A direct parent can therefore create a pipe, place matching bytes in it, write
the matching spec, and declare its own PID. Authentication then succeeds and
`safe_writes` becomes true. It need not know a valid executable-manifest digest:
the subsequent manifest mismatch enters `_worker_failure`, which writes the
child and the externally selected progress path.

Repository, JAXMARL, and corpus guards still constrain those paths, so this is
not the original source-overwrite vulnerability. It does contradict the
stronger claim that an unauthenticated or unsupervised direct worker cannot
open any output path, and it permits replacement of an arbitrary otherwise
allowed external `.json` progress target without the controller's quarantine.

Patch-ready correction: keep every worker-owned write, including raw progress,
inside the supervisor-created private directory and have the supervisor relay
validated checkpoints to the public progress path. Then a self-issued worker
can affect only the directory it created, while only the controller performs
external quarantine/replacement. Add a test that supplies an internally
consistent pipe capability, parent PID, spec digest, and temp layout but a
deliberately wrong manifest digest; an existing external progress sentinel
must remain byte-identical.

## 6. Scalar semantic gate and backend closure

**Static verdict: PASS.**

The same-call audit serializes `semantic_valid` itself as
`license_semantic_gate_valid`; the earlier vacuous rowwise expression is gone.
The flag is a positive stage gate, and the pure validator explicitly requires
a false scalar gate to make both the program and final row invalid.

The contract now declares exactly:

```text
-1 unsupported, 0 scalar, 1 axis_stream, 2 pair
```

`_result_row`, `summarize_games`, and `_validate_backend` all enforce that an
invalid row uses only -1 and a valid row only 0/1/2. Names must match IDs, and
categorical backend counts must sum to every valid row. Unknown valid backend
3 can no longer disappear from the totals. Only valid rows enter work maxima.

The authored pure tests include the false scalar-gate case, unknown ID,
misnamed backend, all three supported IDs, and exhaustive count. They were not
run during this review.

## 7. Relational result, progress, and failure validation

### 7.1 Positive result path: PASS

The correction is substantially stronger than the prior freeze. A standard-
library validator now independently reconstructs:

- signed attempt, game, corpus, profile, boundary, and worker-protocol shape;
- manifest executable/narrative partitions and coordinate digests;
- imported module maps and concrete environment-class ownership;
- raw/validator legal IDs, numeric order, uniqueness, counts, accepted row,
  exact prefix, observer coordinate, NOOP exclusion, and topology;
- selected-action row types, state flags, backend closure, fail-closed bits,
  and public/private work-count relations;
- every accepted transition, contiguous pre/post counters, archived corpus
  action, actor agreement, and terminal position;
- requested/observed boundaries, full action count, complete dual terminal
  owners, and final archive/state/authority/RNG digest presence; and
- the complete summary and success/failure status from raw game rows.

The worker calls `validate_worker_result` before child handoff and validates
completed progress before its final progress replacement. The controller calls
the same result validator and completed-progress validator before publishing.
Stale summaries, wrong attempts, owner substitutions, missing/duplicate legal
IDs, transition gaps, false terminal positions, wrong corpus digests, state
flags, unknown backends, and manifest-field tampering are covered by authored
synthetic mutations.

### 7.2 Failure handoff: partial

Worker and controller each validate the failure envelope they themselves
construct, and every failure envelope fixes `positive_evidence`,
`valid_row_maxima`, `summary`, and `games` to null. This is fail-closed.

On a nonzero worker exit, however, `run_controller` parses `child_path` and
stores it as `process["worker_failure"]` without calling `validate_failure` on
that nested object. `_progress_record` likewise reads only status and hash; it
does not call `validate_progress` on the failed checkpoint. The outer
controller failure is validated, but its nested worker-failure and failed
progress provenance are not recomputed.

This cannot create a positive result, so it is not the B0 trace blocker. It is
still weaker than the stated requirement that failure/progress schemas be
strictly re-established by both worker and controller. The controller should
validate any present worker-failure child, validate any readable failed
progress checkpoint, bind both attempts/manifests to its request, and record a
separate malformed-child diagnostic if either is invalid.

Two smaller relational hardening opportunities remain:

- preset `game_seed` is checked only as a nonnegative integer, not recomputed
  from the protected preset run-seed plus game index; and
- the pure validator checks the signed corpus label and result/spec hash, but
  does not explicitly equate the signed corpus size/hash with the matching
  executable-manifest file record.

The frozen worker constructs both correctly and post-scan manifest checking
prevents persistent drift. Adding these relations would make the serialized
certificate more independently self-authenticating.

## 8. Schemas, tests, limits, and static drift

The result and failure JSON Schemas are well-formed by static inspection and
are included in the executable manifest. `schema.md` correctly distinguishes
outer JSON shape from stronger relational checks. The final public result may
add the schema-declared `supervisor` field only after the raw worker result has
passed its exact-key validation.

Authored coverage is broad, but every test remains unexecuted at this freeze.
The most important missing case is a JAX trace/compile test for
`_make_same_call_executable`; the source-only adoption test is why the
`tree_all` defect escaped. The direct-worker tests use `--supervisor-fd -1`
and do not test a self-issued valid capability. Controller failure tests check
null maxima but do not corrupt the nested worker-failure or failed progress
payload.

Static physical limits pass:

- largest file: `scan_legal_action_envelope.py`, 979 lines;
- largest callable: `_run_worker`, lines 816--915, exactly 100 physical lines;
- `_scan_game`, lines 655--753, 99 physical lines;
- `_validate_certificate`, lines 207--304, 98 physical lines;
- `_validate_row`, lines 108--204, 97 physical lines; and
- `run_controller`, lines 232--328, 97 physical lines.

Every other callable is smaller. The scanner hashes remained unchanged across
two hash passes during this inspection. The protected H-Group source/test diff
was empty.

## 9. Minimum correction and execution order

Do not invoke the frozen scanner, even as a debugging B0 run. The first safe
sequence is:

1. replace the jitted `tree_all` with a JAX-native scalar conjunction;
2. add a focused trace/JIT test that exercises both state-equality flags;
3. make worker progress private to the supervisor handoff, or otherwise close
   the self-issued direct-worker external-progress path;
4. have the controller revalidate a worker-failure child and full failed
   progress record before embedding them;
5. run the three pure/static scanner test files in one permitted pytest
   process;
6. run only the new smallest same-call JIT test in one JAX process;
7. independently statically rereview the resulting hashes; and
8. only then run the supervisor-owned preset B0 scan to a fresh external
   `/tmp` result while all source writers are idle.

A passing corrected B0 scan would be retainable only as the scanner's stated
finite-corpus, untimed current-finalist work sample. It would not establish
protected selected-action parity, latency, memory, universal reachable-state
coverage, or parallel JAX execution.

## 10. Disposition

Retain the corrected architecture and relational validator. The earlier state,
module-owner, repository-path, scalar-gate, backend, and positive-result
omissions have credible source-level repairs. Do not retain or cite an output
from this freeze: the state proof cannot currently pass JIT tracing, the direct
worker is not literally supervisor-exclusive, and failure handoff validation
is not yet symmetric. Correct those seams and rereview before B0 execution.
