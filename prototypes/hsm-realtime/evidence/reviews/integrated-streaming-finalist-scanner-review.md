# Independent static review: current-finalist legal-action scanner

Date: 2026-08-27 (Europe/London)

Reviewer: `/root/finalist_scanner_review`, independent of the scanner author

Review target:
`prototypes/hsm-realtime/validation/integrated-streaming-finalist/`

Execution boundary: static, read-only inspection. I did not run or import
Python, JAX, JAXMARL, pytest, the scanner, a candidate executable, or a
benchmark. I did not modify the scanner, candidate, protected source, corpus,
test, or existing evidence. This review is the only file I wrote.

## 1. Decision first

**Overall verdict: REVISE before the first positive-evidence run.**

The redesign closes the predecessor scanner's principal structural defects:
it targets the exact scalar finalist, traverses the exact authority-legal
non-NOOP set, executes the complete selected seam for every inspected
alternative, partitions invalid diagnostics from valid maxima, replays every
declared-complete game through terminal, and places a standard-library
controller manifest before the worker's JAX/candidate imports. Those are real
improvements and most are source-level PASSes at the frozen coordinate.

Five remaining seams prevent a positive output from being self-authenticating:

1. the public/private equality certificate omits the retained-state adoption
   result, so identical but wrong outgoing state can pass;
2. manifested repository/JAXMARL paths are not proven to own the modules that
   Python actually imports;
3. the private `--worker` interface bypasses all output-path validation and can
   atomically overwrite a source/corpus path, while the public allowlist also
   leaves `.git` and unrelated repository paths writable;
4. `gate_valid` is not the scalar semantic gate actually consumed, and an
   unknown valid backend can disappear from counts without failing status; and
5. the pure summary/schema validator does not independently re-establish its
   legal-set, row-count, backend, selected-row, transition, and terminal
   invariants.

The minimum safe disposition is therefore **NO-GO for retaining B0 output as
positive scanner evidence at these hashes**. A supervisor-only `/tmp` run
with trusted environment/module resolution would still be a debugging
diagnostic, but it should not be promoted around the five defects above.

### 1.1 Criterion matrix

| Requested criterion | Static result | Qualification |
|---|---|---|
| Exact current-finalist target | **PASS** | Exact `integrated.py` path and hash are checked before runtime import. |
| Authority/all-legal traversal | **PASS** | Conditional on the protected/JAXMARL modules actually being the manifested modules. IDs 0--47 are bidirectionally matched; 48 is rejected. |
| Unchanged-boundary counterfactual method | **PASS** | Every alternative uses identical lane/state; only the corpus action advances. |
| Complete scalar seam per alternative | **PASS** | Public `evaluate_selected_action` is called, not compile-only work. |
| Public/private non-state equality | **PASS** | Every frozen non-state `IntegratedSelectedResult` field is compared. |
| Public/private state equality | **REVISE** | Public state is hashed and cross-action-compared, but never compared with the private expected adoption. |
| Valid-only maxima | **PASS** | Invalid rows cannot compete in `valid_row_maxima`. |
| Backend handling | **REVISE** | Invalid `-1` is enforced; valid unknown IDs are not rejected or counted. |
| Complete corpus/terminal lifecycle | **PASS** | All actions execute; terminal owner agreement and final terminal transition are required. |
| Pre-runtime-import controller/worker manifest | **PASS** | The worker checks the controller digest before importing JAX/protected/candidate code. |
| Executed-module ownership | **REVISE** | Protected and JAXMARL imports are not checked against the inventoried paths. |
| Transitive file/corpus/Git provenance | **PASS with ownership qualification** | The declared closure is broad and pre/post checked; module resolution remains unbound. |
| Atomic progress/stale-result handling | **PASS with schema corrections** | Writes replace atomically and stale outputs are quarantined; some progress labels and early failures are inconsistent. |
| Output/path safety | **REVISE** | Direct worker bypass and repository-wide holes remain. |
| Schema/tests | **REVISE** | Useful pure negative tests exist, but positive/self-validation, state, ownership, backend, and path-bypass cases are absent. |
| File/callable limits | **PASS statically** | Largest file is 930 lines; largest top-level callable is 97 lines. |

## 2. Frozen review coordinate

The repository coordinate observed at review was branch `hgroup-ravi`, commit
`b8cc6b2d1081167dc1232bfc49f4b9442cd52981`. The research tree is untracked,
so these file hashes, not the commit alone, identify the review target.

### 2.1 Scanner files

| File | SHA-256 | Lines |
|---|---|---:|
| `README.md` | `791cedcaba56628098b74250f40bbbaaebb0e42171d089821c38b59c7cde878d` | 161 |
| `scan_legal_action_envelope.py` | `c58bcddeaad0a342725f27bf74d02814910ab098dbe3c860acc62b801a796da9` | 930 |
| `scanner_contract.py` | `4ab35e45335d5699a15146d0f5b7c4a93279c3789392a1df5f885e9310bc4c4d` | 501 |
| `scanner_supervisor.py` | `2703d4c0844aff3e3663632865a0c8cc21ea53ff2b86f4835321da98d32983d9` | 261 |
| `schema.md` | `e97de58ec412389c140bf4cf28a7086232f26541c8151052024e67ba85c1e727` | 145 |
| `test_scanner_contract.py` | `9d9fa1321027a52b7d980ad20fd258e8664e36196bc5f5819fed89c1cf078456` | 256 |

### 2.2 Governing sources and inputs

| Artifact | SHA-256 |
|---|---|
| finalist `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| finalist validation-gap review | `b68102392212208047fbfa3c5f1fd1c15b68a01ba990de66b633f277d81a0d00` |
| predecessor scanner review | `9d943d14cef1b359c24d7d7788efcde0b109d06e854368ebaaa99701910911fb` |
| integrated adversarial plan | `9db52dcb384c93582d339aedaf0586039897a31bc169049dced57bfb68b5ae2e` |
| runtime complexity audit | `ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c` |
| protected `profiler/preset.py` | `27be6f997d997979c6dfc78aad0873dda355d5a7f7234c7058c4bb7c39e522ae` |
| protected `profiler/transition.py` | `4be34ee28e43c4759f23244fd067d81850b72660fa0a0db968deb06d67122283` |
| protected preset corpus | `126ffa770c0c5e4435bbde3faf94fb1188236d5cc577ab21732d76d29bf03e3e` |
| maximum-history corpus | `f0a64496c6a22a2f9181db8636e0f9e4126dd326e7986bf08ecd516475b569e1` |
| installed JAXMARL `__init__.py` | `48f7dd430a8154ef72331852af204bfd320619c1f6621786ee937e8fe825b758` |
| installed JAXMARL `registration.py` | `5c883cf377ae69a656ae3b0034ea7a537446f8918ffa4a3bc0ac7d552744573c` |
| installed JAXMARL `hanabi.py` | `1114b0e209478ebdc7207c17c443fa72b5823f90aa75311ea47ff1c73453577d` |
| installed JAXMARL `hanabi_game.py` | `e6cafc72c1568a98d1a49629d351dca5b06fdeeb71b49c6dfde89c9ad574e4cd` |

I separately recomputed all 18 component hashes named in the finalist's
`_EXPECTED_HASHES`; every file exactly matched the pin in `integrated.py`
lines 84--102. Thus no direct/transitive pin drift was present at review.

## 3. Exact target, authority set, and trajectory

### 3.1 Finalist target: PASS

The worker's only candidate entry path is
`candidates/integrated-streaming-finalist/integrated.py` (scanner lines
24--26 and 130--134). The standard-library contract rejects any scalar target
whose SHA-256 differs from `4decfb...` before spawn. The loaded candidate also
checks its exact module path, and its own import-time pin set binds the 18
decisive component files.

At each inspected alternative, scanner lines 207--295 call the public scalar
`integrated.evaluate_selected_action` and then reconstruct the retained
chronology, accepted history, direct ONTIC context, streaming Mistaken fixed
point, disabled-Source current plan, fast rectangle program, and final fold.
This is the complete finalist composition, not the predecessor integration and
not the old compile-only envelope.

### 3.2 Exact authority-legal set: PASS under module ownership

For one active standard five-player boundary, scanner lines 300--376 derive:

```text
raw set = every true bit of acting_legal_actions(...)[0:48]
validator set = every ID in 0..47 for which all protected acceptance premises hold
```

The certificate requires equality of those two sets. It also requires:

- five players, four-card hands, and a raw 49-position authority axis;
- exactly one physical actor equal to the archive actor;
- a complete Seat Order permutation and equal acting Roster Player;
- authority turn equal to archive transition count and inspected boundary;
- authority and archive both nonterminal;
- acting-row NOOP 48 false; and
- the complete raw and validator masks retained in the result.

This proves, for the actual protected authority coordinate:

- missed legal non-NOOP actions: **none**;
- added illegal actions: **none**; and
- omitted action: **ID 48 only, correctly omitted**.

Ascending Canonical Action ID order is explicitly labelled. MCVP is a static
semantic profile and correctly does not alter authority legality.

### 3.3 Counterfactual isolation and canonical advancement: PASS

Scanner lines 437--502 invoke every legal alternative from the same incoming
lane and retained state. They do not step authority or replay. After all
alternatives, lines 514--534 accept only the corpus action through protected
`accept_transition`; candidate state is returned to the caller only after
`chosen.valid_input`, `accepted`, and `archive_consistent` all hold.

The chosen transition therefore remains the sole canonical trajectory. The
scanner correctly does not branch successor games for mutually exclusive
current actions. Exact leafwise equality among alternative outgoing states is
also required, which is the correct action-independence invariant for this
pre-transition retained chronology state.

## 4. Complete corpus and terminal behavior

**Static verdict: PASS.**

`--inspect-boundaries` only changes the boundaries at which all alternatives
are enumerated; it never truncates replay. `_scan_game` executes every corpus
action, authenticates the legal set before each action, evaluates the selected
candidate even at uninspected boundaries, and retains every protected
accepted-transition field.

Preset input outside the checkout must match the complete protected corpus
file byte-for-byte. Maximum-history input must carry and reproduce the exact
72-action/B71/terminal certificate. Runtime completion additionally requires:

- final archive count equal to the full action-list length;
- authority terminal true;
- archive terminal true;
- terminal owner agreement; and
- `returned_episode` on the final accepted transition.

An early terminal with a remaining suffix fails at the next active-boundary
certificate. A nonterminal end fails completion. The scanner therefore fixes
the predecessor's early-ending preset hole and never scans B72.

Two evidence-strengthening fields are still worth adding: the final authority
state digest and RNG digest. The current final record (scanner lines 698--715)
retains archive/state digests but not those two owners. This is not an
action-set defect, but it weakens independent reproduction of the final owner
coordinate.

## 5. Valid-row maxima and backend routing

### 5.1 Supported maxima: PASS

`summarize_games` partitions rows by public `valid_input`. Invalid rows must
carry backend `-1`. Only the valid partition enters every work maximum; raw
invalid rectangle/scan diagnostics remain separate. Backend is categorical,
not incorrectly maximized numerically. Missing boundaries, invalid rows,
failed stage flags, bad authority certificates, changed inputs, unequal
alternative states, or incomplete games all prevent positive status.

This closes the predecessor overflow/truncated-scan defect.

### 5.2 Unknown valid backend: REVISE

Contract lines 449--452 count only IDs 0, 1, and 2, but positive status at
lines 439--448 never requires every valid row to use one of them. A malformed
valid row with backend 3 can receive positive status while disappearing from
all `valid_backend_counts`. The frozen fold source currently emits only the
three documented IDs, so this is a schema/authentication defect rather than an
observed candidate route.

Patch-ready correction:

1. derive or explicitly pin `BACKEND_SCALAR`, `BACKEND_AXIS_STREAM`, and
   `BACKEND_PAIR` alongside `BACKEND_UNSUPPORTED`;
2. reject any invalid row not equal to `-1` and any valid row outside the
   exact supported set;
3. require `sum(valid_backend_counts.values()) == valid_action_count`; and
4. serialize a named backend as well as its numeric ID.

Minimum pure test: one otherwise-positive valid row with backend 3 must raise
or produce failed status, while valid rows 0/1/2 must each be counted exactly
once.

## 6. Blocking revision findings

### 6.1 Public/private equality omits state adoption

Severity: **blocking semantic-evidence defect**.

Scanner lines 253--273 compare all 19 non-state public result fields with the
private recomputation. `result.state` is excluded. `_result_row` only stores a
digest (line 413), and `_inspect_boundary` only proves that all alternatives
return the same state (line 480).

Those checks cannot distinguish the correct action-independent candidate state
from an identically wrong state. For example, a public seam that always
returns the incoming state can pass every alternative-state check; later
calls may silently full-rebuild and still finish the game. This is precisely
the state-adoption gap identified by the finalist validation review.

Patch-ready correction inside the same compiled audit call:

```text
expected_state = integrated._adopt_state(
    fold.valid_input, chronology.state, incoming_state
)
state_matches = exact pytree-structure and leaf equality(
    result.state, expected_state
)
same_call_projection_matches &= state_matches
```

Expose `result_state_matches_private_adoption` as its own stage flag. Keep the
cross-action equality check as a second, independent invariant. Also include
pytree structure/path metadata in `_tree_digest`; its current digest encodes
only leaf dtype, shape, and bytes.

Minimum tests:

1. a valid B0 row must equal the private `chronology.state` leaf-for-leaf;
2. an injected public result that returns previous state while all
   alternatives agree must fail the new flag and positive summary; and
3. an invalid injected fold must return the previous state exactly and still
   fail positive status for invalidity.

### 6.2 The manifested files are not proven to own runtime imports

Severity: **blocking provenance/source-ownership defect**.

The controller does hash an unusually broad closure: scanner Python,
finalist/component Python, protected HSM Python/JSON, consumed corpora,
repository contracts, and every installed JAXMARL Python file plus decisive
distribution metadata. The worker verifies that digest before lines 821--823
import JAX and build the executable. Persistent pre/post source drift is
therefore caught.

However, `_load_worker_runtime` imports `jaxmarl`, `llm_hanabi`, and protected
`obl` symbols by module name (scanner lines 114--128). Only the dynamically
loaded finalist gets an exact `__file__` assertion (lines 130--134).
`jaxmarl_inventory()` locates one installed distribution, but the worker never
proves that `import jaxmarl` resolved to that distribution. Likewise, the
manifest hashes repository `src/obl` and `src/llm_hanabi`, but the worker never
proves those imported modules came from those paths.

The current environment uses an editable-path file
`.venv/lib/python3.11/site-packages/_editable_impl_llm_hanabi.pth` (SHA-256
`e682745292817bc0b73033c34e9189d9ffe46fc50fddfbd771382f452aa04274`)
to add repository `src`; that resolution owner is not inventoried. `PYTHONPATH`,
`sys.path`, `PYTHONNOUSERSITE`, `sitecustomize`, and `usercustomize` are also
not recorded. A shadow package can therefore execute while the result carries
hashes for unused repository/distribution files.

Patch-ready correction:

1. import the decisive modules as modules, not only symbols, and verify each
   resolved `__file__` against an exact path already in the controller
   manifest;
2. require the imported `jaxmarl.__file__`, `registration.py`, Hanabi class
   owner, `llm_hanabi.game_seed`, and every protected authority/replay module
   to lie under their expected manifested roots;
3. record the resolved imported-module map and hash it again after scan;
4. include ordered `sys.path`, `PYTHONPATH`, user-site enablement, editable
   `.pth` files, and loaded customization modules in the executable
   coordinate; and
5. fail before compilation on any unmanifested or differently owned module.

Minimum tests:

1. prepend a temporary shadow `llm_hanabi` package and require pre-runtime
   ownership rejection;
2. prepend a temporary shadow `jaxmarl` package while the real distribution
   metadata remains installed and require rejection; and
3. on the real repo/venv coordinate, require every recorded decisive module
   path to be present with the same hash in `executable_files`.

These tests can run in disposable subprocesses without executing the semantic
scanner after module ownership is checked.

### 6.3 Private worker bypasses output safety

Severity: **blocking destructive-path defect**.

The supervisor validates and quarantines the public output/progress paths.
The same script also exposes `--worker` directly at lines 907--918. Its private
arguments accept arbitrary `--child-result` and `--progress` paths, and
`_run_worker` never calls `validate_output_path` for either. Any early worker
failure calls `_worker_failure`, whose atomic replacements at lines 758--759
can overwrite those arbitrary targets. A correct manifest digest is not
needed to reach that failure writer.

Separately, the public forbidden roots in contract lines 315--331 omit
`REPO/.git` and most of the repository outside selected source roots. A new
`docs/reference/result.json`, `.git/result.json`, or other unrelated repo path
passes validation. The README already recommends `/tmp`, so broad repo writes
are unnecessary.

Patch-ready correction:

1. validate worker `child_path` and `progress_path` before the first write;
2. require them distinct from each other, the spec, every manifest input, and
   every corpus;
3. require the child handoff to be the supervisor-created temp directory and
   require progress to equal the supervisor-validated path carried in the
   signed spec;
4. reject the entire repository (including `.git`) for runtime outputs, or
   define one explicit ignored raw-result allowlist; and
5. make a direct unsupervised `--worker` invocation fail before opening any
   output path.

Minimum tests:

1. direct worker with child/progress equal to scanner, protected, corpus, and
   `.git` targets must leave every target byte-identical;
2. nonexistent paths under every forbidden root must be rejected;
3. child and progress aliases must be rejected; and
4. the supervisor-created temp child plus external validated progress path
   must be accepted.

The controller's `_spec` and `_validated_paths` also execute before the
`try` in `run_controller` (supervisor lines 189--202). That is reasonable for
an invalid forbidden output, which must not be written, but it contradicts the
blanket documentation claim that every exception produces a structured
failure. Narrow the claim or add a safe preflight failure channel. Also make
the two-file quarantine transactional enough that failure moving the second
file cannot silently strand the first without a controller record.

### 6.4 `gate_valid` does not report the consumed semantic gate

Severity: **blocking diagnostic-field defect; final invalidity still fails
closed**.

The finalist classifier's `_license_semantic_gate` returns an enabled row
vector and one scalar `fragment_valid`. `_LicenseGates.valid_input` receives
that scalar. Scanner line 282 instead records:

```text
all(~enabled | semantic_valid)
```

When `semantic_valid` is false and every row is disabled, the recorded
`gate_valid` is true even though the program consumed a false gate. The final
program remains invalid, so this cannot create a positive valid row, but it
misidentifies the failed owner and corrupts stage-failure counts.

Patch-ready correction: serialize the scalar `semantic_valid` directly as
`license_semantic_gate_valid`. If rowwise support is useful, record it under a
different descriptive name; do not substitute it for the scalar gate.

Minimum pure/private test: construct a false scalar semantic gate with no
enabled rows and require the gate field false, program invalid, backend `-1`,
and the exact named stage failure.

### 6.5 Summary is not a strict result-schema validator

Severity: **evidence-integrity revision**.

`summarize_games` trusts the worker's construction instead of independently
checking the emitted certificate relationships. It does not verify, for
example:

- alternative IDs equal the true raw/validator-mask IDs exactly once;
- `legal_action_count == len(alternatives)`;
- the accepted action has exactly one alternative row;
- every row coordinate equals its enclosing turn/certificate;
- backend counts cover every valid row;
- transition boundaries/counts are contiguous and match the corpus action;
- the last acceptance is terminal and completion counts match the action
  digest; or
- the result attempt/profile/corpus identities match the signed spec.

The current construction source appears to maintain these relationships, but
a machine-readable positive artifact should validate them before status and
again in the standard-library controller before persistence. Otherwise a
future loop/schema edit can silently omit a row while the summary still says
positive.

Patch-ready correction: add a pure `validate_worker_result(spec, result)` that
recomputes all relationships from raw fields, recomputes the summary rather
than trusting it, and is called by both worker and controller. Version a
machine-readable JSON schema in addition to the prose schema.

Minimum tests should mutate one relationship at a time in an otherwise valid
small synthetic result: missing/duplicate legal ID, wrong raw bit, wrong
accepted ID, coordinate mismatch, unknown backend, missing transition,
noncontiguous boundary, false terminal, wrong corpus digest, wrong attempt,
and stale summary. Every mutation must prevent positive persistence.

## 7. Provenance and persistence audit

### 7.1 What passes

- The controller is standard-library-only and hashes before spawning the
  runtime worker.
- The worker verifies the controller coordinate before importing JAX,
  JAXMARL, protected HSM, or the finalist.
- The finalist scalar file is hard-pinned and the candidate itself hard-pins
  its decisive component files.
- The manifest includes all protected HSM Python/JSON, current finalist and
  named component Python, both JAXMARL dispatch files, all installed JAXMARL
  Python, selected corpus files, Git branch/commit/status/diff, dependency
  versions, Python executable/version, platform, cwd, and core JAX/XLA/thread
  flags.
- Worker post-scan, controller post-worker, and controller pre-replace
  executable coordinates must equal the controller pre-spawn coordinate.
- Only selected corpus paths receive the `consumed_corpus` category, and
  external labels never require `relative_to(REPO)`.
- Output and progress replacement is same-directory atomic; stale public
  outputs are moved to attempt-specific recoverable siblings first.
- Timeout supervision kills the worker process group and preserves bounded
  stdout/stderr plus progress metadata.

### 7.2 Qualifications

- Markdown is deliberately excluded from `coordinate_sha256`; a narrative
  change sets `narrative_manifest_unchanged=false` but does not fail status.
  This is acceptable only because no Markdown is executable and the behavior
  is explicit. Do not describe it as an unchanged complete manifest.
- The protected preset corpus is present in the protected-HSM inventory even
  during max-only scans, so the README phrase “only consumed corpus files” is
  not literally true at the full-file-manifest level. `corpus_labels` and the
  `consumed_corpus` category remain correct.
- The corpus is read separately from the hash reads. Persistent mutation is
  caught, but a change-and-revert race can execute bytes not named by the final
  hash. Content-addressed staging or hashing the exact bytes parsed would
  close this residual TOCTOU seam.
- The controller loaded its own scanner/contract bootstrap before measuring
  the first manifest. This is unavoidable for a Python bootstrap but should be
  acknowledged; a tiny immutable launcher or verified source-byte execution
  is needed for adversarial self-attestation.

## 8. Progress and failure schema

The progress mechanism is materially better than the predecessor: it writes
after each legal alternative and accepted boundary, keeps an attempt ID and
manifest digest, and survives a worker timeout or crash.

One concrete schema bug remains. `_inspect_boundary` receives `turns` and
`transitions` lists as `prior_turns`/`prior_transitions`, then stores the whole
`turns` list under the count-named field `completed_inspected_turns` (scanner
line 462). Rename it to `prior_inspected_turns` or serialize
`len(prior_turns)` and retain the list separately. Add a pure checkpoint-schema
test for the first alternative, first accepted boundary, later alternative,
worker failure, and worker completion.

The worker-failure sidecar has `positive_evidence=null` but no explicit
`valid_row_maxima=null`; the final supervisor failure wrapper supplies both.
Align both shapes so a progress/child artifact cannot be mistaken for a
different failure schema.

## 9. Tests and static limits

No tests were run in this review. The authored pure test file contains useful
source-level cases for invalid-row maxima, empty valid partitions, invalid
backend `-1`, missing/incomplete coverage, external corpus labels, exact
preset bytes, finalist/JAXMARL inventory presence, scalar-result field order,
pre-import ordering, file/callable size, and supervisor failure null maxima.

It does not yet cover:

- a fully valid positive summary;
- public/private retained-state adoption;
- the exact scalar gate field;
- unknown valid backends;
- legal-mask/result relationship validation;
- actual imported-module ownership;
- direct-worker path bypass, `.git`, or unrelated repository paths;
- stale-output/quarantine rollback;
- progress-event schema;
- final authority/RNG ownership; or
- controller recomputation of a tampered worker result.

Static size inspection at the frozen hashes found:

- every scanner Python/Markdown file at or below 1,000 physical lines;
- largest file: `scan_legal_action_envelope.py`, 930 lines;
- largest top-level callable:
  `_make_same_call_executable`, lines 201--297, 97 physical lines;
- `_scan_game`, lines 622--716, 95 physical lines;
- largest nested callable `evaluate`, lines 207--295, 89 physical lines; and
- every other callable below those limits.

Thus repository file/callable limits pass statically. The authored AST test
for those limits remains unexecuted.

## 10. Minimum correction and execution order

Do not run JAX or the scanner as positive evidence on the reviewed hash. The
smallest safe sequence is:

1. add private/public state-adoption equality and exact-tree digest structure;
2. bind actual imported module owners and module-resolution inputs;
3. close direct-worker and repository-wide output-path holes;
4. correct the scalar gate field and reject unknown valid backends;
5. add strict worker-result/schema validation in worker and controller;
6. add the focused pure tests above and run only
   `test_scanner_contract.py` in one process;
7. independently statically rereview the new scanner hashes; and
8. only then run the supervisor-owned B0 diagnostic to external `/tmp` output,
   with all source writers idle and one JAX process at a time.

A passing corrected B0 scan would establish only a finite-corpus,
authority-certified, untimed current-finalist work sample. It would still not
establish protected semantic parity, universal reachable-state coverage,
latency, memory, parallel JAX execution, or any finalist hard qualification
gate.

## 11. Disposition

Retain the redesigned scanner architecture. Its target selection, exact legal
set, unchanged-boundary traversal, complete-game lifecycle, and valid-only
maxima do not require another redesign. Correct the five evidence-integrity
seams before executing it for retained evidence. Until then, do not cite an
output as the streaming finalist's authenticated legal-action envelope.

