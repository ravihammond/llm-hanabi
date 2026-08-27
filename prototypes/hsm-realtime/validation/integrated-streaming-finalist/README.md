# Current-finalist legal-action envelope scanner

Status: **PROTOTYPE; TWO AUTHENTIC PRESET-SEED-0/B0 SCANS, ONE MCVP-OFF AND
ONE MCVP-ON, PASSED THE POSITIVE FINITE-CORPUS GATE AND INDEPENDENT REVIEW;
TWO EARLIER B0 ATTEMPTS REMAIN FAILED/NON-POSITIVE**.

This directory supersedes neither the predecessor scanner nor its review. It
contains a new untimed diagnostic specifically bound to the frozen
`candidates/integrated-streaming-finalist` composition. It asks a narrow
question: at each requested boundary in a complete authority-backed game,
what exact current-work route does that candidate execute for every action
that the raw five-player JAXMARL authority declares legal?

It is not latency evidence, protected-oracle parity evidence, exhaustive
reachable-state evidence, or a qualification result.

## Reviewed inheritance and new target

The authority certificate and counterfactual traversal are carried forward
from the independently reviewed predecessor:

- predecessor scanner SHA-256:
  `a50ad400ca061c3ea3f11aa923a82673ea88645c8a2b7c7c01f785aff6f845db`;
- superseding review SHA-256:
  `9d943d14cef1b359c24d7d7788efcde0b109d06e854368ebaaa99701910911fb`.

The first independent review of this current-finalist scanner is
`prototypes/hsm-realtime/evidence/reviews/integrated-streaming-finalist-scanner-review.md`,
SHA-256
`ad00841c34b2fa92b7681e148b02a51501d07cd47341feb6b966354d0accbace`.
The first correction was independently rereviewed in
`integrated-streaming-finalist-scanner-corrected-rereview.md`, SHA-256
`aef54de01c25b8e3be9dbfb27760ea7e19f42607983d5d8ff0bbf6169184c72f`.
This second static correction addresses that rereview's trace-safety,
worker-confinement/no-clobber, and failure-handoff findings. It has not been
executed. The independent second-correction rereview is
`integrated-streaming-finalist-scanner-second-corrected-rereview.md`, SHA-256
`3629b337f48bb854bfabb561277ae83f4c685adfd6221912ec1e42307ecf3b0a`.
The third static correction addressed its deterministic pure-test,
nested-manifest, semantic partial-checkpoint, checkpoint-retention, and
focused-JIT-test findings. Its independent rereview is
`integrated-streaming-finalist-scanner-third-corrected-rereview.md`, SHA-256
`641615b143a134842b8aea2e5a94cf7c2b5d08640bc46139189662aaad49cad1`.
The fourth static correction fixed the remaining source-order test and bound
every relayed completed game, counter, retained partial, and global coordinate
projection to the signed request. Its final independent rereview is
`integrated-streaming-finalist-scanner-final-corrected-rereview.md`, SHA-256
`e5d58608e70c420a153a5d01944e420273f2ecf7e55a5c287c648b0e952121a4`.
The later pure-delta review is
`integrated-streaming-finalist-scanner-pure-delta-review.md`, SHA-256
`200872ffc6788fef795a4cb34e8f85acdb650a943ef23343b4eda9a706085da2`.
The present manifest-stability correction follows the two failed external B0
attempts documented below. It first passed the pure compatibility validation
documented below, then completed the authentic external B0 a3/off and a4/on
scans and independent raw-artifact reviews recorded below.

Its first independent static review,
`integrated-streaming-finalist-scanner-manifest-stability-review.md`, is a
REVISE artifact with SHA-256
`a6b6ea3a4570747ced9649d2a5e02ee71375caba9a719fdefbce2586144f2d61`.
It rejected name-only finder provenance, missing controller-side provider-byte
rehashing, and a duplicate-identity ordering loophole. The current source and
tests address all three findings. The final independent static compatibility
rereview is
`integrated-streaming-finalist-scanner-manifest-stability-compatibility-rereview.md`,
SHA-256
`4fe66971e8e9729eb697fd45eba32330b02ce58aaa8d2cbc735fd718e1305b77`.
It is a PASS for the exact source/test coordinate recorded below and authorizes
only the separately run pure/static compatibility stage, not JAX or scanner
execution.

The new worker loads
`candidates/integrated-streaming-finalist/integrated.py` directly. Its frozen
five-file source/test coordinate at this correction freeze is:

| File | SHA-256 |
|---|---|
| `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| `batch.py` | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` |
| `test_integrated.py` | `29453fde810c0937eb806ca56d9a648bb7e4eab26a7fc060dbff168dbb97c0c3` |
| `test_batch.py` | `d30f3fe9c40c0d9f049f6e8ff796e0690e966a2f1c04bbfcb231afb1761b3203` |
| `benchmark.py` | `9760b75b87499352b4501baad5586b98e993725542d762060d44a3919fcfccb3` |

The candidate README remains a mutable evidence log while serialized gates are
being recorded, so it is not pinned in this table. Runtime provenance is
stricter than the table: every run inventories all finalist/transitive Python
and README files, protected HSM Python/JSON, consumed corpora, scanner sources,
repository contracts, Git state, and the JAXMARL closure. Non-consumed
narrative Markdown hashes are reported separately and do not enter the
executable coordinate digest; a consumed corpus remains executable input
regardless of its filename suffix.

## Exact action path

For every certified legal action, one JIT call invokes the finalist's public
`evaluate_selected_action` scalar seam from the identical incoming lane and
retained state. This includes retained chronology, accepted history, direct
current ONTIC context, streaming historical/Mistaken resolution, disabled
Sources, current compilation, and the final scalar/axis/pair fold.

The same call also reconstructs a private audit projection from the finalist's
own compiler-owned locals. It must match the public result for every gate,
historical pass count, current rectangle count, scan cost, backend, Follow,
Violation, and retained state. The expected outgoing state is computed by the
private `_adopt_state(fold.valid_input, chronology.state, incoming_state)`
operation. Both pytree structure and every leaf must equal the public state.
The duplicate projection exists only to authenticate work metadata; this
scanner is deliberately untimed.

All alternative outgoing states are compared leaf-for-leaf. They are then
discarded. Only the corpus action is accepted through the protected authority
transition, and its candidate state is adopted only after both candidate
validity and `archive_consistent` authority evidence pass.

## Authority certificate

Every inspected boundary records and requires:

- five players, four cards, and the raw 49-action geometry;
- exactly one physical actor, its equality with the archive actor, and the
  complete Seat Order permutation;
- raw acting-player legal mask, protected validator mask over IDs 0--47, and
  exact set equality;
- NOOP 48 false, active nonterminal authority/archive state, and matching
  authority turn/archive boundary;
- request target/evidence boundary, observer, prepared-active flag,
  Generation ID, and accepted prefix;
- typed, path-aware incoming archive/state digests; explicit returned-state
  tree metadata; private adoption equality; and lossless leafwise equality of
  all returned alternative states.

Every corpus is declared complete. The worker always replays its entire action
sequence, even when `--inspect-boundaries` requests only B0. Positive status
requires all actions executed, authority and archive terminal true, matching
terminal state, exact transition count, and a terminal final transition.

## Provenance and persistence protocol

The executable is split into a standard-library-only supervisor and a fresh
worker:

1. The supervisor hashes the declared closure before spawning.
2. The supervisor sends a one-use random capability through an inherited
   anonymous file descriptor. The private worker verifies that capability,
   its parent PID, specification digest, and fresh child/progress paths inside
   the signed supervisor temporary root before its first permitted write. It
   never receives a public output coordinate.
3. The worker verifies the manifest digest before importing JAX, JAXMARL,
   protected HSM code, or the finalist. After import it proves that every
   loaded JAXMARL, `llm_hanabi`, HSM, and finalist module is owned by a hashed
   executable-manifest file; the concrete Hanabi class owner is checked too.
4. It atomically checkpoints to its private path after every legal alternative
   and accepted boundary.
5. It hashes the closure and imported-module ownership map again after scanning.
   The pre-import manifest is privately sealed in a zero-input revalidation
   closure. Every stable resolution field must remain exact, and every
   pre-import finder object must remain exactly once in the same relative
   order. Runtime imports may add finders only through the general
   source-grounded record rule: the provider module must export the exact live
   finder type at its declared qualname; its module spec and loader must agree;
   file-backed code-bearing methods must resolve to the provider source; and
   that source is bound to an exact absolute path, manifest label, and hash or
   to a built-in/frozen interpreter origin. A borrowed interpreter method is
   accepted only when its pseudo filename is the exact live code object of an
   exported callable in a loaded built-in/frozen module. Its filename, callable
   identity, module spec, and loader identity are recorded and re-resolved by
   the controller. The observed post-import finder sequence and its
   unnormalized coordinate digest are retained in
   `post_import_resolution_observation`; only that proven additive sequence is
   normalized back to the authenticated pre-import `meta_path` coordinate. The
   controller re-resolves every file path/label and rehashes provider bytes
   before positive relay. It requires each serialized finder to match its exact
   live type record. A runtime-added provider not loaded in the controller is
   accepted only when its rehashed `.py` path is the exact module path beneath
   the authenticated `sys.path`, its claimed class is uniquely source-defined
   there with a finder method, its loader is the standard source loader, and
   it claims no borrowed interpreter code that the controller cannot relate to
   the unloaded class.
6. The supervisor hashes after worker exit and immediately before atomic
   replacement of the requested result.

Every installed JAXMARL Python file (including `__init__.py`,
`registration.py`, common environment files, and Hanabi sources), distribution
metadata/version, and package root is an explicit manifest entry. Corpus labels
support paths outside the repository without unguarded `relative_to` calls;
the exact bytes parsed are hashed and must match the supervisor-signed input.
The coordinate also binds ordered `sys.path`, source-grounded meta-path finder
types, user-site state, Python resolution environment variables, loaded
customization modules, every `.pth` file, and paired editable-loader sources.
The post-runtime seam has no caller-supplied baseline parameter and rejects a
modified returned baseline before normalization.

Output is rejected anywhere beneath the repository or JAXMARL package, and at
every exact consumed corpus/input file, even when a target is nonexistent or
reached through a symlink.
Existing output and progress files move together to attempt-specific
recoverable `.stale-*` siblings; a failed later move rolls back earlier moves.
After strict result or failure-handoff validation, only the controller creates
public progress/result paths, refusing to replace anything that appeared after
quarantine.
The reproduction examples therefore use `/tmp`.

Before worker handoff and again in the controller, a pure relational validator
recomputes mask/ID/count/coordinate/backend/selected-row/transition/terminal,
corpus/spec, ownership, and summary relationships. The machine-readable shape
is [result-schema.json](result-schema.json); [schema.md](schema.md) describes
the stronger relational checks that JSON Schema alone cannot express, and
[failure-schema.json](failure-schema.json) aligns worker/controller failures.

See [schema.md](schema.md) for the positive gate and result fields.

## Failed external B0 diagnostics

Two authentic preset-seed-0/B0 attempts completed their semantic scan but
failed at `post_scan_manifest`. They are external failed diagnostics, are not
copied into the repository raw-results tree, and establish no positive
evidence:

- `/private/tmp/hsm-streaming-finalist-legal-b0-a1.json`, SHA-256
  `8129644e6c7a8f3a5d882ec7b498c53be0f21016ca1821dcf1166a48522343d4`,
  with progress SHA-256
  `cc47faa3ce3bf00c577bddf0da5f11198dc4ce0d988baa222752241589714aa7`;
  it retained 27 legal alternatives, 53 accepted boundaries, one completed
  game, and zero pending games, then correctly rejected repository/Git drift
  caused by an independent review file appearing during the run;
- `/private/tmp/hsm-streaming-finalist-legal-b0-a2.json`, SHA-256
  `9e10f1458f8edc8306c9fb5331be52efd2122607feb6679c836a4447928cf0e8`,
  with progress SHA-256
  `c329ffc36e6e43d04107a588085e29c73042c3412a0edeb1b862f34571ca3811`;
  the idle rerun retained the same complete semantic scan and failed only
  because runtime imports added
  `absl.flags._flagvalues.ReloadDetector` and
  `six._SixMetaPathImporter` to `python_resolution.meta_path`.

A focused same-process field-by-field diagnostic found every executable-file,
Git, host, JAXMARL, module-owner, corpus, and other Python-resolution field
exact across the idle run; only the two legitimate source-owned finder
additions differed. This correction has not been exercised by an authentic
scan in either artifact. The later a3 success does not upgrade either failed
artifact.

A later pure-test compatibility diagnostic found one narrower defect in the
first correction. Its focused new selection completed 13/13, but the full
`test_scanner_safety.py` file emitted two failures at
`python_resolution_coordinate()`. Both had the same cause: pytest's real
`AssertionRewritingHook` owns ordinary methods in
`_pytest/assertion/rewrite.py` but borrows `PathFinder.find_spec`, whose exact
code filename is `<frozen importlib._bootstrap_external>`. Treating every code
filename as a filesystem path incorrectly resolved that interpreter sentinel
under the repository. This is failed compatibility evidence, not scanner
positive evidence; no JAX or scanner execution was involved.

## Positive external B0 a3 evidence

The corrected scanner subsequently completed one authentic positive run at
the strict preset-seed-0, inspected-B0, MCVP-off coordinate. The external and
persisted artifacts are byte-identical pairs:

| Artifact | SHA-256 | Lines | Bytes |
|---|---|---:|---:|
| `/private/tmp/hsm-streaming-finalist-legal-b0-a3.json` | `e14d2f491046f3e2b322ae68804846de487475926fad61e8b39b15bf9308291e` | 1 | 1,683,721 |
| `prototypes/hsm-realtime/evidence/raw-results/finalist-scanner-b0-off-a3.json` | `e14d2f491046f3e2b322ae68804846de487475926fad61e8b39b15bf9308291e` | 1 | 1,683,721 |
| `/private/tmp/hsm-streaming-finalist-legal-b0-a3.json.progress.json` | `11d89ce875b5ed5805a759d51322cbd7d37196e4dcc71e84f2e989fc1626feb7` | 1 | 513,990 |
| `prototypes/hsm-realtime/evidence/raw-results/finalist-scanner-b0-off-a3.progress.json` | `11d89ce875b5ed5805a759d51322cbd7d37196e4dcc71e84f2e989fc1626feb7` | 1 | 513,990 |

Both artifacts bind attempt ID `25a370ab5b07453c9b5011c1e1d5093c`.
The result's exact status is
`FINITE_CORPUS_CANDIDATE_WORK_SAMPLE_NOT_LATENCY_OR_PROTECTED_PARITY`, and the
progress status is `worker_complete`. The result passed the positive evidence
gate with all 27 exact authority-legal B0 actions valid:
`[4,5,6,7,8,9,10,12,13,16,19,22,23,24,25,27,28,29,30,34,35,36,38,39,40,45,46]`.
All 27 used backend `0`/`scalar`; all three public/private state-tree,
adoption, and same-call projection flags were true on every row; all 18 stage
failure counts were zero; and all alternative outgoing states were exactly
equal. The complete protected preset was replayed through 53 contiguous
accepted transitions, including its terminal B52 transition, with one
completed game and zero pending games.

All five pre-import/post-scan/controller manifest coordinates reproduced
`404a635096e542cda158f6fb82923698c8def43300960677f39c9836d1046a72`.
The executable and narrative manifests were separately unchanged. The
independent read-only review is
`prototypes/hsm-realtime/evidence/reviews/integrated-streaming-finalist-scanner-b0-a3-independent-review.md`,
SHA-256
`da31ddb478487df35fd2612ac02602ef4d46fee7893d5e2bf204dc878ac7e8df`.
It passed only this finite authentic coordinate.

This a3 result is strictly B0, preset seed 0, MCVP off, untimed,
non-latency, non-protected-parity, and nonparallel evidence. It establishes no
other boundary/profile/corpus, no invalid/axis/pair/repair/rollback/reset
behavior, no warmed timing or memory qualification, and no simultaneous-game
or parallel JAX result. The failed a1/a2 artifacts remain non-positive.

## Positive external B0 a4 MCVP-on evidence

The same corrected scanner subsequently completed an authentic positive run
at the strict preset-seed-0, inspected-B0, MCVP-on coordinate. The external
and persisted artifacts are byte-identical pairs:

| Artifact | SHA-256 | Lines | Bytes |
|---|---|---:|---:|
| `/private/tmp/hsm-streaming-finalist-legal-b0-on-a4.json` | `170468ffed32600202e1d897ebf6c1be1457e688fa91d7558a327d97dd0c7242` | 1 | 1,686,672 |
| `prototypes/hsm-realtime/evidence/raw-results/finalist-scanner-b0-on-a4.json` | `170468ffed32600202e1d897ebf6c1be1457e688fa91d7558a327d97dd0c7242` | 1 | 1,686,672 |
| `/private/tmp/hsm-streaming-finalist-legal-b0-on-a4.json.progress.json` | `28f22cec6b6b17a8a2a801c1f35813e1d2b048623ed117b475cb110ca8aec1d0` | 1 | 513,980 |
| `prototypes/hsm-realtime/evidence/raw-results/finalist-scanner-b0-on-a4.progress.json` | `28f22cec6b6b17a8a2a801c1f35813e1d2b048623ed117b475cb110ca8aec1d0` | 1 | 513,980 |

The artifacts bind attempt ID `488a4533c88141c0af096beafb2e7af2`.
Top-level and signed-spec `mcvp_enabled` are both exactly true, and canonical
rehash of the newline-terminated signed spec reproduced
`8696f173501461bf12a10af89608f35aeb368f13f66e3e050df06c3fa9c80ac3`.
The result's exact status is
`FINITE_CORPUS_CANDIDATE_WORK_SAMPLE_NOT_LATENCY_OR_PROTECTED_PARITY`, and
progress is `worker_complete`.

The positive gate covered the same ordered 27 authority-legal B0 IDs:
`[4,5,6,7,8,9,10,12,13,16,19,22,23,24,25,27,28,29,30,34,35,36,38,39,40,45,46]`.
All 27 were valid backend `0`/`scalar`. Every row had all three public/private
state-tree, adoption, and same-call projection checks true; all 18 stage
failure counts were zero; counterfactual inputs were unchanged; and all
alternative outgoing states were exactly equal at digest
`b737b647f682474893962d31f0d386816b2ac992b9985ba34c13a22aea2100ff`.
Corpus action 28 was the unique adopted B0 evaluation.

The complete 53-action protected preset was replayed through contiguous
accepted transitions, with the only terminal return at B52. All seven
completion flags are true. Progress binds the exact completed game and records
27 alternatives, 53 accepted boundaries, one completed game, zero pending
games, and sequence 81. Worker return code is 0, signal and timeout are absent,
stderr is empty, and there was no quarantined prior output.

All five worker/controller manifest coordinate hashes reproduced
`3e899d71dfbd58cc353d47c3baf38145a66baa966d4294382c33c1a0132b55b0`.
Their complete coordinate fields agree. The worker executable and narrative
partitions were separately unchanged at 484 and 20 files, and the pre/post
149-record imported-module owner maps are exactly equal at digest
`7a1f6ed6b64b9eff59bf1149b1ea320ac04708f2807f0d6ed776b015b4657b93`.

The independent read-only review is
`prototypes/hsm-realtime/evidence/reviews/integrated-streaming-finalist-scanner-b0-a4-independent-review.md`,
SHA-256
`fc7f873f74e93294f699527af466a6d0714d134f32bcafffe158879c049abb6d`.
It passed only this finite authentic MCVP-on coordinate.

The review also made one bounded comparison to a3/off. At inspected B0, the
27 complete alternative row objects become exactly equal after removing only
`license_count`: legal IDs, Follow/Violation and universal-fold outcomes,
routes, gates, state-adoption flags, state hashes, and state-tree metadata are
otherwise exact. IDs 4--7 retain license count 1; 20 IDs change from 2 off to
3 on; and IDs 19, 29, and 38 change from 3 off to 4 on. This is B0 agreement,
not profile-independent semantics.

Later selected replay evaluations do diverge. At B12/action 40, one universal
rule component changes while Follow/Violation remains the same. At B18/action
4 and B36/action 4, off is Follow/non-Violation while on is
non-Follow/Violation. Profile-sensitive work fields also change across the
replay: `license_count` at 20 boundaries, `disabled_source_count` at 15, and
`historical_pass_count` at one. Although all 53 retained-state hashes and
protected acceptance objects remain pairwise equal between a3 and a4, these
later semantic/work differences prohibit a universal off/on equivalence
claim.

This a4 result is strictly B0, preset seed 0, MCVP on, and untimed. Neither its
process wall time nor scanner timestamps are candidate timing evidence. It is
not protected selected-action parity, warmed-latency or memory qualification,
parallel/batched JAX evidence, or evidence for any other boundary, profile,
corpus, invalid route, backend, repair, rollback, or reset behavior. The a3
scope remains unchanged, and the failed a1/a2 artifacts remain non-positive.

## Final manifest-compatibility pure validation

After the final independent static PASS, the coordinator ran the corrected
pure tests against this exact frozen seven-file source/test coordinate:

| File | SHA-256 |
|---|---|
| `scanner_manifest.py` | `598d2e71e4380803c90859b4c565e54b9e5d01e980b17513a733383199399860` |
| `scanner_contract.py` | `3ea086f3de549c0eefe4686595eb54638f3a0e1b2c39dd50537e955d18831244` |
| `scan_legal_action_envelope.py` | `e5fcadf45a595f45afffd1f60271f68f6a17d442fb8a6edb85ec5774c80ef302` |
| `scanner_validation.py` | `ef78ccba514758815b1e6198ac812848ece2c0b214e606553243c64d6f226f3c` |
| `test_result_validation.py` | `ff65674e46ceeebaf922ef907942ed15a137a0bbbe0ee084e43e8a66d0f348bb` |
| `test_scanner_contract.py` | `f9a7ee99b5c96e20f55114adb05bdcaded72467e1d3193fdfb56f838d4dde905` |
| `test_scanner_safety.py` | `1db78c8eb696f3b2f76c2173dcd3d11aa97102fa894a07ff6eafa7efd97d5d69` |

The focused manifest/finder/controller safety selection passed 17/17 with
exit 0 in approximately 0.3 seconds. The complete safety file then passed
39/39 in approximately 1.4 seconds, the contract file passed 16/16 in
approximately 0.5 seconds, and result validation passed 58/58 in approximately
0.4 seconds. These were separate pure pytest validations. They produced no raw
artifact and did not import or execute JAX or the scanner. Their aggregate wall
times are test-run observations, not candidate or scanner performance
evidence. They supersede only the failed 13/13-plus-two-failures compatibility
diagnostic above; they do not upgrade either external B0 attempt or establish
positive scanner evidence.

The coordinator then verified JAX `0.4.33` and ran the isolated authentic-B0
same-call retained-state node in its own process. It passed 1/1 with exit 0 in
approximately 30.0 seconds of aggregate pytest/import/trace/compile wall time.
The first evidence-capture wrapper crossed its 30-second handoff boundary and
lost the completed output, so the exact same node was rerun once to retain the
green result. Neither run produced a raw artifact. This gate proves public and
private retained-state adoption at that one coordinate; it is not latency
evidence and does not upgrade either failed external scan.

## Review-finding test map

| Review finding | Authored coverage and current status |
|---|---|
| Public/private retained-state adoption | pure source-order pin; authentic B0 same-call JIT node passed 1/1 on JAX 0.4.33; `wrong_public_state`/`wrong_state_tree`/state-tree-metadata mutations; invalid previous-state case |
| Actual imported-module ownership | manifest-owner closure test; disposable `llm_hanabi`/JAXMARL shadow tests; owner path/class mutations |
| Post-runtime manifest stability | earlier focused selection completed 13/13, then the full safety file failed twice on the one frozen-sentinel cause above; on the final frozen coordinate, the focused correction selection passed 17/17 and the complete safety file passed 39/39, covering the real pytest borrowed-frozen-method positive, arbitrary/exact-looking pseudo-filename, extra-file-owner, name-only-frozen, and unloaded-identity negatives, plus interpreter-record and provider-byte mutation, claimed-module-alias, stable-field, ordering, baseline-substitution, and zero-input-seam coverage |
| Worker/output/quarantine safety | repository/JAXMARL/nonexistent/alias tests; self-issued-capability external-sentinel test; signed private child/progress test; transactional quarantine/no-replacement tests |
| Scalar gate and backend closure | scalar-gate source pin and false-gate case; unknown/misnamed backend mutations; exact `0/1/2` aggregation test |
| Strict result/progress/failure validation | contract file passed 16/16 and result-validation file passed 58/58 on the final frozen coordinate: positive synthetic result plus one-relation mutations; worker/controller call-order pin inside `_run_private_attempt`; semantic current/boundary checkpoints; signed multi-game and post-scan projections; opaque/completed-ID/counter/roster/terminal/global-coordinate mutations; empty/cyclic partial rejection; nested manifest-coordinate mutations; timeout/signal/malformed-handoff checkpoint relay |

## Reference commands

Pure/static contract tests:

```bash
uv run pytest \
  prototypes/hsm-realtime/validation/integrated-streaming-finalist/test_scanner_contract.py \
  prototypes/hsm-realtime/validation/integrated-streaming-finalist/test_scanner_safety.py \
  prototypes/hsm-realtime/validation/integrated-streaming-finalist/test_result_validation.py \
  -q
```

Focused runtime trace gate, subsequently passed 1/1 as recorded above:

```bash
uv run pytest \
  prototypes/hsm-realtime/validation/integrated-streaming-finalist/test_same_call_state_jit.py::test_authentic_b0_same_call_jit_adopts_exact_private_state \
  -q
```

Smallest runtime semantic gate: inspect every B0 legal alternative, then keep
replaying the trusted preset to prove its declared completion:

```bash
uv run python \
  prototypes/hsm-realtime/validation/integrated-streaming-finalist/scan_legal_action_envelope.py \
  --preset-seeds 0 \
  --inspect-boundaries 0 \
  --timeout-seconds 7200 \
  --output /tmp/hsm-streaming-finalist-legal-b0.json
```

Maximum-history input can be external and is hashed exactly as consumed:

```bash
uv run python \
  prototypes/hsm-realtime/validation/integrated-streaming-finalist/scan_legal_action_envelope.py \
  --preset-seeds '' \
  --max-seeds 0 \
  --max-corpus /absolute/path/to/corpus.json \
  --inspect-boundaries 0,51,71 \
  --output /tmp/hsm-streaming-finalist-legal-max.json
```

The three pure test files in the first example were subsequently executed in
separate processes after the independent static PASS, as recorded above. The
focused JIT and scanner examples were not part of that pure compatibility
validation. The failed external attempts above predate this correction.

## Evidence limits

- `valid_row_maxima` excludes invalid rows. Invalid rows retain raw diagnostics
  and must expose backend `-1`; any invalid legal row prevents positive status.
- Backend is aggregated categorically, never as a numeric maximum.
- Valid backends are the closed set scalar `0`, axis-stream `1`, and pair `2`;
  an unknown valid ID or mismatched name is rejected rather than omitted.
- After private path authentication, a process exception, timeout, signal,
  nonzero exit, manifest drift, missing
  coordinate, completion failure, authority failure, or same-call mismatch
  yields structured failure evidence with no positive maxima.
- Before temporary-directory cleanup on timeout, signal, or malformed handoff,
  the controller independently validates any private checkpoint's attempt,
  manifest, coordinate lists, full retained turns/transitions, certificates,
  and rows. Every completed game is revalidated through the complete-game
  authority contract, must be the signed request prefix, and must reconcile
  pending-game count and the ordered global alternative/boundary projections.
  A retained post-game partial must be the exact terminal projection of its
  validated completed game. A valid checkpoint is wrapped as failed
  non-positive progress and atomically created at the public progress path;
  malformed or recursive private bytes are retained only as bounded rejection
  metadata.
- A forbidden public output or unauthenticated direct `--worker` request fails
  before an evidence write; it intentionally has no JSON envelope at the
  rejected target.
- A self-issued worker capability authorizes only fresh paths below its own
  signed temporary root. It cannot name or replace an external progress file;
  controller publication is create-without-replacement after quarantine.
- The standard-library controller necessarily loads its scanner bootstrap
  before computing the first manifest. Persistent source substitution is
  caught by exact hashes and imported-owner checks; this is not an
  adversarial immutable-launcher attestation.
- Finite corpus observations do not establish universal HSM semantics. This
  scanner does not compare alternatives to the protected selected-action
  implementation and cannot upgrade the finalist's existing parity scope.
- The scanner intentionally duplicates the candidate's internal work to audit
  metadata. Its wall time and compiler memory are not candidate performance.
