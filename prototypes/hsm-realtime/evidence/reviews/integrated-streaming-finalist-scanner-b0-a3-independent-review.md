# Integrated-streaming-finalist scanner B0 a3 independent review

Verdict: **PASS for authentic positive finite-corpus scanner evidence at the
exact preset-seed-0, B0, MCVP-off coordinate below.**

This is the first one of the three external B0 attempts whose process-level
positive status is supported by a completed worker result, completed progress,
all semantic gates, and all five provenance coordinates. It supersedes a1/a2
only as evidence that the final manifest-stability correction can complete an
authentic scan. It is expressly **not** latency evidence, protected-parity
qualification, universal semantic proof, or parallel/batched evidence.

I performed a fresh static/read-only review of the scanner source and the raw
JSON. I did not run or import Python, pytest, JAX, the scanner, the candidate,
or any authored test. Mechanical checks used `jq`, `shasum`, `cmp`, `wc`, and
source-text inspection. I edited no candidate, protected, scanner, schema,
contract, test, documentation, or raw file; this review is the only file I
created.

## Immutable artifacts

The originals and their canonical repository copies were byte-identical before
this review (`cmp` exit 0 for both pairs):

| Artifact | SHA-256 | Lines | Bytes |
|---|---|---:|---:|
| `/private/tmp/hsm-streaming-finalist-legal-b0-a3.json` | `e14d2f491046f3e2b322ae68804846de487475926fad61e8b39b15bf9308291e` | 1 | 1,683,721 |
| `evidence/raw-results/finalist-scanner-b0-off-a3.json` | `e14d2f491046f3e2b322ae68804846de487475926fad61e8b39b15bf9308291e` | 1 | 1,683,721 |
| `/private/tmp/hsm-streaming-finalist-legal-b0-a3.json.progress.json` | `11d89ce875b5ed5805a759d51322cbd7d37196e4dcc71e84f2e989fc1626feb7` | 1 | 513,990 |
| `evidence/raw-results/finalist-scanner-b0-off-a3.progress.json` | `11d89ce875b5ed5805a759d51322cbd7d37196e4dcc71e84f2e989fc1626feb7` | 1 | 513,990 |

Repository paths in this table are relative to `prototypes/hsm-realtime/`.
Both JSON documents parsed successfully with `jq`. Their common attempt ID is
`25a370ab5b07453c9b5011c1e1d5093c`.

## Exact source and review coordinate

The raw manifest records candidate `integrated.py` at SHA-256
`4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088`.
The current file matched. The final scanner files relevant to result assembly,
the relational gate, and manifest compatibility also matched both their raw
manifest records and the current filesystem:

| File | SHA-256 |
|---|---|
| `scanner_manifest.py` | `598d2e71e4380803c90859b4c565e54b9e5d01e980b17513a733383199399860` |
| `scanner_contract.py` | `3ea086f3de549c0eefe4686595eb54638f3a0e1b2c39dd50537e955d18831244` |
| `scan_legal_action_envelope.py` | `e5fcadf45a595f45afffd1f60271f68f6a17d442fb8a6edb85ec5774c80ef302` |
| `scanner_validation.py` | `ef78ccba514758815b1e6198ac812848ece2c0b214e606553243c64d6f226f3c` |
| `scanner_records.py` | `6bcfaee6be9cc013db5c0ec09a06c51ebf1dfacb69f427bab6ac2ad6aaf71a89` |
| `scanner_supervisor.py` | `414bd2d20565e932d3620bd5fd5ed94094897db43a5bd7e04dba058ffa255b00` |
| `result-schema.json` | `2880b217bc48639ee019bf8121797b4ca093caf36b5f191a3be6a0b9ee2fbff9` |
| `schema.md` | `fd6f2f89a68a75ca68020e900216c218d4a61cd6d6da4930b5fca94dfb55e3fd` |

The remaining manifested scanner runtime files also matched the current
filesystem: `scanner_corpus.py` `c279d305...`,
`scanner_failure_validation.py` `5ef85a82...`, `scanner_guard.py`
`a161c5dd...`, and `failure-schema.json` `c64795e3...`.

The final manifest-stability compatibility rereview is byte-exact at SHA-256
`4fe66971e8e9729eb697fd45eba32330b02ce58aaa8d2cbc735fd718e1305b77`.
Its exact executable source/test hashes match this run. Its reviewed README
was an earlier narrative revision (`a7113764...`); the a3 manifest instead
records the later README at `5936d384...`, consistently before and after the
run. That Markdown is explicitly a narrative partition, not an executable
coordinate input. The prior review was a static PASS and did not itself claim
runtime execution; a3 supplies the previously missing authentic execution of
the exact compatibility code.

## Positive-gate trace

The source-level publication path is fail-closed:

1. `_inspect_boundary` evaluates each certified legal ID from identical lane
   and retained-state inputs, performs direct pytree/leaf equality, and retains
   the selected alternative.
2. `summarize_games` requires a nonempty valid set, no invalid row, no missing
   boundary, valid certificates, unchanged counterfactual inputs, equal
   outgoing states, complete corpora, and zero failures across all 18 stage
   flags before setting `positive_evidence_gate_passed`.
3. `worker_result` derives the success status from that Boolean.
4. The worker calls `validate_worker_result` before private handoff. That pure
   validator reconstructs legal sets, row order/counts, accepted transitions,
   corpus binding, completion, owner maps, summary, status, and normalized
   manifest relations.
5. The controller calls the same validator and validates completed progress,
   then checks a fresh pre-replace manifest before create-without-replacement
   publication.

The artifact follows that positive path. Its exact status is
`FINITE_CORPUS_CANDIDATE_WORK_SAMPLE_NOT_LATENCY_OR_PROTECTED_PARITY`, its
scope is `untimed finite-corpus candidate diagnostic`, and
`summary.positive_evidence_gate_passed` is true. All of the following raw
relationships independently agreed:

- 27 rows, all 27 valid, zero invalid, and an empty `invalid_diagnostics`;
- all 18 `stage_failure_counts` are zero (aggregate zero), including the
  scalar license-semantic gate, state-tree match, private adoption match, and
  same-call projection match;
- requested coverage true, missing-boundary count zero, all authority
  certificates true, counterfactual inputs unchanged, alternative outgoing
  states equal, and corpus completion true; and
- worker exit 0, no signal, no timeout, empty stderr, and public progress
  `worker_complete`.

There is no hidden failure promoted as positive: the result has no invalid
diagnostic, progress has no failure object, and the supervisor reports no
quarantined prior output.

## Authority and exact B0 legal envelope

The signed request is exactly one game, `{kind: "preset", seed: 0}`, one
inspected boundary `[0]`, and `mcvp_enabled == false`. At B0 the raw 49-bit
authority mask, the protected validator mask for IDs 0--47, and the emitted row
IDs mechanically produce the same ordered, unique 27-ID set:

`[4,5,6,7,8,9,10,12,13,16,19,22,23,24,25,27,28,29,30,34,35,36,38,39,40,45,46]`.

The counts are 27/27/27 and the unique row count is 27. NOOP 48 is false. The
certificate is active/nonterminal and true for action-set equality,
chronology, topology, physical/archive actor agreement, and roster mapping.
It records five players, hand size four, 49 authority actions, Seat Order
`[2,3,1,0,4]`, authority/archive boundary zero, physical/archive actor 0,
acting/validator roster player 2, and Generation ID 1.

Corpus action 28 is present exactly once in the legal rows and is the unique
accepted B0 action. Its row is valid scalar backend 0, Follow true, Violation
false, and exact private state-adoption/projection flags true. It is byte-for-
byte the `selected_evaluation` retained in accepted transition zero.

## Public/private state and semantic evidence

Every one of the 27 alternatives reports all three private/public checks true:
`result_state_tree_structure_matches_private`,
`result_state_matches_private_adoption`, and
`same_call_projection_matches`. All rows have the same outgoing state digest
`b737b647f682474893962d31f0d386816b2ac992b9985ba34c13a22aea2100ff`
and one identical state-tree metadata object. The turn-level archive and
incoming-state before/after digests are respectively equal
(`dac2cf7b...` and `b38b2064...`), so the counterfactual calls did not mutate
their shared inputs. The turn-level exact-alternative-state flag is true.

The source computes these facts more strongly than digest comparison:
`_make_same_call_executable` directly compares the public state with private
`_adopt_state`, and `_tree_equal` uses exact pytree structure plus leafwise
`array_equal`. The JSON retains the resulting Booleans, typed digest, and tree
metadata but not all leaf bytes. Therefore this read-only review can verify the
recorded flags, equality relations, code path, and digests; it cannot replay the
JAX equality or reconstruct every leaf byte independently from JSON alone.

The semantic partition is six Follow/non-Violation IDs
`[10,12,19,28,29,38]` and 21 non-Follow/Violation IDs. There are no other
Boolean combinations. All 27 rows route to backend `0`/`scalar`; backend
counts are exactly `{"0":27,"1":0,"2":0}`. Work maxima recompute to
license count 3 and zero for predicate sets, rectangles, scan cost, maximum
axis width, disabled Sources, and historical passes. Public and private
program rectangle/scan counters agree for every row.

## Corpus, replay, and progress binding

The signed corpus record names the protected preset resource at SHA-256
`126ffa770c0c5e4435bbde3faf94fb1188236d5cc577ab21732d76d29bf03e3e`
and 1,288 bytes. The current consumed file matched both values. The game record
matches the signed label/hash and its protected-resource hash, identifies
`willflame_hgroup_level1_5p_v1` version 1 game 0, and contains 53 canonical
actions. Compact-JSON rehash of that action array reproduced
`f1c53089b2f55df5e9d055f0835a600b498624a69843e02cca228b2f29692839`.
Compact sorted-JSON rehash of the newline-terminated signed spec reproduced
`f87a097a9e367be373e245a8aa56450413aa36f530f09510b170d4db25b8143b`.

All 53 corpus actions were replayed even though only B0 enumerated legal
alternatives. The artifact contains 53 contiguous accepted transitions; every
selected and archived action matches the canonical sequence, all required
acceptance flags are true, pre/post authority and archive counters advance
exactly once, and the sole terminal return is B52. Final transition count is
53, authority and archive are both terminal, and all seven completion flags
are true.

The result and progress agree exactly on attempt, manifest, completed game,
the ordered 27 alternative coordinates, and the ordered 53 boundary
coordinates. Progress records 27 alternatives, 53 boundaries, one completed
game, zero pending games, and sequence 81, which equals `27 + 53 + 1` for
worker completion. Its last boundary coordinate is B52. The supervisor's
progress SHA is the independently observed progress artifact hash above.

## Manifest stability and ownership

Canonical compact sorted-JSON rehash independently reproduced the same
manifest coordinate for each of these five manifests:

- worker pre-import;
- worker post-scan normalized;
- controller pre-spawn;
- controller post-worker; and
- controller pre-replace.

The common coordinate is
`404a635096e542cda158f6fb82923698c8def43300960677f39c9836d1046a72`.
The complete coordinate fields are equal, not merely their recorded digests.
Worker executable and narrative partitions are separately equal before/after,
and both public unchanged flags are true. The worker manifests each retain
504 files: 484 executable and 20 narrative.

The pre-import meta path contains five finders. The raw post-import observation
contains those five in relative order plus the expected source-owned additions
`absl.flags._flagvalues.ReloadDetector` (`42a08c4f...`) and
`six._SixMetaPathImporter` (`c51c91f...`); the normalized post-scan coordinate
returns to the original five. Reconstructing the raw coordinate with the
seven-finder observation reproduced the recorded unnormalized digest
`642ed58d06adf7dc7cb0fe401ad8a03f688a63e20c45f19cdda7062b71774654`.
This is the exact authentic compatibility case that a2 rejected before the
final source-grounded additive-finder correction.

The pre/post imported-module maps are exactly equal, contain 149 module
records, and their canonical modules digest independently reproduces
`7a1f6ed6b64b9eff59bf1149b1ea320ac04708f2807f0d6ed776b015b4657b93`.
They bind the finalist to `integrated.py` at `4decfb88...` and the concrete
Hanabi environment to manifested JAXMARL `hanabi.py` at `1114b0e2...`; the
game's environment-owner record equals that post-scan owner record.

The declared runtime is JAX/JAXLIB 0.4.33, CPU backend, one `TFRT_CPU_0`
device, x64 disabled, Python 3.11.15 on arm64 macOS, branch `hgroup-ravi`, and
commit `b8cc6b2d1081167dc1232bfc49f4b9442cd52981`. The complete dirty/untracked
listing and empty tracked-diff digest are part of the captured coordinate.

## Relation to failed a1/a2

The four earlier files still match their documented hashes:

| Attempt | Result SHA-256 | Progress SHA-256 |
|---|---|---|
| a1 | `8129644e6c7a8f3a5d882ec7b498c53be0f21016ca1821dcf1166a48522343d4` | `cc47faa3ce3bf00c577bddf0da5f11198dc4ce0d988baa222752241589714aa7` |
| a2 | `9e10f1458f8edc8306c9fb5331be52efd2122607feb6679c836a4447928cf0e8` | `c329ffc36e6e43d04107a588085e29c73042c3412a0edeb1b862f34571ca3811` |

Both remain `FAILED_DIAGNOSTIC_NO_POSITIVE_EVIDENCE`, with null positive
evidence/maxima/summary/games and worker failure at `post_scan_manifest` for
source/corpus/Git/environment drift. Their failed progress retained the same
27 alternatives, 53 boundaries, one completed game, and zero pending games,
but failure sequence 80. Those semantic checkpoints never became positive
results. a3 does not retroactively upgrade them; it demonstrates that the
exact final correction accepts the legitimate a2 finder growth while retaining
all process gates.

## Scope limits and final assessment

This artifact proves one finite, authentic, exact B0 envelope under one
protected preset and MCVP off. It covers every authority-legal action at that
boundary and replays the complete 53-action game. It does **not** establish:

- any other boundary, preset seed, maximum-history game, or MCVP-on profile;
- invalid-row behavior, axis-stream backend 1, pair backend 2, repairs,
  rollbacks, reset behavior, or universal semantics;
- multiple simultaneous games, multiple devices, `vmap`/parallel JAX, or
  production integration;
- selected-action latency, warmed latency, throughput, memory qualification,
  or the requested sub-second target; or
- protected parity beyond the authority/corpus/acceptance relations embedded
  in this finite diagnostic.

The process timestamps span the whole import/compile/27-alternative/full-replay
diagnostic and the schema labels it untimed; deriving a per-action latency from
them would be invalid. Within its declared boundary, however, I found no raw
hash, source-coordinate, legal-set, authority, public/private state,
transition, corpus, progress, backend, summary, failure, ownership, manifest,
or publication inconsistency. Verdict: **PASS for the exact bounded positive
scanner evidence claimed, and no broader claim.**
