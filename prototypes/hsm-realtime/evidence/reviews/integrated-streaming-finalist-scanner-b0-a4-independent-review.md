# Integrated-streaming-finalist scanner B0 MCVP-on a4 independent review

Verdict: **PASS for authentic positive finite-corpus scanner evidence at the
exact preset-seed-0, B0, MCVP-on coordinate below.**

The result, progress, profile binding, legal-action envelope, private-state
adoption evidence, complete protected replay, and five manifest coordinates
are mutually consistent. The exact B0 semantic outcomes and retained-state
digests also agree with the prior a3 MCVP-off run. This is expressly **not** a
claim that MCVP is inert: MCVP-on changes B0 license work counts and changes
some later selected evaluations in the full replay. Nor is this latency,
protected-parity qualification, universal semantic proof, or parallel/batched
evidence.

I performed a fresh static/read-only review of the scanner source and the raw
JSON. I did not run or import Python, pytest, JAX, the scanner, the candidate,
or any authored test. Mechanical checks used `jq`, `sha256sum`, `cmp`, `diff`,
`wc`, and source-text inspection. I edited no candidate, protected, scanner,
schema, contract, test, ledger, README, or raw file; this review is the only
file I created.

## Immutable artifacts

The originals and canonical repository copies were byte-identical before this
review (`cmp` exit 0 for both a4 pairs):

| Artifact | SHA-256 | Lines | Bytes |
|---|---|---:|---:|
| `/private/tmp/hsm-streaming-finalist-legal-b0-on-a4.json` | `170468ffed32600202e1d897ebf6c1be1457e688fa91d7558a327d97dd0c7242` | 1 | 1,686,672 |
| `evidence/raw-results/finalist-scanner-b0-on-a4.json` | `170468ffed32600202e1d897ebf6c1be1457e688fa91d7558a327d97dd0c7242` | 1 | 1,686,672 |
| `/private/tmp/hsm-streaming-finalist-legal-b0-on-a4.json.progress.json` | `28f22cec6b6b17a8a2a801c1f35813e1d2b048623ed117b475cb110ca8aec1d0` | 1 | 513,980 |
| `evidence/raw-results/finalist-scanner-b0-on-a4.progress.json` | `28f22cec6b6b17a8a2a801c1f35813e1d2b048623ed117b475cb110ca8aec1d0` | 1 | 513,980 |

Repository paths in this table are relative to `prototypes/hsm-realtime/`.
Both documents parsed as JSON objects with `jq`. Their common attempt ID is
`488a4533c88141c0af096beafb2e7af2`.

For the bounded comparison, the a3 originals and repository copies also
remained byte-identical:

| Profile/attempt | Result SHA-256 | Progress SHA-256 |
|---|---|---|
| MCVP off, a3 | `e14d2f491046f3e2b322ae68804846de487475926fad61e8b39b15bf9308291e` | `11d89ce875b5ed5805a759d51322cbd7d37196e4dcc71e84f2e989fc1626feb7` |
| MCVP on, a4 | `170468ffed32600202e1d897ebf6c1be1457e688fa91d7558a327d97dd0c7242` | `28f22cec6b6b17a8a2a801c1f35813e1d2b048623ed117b475cb110ca8aec1d0` |

## Exact profile and source coordinate

The profile is bound at every relevant layer:

- top-level `mcvp_enabled` is exactly `true`;
- `signed_spec.mcvp_enabled` is exactly `true`;
- the signed request is exactly preset seed 0, no maximum-history seed, and
  inspected boundary `[0]`;
- result, signed spec, and progress carry the same attempt ID; and
- newline-terminated canonical compact sorted-JSON rehash of the signed spec
  reproduced `spec_sha256`
  `8696f173501461bf12a10af89608f35aeb368f13f66e3e050df06c3fa9c80ac3`.

The worker command records that exact expected spec digest. The result schema
name, success status, and scope are respectively
`hsm-integrated-streaming-legal-envelope-v1`,
`FINITE_CORPUS_CANDIDATE_WORK_SAMPLE_NOT_LATENCY_OR_PROTECTED_PARITY`, and
`untimed finite-corpus candidate diagnostic`.

The raw manifest records finalist `integrated.py` at SHA-256
`4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088`.
The current file matched. The executable scanner/source coordinate also
matched the prior final compatibility review and the current filesystem:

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

The manifest-stability compatibility rereview itself remained exact at
`4fe66971e8e9729eb697fd45eba32330b02ce58aaa8d2cbc735fd718e1305b77`.
At the current-file check, all 484 manifested executable files and all 20
manifested narrative files matched their captured hashes (504/504 total).

## Static schema and positive-gate relations

I independently checked the published result against the declared top-level
schema properties and required keys. The game, signed-spec, progress,
acceptance, state-tree/leaf, and module-owner objects had their exact allowed
key shapes. A separate relational `jq -e` audit returned true for all ten
material groups: profile binding, positive summary, authority/legal IDs, B0
row validity/adoption, accepted-row adoption, maxima recomputation, corpus and
transitions, progress binding, manifest relations, and supervisor success.

The source-level publication route is fail-closed in the exact captured code:

1. `_inspect_boundary` evaluates every certified legal ID from identical
   inputs, compares pytree structure and leaves directly, and retains the
   selected alternative.
2. `summarize_games` requires a nonempty all-valid set, all 18 stage gates,
   valid authority certificates, unchanged counterfactual inputs, equal
   outgoing states, complete requested coverage, and complete corpora before
   setting `positive_evidence_gate_passed`.
3. The worker derives success from that Boolean and validates its private
   result before handoff.
4. The controller revalidates the result and completed progress, then checks a
   fresh pre-replace manifest before create-without-replacement publication.

The artifact follows that path. It contains 27 valid rows, zero invalid rows,
an empty invalid-diagnostic list, zero failures in every one of the 18 stage
failure counts, and all positive aggregate flags true. Worker return code is
0, signal is null, timeout is false, stderr is empty, progress is
`worker_complete`, and there was no quarantined prior output.

## Authority and exact B0 legal envelope

The 49-bit raw authority mask, the protected validator mask for IDs 0--47,
and the emitted row IDs independently produce the same ordered, unique 27-ID
set:

`[4,5,6,7,8,9,10,12,13,16,19,22,23,24,25,27,28,29,30,34,35,36,38,39,40,45,46]`.

All three counts are 27, and NOOP 48 is false. The certificate is
active/nonterminal and true for action-set equality, chronology, topology,
physical/archive actor agreement, and roster mapping. It records five
players, hand size four, 49 actions, Seat Order `[2,3,1,0,4]`, authority and
archive boundary zero, physical/archive actor 0, acting/validator roster
player 2, and Generation ID 1.

Corpus action 28 occurs exactly once in the alternatives and is the unique
accepted B0 row. It is valid backend `0`/`scalar`, Follow true, Violation
false, and has all exact private-state adoption/projection flags true. It is
structurally equal to accepted transition zero's `selected_evaluation`.

## B0 state, semantics, and work evidence

Every B0 alternative has all 18 stage flags true, public/program rectangle and
scan counters equal, and all three state checks true:
`result_state_tree_structure_matches_private`,
`result_state_matches_private_adoption`, and
`same_call_projection_matches`. All rows have the same outgoing-state digest
`b737b647f682474893962d31f0d386816b2ac992b9985ba34c13a22aea2100ff`
and identical state-tree metadata. Archive and incoming-state before/after
digests are equal (`dac2cf7b...` and `b38b2064...`), so recorded shared inputs
did not change across alternatives.

The MCVP-on B0 semantic partition is six Follow/non-Violation IDs
`[10,12,19,28,29,38]` and 21 non-Follow/Violation IDs; no other Boolean
combination occurs. All 27 rows use the scalar backend. Recomputed maxima are
license count 4, and zero for predicate sets, rectangles, scan cost, maximum
axis width, disabled Sources, and historical passes. The license maximum is
reached by IDs `[19,29,38]`. All summary maximum values, coordinate counts,
first-20 truncation flags, and stored coordinate projections recomputed from
the rows.

The JSON stores exact-comparison results, typed digest, and tree metadata, not
all state leaves. Static review can therefore verify the recorded flags,
relational equality, code path, and digests, but cannot replay the JAX leafwise
`array_equal` operation or reconstruct all leaves from JSON alone.

## Exact bounded comparison with a3 MCVP off

The comparison is deliberately restricted to the two captured preset-seed-0
runs and distinguishes the inspected B0 alternatives from later accepted
replay rows.

At B0:

- ordered legal IDs, authority certificate, accepted ID, Follow/Violation and
  universal-fold outcomes, validity, route, stage flags, public/private state
  checks, state digests, tree metadata, and input digests are exactly equal;
- deleting only `license_count` from each serialized alternative makes all 27
  complete row objects exactly equal;
- IDs `[4,5,6,7]` retain license count 1 in both profiles;
- 20 IDs change from license count 2 off to 3 on; and
- IDs `[19,29,38]` change from 3 off to 4 on, so the B0 summary maximum changes
  from 3 to 4.

Thus a4 supplies exact semantic/state agreement with a3 for this one B0 legal
envelope while also recording non-inert MCVP-on work accounting.

Across the complete 53 selected transitions, the boundary sequence, selected
actions, complete protected acceptance objects, retained-state hashes, and
state-tree metadata are pairwise equal between a3 and a4. Final archive,
authority, and retained-state digests are also equal. However, this does not
establish profile-independent semantics:

- selected-evaluation fields changed at 32 of the 53 rows in at least one
  profile-sensitive work/semantic field;
- `license_count` changes at 20 boundaries, `disabled_source_count` at 15,
  and `historical_pass_count` at one;
- at B12/action 40 the profiles retain the same Follow/Violation result, but
  one universal-rule component differs;
- at B18/action 4 and B36/action 4, off is Follow/non-Violation while on is
  non-Follow/Violation; and
- final RNG digests differ (`d539c9b9...` off versus `c75d599e...` on), even
  though the final archive, authority, and retained-state digests match.

The only changed selected-evaluation field names across those 53 rows are
`disabled_source_count`, `fold_universal_final_violation`,
`fold_universal_rule_violation`, `follows`, `historical_pass_count`,
`license_count`, and `violates`. This bounded comparison therefore supports
B0 agreement, not universal off/on equivalence.

## Corpus, replay, completion, and progress

The signed preset resource is 1,288 bytes. Its signed and protected corpus
digest, which matched the current consumed file and every corpus projection,
is
`126ffa770c0c5e4435bbde3faf94fb1188236d5cc577ab21732d76d29bf03e3e`.

The corpus record identifies `willflame_hgroup_level1_5p_v1` version 1 game 0
and 53 canonical actions. Compact-JSON rehash of the action list reproduced
`f1c53089b2f55df5e9d055f0835a600b498624a69843e02cca228b2f29692839`.
The top-level `corpora` array is exactly the game corpus projection.

All 53 corpus actions were replayed although only B0 enumerated alternatives.
The 53 transitions have contiguous boundaries 0--52, and every selected and
archived action matches the canonical sequence. Every required acceptance and
stage flag is true; authority/archive counters advance once; actors agree;
and the only terminal return is B52. Final transition count is 53, and all
seven completion flags are true.

Result and progress agree exactly on the attempt, manifest, complete game
object, ordered 27 alternative coordinates, and ordered 53 boundary
coordinates. Progress records 27 alternatives, 53 boundaries, one completed
game, no pending game, and sequence 81 (`27 + 53 + 1`). Its final coordinate
is preset seed 0 B52. The supervisor's independently recorded progress digest
is the immutable progress hash above.

## Manifest stability and ownership

Canonical compact sorted-JSON rehash independently reproduced the same
manifest coordinate for worker pre-import, worker normalized post-scan,
controller pre-spawn, controller post-worker, and controller pre-replace:

`3e899d71dfbd58cc353d47c3baf38145a66baa966d4294382c33c1a0132b55b0`.

The complete seven coordinate fields are pairwise equal across all five
manifests, not merely their digests. Worker executable and narrative
partitions are separately equal before/after, with 484 executable and 20
narrative files. Both unchanged flags are true.

The pre-import meta path has five finders. The raw post-import observation
retains those five in order and adds only the source-owned
`absl.flags._flagvalues.ReloadDetector` (`42a08c4f...`) and
`six._SixMetaPathImporter` (`c51c91f...`). Reconstructing the unnormalized
coordinate with that seven-finder observation reproduced
`c1f68e49f2f1d8bcbde787e0c90a9e7b4427c11140ce4abe55f77e9b601eedee`.

Pre/post module-owner maps are exactly equal, contain 149 records, and their
canonical modules digest independently reproduced
`7a1f6ed6b64b9eff59bf1149b1ea320ac04708f2807f0d6ed776b015b4657b93`.
They bind the finalist to `integrated.py` at `4decfb88...` and the concrete
Hanabi environment to manifested JAXMARL `hanabi.py` at `1114b0e2...`; the
game's environment-owner projection is exact.

The recorded runtime is JAX/JAXLIB 0.4.33, CPU backend, one `TFRT_CPU_0`
device, x64 disabled, Python 3.11.15 on arm64 macOS, branch `hgroup-ravi`, and
commit `b8cc6b2d1081167dc1232bfc49f4b9442cd52981`. The complete untracked listing
and empty tracked-diff digest are part of the captured coordinate.

## Scope limits and final assessment

This artifact proves one finite, authentic, exact B0 legal envelope under one
protected preset and the MCVP-on profile, plus successful replay of that one
53-action corpus. It does **not** establish:

- another inspected boundary, preset seed, maximum-history game, or a general
  relationship between MCVP profiles;
- invalid-row behavior, axis-stream backend 1, pair backend 2, repairs,
  rollback, reset, or universal semantics;
- multiple simultaneous games, multiple devices, `vmap`/parallel JAX, or
  production integration;
- selected-action latency, warmed latency, throughput, memory qualification,
  or the requested sub-second target; or
- protected parity beyond authority/corpus/acceptance relations embedded in
  this finite diagnostic.

The artifact is explicitly untimed. Deriving latency from process or manifest
timestamps would be invalid. Within the declared MCVP-on B0 boundary, I found
no raw hash, schema-shape, profile, source-coordinate, legal-set, authority,
public/private state, transition, corpus, progress, summary, ownership,
manifest, supervisor, or publication inconsistency. Verdict: **PASS for the
exact bounded positive scanner evidence claimed, and no broader claim.**
