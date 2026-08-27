# Independent semantic review: integrated retained/factorized candidate

Date: 2026-08-26

Frozen scalar snapshot: `2026-08-26T21:24:43Z`

Reviewer: `/root/final_streaming_rereview`, independent of the candidate author

Review target:
`prototypes/hsm-realtime/candidates/integrated-retained-factorized/**`, plus
the exact transitive prototype and protected-source revisions recorded below.

Execution boundary: read-only static inspection. I did not run Python, pytest,
JAX, lowering, compilation, or a benchmark. Candidate and protected files were
not edited. Existing tests and raw results are author evidence, not independent
execution evidence. This file is the only file I wrote.

The source changed while review was open. This report supersedes my earlier
notes and applies only to `integrated.py=a2b8fc...` with the corrected
`chronology_retained.py=30ea51...`. An integrated batch API and maximum-boundary
and adversarial execution evidence were explicitly still pending at freeze
time; they require a delta review.

## 1. Result first

**Overall verdict: REVISE before integration.**

**Scalar semantic composition: PASS by source on the supported paired profile,
conditional on every recorded exactness/capacity premise.** I found no
remaining counterexample in that domain. One compiler-owned
coordinate flows through retained literal chronology, activation-normalized
accepted history, factorized Mistaken Action, final Source preparation, current
compilation, selected compaction, and a private streaming fold over the shared
exact ONTIC physical relation.

**Private current streaming fold: PASS, conditional.** The integrated wrapper
does not accept `CurrentWriterProvenance`, free fit Booleans, evidence arrays,
raw Sources, or a caller-selected disabled mask. It derives row gates, context,
capacity, and selected rows inside the atomic call and uses only the reviewed
scalar/axis/pair fold algebra. This closes the standalone component's authority
counterexamples for this call path; it does not reverse that component's public
`REJECT` verdict.

**Exact invalid-output state adoption: PASS.** `_adopt_state` selects every
retained-state leaf with the final streaming fold's `valid_input`. Any detected
chronology, history, Mistaken, current, compaction, context, normalizer, rank,
or fold failure returns the previous state tree unchanged. This closes the
earlier unconditional speculative-state adoption bug.

The candidate remains REVISE because:

1. there is no integrated batch API or reviewed bounded-memory lane schedule;
2. maximum-boundary, repair/rebuild/restore, MCVP-true, and adversarial
   current-source execution evidence is absent;
3. current correctness evidence is only two author-run protected coordinates
   plus three nonqualifying, non-oracle scalar game diagnostics;
4. raw results hash only two files even though dynamic dependencies have already
   changed outcomes under an identical recorded manifest; and
5. ADR-0024 lifecycle ownership, stable packaging/imports, checkpoint/repair/
   terminal policy, and the public two-Boolean projection remain outside this
   research module.

No result here supports `FINALIST`, `QUALIFYING`, universal sub-second, batch-
suitable, maximum-boundary-complete, or production-ready language.

### Required verdicts

| Axis | Verdict | Disposition |
| --- | --- | --- |
| Observer/evidence coordinate | **PASS** | Target and evidence are archive boundary `B`; perspective is `current_player[B]`; accepted, historical, current, context, and frame IDs are derived from that request. |
| Retained chronology | **PASS, conditional** | Ordinary paired five-root and full routes are source-exact; root-72 padding now uses an out-of-range drop sentinel. Maximum-boundary/lifecycle execution remains unverified. |
| Accepted history / `A_complete` | **PASS** | The atomic adapter uses activation-normalized accepted completeness, not raw `history.within_capacity`; inactive clue raw false values do not poison ordinary Play/Discard history. |
| Factorized Mistaken Action | **PASS, conditional** | The authenticated current-writer historical fragment, root fits, shared base, chronological Source scan, and two-stage cut match the reviewed reduction. |
| Corrected guarded-pair theorem | **PASS** | Only source-free, one-set **Focused Clue** rows enter the exact pair census; authentic Save-Principle Follow set rows are outside that theorem. |
| Turn-0/no-positive scalar guard | **PASS by source** | Positive historical Violation is tested before factor IR construction and hybrid compilation; the empty route still checks fit, frame, safety, completeness, and coordinate evidence. |
| Streaming historical family packer | **PASS for current writer; harden** | The live license-major rectangle prefix is scanned once, stable family slots are preserved, and overflow is counted before truncation. Route exclusivity is indirect, not locally asserted. |
| Historical hybrid compiler | **PASS by source** | Axis-bitset and rank-bucketed pair paths compile the same five exact family unions; the threshold changes representation only. |
| Current Source/plan preparation | **PASS** | The internally computed final Mistaken cut is used for both final Source preparation and protected selected-row activation/compaction. |
| Private current fold / nine classifiers | **PASS, conditional** | All 36 kind/polarity/classifier groups, positive-minus-negative reduction, Violation precedence, and existential/universal folds are exact on the internally owned program. |
| MCVP | **PASS by source; evidence REVISE** | Static profile selection rebuilds accepted/current writers and classifier 6 is present in both historical and current reducers. No MCVP-true integrated run is recorded. |
| Physical base/copy constraints | **PASS, conditional** | The shared context is internally constructed from the same accepted chronology; exact standard-copy feasibility and canonical packed tail are retained. |
| Capacity and fail-closed behavior | **PASS by source; evidence REVISE** | All integrated capacities reach final validity; rank overflow invalidates; padded retained rows now drop instead of colliding. Capacity-edge execution is incomplete. |
| Invalid-output state adoption | **PASS** | Final `fold.valid_input=false` preserves every previous state leaf exactly and gates Follow/Violation false. |
| JAX scalar | **PASS at source; measured narrowly** | Fixed shapes and scalar `lax.cond`/`lax.map` control are present. Author diagnostics exist; this review did not execute or lower the code. |
| Batch control and memory | **REVISE** | No integrated batch entry point, heterogeneous compaction, saturation sweep, or optimized-HLO/peak-memory proof exists. |
| Performance evidence | **REVISE / NOT QUALIFYING** | Three `a2b8fc...` predecessor-graph games are promising and below one second, but are nonqualifying, non-oracle, MCVP-false diagnostics with incomplete provenance. |
| ADR-0024 integration readiness | **REVISE / NOT READY** | Batch placement, maximum/adversarial evidence, state/archive lifecycle, public projection, stable imports, and durable provenance remain open. |

## 2. Frozen review coordinate

The directory is untracked, so no commit, branch, or merge-base identifies it.
The complete integrated-candidate tree visible at `2026-08-26T21:24:43Z` was:

### 2.1 Candidate-tree manifest

| File | SHA-256 |
| --- | --- |
| `benchmark.py` | `3227a03c6bf9f3e0110efe6fc3db654556ca2ec36f2df039a866447360987fcb` |
| `integrated.py` | `a2b8fc188887797b4e67177cf86826e6512e07cc7ca9316b877cfa7bb57dc465` |
| `test_integrated.py` | `c424169477774239d334c251047f9212bf8d5d52276ee426c57ad929d9bb7b70` |
| `raw-diagnostic-seed0-hybrid.json` | `cf20f41060893fbdc048fdcd3ca78dc4b40c65fa29d3ebddad521b0749625e8e` |
| `raw-diagnostic-seed0-stream-pack.json` | `9df4b89391f2fe07e90c06e71ef6d882e3c467e72e5b527659a252cd04c43cbf` |
| `raw-diagnostic-seed0-streaming-final.json` | `7ec1b828bacbaa883d6c2fb0cc0c937b2298cc8c615a64145723dc93a3fc64c0` |
| `raw-diagnostic-seed0-v2.json` | `c91dca52604f16bd3e38436744bfb8a1cc2fb60cb3c0c7e0e7312b3e6d4455c6` |
| `raw-diagnostic-seed1-certificate-fix.json` | `21c7dd0e09e41523fc6fcdd42be917bc89bbf02badd9c7d19e9f4f9dcc675fea` |
| `raw-diagnostic-seed1-invalid-boundary.json` | `4980ee9dc8462a59e95512f0e1fbd460a586681107b358540a1c4707135e2743` |
| `raw-diagnostic-seed1-stream-pack-fixed.json` | `3669adc163dbe04a44aab65bd5ecf3da7288ea13ced694934e1beb89e60dbfa6` |
| `raw-diagnostic-seed1-stream-pack.json` | `d3df695e8c80f26a165f30304b2fe4201d6380c6ab01712c6e91d2e552eb1800` |
| `raw-diagnostic-seed2-stream-pack-atomic.json` | `35ccd7f0098be0a259720b6ac310862e213df64b38c5539e82924e727f3a157a` |
| `raw-diagnostic-seed2-streaming-final-smoke.json` | `871e9818afd92dddf119901bc7a8d9e9db35760e2a6da2e43c587a006ab0fc0a` |
| `raw-diagnostic-seed2-streaming-final.json` | `9e052dc40e8a947b5c14ca65a65091e5ed68bf2169d34b05e360cfca23cd8e59` |
| `raw-diagnostic-seed3-streaming-final.json` | `4b775da037465aed657b933b4ab2310cdc4081ee706f2b182f99766cf5ee58a5` |
| `raw-diagnostic-smoke-hybrid.json` | `e9ab1a95d0f845b5bdc27c33e89b1dd11dc03f7c82a39f3cb3cdcddadc01adce` |
| `raw-diagnostic-smoke-optimized.json` | `77b9508e6f2179e58e1d548d6d606af878bc70f80373983981ad6f6611daed13` |
| `raw-diagnostic-smoke-stream-pack.json` | `2cb55a0cca7b02a0270dd59b5a73b4d70fd1b363bcad8f6a49baeeba1f3afe66` |
| `raw-diagnostic-smoke.json` | `cc7f4fbde1100524f03801023fa21e2389c0cbf154ed7b89795aa5708f6eba7b` |
| `__pycache__/benchmark.cpython-311.pyc` | `d0ba7695fb6827cc4db84e12afe9e2f09f45d77e77cdacc236b17fe7e057bdb7` |
| `__pycache__/integrated.cpython-311.pyc` | `ddacc618030f53dd1c161412b46fffab5cb07f936900d0839a333e14c85614ac` |
| `__pycache__/test_integrated.cpython-311-pytest-9.0.3.pyc` | `99eba4060db7ff008fdd1186d3117fde8436048d1eb79fd67da41458f8e9bdbb` |

### 2.2 Decisive transitive prototype inputs

| Input | SHA-256 |
| --- | --- |
| `chronology-retained/chronology_retained.py` | `30ea51a3ebcf0e754040284c0e27184b58710f1b3d74529a8e71245e817c540d` |
| `chronology-retained/test_chronology_retained.py` | `f0ae6678a6cf85df4743166dfb73fd3c7c635688c9ec71bd7978da9d19937bdb` |
| `chronology-direct/chronology_direct.py` | `11b43b436e4989d75aef519e36cd35bc8b258aa0a1bf8e3eb7e5ba774ae0555c` |
| `frontier-subset-dp/frontier_dp.py` | `5a7c893845579c5a6f17c8762db3e20116c96845b3cb56c9275741514ea8d7f4` |
| `historical-factorized/retained_integration.py` | `86a31ab50471887c16299689aee8f9d899da6dcdcdd51be1e6ca83711463541b` |
| `historical-factorized/adapter.py` | `e7ac979a5f0d0a838a04e4addb99ca68087ddd5cd9748f89e3a9f1f739c3c48b` |
| `historical-factorized/factorized.py` | `00e9cd06945afd159f7b3ccb495398bafa0af76117ec1b24b9a1ab5447aaa889` |
| `integrated-dense-engine/accepted_history.py` | `7f1827d5ba806dd68489dbb8ab38279232ca7206af3ae783d7ce1bea88ea6a06` |
| `integrated-dense-engine/current_action.py` | `3e6fcc359d47b63759578f4ebe17c4b69af56f6b37fdcb22edf624cf2b0bdf62` |
| `integrated-dense-engine/historical_dense.py` | `c15021c894135d3f9d8978f027792b35a2895c20d16d274236ec12db5d013d68` |
| `integrated-dense-engine/normalizer.py` | `b35b5d8771acc0b62abd701a0b18dc9cb853ec34c318e3e27ce3ce6472c2a340` |
| `integrated-dense-engine/selected_classifier.py` | `d93c6399ad892059bbf5dd999a586b92ebfcb89b328543bd6fe351ca3d5d0df9` |
| `integrated-dense-engine/frame_solver.py` | `567289b1fd619741073f509276d65b70a73d1ef86fdc4959b760248352556db5` |
| `dense-physical-mask/dense_mask.py` | `180a56c71b46f6109eadf8002d007ced2152575956bc6a8dde54242c525d1476` |
| `sparse-rectangle-backend/backend.py` | `e9b156885bb761e7995b7bfa87ff8ae16b41ae636b4d318c4cc3196b258cb995` |
| `final-streaming-classifier/streaming_classifier.py` | `1f389cc608efd59b8d086275e8d92b5aaf762dc81600ef6731b2f62530324bba` |
| `final-streaming-classifier/certificates.py` | `eb05019143a2eace8913b332611de7020fea542f52cab4ca4a9ec0f524c0ca67` |

The standalone streaming component is loaded transitively even though its
public provenance path is not called. Both of its hashes are therefore part of
this coordinate.

### 2.3 Governing fixed points

| Authority | SHA-256 |
| --- | --- |
| root `AGENTS.md` | `f3c6d55a60b9ef3d194b045eb66b8b605338a50e6dd3ef03575d5d86383517c1` |
| root `CONTEXT.md` | `3e5f56b16768837f5986b42350dac649adcc819a9551d12267862dbed4d0b60c` |
| ADR-0024 | `f5b4a14078a4b6437d73eeb03befe438edac7220b4c02fda127829bb4e613baf` |
| canonical `hsm-runtime-complexity-audit.md` | `ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c` |
| protected `projections/selected.py` | `809f36118d05e4a21d5fe53c16fd67f8d7124840318e24daf3049c19e91d5a75` |
| protected `history/interpretation.py` | `61d522787f32fe0e4325b7e515c63e0924485ea398f0dab1b033b64e2fc483d4` |
| protected `history/fixed_point.py` | `907c68426f0262da4f03d45d942c863ece06fcc02d6b334d3db2b634f51b6945` |
| protected `history/source_graph.py` | `4f39cc376f0158bc861e4224e070953803f1e633ae1306761baaa92beaa04326` |
| protected `solver/solve.py` | `2734083746c82c7ff19ed9ba3dc5aa6aa8a85f718831c4cbd8d002003162dc51` |
| protected `solver/plan_compilation.py` | `67db60c0f50fe6f4bb606bc05d69f9857e1a0bacda371e030a7a240938014568` |
| protected clue `licenses.py` | `3d9f81ac4e1927e53963f3b76b266eda1acafb05cfe42ee304984e6ee0c29362` |
| protected clue `save_principle.py` | `88d766212704ccc4ae19e9f849835279ef794f2c0a6d4f14a51bb3e800ef532e` |

I read canonical AUDIT sections 6--12, the normative H-Group classifier and
Source documents, the current frontier/canonical-license/accepted-incremental,
all-false Decision quotient, rectangle normal form, shared ONTIC base, and
Mistaken factorization dossiers, and the prior chronology, accepted-history,
historical-factorized, integrated-classifier, and final-streaming reviews. I
also traced decisive protected replay, Source, license-writer, activation,
hierarchy, fold, plan-compaction, and physical-solver owners directly. Prior
reviews were leads to verify, not inherited approvals.

### 2.4 Standards axis

- `benchmark.py` has 260 lines, `integrated.py` 589, and
  `test_integrated.py` 225; static callable spans are below 100 lines.
- Reviewed Python callables use docstrings and document non-obvious control.
- The candidate has no README or durable dependency manifest, remains wholly
  untracked, and contains generated bytecode. Clean those before packaging.

## 3. Atomic path trace

The authoritative path is one-way; no public semantic certificate is supplied
by the caller:

| Stage | Derivation and gate |
| --- | --- |
| Request | `_request_and_boundary` fixes target/evidence to archive transition count and perspective to the target current actor (`integrated.py:402-412`). |
| Literal chronology | The retained compiler validates the opaque carry, generation/protocol/invalidation facts, exact literal projection, and update status (`chronology_retained.py:757-775`). |
| Accepted history/context | `_atomic_inputs_from_trusted_chronology` compiles activation-normalized accepted history, historical roots, played Stable Cards, and the shared ONTIC physical context from that same request. |
| Mistaken Action | `_resolve_mistaken_fast` performs the complete positive census first, then at most two exact factorized Source cuts (`integrated.py:339-391`). |
| Current action | `_compile_current` gives the final disabled mask to `prepare_current_action`, the protected writers, and `_prepare_action_plan`; it retains current and compact fit (`integrated.py:434-463`). |
| Complete fit | `_capacity_fit` conjoins chronology exact/protocol, accepted completeness, Mistaken capacity/validity, current completeness, selected compaction, and the all-false certificate (`integrated.py:466-483`). |
| Current fold | `_classify_current_streaming` derives selected row gates internally, normalizes a `_FastProgram`, conjoins context canonicality/frame/fit, then chooses scalar, axis, or pair algebra (`integrated.py:494-538`). |
| State/result | `evaluate_selected_action` gates semantic output in the fold and adopts chronology state only under final `fold.valid_input` (`integrated.py:541-584`). |

This ordering matches the protected selected operation: resolve historical
Mistaken state before preparing current Sources, then classify only the chosen
current action against the exact current ONTIC frame.

## 4. Semantic findings

### 4.1 Observer coordinate and shared base — PASS

`target_boundary=evidence_boundary=B`, the outer observer is
`current_player[B]`, and the same request is passed through retained chronology,
accepted roots, historical queries, current compilation, and ONTIC frame lookup.
The shared context is built before current convention rows from the accepted
literal plan at this coordinate. Under the reviewed all-false and shared-base
lemmas, current clue-branch restrictions and relationship packages are
inactive, standard-copy rows are root-invariant, and the same exact correlated
physical relation applies to every historical stage and the current fold.

The final wrapper additionally requires `context.valid_input`, exact packed-tail
satisfiability equivalence, and `context.frame_id==frame_id`. Because the
context and frame are compiler-owned inside this call, the standalone forged-
subdomain and cross-request context counterexamples are unavailable.

### 4.2 Retained root-72 padded scatter correction — PASS by source

The predecessor storage helper clipped padding roots onto the final live slot.
For `cached_through[o]=71`, target 72, fast roots `[72,73,74,75,76]`, and
selected mask `[T,F,F,F,F]`, five repeated index-72 `.set` updates could race a
real row against padding while the cursor advanced.

The frozen dependency now computes:

```text
root_capacity = state.row_valid.shape[1]
target_roots = where(selected, roots, root_capacity)
scatter(..., target_roots, mode="drop")
```

(`chronology_retained.py:543-579`). Live roots remain unique and in range;
every inactive root becomes the one-past-end sentinel and is dropped. The real
root-72 row therefore cannot collide with padding. All mirrored candidate,
input, validity, frontier, and row-valid payloads use the same target mapping.

The added direct regression constructs exactly this one-live/four-padding edge
and checks row 72 plus cursor advancement
(`test_chronology_retained.py:110-144`). I inspected but did not execute it.
The coordinator reports the transitive integrated protected B0/B1 nodes passed
after this change. Maximum-boundary full integration, short backlogs 2--4,
repair/restore routes, and batch scatter remain execution gates, not source
counterexamples.

### 4.3 Accepted history and capacity provenance — PASS

The adapter's atomic accepted compiler retains separate `A_safe` and
activation-normalized `A_complete`. Source, relationship, Play/Discard, and
active clue demand must fit; an inactive clue's raw false return is normalized
away. Thus an ordinary accepted Play/Discard no longer causes the false
rejection found in the standalone streaming producer, while a demanded atomic
append overflow still fails closed.

`_capacity_fit` carries chronology exact/protocol, accepted completeness,
Mistaken fit/validity, activation-normalized current fit, selected raw-row/
physical-width compaction fit, and `plan_all_false_certificate` into final
validity. No caller-supplied fit Boolean exists on `evaluate_selected_action`.

### 4.4 Corrected Focused pair certificate — PASS

Protected `append_save_principle` emits authentic positive Save-Principle
Follow rows that can reuse one guarded physical set. Protected Focused writers
separately emit the exact positive-Follow/negative-Violation pair for each
guarded Focused set. The predecessor adapter selected all source-free one-set
rows, then rejected the Save row for having the wrong classifier.

The current predicate requires:

```text
valid AND source_id == -1 AND set_count == 1
      AND classifier_id == FOCUSED_CLUE
```

before enforcing the exact pair census (`adapter.py:225-274`). The Save row is
correctly outside this **Focused** theorem. Duplicate, missing, wrong-action,
wrong-polarity, noncanonical, or orphaned Focused halves still fail. The added
Save-Principle regression is a useful tripwire; I verified the correction from
writer and adapter source rather than from test success.

### 4.5 Factorized Mistaken Action and Turn 0 — PASS, conditional

The adapter authenticates the current-emitted historical Violation fragment:
Focused, Finesse/2-Save set ownership, Good Touch, the reviewed scalar families
including MCVP, and positive Source-sensitive Play Response. It checks every
root's selected-row fit, accepted safety/completeness, physical ownership,
Source mapping/metadata, frame geometry, played Stable Card, base tail, and
family rank before a valid result escapes.

Each classifier computes asserted union minus retracted union. Source masks
scan roots chronologically, query before installing the Source born at that
root, and use Stable Card IDs. The optional second pass runs only after the
first cut and requires the final disabled set to be stable. This is the
protected monotone Mistaken reduction for the reviewed writer fragment.

`_resolve_mistaken_fast` performs the complete positive historical Violation
census before calling `_factorized_history_fast`. Turn 0 and any complete
no-positive case therefore skip normalizer, family packing, and hybrid
compilation at scalar runtime. `_empty_mistaken_result` still checks root fits,
frames, accepted safety/completeness, and coordinate validity, so overflow does
not masquerade as an exact empty proof.

### 4.6 Streaming historical family packer — PASS; harden locally

The normalizer's fixed five slots per license are license-major and the license
table must be a canonical counted prefix. `_pack_routes_streaming` loops only
through `license_count*5`, maintains per-root/family stable counters, writes the
pre-increment slot if it fits, and increments even on overflow
(`integrated.py:142-193`). The exact family capacities/offsets
`(1,1,5,34)/(0,1,2,7)` match the factorized descriptor layout.

The current writer census makes Focused, Finesse, 2-Save, and Good-Touch routes
mutually exclusive, so `argmax(route)` is exact on reachable rows. The helper
would silently select the first family for a private overlapping `_Routes`
input. Harden it without changing the theorem:

```text
route_count = sum(route_matrix, axis=1)
ir_valid &= all(route_count <= 1)
active = (route_count == 1) AND root_in_range
```

Add zero/exact/exact+1 capacity cases, interleaved roots, inactive suffixes,
bad counts/roots, and intentional overlap. Also remove the duplicate identical
`_license_routes(...)` call in `_factorized_history_fast`; it is not a semantic
bug but needlessly enlarges the staged graph if common-subexpression elimination
does not remove it.

### 4.7 Historical hybrid compiler — PASS by source

Each root's 42-slot descriptor is stably compacted. Scan cost is the sum of the
smaller allowed/excluded identity side over four axes. At cost at most 512, the
sparse backend ORs exact identity bitsets and intersects axes. Above it, the
rank-2/8/16/42 pair backend performs the same exact rectangle unions. Family
IDs and canonical tails survive either route, and backend validity reaches the
final Mistaken result. The threshold is representational, not semantic.

Evidence is much narrower than the algebra. Add exact differentials around
costs 511/512/513; rank-bucket edges 1,2,3,8,9,16,17,41,42; complement-heavy
masks; all families; empty unions; and final-word boundaries.

### 4.8 Current preparation and private streaming fold — PASS, conditional

The final Mistaken disabled mask has one internal producer. It enters
`prepare_current_action`, protected current writers, and `_prepare_action_plan`.
The compact selected plan and shared context therefore refer to the same
request and final Source stage.

The private wrapper then:

1. derives enabled rows with protected `_license_semantic_gate`, checking
   selected root/action, classifier/kind range, Source range/validity, and
   availability;
2. runs the reviewed normalizer, which rejects non-null Decision, Guard,
   required-Source, or Formula references; expected-false sets; malformed DNF;
   high identity bits; invalid fixed/frontier cards; and noncanonical prefixes/
   padding;
3. separates full-universe scalar groups from at most 180 nonconstant boxes;
4. encodes all `2 kinds * 2 polarities * 9 classifiers` without collisions;
5. conjoins internally derived context/frame/capacity/program validity; and
6. dispatches scalar, tiled axis, or exact pair reduction.

For each kind/classifier, the fold unions positive rows, unions negative rows,
and subtracts only after those unions. Rule-local Violation suppresses the
same classifier's Follow, then any classifier Violation suppresses hierarchy
Follow. It records a base witness for existential Violation and outside-base
witnesses for universal predicates, with explicit nonempty-base gating. This
matches protected activation, hierarchy, and empty-fold semantics for all nine
classifiers, including MCVP.

The axis route streams 128-word tiles, builds each axis union from the smaller
identity side, intersects four axes, and OR-scatters by group. The pair route
uses an exact int32-preferred pair join. Full scalar groups override the
corresponding physical union. Both consume the same exact packed base.

The capacity-fit current-writer rank audit gives nonconstant rank zero for
current clue/discard, at most 180 for an outer-observer Play (one scalar base
row leaves 180 Source rectangles), and at most 144 for the other-observer
source case. `_compile_fast_program` counts before packing and makes
`count>180` invalid, so it fails closed rather than publishing truncation.

The standalone `final-streaming-classifier` remains rejected at its public
boundary: its caller can forge context, Source cut, coordinates, and seven fit
Booleans, and its bundled accepted-fit producer used the raw false-on-ordinary-
Play/Discard bit. None of those fields is accepted here. The integrated module
uses only private fold primitives over compiler-owned values, which is the
atomic-wrapper correction that review required. Exposing these helpers or a
caller-built provenance object would reopen the rejection.

One hardening caveat follows from that boundary. Direct private calls to
`_classify_current_streaming` are not exact for arbitrary plans; for example a
caller could pass `capacity_fit=true` with a malformed unused Branch Decision,
while the helper omits the dense classifier's direct branch-domain check. The
public atomic path makes this unreachable because its internally computed
all-false certificate authenticates Branch/Guard structure. Keep the helper
private or give it an authenticated input type and explicit branch check.

### 4.9 MCVP — PASS by source; execution incomplete

`mcvp_enabled` is a static JIT argument placed in the canonical request.
Retained state stores only profile-independent literal physical domains;
accepted and current semantic writers rebuild under the chosen profile.
Historical scalar routing includes classifier 6 and the current 36-group fold
includes all nine classifiers. No stale profile-specific plan is retained.

All recorded integrated diagnostics and the two protected tests use
`mcvp_enabled=False`. Before promotion, compare the same authentic actions with
both static profiles, including a clue where the MCVP writer actually emits its
one scalar row.

### 4.10 Exact state adoption — PASS

The final state is:

```text
jax.tree.map(where(fold.valid_input, chronology.state, previous_state))
```

and `fold.valid_input` contains the complete integrated capacity/context/
normalizer/fold conjunction. A malformed schema may trigger speculative reset
or rebuild, but final invalidity returns every original leaf. A later accepted,
Mistaken, current, compaction, all-false, context, rank, or classifier failure
does the same. Follow and Violation are also false on the invalid fold.

The authored malformed-schema regression checks exact tree-value identity with
the incoming carry (`test_integrated.py:208-225`). Source inspection establishes
the broader final-validity gate; I did not execute the regression.

Archive advancement is an external workflow action after pre-transition
classification under ADR-0024. The benchmark times it separately. Production
must still own the atomic policy for valid adoption, invalid retry/fail-stop,
authority advance, terminal reset, repair, checkpoint, and restore.

## 5. Evidence review

### 5.1 Scalar diagnostics and current protected smoke

Three full-game artifacts record `integrated.py=a2b8fc...`,
`benchmark.py=3227a03...`, macOS arm64 CPU, JAX/jaxlib 0.4.33, one warmup, and
three timed repetitions per turn:

| Seed | Turns / valid | p50 | p95 | p99 | max | Historical pass counts 0/1/2 |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0 | 53 / all | 0.360750 s | 0.423747 s | 0.428007 s | 0.433492 s | 7 / 4 / 42 |
| 2 | 55 / all | 0.361853 s | 0.425545 s | 0.429027 s | 0.432577 s | 3 / 23 / 29 |
| 3 | 56 / all | 0.367355 s | 0.433290 s | 0.437759 s | 0.439045 s | 6 / 12 / 38 |

All report zero deadline exceedances and no full rebuild. The common compiler
record is 393,117 argument bytes, 144,602 output bytes, 91,614,856 temporary
bytes, and 21,412,320 generated-code bytes. Process maximum RSS ranges from
2,352,775,168 to 2,663,809,024 bytes under the recorded macOS convention.
Lowering is 4.269--4.687 seconds; compilation 16.397--16.468 seconds.

These runs preceded the transitive chronology hash `30ea51...`; their two-file
manifests cannot distinguish it from predecessor `517b7a...`. The repaired code
only changes padded root storage and these games stop before boundary 72, so
their observations remain useful predecessor diagnostics, not current full-
graph evidence. The 144,602-byte result includes the 144,304-byte logical
retained state plus result/status fields.

Every file labels itself `MEASURED_DIAGNOSTIC_NOT_QUALIFYING`. None compares
the protected oracle, enables MCVP, reaches boundary 72, exercises repair/
rebuild/restore, establishes batch memory, or proves semantic parity.

The coordinator reports that the authored protected B0 and positive-history
B1 tests both passed after the root-72 correction and private streaming
integration (`..`, exit 0). That is useful current-transitive-source author
evidence. It covers two coordinates with MCVP false and is not an independent
run or a full-game differential.

One separate B53 experiment reports all six dense-versus-private-streaming
semantic fields equal. Its selected action is a clue and the streaming program
is scalar (`rectangle_count=0`, `scan_cost=0`): dense p50 0.067498 seconds and
219,168,560 temporary bytes versus streaming p50 0.000454 seconds and
88,654,808 temporary bytes. The result/script hashes are respectively
`21bd98da...` and `24bc9a18...`. This is a valuable predecessor diagnosis, not
evidence for axis/pair paths or the complete current integrated operation.

### 5.2 Raw provenance is demonstrably incomplete

Every result hashes only `integrated.py` and `benchmark.py`, despite a large
dynamically loaded graph. The defect already changed behavior under an
identical recorded manifest:

- `raw-diagnostic-seed1-invalid-boundary.json` and
  `raw-diagnostic-seed1-certificate-fix.json` both record the same
  `integrated.py=7cc682...` and `benchmark.py=3227a03...`;
- the first becomes invalid at B10 because the predecessor adapter rejects an
  authentic Save-Principle row;
- the second becomes valid after only `historical-factorized/adapter.py`
  changes; and
- neither JSON records the adapter hash.

The current chronology-only change creates the same ambiguity for all three
`a2b8fc...` diagnostics. Matching raw `source_hashes` do not identify executable
semantics.

Patch `benchmark.py` to hash the complete transitive graph in section 2.2 plus
decisive protected owners, store a deterministic manifest digest, and fail if
anything changes between lowering and persistence. Record exact preset digest,
command, static profile, warmup/repetition policy, machine/device, and source
status. Keep protected differentials in a separate supervised process so oracle
expense cannot contaminate or erase timing evidence.

### 5.3 Required semantic evidence

Before semantic promotion, add current-hash protected comparisons across full
authority-valid games and independently chosen early/middle/late actions;
all nine classifiers; MCVP off/on; zero/one/two Mistaken passes; Source birth
and disabling; Save-Principle set reuse; negative rows; repairs and generation
changes; empty bases; every capacity edge; invalidity injected at each stage;
and short/full suffixes ending at boundary 72. Compare all six fold fields when
testing the private reducer, not only final Follow/Violation.

For the current fold specifically, exercise scalar, axis, and pair paths,
rank 0/1/144/180/181, scan costs 319/320/321, complement-heavy masks, final
word padding, and exact dense/protected parity. Authored tests are tripwires,
not an equivalence proof.

## 6. Batch, control flow, and memory — REVISE

The current integrated module exports only a scalar JIT. In that scalar:

- the no-positive `lax.cond` guards factor IR construction;
- the validated-positive `lax.cond` guards hybrid compilation;
- `lax.map` serializes the 72 historical root compilers;
- the family packer retains `[72,41,4]` masks plus counters rather than a
  root-by-all-rectangle broadcast; and
- the current fold keeps compact program data and tile-wise witnesses on its
  scalar/axis route, with a fixed exact pair fallback.

Those source controls do not define production batching. A naive outer
`vmap(evaluate_selected_action)` can turn per-lane scalar conditionals into
selects and replicate axis and roughly 56 MB pair-join buffers across lanes,
while vmapping complete chronology, accepted-plan, physical-context,
current-plan, and fold storage before lane compaction. The standalone streaming
component's public batch API cannot be substituted because its authority
certificate remains rejected.

A concrete stress mix is one B0/no-positive lane, one late two-pass lane, one
invalid lane, and one root-72 short suffix. Semantics require exact lane-order
scatter and previous-state preservation; physical execution requires that B0
and padding avoid expensive work and that compact padding never collides with a
real lane/root.

Patch-ready direction:

1. start with a static-chunk `lax.map` over complete scalar lanes to preserve
   scalar conditionals and cap peak memory;
2. then compact only after cheap chronology/coordinate/status checks, run
   exceptional/full-history and positive-family bodies under scalar map, and
   scatter complete result/state trees by unique original lane IDs;
3. use one-past-end drop sentinels for every padded scatter; and
4. make final per-lane validity select both semantic result and retained state,
   followed by the actual runtime's archive/state ownership policy.

Measure heterogeneous widths 1,2,4,8,... to saturation: all-B0, all-positive,
mixed 0/1/2-pass, late history, invalid, repair/rebuild, MCVP profiles, and
root-72 suffixes. Inspect optimized HLO for conditional placement and report
makespan, throughput, compiler memory, device peak, process RSS, and failures.
Do not divide makespan by width and call it turn latency.

## 7. Integration blockers

### 7.1 Dynamic import identity

`integrated._load` reuses an existing `sys.modules[name]` without verifying its
resolved path. The integrated names are specific, but transitive
`historical-factorized/retained_integration.py` still uses the generic global
name `factorized`, and `adapter.py` imports that name. A preloaded unrelated
module can silently change or break the executable.

Use package-relative imports under stable unique names, or reject an existing
module whose `__file__` does not equal the required path. Add a sentinel
same-name preload test.

### 7.2 ADR-0024 lifecycle and API

The research operation returns `IntegratedSelectedResult`, mutable retained
state, work counters, and fit diagnostics. ADR-0024's training semantic surface
returns only stopped-gradient `FollowViolation`; the runtime owns archive and
state pairing, authority advance, terminal action, generation reset, repairs,
checkpoint/restore, and batch placement.

Wrap the prototype behind one private runtime carry. Commit the candidate state
only on complete final validity, pair it atomically with the exact archive
coordinate, define invalid/terminal/repair/reset behavior, authenticate or
recompute restores, and expose only the two Booleans. Keep diagnostics in the
profiler/evidence path.

### 7.3 Packaging and provenance

Create one immutable source snapshot with a README that states the exact
theorem, supported protocol, complete dependency hashes, evidence
classification, and current verdict. Remove generated bytecode and move raw
diagnostics to provenance-owned evidence storage. Do not make another
performance or parity claim from only the two-file manifest.

## 8. Final disposition

At the frozen scalar snapshot, the core composition has a defensible narrow
theorem:

```text
canonical five-player paired lane
+ same-coordinate retained chronology exact/protocol evidence
+ activation-normalized accepted/current fit
+ reviewed factorized Mistaken fragment
+ compiler-owned Source cut, compact rows, and shared ONTIC base
+ current program rank <= 180
+ every structural/capacity certificate true
=> exact protected Follow/Violation algebra
   and final-validity-gated retained-state adoption
```

That theorem is **PASS by independent source review**. The corrected Focused
certificate, root-72 drop sentinel, internal private streaming boundary, and
final state-wide selection close the four concrete predecessor defects
examined here.

The current candidate is nevertheless **REVISE**. Maximum-boundary and
adversarial execution are absent, batch composition is not implemented,
current correctness evidence is narrow and author-owned, and provenance/API
packaging is incomplete. Review the planned batch and evidence additions as a
new frozen delta before claiming integration readiness.
