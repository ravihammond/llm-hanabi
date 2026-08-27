# Integrated retained/factorized adversarial validation plan

Date: 2026-08-26

Status: `PLAN_ONLY_NOT_EXECUTED`

Review owner: independent of the integrated-candidate authors

Target:
`prototypes/hsm-realtime/candidates/integrated-retained-factorized/`

## 1. Result and scope

This dossier defines the minimum correctness and adversarial evidence needed
before the current integrated retained/factorized prototype can be called a
finalist. It is not evidence that the prototype passes any item. I did not run
pytest, JAX, an oracle capture, lowering, or a benchmark while preparing it.

The plan has two explicitly different tiers:

- **Minimum finalist gate (MFG):** every case marked `MFG` is mandatory, every
  protected/candidate comparison must have zero mismatches, and every legal
  game case must carry an authority certificate.
- **Extended coverage (EXT):** broader seeds, metamorphic permutations, and
  larger property samples. These improve confidence but cannot repair a failed
  MFG case.

The supported selected-action coordinate is five-player Hanabi, live hand size
four, one already authority-legal action, and the unchanged pre-transition
Replay Boundary. In a maximum-length game the last selected action is at
boundary 71; boundary 72 is terminal state, not another selected-action turn.
The fixed history/root arrays nevertheless have 72 slots. This distinction is
part of the capacity tests.

The candidate currently returns public Follow/Violation, an updated opaque
retained chronology state, validity/capacity facts, rebuild work, solved-root
count, and historical-pass count. It has no completed finalist corpus. Its
five existing integrated tests cover only boundary zero, one positive-history
turn, and three component packer/compiler comparisons
(`integrated-retained-factorized/test_integrated.py`).

`integrated.py:evaluate_selected_action` also does not own archive advancement
or the caller's state-adoption decision. A finalist integration must expose and
test one atomic carry that adopts `result.state` only with an accepted action
and valid result. Testing a hypothetical caller policy without a real composed
surface is not sufficient.

## 2. Authorities and evidence policy

| Authority | What this plan takes from it |
| --- | --- |
| `docs/h-group/*.md` and root `CONTEXT.md` | Normative convention rules, Observer-Legal Evidence, stable cards, three-valued applications, Sources, Mistaken Action, and unresolved source discrepancies. |
| ADR-0024 | Selected-action is one of two semantic operations; it classifies before transition and returns the narrow pair. |
| `docs/reference/hsm-runtime-complexity-audit.md` (`AUDIT`) §§4–7 | Exact current execution boundary, historical/current dataflow, two Source-graph builds, solver quantifiers, and observer coordinates. |
| `AUDIT` §§5 and 10 | Five-player capacities: `H=72`, `C=50`, `I=25`, 49 canonical actions including No-op, live hand 4, compact selected licenses 181, and full 17-table capacities. |
| `AUDIT` §11 | What current production retains (archive only) and what the replacement proposes to retain. |
| Protected current source and tests | Read-only differential oracle where they agree with the semantic contract. |
| `evidence/conventions/semantic-matrix-review.md` | Independently checked 29-feature/20-invariant concordance and discrepancies D01–D20. |
| `docs/reference/h-group-semantic-anchor-corpus.json` | Existing direct-Play, blind-Play, neither, parity-boundary, observer-privacy, and chronology anchors; non-five-player rows are seeds for lifting, not finalist evidence. |

Every result row must carry one of these expectation classes:

1. `NORMATIVE_AND_ORACLE`: convention sources and current behavior agree; both
   the invariant and exact current output must pass.
2. `ORACLE_ONLY_OPEN`: D01–D20 or advisory language leaves normative scope
   unresolved. Preserve current observable behavior exactly, but report that
   differential agreement does not resolve the convention.
3. `INVARIANT_ONLY`: the source states an information or state invariant but
   current HSM has no corresponding classifier row. Do not invent a final bit.
4. `MALFORMED_FAIL_CLOSED`: not a legal semantic input. Require invalidity,
   neutral public bits, and non-adoption of the proposed retained state; never
   compare it as a Hanabi convention outcome.

The fixed classifier vocabulary has nine rows (`rules/meaning.py:Classifier`):
Focused Clue, Play/Prompt/Finesse response, Good Touch, Save Principle, MCVP,
Early Game, and Trash-before-chop. General-strategy preferences in F17–F18
therefore need `ORACLE_ONLY_OPEN` treatment unless another authority supplies a
current rule mapping.

The protected aggregate `PreparedHistory.within_capacity` is not an oracle for
accepted-plan completeness. On trusted seed 0, boundary 3, prefix `[28,6,9]`,
it is false because the clue branch compiler returns false for the inactive
Play root; the actual stored packages fit and protected Mistaken resolution is
fit. The MFG compares the reviewed structural `accepted_complete` certificate
and protected fixed-point observables, not that false aggregate bit. See
`evidence/reviews/accepted-history-fit-certificate-review.md`.

## 3. Legal workload admission

### 3.1 Authority certificate

A case counts as a legal five-player workload only after its manifest records:

- five players, hand size four, game/deck identity, generation ID, boundary,
  current actor, complete accepted action prefix, selected action, and static
  MCVP profile;
- the raw authority legal-action mask at the selected boundary and proof that
  the selected bit is true;
- for every prefix action, `accept_transition` evidence with both `accepted`
  and `archive_consistent` true;
- an unchanged archive digest before classification and exactly one accepted
  transition only after classification;
- no use of No-op as an active selected action; and
- terminal evidence after the last accepted action for complete games.

Use the unmodified JAXMARL authority plus `CanonicalReplay`, following
`profiler/preset.py:initialize_profile_environment`, `acting_legal_actions`,
and `profiler/transition.py:accept_transition`. A custom source-worked fixture
must either supply the same raw-authority trace or an independently verified
full standard-deck/reachable-transition certificate. A hand-authored archive
with a fabricated legal mask does not enter the MFG.

Rare convention witnesses should be found by constraint-directed search over
seeded initial layouts and authority-legal action prefixes. Search output is
provisional until replayed from a fresh authority state and certified as above.
Extra players are not “neutral padding”: their visible cards can change Prompt
ownership, Finesse availability, duplicate/copy facts, and clue priority.

### 3.2 Corpus-owned legal games

Two checked-in corpora provide deterministic starting material:

- `profiler/data/preset_game_corpus_v1.json`: ten five-player seeds 0–9 with
  ordered sequences of lengths 51–56. The trusted loader and offline authoring
  behavior are anchored by `test_profiler_corpus.py` and
  `test_profiler_corpus_generation.py`.
- `validation/max-history-corpus/corpus.json`: seeds 0–3, exactly 72 accepted
  actions each, last selected boundary 71, final transition count 72, terminal
  true. The generator spends a legal clue when possible and otherwise discards
  slot 0, validating every transition against authority and replay.

Revalidate the authority certificate during capture; checked-in provenance is
not a substitute for detecting later source drift.

## 4. Oracle-capture boundary

### 4.1 Capture procedure

Oracle capture is an untimed, read-only diagnostic, separate from every
benchmark. For each static MCVP profile, a fresh process must:

1. pin the repository commit and SHA-256 hashes of protected source, candidate,
   dynamically loaded dependencies, fixture, and corpus;
2. reconstruct the authority/replay lane and incoming candidate state;
3. prepare the exact current-actor observer request;
4. call protected selected-action evaluation and the candidate on identical
   inputs, synchronizing both results before serialization;
5. for deep coordinates only, capture the protected chronological compilation,
   accepted history, fixed point, current plan, and narrow solve described
   below;
6. compare in-process and write one atomic machine-readable record; and
7. advance authority/archive and adopt candidate state only when the action was
   accepted and every candidate validity premise was true.

Do not use the callback-instrumented full profiler merely to obtain oracle
bits. A prototype-local capture driver may import protected functions
read-only. Complete-game capture should compile one fixed-topology callable per
static MCVP profile and walk the bounded action sequence. It must save every
turn, mismatch, timeout, and failure; it must not silently skip a slow turn.

Respect the repository guardrail if protected pytest anchors are executed:
one explicitly named H-Group test file (or selected nodes from it) per pytest
process, one process at a time, never a directory/glob/aggregate H-Group run.

### 4.2 Required capture record

Each JSON record must contain these exact fields:

```text
schema/status/case_id/expectation_class
git_commit/source_hashes/candidate_hashes/corpus_hashes
environment (Python, JAX/JAXLIB, backend, device, x64, flags)
coordinate:
  num_players, hand_size, generation_id, game_seed_or_deck_id,
  boundary, observer, actor, accepted_action_ids, selected_action_id,
  mcvp_enabled, authority_legal_action_mask, archive_digest
protected:
  follows, violates
candidate:
  follows, violates, valid_input, protocol_valid, chronology_exact,
  accepted_complete, historical_valid, current_complete,
  compact_complete, used_full_rebuild, solved_root_count,
  historical_pass_count
state:
  incoming_digest, outgoing_digest, adopted, fresh_rebuild_digest,
  action_alternative_state_digests
deep_oracle (when requested): chronology, history, fixed_point,
  current_plan, physical_context, selected_fold
comparison:
  exact_fields_equal, semantic_fields_equal, mismatch_paths
authority_certificate/semantic_invariants/open_discrepancies
```

Archive/state digests are only indexes. The record set must also retain the
canonical typed arrays or an exact lossless sidecar so a digest collision can
never establish equality.

### 4.3 Exact and representation-equivalent comparisons

| Layer | Required comparison |
| --- | --- |
| Public operation | Byte/Boolean equality of `follows` and `violates`; input archive unchanged during classification. |
| Candidate certificates | All seven semantic/capacity validity flags true on every supported legal case. Counts must be in range and agree with independently captured work. |
| Chronology | Exact pytree equality of `ChronologicalKnowledgeCompilation`: all 17 `plan` tables including counts, valid masks, payload and canonical padding; historical actor candidate masks; solver state; current hand validity/Card IDs/masks. |
| Accepted history | Exact historical roots, `source_by_transition`, canonical Source rows/payload/order/duplicates, source graph/view, and reviewed `accepted_complete`; do not require the defective raw aggregate fit to be true. |
| Mistaken fixed point | Exact `disabled_sources`; all `MistakenActions` fields (`count`, `valid`, transition, actor, action, nine-rule violation mask); per root/cut `satisfiable`, nine universal rule-violation bits, universal final violation, root fit, and pass count. |
| Current compilation | Exact current finalized and compact plan table values, final disabled cut, frame/root/action coordinate, and every capacity certificate. |
| Physical context | Exact `card_valid`, supported `identity_domains`, residual copy counts, frontier cards/validity, and satisfiable bit against protected matching/CSP results. Candidate packed world words are checked by decoded set equality, not byte-compared to a nonexistent protected format. |
| Selected fold | Exact satisfiable/nonempty status, nine universal rule-violation bits, final Follow, final Violation, and universal final Violation. Enumeration/interpretation counts need not match because the reviewed all-false quotient changes representation cardinality; equality of the represented physical-world relation and folds is required. |
| Retained state | Exact leaf equality between incremental state and an independent empty-state/full-catchup reconstruction at the same boundary, including canonical padding. Selected-action alternatives and MCVP profiles must produce the same literal chronology state. |

Protected deep capture follows the AUDIT §7 path:
`compile_chronological_knowledge`, `interpret_accepted_actions`,
`resolve_mistaken_actions`, `prepare_current_action`,
`compile_current_action_plan`, `_prepare_action_plan`, and the narrow solver.
Pin these private entry points by source hash; they are diagnostic evidence, not
a new public API.

## 5. Minimum complete-game and boundary corpus

Every row below runs with MCVP off and on. “All turns” means the actual selected
action at every active pre-transition boundary, sequential candidate state
adoption, protected parity, and authority advancement.

| ID | Exact legal workload | Required coverage | Tier |
| --- | --- | --- | --- |
| `GAME-P0` | Trusted preset seed 0, 53 actions | All turns; B0 no history; B3 prefix `[28,6,9]`; B18 action 4; B33 action 0; B51 action 0; terminal transition. | MFG |
| `GAME-P2` | Trusted preset seed 2, 55 actions | Independent natural complete game; early/middle/late/final-round turns and heterogeneous action kinds. | MFG |
| `GAME-M0` | Max-history seed 0, 72 actions | Every B0–B71; all 50 cards born where reached; final-round progression; terminal state at B72. | MFG |
| `GAME-M1` | Max-history seed 1, 72 actions | Independent maximum-history trajectory and later-turn state/cache behavior. | MFG |
| `GAME-P1,3..9` | Remaining trusted games, lengths 51–56 | Every turn and both profiles. | EXT |
| `GAME-M2,M3` | Remaining 72-action games | Every turn and both profiles. | EXT |

Additional all-legal-action snapshots use the same incoming state for each
action, discard every alternative outgoing state, then evaluate/adopt only the
corpus-selected action:

| ID | Coordinate | Purpose | Tier |
| --- | --- | --- | --- |
| `ALL-B0` | preset seed 0, boundary 0 | Severe no-history path; every authority-legal play/discard/clue; output state must be selected-action independent. | MFG |
| `ALL-B3` | seed 0, prefix `[28,6,9]` | Mixed clue/Play history; raw-fit false but `accepted_complete=true`; all current action kinds. | MFG |
| `ALL-B18/B33/B51` | seed 0 at the named prefixes | Positive-history roots, one/two-stage Source cuts, history-growth differential. | MFG |
| `ALL-B71` | max seed 0 at boundary 71 | Maximum legal selected boundary and final transition. | MFG |
| `ANCHOR-5P-B1/B2` | performance corpus `p5-b1-ambiguous` (seed 18750, prefix `[4]`) and `p5-b2-search-heavy` (seed 18755, prefix `[4,4]`) | Preserve existing five-player parity coordinates and all legal action outputs. | MFG |

Minimum complete-game parity is therefore 252 actual turns per MCVP profile
(504 protected/candidate comparisons) before all-legal and targeted cases. A
timeout is a recorded failed gate, not permission to sample the remaining
turns.

## 6. Concrete convention-targeted legal workloads

### 6.1 Workload definitions

Each named group below must be authored as a five-player authority-certified
case under §3. The target predicate is checked from the protected prepared
boundary before the case is admitted; matching only the final bits is
insufficient.

| IDs | Required precondition, action, and adversary |
| --- | --- |
| `PHY-PRIVACY`, `PHY-COPY` | Pair two observer-equivalent boundaries differing only in the actor's still-hidden physical identities; classify every common legal action and require equal observer projection/outputs. Separately exhaust one identity's copies with visible/played/discarded cards and require an apparently local edge to lose global support. |
| `STABLE-SHIFT`, `LITERAL-SPLIT`, `GROUND-NOTE` | Establish clue/meaning on a Stable Card, remove a card on each side in separate variants, draw/compact, then select its response. Require clue/source/obligation to follow Stable Card ID. Repeat one literal touch geometry under two interpretation domains; literal tensors equal, semantic rows may differ. Ground a note via public stack/copy/clue changes and require reason-labelled supported domains to narrow/retract. |
| `CHOP-0`, `CHOP-INTERLEAVED`, `CHOP-ALL`, `TRASH-FIRST` | No clues; interleaved touched cards; all four live cards clued; and clued known Trash to the right of an unclued chop. Select the legal discard alternatives and compare chop/Trash evidence plus final pair. The all-clued-known-Trash intersection is `ORACLE_ONLY_OPEN` (D16). |
| `FOCUS-RETOUCH`, `FOCUS-ONE`, `FOCUS-CHOP`, `FOCUS-LEFT`, `FOCUS-FINESSED` | Legal clues realizing respectively no new touches, exactly one new touch, multiple new including pre-clue chop, multiple new excluding chop, and a later clue touching one finessed-as-gotten plus one genuinely new card. Require the exact one Stable-Card focus before inspecting meanings. |
| `PLAY-COLOR`, `PLAY-RANK` | Color clue with focus compatible only with next needed rank; rank clue retaining at least three currently playable suits. Require nonfocus touches held and exact Focused Play domain. |
| `DELAY-ONE`, `DELAY-MISSING`, `DELAY-MIXED`, `DELAY-CHAIN` | One accounted prerequisite; a missing intermediate rank; mixed direct and delayed focus identities; and a complete multi-link chain. Require ordered correlated prerequisites, reject the missing-link route, and keep a mixed target waiting until every surviving alternative is ready. Later support-loss semantics are recorded under D12. |
| `DUAL-PLAY-SAVE`, `SAVE5-RANK`, `SAVE5-COLOR`, `SAVE2-VISIBLE`, `SAVE2-DOUBLE`, `SAVE2-DISCARDED`, `SAVE-CRITICAL` | A chop clue supporting both Play and Save; rank-5 chop save; same card color clue; visible live twin off chop; two copies simultaneously on two chops; one copy discarded; and final-copy non-5 chop. Require exact focused-meaning coexistence/reduction, visible-copy viewpoint, and copy counts. |
| `GT-USEFUL`, `GT-DUPLICATE`, `GT-TRASH`, `SAVE-BAD-SIDE` | Useful newly touched side, duplicate side touch, known-Trash side touch, and urgent Save whose side touch violates Good Touch. Require focus and side evidence independently; the last case must be final Violation despite Save evidence. `GT-TRASH` records D04 separately. |
| `MCVP-TEMPO`, `MCVP-FORCED`, `MCVP-CONNECTION` | Same old-card Tempo clue under static MCVP off/on; authority-forced clue/order-repair exception; and clue whose only new value is Prompt/Finesse connection. Require literal retained state equal across profiles and current exact differential. D03 remains explicit. |
| `EARLY-OPEN`, `EARLY-TRASH-DISCARD`, `EARLY-CHOP-DISCARD`, `EARLY-NO-ACTION` | Before any discard; after known-Trash discard; after ordinary non-Trash chop discard; and an opening state with no Level-1 clue. Compare current Early Game row and phase state. These are `ORACLE_ONLY_OPEN` because D01/D02 are blocking. |
| `PROMPT-ONE`, `PROMPT-SPLIT`, `PROMPT-SAVE`, `PROMPT-SEQUENCE`, `SELF-PROMPT` | Exactly one owner of qualifying clued candidates; same candidates split across two owners; documented Critical-Save suppression; three left-to-right candidates where two nonmatching plays precede connector; recipient-owned correlated connector/target pair narrowed by reveal. Require owner reduction, Stable-Card order, one-current status, and correlation. Label differences remain D06/D07. |
| `FINESSE-BASIC`, `FINESSE-SHIFT`, `PROMPT-BEFORE-FINESSE`, `FINESSE-GOTTEN`, `FINESSE-RETRACT`, `FINESSE-URGENCY` | Basic and shifted Finesse positions; observer-possible Prompt eliminating Finesse; later focus treating Finesse as gotten; removal/discard of candidate retracting response without transferring to draw; and a direct play competing with Finesse urgency. The last is invariant/current differential only because D10 has no total rule. |
| `MISTAKEN-ALT`, `MISTAKEN-ALL`, `MISTAKEN-TRANSITIVE`, `MISTAKEN-LATER-EVIDENCE` | Historical action with two complete explanations (one Follow), same geometry with following witness removed, downstream Prompt/Finesse Source chain, and pair of outer-observer boundaries where later evidence would expose hidden truth. Require universal-not-existential proof, exact disabled Source cut, transitive retraction, literal survival, and no retroactive actor knowledge. |
| `SEM-COEXIST`, `SEM-THREE`, `SEM-CARDINALITY` | Peer Play/Save applications with no Meaning Constraint; feasible worlds producing all/none/some support; and exact min/max constraint eliminating a locally valid meaning. Require provenance, no implicit one-hot, and exact TRUE/FALSE/UNRESOLVED reduction. |
| `STRATEGY-DELEGATE`, `STRATEGY-PLAY-SAVE`, `STRATEGY-DELAY-REVERSE`, `STRATEGY-COLOR-RANK`, `STRATEGY-RANK-REACH` | Five-player versions of threatened-chop delegation, direct Play versus Save, delayed Play leaving recipient free to discard, comparable color/rank clues, and rank clue reaching two cards. Preserve current behavior but do not turn advisory words into a new Violation (D11/D20). |
| `PRETRANSITION`, `COUNTERFACTUAL-FUTURE`, `HIER-NEITHER`, `HIER-VIOLATION-WINS` | Verify classification before archive transition; two cases differing only in future draw/reveal; authority-legal action with no applicable classifier; and Save plus side Bad Touch. Require no future leakage, both-false “neither” without a new label, and one hierarchy reduction with Violation precedence. |

Existing protected scenarios are useful source-grounded seeds, but their two-
and three-player results do not count as five-player evidence. Important
anchors are in `test_workflow_scenarios.py`: direct clue rules; 2/Critical Save;
Save plus Bad Touch; Prompt owner/ordered response; Finesse survival/removal;
failed Prompt; MCVP Tempo; correlated Trash/Early Game; hidden-truth privacy.
The five-player lifted cases must be independently authority-certified because
the added visible hands can change the semantics.

### 6.2 Feature/document coverage map

| Semantic features | Required workload IDs | Expectation |
| --- | --- | --- |
| F01 physical/observer | `PHY-*`, `GAME-*` | Normative + oracle |
| F02 stable cards | `STABLE-SHIFT` | Normative + oracle |
| F03 literal/interpretation | `LITERAL-SPLIT` | Normative + oracle |
| F04 current notes | `GROUND-NOTE`, `SEM-*` | Normative + oracle |
| F05 chop/Trash | `CHOP-*`, `TRASH-FIRST` | Mixed; D16 open |
| F06 focus | all `FOCUS-*` | Normative + oracle |
| F07 Play clue | `PLAY-*` | Normative + oracle |
| F08 delayed play | `DELAY-*` | Normative; D12 tagged |
| F09 Play/Save coexistence | `DUAL-PLAY-SAVE`, `SEM-COEXIST` | Normative + oracle |
| F10 5 Save | `SAVE5-*` | Normative + oracle |
| F11 2 Save | `SAVE2-*` | Mixed; D01/D19 tagged |
| F12 Critical Save | `SAVE-CRITICAL` | Normative + oracle |
| F13 Good Touch | `GT-*` | Mixed; D04 tagged |
| F14 Save Principle | `SAVE-BAD-SIDE` | Normative violation-wins |
| F15 MCVP/Tempo | `MCVP-*` | Static profiles; D03 open |
| F16 Early Game | `EARLY-*` | Oracle only; D01/D02 open |
| F17 chop delegation | `STRATEGY-DELEGATE` | Oracle/invariant; D11 |
| F18 clue priorities | remaining `STRATEGY-*` | Oracle/invariant; D11/D20 |
| F19 Prompt owner | `PROMPT-ONE/SPLIT/SAVE` | Mixed; D07 tagged |
| F20 Prompt order | `PROMPT-SEQUENCE` | Normative + oracle |
| F21 Self-Prompt vocabulary | `SELF-PROMPT` | Semantic correlation; D06 label open |
| F22 Finesse | `FINESSE-BASIC/SHIFT` | Covered shapes only; D09 |
| F23 Prompt priority/gotten | `PROMPT-BEFORE-FINESSE`, `FINESSE-GOTTEN` | Normative + oracle |
| F24 Finesse urgency | `FINESSE-URGENCY` | Invariant/current only; D10 |
| F25 Mistaken/Source | all `MISTAKEN-*` | Normative + exact fixed point |
| F26 symbolic/three-valued | all `SEM-*` | Normative + exact worlds |
| F27 selected operation | `PRETRANSITION`, every case | Normative + oracle |
| F28 counterfactual clue | `COUNTERFACTUAL-FUTURE` | Normative + privacy pair |
| F29 hierarchy | `HIER-*`, `SAVE-BAD-SIDE` | Current exact; D15 recorded |

This covers all 17 convention documents: overview (`PHY`, `PLAY`), figure
layout (`STABLE`, `LITERAL`, `GROUND`), chop/focus (`CHOP`, `FOCUS`), play and
clue interpretation (`PLAY`, `DUAL`), delayed (`DELAY`), 5/2/Critical Save
(`SAVE*`), Good Touch/Save Principle (`GT`, `SAVE-BAD-SIDE`), MCVP (`MCVP`),
Early Game (`EARLY`), Prompt (`PROMPT`, `SELF-PROMPT`), Finesse (`FINESSE`),
and general strategy (`STRATEGY`).

## 7. Physical, copy, and ambiguity adversaries

The following are mandatory in addition to the legal convention witnesses.

### 7.1 Exact physical support

- Reuse all seven reduced protected physical-CSP cases from
  `test_physical_csp_oracle.py`: ambiguous playable focus, exhausted rank-five
  edge, unsatisfiable playable focus, duplicate-copy correlation, matching
  removal, named-set min/max, and signed clue restrictions.
- Lift at least duplicate correlation, matching removal, and signed clue
  restrictions into authority-certified five-player selected-action cases.
- Exercise an empty domain, an exhausted singleton, negative residual count,
  two identical masks competing for one remaining copy, Hall deficiency with
  every local domain nonempty, and one unsupported edge whose deletion leaves
  global satisfiability intact.
- Require standard copy counts `(3,2,2,2,1)` in every suit, exact `C=50` card
  validity/birth masking, no high identity bits, and zero canonical padding.

### 7.2 High ambiguity

- Current ONTIC frontier sizes `n=0,1,2,3,4`, including four full 25-identity
  domains and an all-`25^4=390,625` physical base (`12,208` uint32 words).
- Chronological non-ONTIC frontier sizes through the reviewed `n=8` limit,
  with a width-8 exact differential against protected matching/full rebuild.
- Axis-backend cases with sparse singleton/low-popcount rectangles and pair-
  backend cases with balanced 12/13-identity masks. Both must equal the
  unbucketed exact compiler.
- Every rank bucket boundary: live descriptors 0, 1, 2, 3, 7, 8, 9, 15, 16,
  17, 41, and 42. Cross-family sparse layouts prevent a prefix-only false pass.
- Feasible worlds where no classifier applies, and an empty feasible relation,
  so universal truth is never obtained vacuously.

## 8. Retained-state, repair, fork, and failure adversaries

### 8.1 Successful lifecycle

1. `STATE-SEQUENTIAL`: start with `initialize_state`, evaluate/adopt every turn
   of `GAME-P0`, and compare each outgoing state to independent full catchup.
2. `STATE-SKIP`: evaluate B0, then present the same legal lane at B3/B18; require
   explicit full suffix catchup, exact output, and `used_full_rebuild=true`.
3. `STATE-ROTATION`: across five consecutive actors, require each observer's
   `cached_through`, row validity, candidate masks, and source evidence to
   advance independently without hidden truth crossing coordinates.
4. `STATE-ACTION-INDEPENDENT`: every legal selected action at one boundary must
   produce byte-identical outgoing retained state; current action semantics are
   not retained chronology.
5. `STATE-MCVP`: MCVP off/on compile as static profiles but produce identical
   retained literal state at the same archive boundary.
6. `STATE-TERMINAL`: classify B71, accept transition 72, preserve terminal
   archive/state, perform no selected evaluation at B72, then reset to a new
   generation at boundary zero.

### 8.2 Repair and branch invalidation

- Admit one valid Grounded Repair available from B0 after state has reached B6;
  require all affected observer suffixes rebuilt and exact protected parity.
- Repeat with a late repair available from B50 at B51; unaffected prefixes and
  other batch lanes must remain unchanged.
- Change birth/source evidence at an earlier boundary and require the earliest
  nonnegative cutoff, not only the current row, to rebuild.
- Fork two authority-certified lanes at prefix `k`, advance them with different
  legal suffixes under the same generation, then offer branch-A retained state
  to branch B. Prefix/source mismatch must trigger exact rebuild or fail closed;
  stale rows may not be reused.
- A different generation is accepted only with boundary-zero reset. A
  different generation at a nonzero boundary is protocol invalid.

Protected lifecycle anchors are
`test_canonical_replay.py::{test_stable_card_id_survives_slot_compaction_and_zone_change,
test_grounded_repair_is_scoped_and_reaches_observer_preparation,
test_grounded_repair_rejects_invalid_scope_and_truth,
test_later_transition_evidence_is_masked_from_earlier_preparation,
test_terminal_transition_precedes_archive_generation_replacement}`.

### 8.3 One-premise malformed state tests

Mutate exactly one field at a time in `RetainedChronologyState`: schema or
specialization version, topology/hand/root count, generation, observed cursor,
per-observer cached cursor, rebuild flag, row validity, mask/mirror, input
domains/hand IDs/hand validity/card validity, row-input certificate, frontier
count/bound, card birth boundary, and repair valid/allowed/excluded payload.
Also mutate one live literal-plan field, actor candidate mask, Source payload,
Source order/duplicate, root/action/observer coordinate, invalid high bit,
noncanonical tail/padding, required Source, Guard/Decision ID, branch domain,
or physical-set owner/polarity/expectation.

For every mutation require:

```text
valid_input == false OR protocol_valid == false
follows == false
violates == false
atomic caller does not adopt candidate.state
archive, authority state, and prior retained state are unchanged
```

If a recoverable cache inconsistency is intentionally rebuilt, require
`incoming_state_valid=false`, exact protected output, `used_full_rebuild=true`,
and a canonical repaired state. The policy for each field must be declared in
advance; the test may not accept either behavior opportunistically.

## 9. Source/Mistaken and capacity-edge constructions

### 9.1 Historical fixed point

Mandatory current-writer cases are:

- no positive historical Violation: `pass_count=0`, no family compilation;
- positive Source-insensitive root: exactly one stage-0 query;
- positive Source-sensitive Play-response root with no proof: no disable;
- a universally violating root whose nonliteral Source is disabled;
- one B51-style Source-sensitive root whose stage-1 query changes the enabled
  relation, reusing the compiled families and reaching a stable cut;
- equal duplicate Sources and multiple Save rows on one Stable Card, preserving
  exact canonical table order and payload;
- a literal Source that is never disabled; and
- an explanation pair with one Follow witness, proving that existence of one
  following world prevents Mistaken classification.

Compare every root/cut field in §4.3. Do not accept agreement only on the final
disabled mask.

### 9.2 Legal envelope versus schema envelope

Keep two labels in raw evidence:

- `LEGAL_REACHABLE`: generated and authority-certified Hanabi state.
- `SCHEMA_CAPACITY_STRESS`: exact well-formed or deliberately malformed table
  construction that need not coexist in a reachable game.

The MFG schema envelope includes:

| Axis/limit | Required edge cases |
| --- | --- |
| History/root `H=72` | B0, B71 legal; synthetic 0/71/72 live roots; root 72 must not fit a 72-row axis. |
| Sources `S=72` | 0, 1, 71, 72 valid rows; invalid 73rd; literal/nonliteral mix; source transition 0/71/out-of-range. |
| Cards/identities | `C=50`, `I=25`, all cards born, all identity copy counts consumed exactly, invalid 51st card/high bit. |
| Full plan | Exact five-player capacities from AUDIT §10.2: Decisions 1,058; Guards 112; Frames 1,460; Restrictions 77,098; Cardinalities 1,825; FI/Connections 288; Prerequisites 1,152; Witnesses/Obligations 576; Progress 288; Action Licenses 19,862; Sources 72; Provenance 3,600; Outputs 2,785; Physical Sets 3,360; Formulas 400. Test full valid prefix and first-overflow rejection per writer family where constructible. |
| Compact current/history | selected license rows 180, 181, and 182; only 181 fits. Test direct physical width four and malformed fifth live direct card. |
| Factorized rank | fixed 42 slots partitioned Focused 1, Finesse 1, 2-Save 5, Good Touch 34, ordinary Source 1; exact full rank and one overflow in each family. |
| Physical relation | four frontier axes, `25^4`, 12,208 words, last-word tail zero, empty/nonempty bases. |
| Mistaken passes | 0, 1, and exact two-stage; a requested third change must be rejected as outside the proved current-writer specialization, never looped unboundedly. |

An inability to construct a reachable state saturating a full table is not a
failure of the schema test, but it must never be reported as a measured legal
game. Conversely, passing synthetic capacities does not replace B71 legal
evidence.

## 10. Reduced exhaustive and property validation

### 10.1 Exhaustive reduced oracles

1. **Physical support:** for 0–4 cards and a 3-identity reduced deck, enumerate
   every nonempty/empty domain subset and every residual count in 0–2. Compare
   satisfiable and every supported edge with an independent assignment
   enumerator. Add exhaustive two-card/three-identity Hall and duplicate cases.
2. **Signed rectangles:** for a 2-identity, up-to-four-axis universe, enumerate
   positive and negative MATCH/EXCLUDE clauses, empty clauses, classifier and
   polarity groups, then compare decoded candidate worlds/folds with a scalar
   per-world evaluator. Malformed/noncanonical DNF must fail closed.
3. **Three-valued applications:** enumerate every nonempty feasible-world
   subset and each application truth subset; require TRUE iff all worlds,
   FALSE iff none, UNRESOLVED otherwise. Add independent peer applications and
   min/max Meaning Constraints.
4. **Mistaken/Source:** with `H<=4`, `S<=4`, enumerate current-writer-valid
   root/source mappings, literal flags, positive Violation world sets, and
   disabled cuts. Compare candidate two-stage result with a scalar monotone
   fixed point. Enumerate malformed mappings separately and require rejection.
5. **Retained chronology:** enumerate reachable action-kind prefixes through
   length four across all five actor seats, every selected outer observer, and
   append/skip/fork schedules. Compare incremental compilation/state with full
   rebuild at every prefix.

Exhaustive tests must report the exact instance count, maximum frontier/rank,
and zero mismatches. “Fixed seed” is not exhaustive evidence.

### 10.2 Fixed-seed properties and metamorphisms

Use fixed, recorded seeds and shrink/store every counterexample. Properties:

- arbitrary reduced domains/residual counts through n=8 versus brute force or
  independent matching;
- suit permutation, player rotation, and copy-slot permutation preserving
  public semantics produce correspondingly permuted/equal outputs;
- swapping only still-hidden own identities leaves observer projection and
  classification unchanged;
- slot compaction changes slot coordinate but not Stable-Card obligations;
- adding unavailable future evidence cannot affect an earlier boundary;
- adding an alternative following explanation can only prevent, never create,
  a Mistaken proof under the same Source cut;
- disabling more nonliteral Sources follows the reviewed antitone relation and
  never disables literal facts;
- rank bucket and sparse/pair backend choice never changes decoded worlds;
- repeated identical call is deterministic and returns identical state; and
- permuting batch lane order only permutes results/states.

## 11. Batch and repeated-state validation

The integrated candidate needs an explicit complete batch API before it can
pass this section. Applying an unrestricted outer `vmap` to scalar family
materialization is not acceptable evidence.

### 11.1 Required heterogeneous chunk

One eight-lane chunk contains, in fixed order and then every cyclic permutation:

1. B0/no positive history;
2. B3 mixed `[28,6,9]` with false raw fit but complete structure;
3. B18 positive history;
4. B51 two-stage Source cut;
5. early Grounded Repair/full suffix rebuild;
6. one malformed retained state (fail closed, no adoption);
7. MCVP-on Tempo boundary; and
8. B71 maximum-history selected action.

Compare complete scalar execution with the explicit chunked result and outgoing
state leaf by leaf. Verify that an exceptional repair/malformed lane cannot
force state changes, hidden evidence, or false work counts in peers. Exercise
all-no-positive, all-positive, and repeated-identical chunks separately.

### 11.2 Widths and scheduling

- Semantic equality widths: 1, 2, 4, 8, 16, 32, and 64, with a final partial
  chunk/padding case.
- Production-shape validation: logical width 1,024 (the checked-in training
  width noted by AUDIT §6.9), processed by a declared static safe chunk size.
- Record whole-batch makespan, throughput, executable/buffer memory, and peak
  observed memory later; never divide makespan by lanes and call it measured
  per-turn latency.
- Require scalar `cond`/compacted `lax.map` semantics for positive expensive
  lanes and prove from HLO/buffer evidence that inactive/no-history lanes do not
  retain per-lane `[H,5,12,208]` family outputs.
- Repeat the same state/action to expose reuse, then alternate every lane's
  boundary/profile/action to expose SIMD divergence. Compile static MCVP-off
  and MCVP-on executables in advance; no runtime-profile recompilation.

Batch semantic tests are correctness evidence. Their timings belong only in
the separately defined benchmark harness with synchronization and fresh-process
reproduction.

## 12. Bounded protected anchors and capture schedule

These protected test nodes are the smallest existing source-grounded anchors.
They may be run later in selected groups, never now and never as a whole
directory:

| One-file process | Selected nodes/purpose |
| --- | --- |
| `test_workflow_scenarios.py` | direct clue; 2/Critical Save; Save plus Bad Touch; Prompt unique owner/ordered response; Finesse survival/removal; failed Prompt; MCVP Tempo; correlated Trash/Early Game; compaction privacy. |
| `test_physical_csp_oracle.py` | all seven parameter IDs under `test_selected_action_training_matches_bounded_physical_oracle`, plus global-edge removal. |
| `test_canonical_replay.py` | stable-card compaction; scoped/invalid repairs; later-evidence masking; terminal generation replacement. |
| `test_replay_architecture.py` | relationship identity, selected/profile evidence equality, narrow JAXPR, and Follow/Violation/neither precedence. |
| `test_capacity_proofs.py` | five-player retained shapes, width-one plan identity, writer emission census, and fixed-point bound. |
| `test_selected_rollout_timing.py` | direct selected parity for active lanes and heterogeneous terminal prefixes; this validates topology, not kernel latency. |

The MFG should not depend on subprocess profiler text. Use a dedicated
prototype-local oracle capturer for the five-player cases, with these bounded
protected nodes as independent regression anchors.

Recommended serialized capture order:

1. generate and authority-certify manifests only (no HSM);
2. run reduced scalar/exhaustive non-JAX oracles;
3. capture `ALL-B0`, B3, B18, B33, B51 and the targeted convention cases;
4. capture `GAME-P0`, `GAME-P2`, `GAME-M0`, `GAME-M1`, one game/profile per
   fresh process so a failure is localized;
5. run candidate comparisons from the immutable captures and also direct
   in-process comparisons to detect serialization defects;
6. run retained lifecycle/malformed-state tests;
7. run scalar/chunk/batch semantic equality; and
8. only after correctness freeze, execute the separately reviewed benchmark.

Each phase stops on the first semantic mismatch, preserves the full
counterexample, and opens a correction/re-review cycle. A slow protected oracle
is allowed to be expensive during evidence capture; a timeout remains an
unmet correctness gate.

## 13. Minimum finalist exit checklist

The candidate is not ready for performance qualification until all are true:

- [ ] Every MFG legal workload has a fresh authority certificate.
- [ ] Both static MCVP profiles have zero public and deep-oracle mismatches.
- [ ] All actual turns of the four minimum complete games pass; B0 and every
      B71 maximum-history turn are included.
- [ ] All 29 semantic features and all 17 convention documents have at least
      one five-player targeted witness, with D01–D20 scopes reported honestly.
- [ ] Observer privacy, historical-actor privacy, stable cards, three-valued
      applications, exact copy constraints, and counterfactual containment pass.
- [ ] Protected/candidate Mistaken roots, rule masks, disabled Sources, and
      one/two-stage cuts match exactly; the B3 raw-fit defect is not laundered
      into a false failure or false success.
- [ ] Incremental, full-catchup, repair, fork, reset, observer rotation, and
      terminal state agree; invalid results are never adopted.
- [ ] Reduced exhaustive tests report complete instance counts and zero
      mismatches; randomized tests retain every counterexample.
- [ ] Legal B71 and synthetic `H=72/C=50/I=25/L_s=181/rank=42` envelopes pass,
      with every overflow failing closed.
- [ ] Scalar, explicit chunk, and heterogeneous batch outputs/states are exact
      through width 64 and logical production width 1,024.
- [ ] Independent semantic, complexity, JAX/memory, and adversarial reviewers
      inspect the frozen hashes and raw evidence.

Passing this checklist establishes a finalist-quality correctness dossier, not
the sub-second result. The complete selected-action path must still satisfy the
separate warmed latency, maximum, first-call, memory, and batch benchmark gates
on declared hardware. Any missing authority witness, protected timeout,
unresolved mismatch, or unrun MFG row leaves the correctness goal unachieved.
