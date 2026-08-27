# Independent source audit: canonical historical-license IR append stability

Date: 2026-08-26  
Reviewer: `/root/formulations_semantic_review`  
Method: read-only source, test, `AUDIT`, and existing proof-artifact inspection;
no test, Python, JAX, or benchmark execution  
Status: independent review evidence, not candidate approval or performance
evidence

## Result first

**Broad resolved-row claim: FAIL.** Canonicalized *emitted* Action Licenses and
resolved classifier truth for an arbitrary already accepted historical root are
not uniformly append-stable across one ordinary later accepted turn. The
historical Play/Discard compiler intentionally reads two fields at the selected
call's current target rather than only at the root boundary: current public
fireworks and current literal-gotten state. A later successful play or clue can
therefore change an old root's packed classifier rows even after current ONTIC
domains/copy factors and final Source activation are separated.

**Narrow clue-root theorem: PASS, source-scoped.** For a root that is a clue and
is already historical in both calls, its root-local, semantic-keyed clue IR is
append-stable under the strict ordinary-append contract in §8. This includes
clue-owned Action License payloads, physical predicate-set contents, direct and
relationship output payloads, Focused Interpretation creation facts, and
provenance payloads. It excludes dense row numbers, current-evidence ONTIC/copy
factors, and runtime Source activation.

**Play/Discard template seam: CONCEPTUAL only.** The formula *schema* for the
five generic classifiers and Save-response route is static. A redesign could
retain a symbolic template and re-evaluate its explicit current-target inputs,
but the current compiler stores only resolved true rows. This audit does not
prove a new symbolic compiler equivalent, bounded, or fast.

**Candidate/performance verdict: no promotion.** This result is an incremental
compilation seam, not an end-to-end algorithm, prototype, JAX result, or latency
claim.

## 1. Exact question and coordinates

Compare two selected-evaluation calls in one archive generation:

```text
q_B     = (generation g, outer observer o, target=evidence B, config kappa)
q_B+1   = (generation g, outer observer o, target=evidence B+1, config kappa)
r       = an accepted root with r < B
A_B+1   = archive A_B extended by exactly one ordinary accepted transition B
```

The same `o` is deliberate. Production normally rotates the selected observer
with the current player, so an implementation must retain separate observer
coordinates or miss this reuse opportunity. The root is already historical in
both calls. Reusing a current-candidate row at `r=B` after it becomes historical
is a different and unsound claim (§7.4).

This audit asks whether one may retain a **canonical semantic IR**, not whether
the freshly allocated 17-table plan has the same bytes or row numbers.

### Canonical IR used by this review

A lossless root-local key must include at least:

```text
RootKey = (generation, outer observer, root boundary, historical actor,
           accepted action ID, player/hand topology, MCVP/static config,
           compiler-schema version)

LicenseKey/Payload =
  (RootKey, rule-family/local-opportunity ordinal, classifier, Follow/Violation,
   polarity, multiset of (Stable Card ID, identity mask),
   canonical signed-DNF contents, Source transition key when present)

OutputKey/Payload =
  (RootKey, rule-family/local-opportunity ordinal, output kind, target/auxiliary,
   application rule, application meaning, subject kind/semantic subject,
   Stable Card/mask, canonical signed-DNF contents,
   Source transition key, semantic provenance parents)
```

The local opportunity ordinal or an explicit multiplicity is retained; this
audit does not assume duplicate rows are observationally irrelevant. Physical
predicate-set IDs, output/provenance row IDs, Decision/Guard row IDs, compact
Action License row IDs, and allocation offsets are links to rebuild, not keys.
Stable relationship IDs may be used because their defining coordinate is
`(source boundary, action ID, focus identity)`; obligations add prerequisite
order (`rules/relationships/identity.py:10-67`).

## 2. Authority and source set inspected

`SOURCE FACT`: `AUDIT` §§6.4-6.7 and §§7.3-7.8 own the selected call order;
§§8.3-8.9 own compiler/Source/history work; §10 owns five-player capacities;
§11 states what is rebuilt versus retained. In particular, every selected call
rebuilds observer preparation, plan, chronological meanings, both Source graphs,
fixed point, and exact state (`AUDIT:3892-3980,4348-4353`).

Direct owners inspected:

- archive append, draw/reveal memory, and repair admission:
  `replay/archive.py:335-571,573-724,726-879`;
- observer projection and actor preparation:
  `replay/projection.py:132-181,228-358` and
  `replay/preparation.py:138-153,196-378`;
- literal plan/base-row construction:
  `solver/plan_compilation.py:35-47,76-267`;
- accepted-root rebuild and root-coordinate selection:
  `history/interpretation.py:139-158,161-436`;
- Source installation, scan, advancement, and view:
  `history/source_graph.py:48-98,258-552`,
  `history/source_advancement.py:105-121,162-456`, and
  `history/source_view.py:52-288`;
- clue context and all clue Action License writers:
  `rules/clues/context.py:153-192,234-492`,
  `rules/clues/licenses.py:19-111`,
  `rules/clues/good_touch.py:21-32,63-214,262-408`,
  `rules/clues/save_principle.py:26-172`, and
  `rules/clues/mcvp.py:16-62`;
- clue physical/output/relationship writers:
  `rules/clues/action_plan.py:28-280`,
  `rules/clues/physical.py:30-139,140-338`,
  `rules/clues/output_storage.py:12-179`,
  `rules/clues/outputs.py:28-419,422-516`, and
  `rules/relationships/emission.py:27-284,292-772,780-972`;
- Play/Discard classifiers and writers:
  `rules/play_discard/classification.py:48-146`,
  `rules/play_discard/plan.py:22-176,179-284`,
  `rules/relationships/responses.py:36-151`, and
  `solver/action_licenses.py:11-96`;
- Source activation/Mistaken separation:
  `history/fixed_point.py:1-6,82-239,242-469`.

Existing independent context was checked but not treated as proving this seam:
`causal-epoch-lemma.md:247-303` and its independent review establish only the
maximal Source-transducer prefix and explicitly reject complete-root append
stability. This audit retraces the license/output writers and finds the sharper
Play/Discard counterexamples below.

## 3. Prefix and observer facts

### 3.1 Ordinary archive append preserves earlier checkpoints and Stable Cards

`SOURCE FACT`: `record_transition` writes transition `B` and checkpoint `B+1`.
Card actions copy checkpoint `B` into the new checkpoint, mutate only that new
row, reveal the acted card, and assign a draw the monotone new Stable Card ID
`archive.card_count` (`archive.py:372-456,480-568`). Clues likewise copy the
old checkpoint into `B+1` and intersect only the new recipient literal row
(`archive.py:581-655,664-723`). Existing Stable Card IDs are never renumbered by
slot compaction.

Read-only tests support, but do not fully prove, these facts:

- Stable Card identity survives slot compaction and zone movement
  (`test_canonical_replay.py:161-211`);
- a later accepted clue cannot alter a separately requested Boundary-zero
  preparation (`test_canonical_replay.py:368-384`);
- relationship/obligation semantic IDs replay from creation coordinates
  (`test_replay_architecture.py:24-45`).

### 3.2 Earlier actor/outer rows are boundary-bounded, but observer-specific

`SOURCE FACT`: actor preparation asks `observer_identity_domains` at the actor
row's own boundary for both historical actor and selected outer observer
(`preparation.py:220-313`). The owner comment explicitly excludes later
evidence (`preparation.py:235-240`). Projection suffix masking clears facts
after the requested evidence coordinate (`projection.py:289-358`). Therefore a
plain append does not change row `r` for fixed `o`.

Changing `o` is a real semantic change. Good Touch correlated-duplicate
construction tests `giver != outer_observer`, reads the outer observer's hand,
and distinguishes unresolved outer domains (`good_touch.py:113-189,285-299`).
Thus the same clue root can add/drop correlated Violation rows under another
observer. `outer_observer` is also persisted in output rows
(`output_storage.py:106-123`). An observer-agnostic cache is unsound.

### 3.3 Grounded Repair is not an ordinary append

`SOURCE FACT`: a Grounded Repair is generation- and availability-boundary
scoped and can be admitted after the relevant accepted prefix. Admission
intersects cumulative checkpoint rows from its declared boundary onward
(`archive.py:726-879`). The test at `test_canonical_replay.py:240-305` confirms
boundary/generation scoping and that preparation changes. A repair at or before
a root/source dependency invalidates its canonical IR; every repair changes the
current ONTIC evidence dependency when available to `q_B`.

## 4. Interpretation and Source-prefix audit

### 4.1 Current code rebuilds; it does not retain this IR

`SOURCE FACT`: `compile_chronological_knowledge` allocates and solves a fresh
literal plan, and `interpret_accepted_actions` reinstalls Sources, builds the
maximal graph with an empty disabled mask, and scans roots in chronological
order (`interpretation.py:161-436`). Each valid historical root receives
`root_request = request.replace(target_boundary=r)` and an action-local actor
boundary, while the enclosed replay retains selected-call target `B`
(`interpretation.py:139-158,352-402`). This last detail causes the negative
Play/Discard result in §7.

### 4.2 Maximal Source prefix is append-stable under the narrow contract

`SOURCE FACT`: clue Sources are compacted in chronological transition order;
an appended later clue does not renumber earlier Source rows while source
capacity fits (`source_graph.py:48-98`). `compile_source_graph` scans increasing
source boundaries and writes checkpointed geometry; old source `s` consumes
only its checkpoint, prior carried Sources, and the projection there
(`source_graph.py:381-488`). A view at `r` selects checkpoint `r` and excludes
unavailable later relationships (`source_view.py:52-85`).

One subtle current-evidence read does not defeat the ordinary-prefix result:
Source advancement uses `archive.card_identity_mask` when interpreting a
successful play (`source_advancement.py:211-223,241-310`). Any play already
successful before old checkpoint `r` wrote its revealed singleton into every
observer's next remembered checkpoint (`archive.py:480-496`); a later ordinary
append cannot change that old match/nonmatch fact. A retroactive Grounded
Repair remains an invalidator.

This re-establishes only the maximal graph compiled with empty disabled mask.
It does not establish stable ONTIC root truth, final disabled Sources, or final
Mistaken publication.

## 5. Writer-by-writer result

| Writer/family | Canonical payload at an already historical clue root | Dynamic or unstable part |
| --- | --- | --- |
| Focused clue | Ordinary Focused Follow/Violation masks name the focus Stable Card; guarded rows name canonical signed-DNF content (`licenses.py:36-111`) | dense predicate-set and license row IDs |
| Good Touch | Unary/correlated conditions name Stable Cards and masks and are fixed by root actor/outer rows plus maximal prefix (`good_touch.py:262-408`) | outer observer is part of key; changing it can change row presence |
| Save Principle | ordinary/guarded Follow payloads are root-context functions (`save_principle.py:57-132`) | output/source links and physical-set row IDs must be relinked |
| MCVP | resolved clue-root row is fixed only when `mcvp_enabled` and static config are keyed (`mcvp.py:22-62`) | config change invalidates |
| Direct clue outputs/Card Notes | application rule/meaning, subject Stable Card/action, masks, and DNF content are root-local (`outputs.py:28-419`) | output/provenance/focused row IDs are allocation links |
| Relationship outputs | stable relationship creation key and root-prefix semantic payload (`relationships/identity.py:10-67`; `emission.py:780-972`) | Decision/Guard/provenance dense links shift and Source activation is dynamic |
| Generic Play/Discard | formula schema and five classifier IDs are fixed (`play_discard/plan.py:234-276`) | resolved row presence can change with current target; broad append theorem fails |
| Save-response Play violation | focus Stable Card, output physical mask/DNF, classifier/kind, and owning Source transition are canonical (`play_discard/plan.py:22-176`) | dense source/output/set IDs relink; Source active/disabled status is query state |

`SOURCE FACT`: ordinary clue license storage writes null Decision, Guard, and
Source references (`license_storage.py:54-99`). Generic resolved Play/Discard
rows are packed only when their Boolean is true (`action_licenses.py:44-95`).
Save-response is the exception carrying a Source from its Focused
Interpretation, while its Guard is still null (`play_discard/plan.py:83-175`;
`outputs.py:455-482`). This agrees with the independently reviewed
`M_sv_guarded=0` census and does not make Source activation constant.

## 6. Narrow clue-root append theorem

### Theorem

Assume §8's ordinary-append contract. For any clue root `r < B`, let
`CanonClueIR(q,r)` be the multiset of canonical payloads from:

1. focused, Good Touch, Save Principle, and MCVP clue Action Licenses;
2. root-owned physical predicate sets by signed-DNF content;
3. direct clue outputs, Card Notes, Focused Interpretations, and provenance;
4. relationship packages/outputs by stable relationship and obligation keys;
5. Source dependency keys, without evaluating the final disabled mask.

Then:

```text
CanonClueIR(q_B, r) = CanonClueIR(q_B+1, r).
```

### Proof sketch

1. Ordinary append leaves every physical/literal/public checkpoint `<=B` and
   every existing Stable Card ID unchanged (§3.1).
2. For fixed outer observer, actor and outer domains at `r` are computed at
   evidence boundary `r`; later evidence does not enter them (§3.2).
3. Both calls treat `r` as archived because `r < B < B+1`, so
   `prepare_clue_context` selects the stored touched mask in both calls rather
   than recomputing hypothetical touches (`context.py:283-306`).
4. The empty-disabled maximal Source graph and its view at `r` have the same
   canonical prefix (§4.2). Thus effective gotten/identity geometry,
   relationships, and Stable Card routes supplied to the clue compiler agree.
5. Every clue writer in §5 is a deterministic fixed-shape function of those
   inputs, `RootKey`, and static config. Historical Source attachment tests
   `r < evidence_boundary`, true in both calls
   (`output_storage.py:51-55`; `outputs.py:450-460`).
6. Canonicalization removes allocation-order row numbers while preserving row
   multiplicity and semantic references. Therefore the canonical multisets
   agree.

The proof is deliberately not a claim about the bytewise plan, Play/Discard
resolved rows, current ONTIC factors, capacity failure behavior, final Source
activation, or exact root outputs.

## 7. Concrete failures of the broad theorem

### 7.1 Later successful play changes an old Play classifier condition

`SOURCE COUNTEREXAMPLE CLASS`: `_action_local_boundary` replaces root actor/hand
fields but leaves `boundary.replay.target_boundary=B`
(`interpretation.py:139-158`). `_ready_play_slot` evaluates prerequisite
fulfilment with `replay.fireworks[replay.target_boundary]`, not fireworks at
root `r` (`relationships/responses.py:36-82`).

Take an old Play root whose selected Stable Card is the focus of a retained
Connection and whose prerequisite identity is not yet fulfilled at `B`. If the
ordinary transition `B` successfully plays that prerequisite, the firework at
`B+1` fulfils it. Recompiling old root `r` can change `ready_play`, hence
`play_follow`/`play_violation` (`classification.py:92-107`), and because only
true contributions are packed, changes the old root's Action License multiset
(`action_licenses.py:44-95`). This is independent of ONTIC copy factoring and
final Source activation.

### 7.2 Later clue changes an old Discard classifier condition

`SOURCE COUNTEREXAMPLE CLASS`: response preparation reads
`literal_gotten_before[replay.target_boundary]` and projects it back onto the
root hand's Stable Cards (`responses.py:114-150`). Discard classification uses
that effective-gotten vector when selecting ordinary chop
(`classification.py:109-126`). A later ordinary clue at transition `B` can
touch another Stable Card that was present in the old root hand, changing the
chop calculation at `B+1` and therefore `trash_follow`/`trash_violation` for
the old discard root. Again the packed resolved license rows change.

### 7.3 Current ONTIC truth and final Source status change even when clue IR does not

`SOURCE FACT`: compiler-created ONTIC restrictions use current
`projection.card_identity_mask`, include cards born through current evidence,
and current Cardinality members include every evidence-born Stable Card
(`plan_compilation.py:104-159,181-261`). A draw/reveal/clue append can therefore
change an old historical root's exact feasible worlds. The Mistaken loop can
then prove a different root set and grow a different disabled-Source mask
(`fixed_point.py:242-469`). The workflow test at
`test_workflow_scenarios.py:1791-1818` demonstrates the intended class: a blind
accepted Play is later proven mistaken after identity revelation.

This does not contradict §6: current ONTIC/copy factors and Source activation
are expressly outside the retained clue IR.

### 7.4 Current-to-historical reuse changes source ownership

Output and Focused Interpretation writers attach a Source only when
`target_boundary < evidence_boundary` (`output_storage.py:51-55,97-99`;
`outputs.py:450-460`). A candidate clue at `r=B` has no accepted Source; after
append it is historical and may have one. The theorem therefore starts with
`r<B`; it does not reuse a current-candidate serialized row as an accepted-root
row.

### 7.5 Observer rotation is an explicit counterexample

The Good Touch dependency in §3.2 is enough to make unkeyed observer reuse
wrong. Production's selected observer is the current player at `B`
(`reconciled-review.md:236-244`), so consecutive turns generally select
different observer-keyed IR. A practical persistent design needs up to five
observer versions or a separately proved observer-neutral compiler.

## 8. Exact preconditions and invalidation contract

The narrow theorem requires all of the following:

1. same nonzero archive generation; no reset;
2. same player/hand topology, canonical-action numbering, schema version, MCVP,
   and other static convention configuration;
3. same outer observer `o`; historical actor/action/root coordinate unchanged;
4. root `r` already accepted and historical in both calls (`r<B`);
5. exactly one authority-accepted ordinary play/discard/clue append, with no
   mutation of earlier archive checkpoints;
6. no newly admitted Grounded Repair whose availability/dependency affects
   root `r` or its maximal Source prefix;
7. current evidence feasible in both calls;
8. Source installation and every relevant root package fit in both calls;
9. relationship views fit their compact capacity; no branch overflow creates
   an orphan package, and every required reference resolves;
10. canonicalization preserves row multiplicity, signed-DNF polarity/clause
    structure, three-valued application data, relationship route order, and
    Stable Card identity;
11. current ONTIC domains, births, standard-copy factors, Source disabled/epoch
    state, and final Mistaken snapshot remain separate dynamic inputs;
12. dense links are rebuilt from collision-free semantic keys; no unchecked
    hash equality is accepted.

### Required retained and dynamic state

```text
RETAIN PER (generation, observer, root, config/schema):
  clue-root canonical license/output/relationship payload multiset
  Stable Card and stable relationship/obligation coordinates
  maximal Source-prefix dependency/version
  exact capacity-fit certificate and repair dependency boundary

REBUILD OR UPDATE PER SELECTED QUERY:
  current observer projection and E_B domains
  evidence-born card set and residual/exact copy factors
  current fixed-evidence status
  Play/Discard current-target response inputs and resolved classifier rows
  Source first-disable/final activation and Mistaken publication
  dense Decision/Guard/restriction/output/provenance/predicate-set links
  all capacity/overflow statuses
```

### Invalidation rules

- generation reset: discard all versions;
- observer change: select another observer-keyed version; never alias it;
- config/topology/schema change: discard incompatible versions;
- ordinary append: append/reuse clue IR only under the theorem; always refresh
  current ONTIC/copy, Source/Mistaken, and Play/Discard dynamic inputs;
- Grounded Repair: always refresh current ONTIC/Source proofs; invalidate clue
  IR at and after the earliest affected root/source dependency (a conservative
  all-root invalidation is exact);
- any capacity-fit change, dangling semantic reference, malformed Guard, or
  unsupported writer: reject the specialization or use another hard-bounded
  exact path; never return stale cached semantics.

## 9. Row-ID shifts and capacity quirks

### Dense row IDs are not a persistent contract

`SOURCE FACT`: the literal plan is rebuilt before root emission. A new draw
increases the evidence-born base Identity Decision prefix
(`plan_compilation.py:237-260`), so every later clue Branch Decision ID shifts.
The Guard row may retain its own ordinal, but its `decision_id` link changes
(`branch.py:33-80`). Knowledge-frame IDs for an unchanged `(boundary, observer,
kind)` remain stable by formula (`plan_compilation.py:35-47`), while the growing
frame/restriction/cardinality prefixes change allocation counts and restriction
row IDs (`plan_compilation.py:76-159,181-236`).

Action Licenses are packed after preceding roots. Because generic Play/Discard
writers emit only true contributions, the §7 changes can alter preceding row
counts and shift every later Action License row. Output, provenance, Focused
Interpretation, physical-set, and relationship tables also use count-plus-local
allocation (`output_storage.py:38-63`; `outputs.py:442-482`;
`physical.py:55-117`; `emission.py:58-80,323-396,576-639`). Reusing serialized
dense IDs is therefore unjustified even when a particular table happens to be
prefix-stable in one trace.

### Five-player capacity envelope that gates the theorem

The audited/common packet fixes:

| Coordinate | Capacity/quirk |
| --- | ---: |
| live/padded hand | `4 / 5` |
| identities / Stable Cards | `25 / 50` |
| historical transitions/boundaries | `H=72 / 73` |
| archive transitions/boundaries | `T=89 / 90` |
| full Decisions / Guards | `1,058 / 112` |
| Knowledge Frames / Identity Restrictions | `1,460 / 77,098` |
| Cardinalities / Sources | `1,825 / 72` |
| Action Licenses / compact selected licenses | `19,862 / 181` |
| Output Contributions / Provenance | `2,785 / 3,600` |
| Physical Predicate Sets / formulas | `3,360 / 400` |
| compact Source-view relationships | `50` |

The full table and nested-payload ledger is at
`formulations/common-problem-packet.md:200-235` and `AUDIT` §10. `H=72` is not
the archive's `T=89`; the stable-key design must preserve that distinction.

Clue `append_rule_licenses` is all-or-nothing on table capacity
(`license_storage.py:31-101`), as are paired output/provenance appends
(`output_storage.py:38-179`). Generic `append_classification_licenses` computes
`within_capacity` but independently saturates/writes destinations below
capacity (`action_licenses.py:55-95`). Existing selected flow also discards or
fails to conjoin some capacity bits (`AUDIT` §§7-11; common packet
`249-254`). This theorem therefore applies only to supported capacity-fitting
inputs; it is not permission to normalize away present overflow behavior.

## 10. Relationship to the reviewed all-false physical quotient

The independently reviewed all-false Decision quotient proves that the
capacity-fit current-emitted selected/historical narrow query has no residual
Decision axis and can be evaluated over complete physical assignment `x`
alone. It does **not** make root compilation append-stable. The two results
compose as follows:

```text
stable clue-root semantic payloads  -> retain/relink where §8 permits
dynamic Play/Discard conditions     -> re-evaluate from current-target inputs
dynamic E_B/copy physical base      -> rebuild/update over Stable Cards
dynamic Source/Mistaken state       -> recompute exact activation/epochs
physical-only all-false query       -> fold the fully refreshed factors over x
```

No Identity/physical fusion is required: non-BRANCH Decisions disappear by
consumer dormancy. The physical assignment is still joint and must preserve
correlated routes, physical witnesses, and exact deck-copy limits.

## 11. Test evidence and missing validation

No existing test inspected here compares canonical root IR before and after an
append. The tests cited in §3 cover important prerequisites only. The workflow
corpus covers observer-equivalent outputs and later Mistaken behavior, not the
new cache seam.

Before any prototype relies on this theorem, add isolated, fixed-seed
differentials that:

1. compile every already historical clue root at `B` and `B+1` for each of five
   outer observers, canonicalize all owned payloads, and require multiset
   equality under ordinary appends;
2. cover every clue family, correlated Good Touch, Save response, Prompt,
   Finesse, delayed routes, and MCVP on/off;
3. separately require the Play/firework and Discard/literal-gotten
   counterexample classes to produce changed resolved rows;
4. compare relinked and fresh full plans at every dense-reference boundary;
5. force Grounded Repairs before/at/after roots, generation reset, observer
   rotation, new draws, terminal/final-round transitions, and exact capacity
   edges/overflow;
6. compare final selected and historical Boolean/rule masks, ever-disabled
   Source state, and final Mistaken snapshot—not only IR bytes;
7. run the eventual retained update inside the timed JAX path and report batch
   makespan/memory; this audit supplies no performance evidence.

## 12. Final review judgment

| Claim | Judgment |
| --- | --- |
| maximal empty-disabled Source prefix is ordinary-append stable | `PASS`, with observer/repair/capacity keys |
| canonical clue-root semantic IR is ordinary-append stable | `PASS`, under §8 only |
| arbitrary historical resolved Action License rows are append-stable | `FAIL` |
| old Play/Discard classifier truth is append-stable | `FAIL`, current-target firework/literal counterexamples |
| current ONTIC/copy factors are append-stable | `FAIL`, explicitly dynamic |
| final Source/Mistaken activation is append-stable | `FAIL`, explicitly dynamic |
| symbolic Play/Discard formula templates can be retained exactly | `CONCEPTUAL`; requires new differential compiler |
| this seam proves latency or qualifies a candidate | `NO` |

The useful exact seam is consequently smaller than “cache accepted root
plans”: retain observer-keyed, semantic-keyed **clue-root payloads**, relink
them into each fresh capacity-checked plan, and re-evaluate every field that is
defined at current evidence/target or Source activation. Any broader reuse is
contradicted by current source.
