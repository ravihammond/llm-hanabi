# Actor-context calculation: preserve counterexamples before taking complements

Criterion 4.04 correctness investigation, 2026-10-03. Follow the strict order in
the [master checklist](hgroup-tickets-4-5-checklist.md). This establishes a direct
actor calculation and its necessary merge rule through independent finite
oracles. It does not complete 4.04 or authorize work on later criteria. The
production building blocks below use the shared occurrence query and retain
original supplier cohorts in the existing record bank. Performance gates remain
deferred under the user's feature-first order.

## Production building block: one shared absence query

`identity_coverage.absence_occurrences` now compiles the target/source exclusion
as an identity-local occurrence factor. `refine_absence` uses it through the
existing `copy_grounding.repair_grounding` seam, replacing the former loop of
25 separately pinned repairs. Both existing callers use this calculation:
the conventional target comparison and the per-choice grouped comparison.

This is the existing weak-positive refinement, not a fresh target-promotion
query. The caller's strong-only absence mask and useful eligibility remain
authoritative. Preserve the original promised flags, physical/useful capacities,
minima, public live identities, pair exclusions and distinct-identity counters;
intersect any retained occurrence factors before projecting support.

For each relevant target identity j, complete assignments in the combined query
with target j satisfy exactly the old pinned-j query. Their union therefore has
exactly the old supported target identities. Multiple occupied target positions
are constrained to share an identity, preserving the old helper's broader
pinned-target meaning. An absent target requires zero incoming baseline support,
as both production callers guarantee. Inactive frames retain their original
post-visible-filter baseline, and unrelated identity bits remain unchanged.

The factor has at most 1,024 position subsets for the existing at-most-ten-card
frame. It does not construct complete hidden hands. No fixture-specific branch,
additional solver, persistent field, or presentation-side deduction was added.
This supplies a reusable calculation for actor absence; it does not yet retain
the complete universal actor predicate or fix the mixed-target production RED.

Executed validation:

- Before the change, both cases in `test_weak_positive_discard.py` passed.
- After the change, the same two production discard cases passed.
- Nine selected cases in `test_redundancy_projection.py` passed, including the
  independent assignment oracle, mixed strong/weak coverage, guards and complete
  alternative Finesse explanations.
- The fixed-revision changed-size check passed for 184 final-tree files.
- Independent source review checked both callers, shapes, padding, target
  equality, retained constraints and inactive-frame semantics.

Logs use `/private/tmp/hgroup-ticket4-absence-occurrence-` with suffixes
`baseline.log`, `regression.log`, `oracles.log`, and `size.log`. The mandatory
protected verifier completed with exit 1: zero games passed, four failed,
8,803 differences and zero replay errors. Its full `verifier.log` report contains
17,160 substantive lines (442,997 characters), SHA256
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.
The candidate source SHA256 is
`55240f1de0d58308bb6f838084dd018ee3d687984bf200cd3b8746b4360d6590`.
No memory/speed measurement or optimization was performed.

Root and independent reviews checked every difference again: 6,884 schema
additions across 3,442 cards, 1,845 category partitions, 17 captured-witness
corrections, 31 side warnings, 12 Minimum Value changes, and 14 other fields.
All 169 selected verdicts are preserved; only the existing unselected B4 action
at seed 0 boundary 46 changes catalogue verdict. All 45 saved assignments across
23 complete choices and all 43 side/value contexts were revalidated. No new
unexplained or incompatible change was found. These assignments validate their
captured constraints, not independent construction of the new query; their
unrestricted occurrence words provide no new nontrivial-factor coverage.

Fresh artifacts with the same prefix are `category-audit.json`,
`agent-category.json`, `agent-other-fields.json`, and `agent-review.md`.
Report equality is only a crosscheck. The protected verifier still fails, and
neither a clean pass nor complete 4.04 is claimed.

## Production failure and the decision it requires

The current production test
`tests/src/rl/conventions/h_group/test_discard_actor_knowledge.py` still fails.
The original trusted non-Chop target may be publicly dead R2 or live G2/B2.
Bob's two weak positive cards can each be G2/B2. Before the discard, G/G, G/B,
B/G and B/B are feasible. After the discard, only G/B and B/G should remain;
neither individual card mask narrows. Production still retains all four.
The rerun is recorded in
`/private/tmp/hgroup-ticket4-actor-knowledge-current-red.log`.

`discard_semantics.retain_discard_evidence` currently recognizes singleton-live
and public-dead-target fragments. This mixed target reaches neither. A producer
that simply requires a supplier for every literal live identity would also be
wrong in general: another observer hand can change actor feasibility and make
some of those identities impossible. The actor's entire uncertain hand must be
accounted for before determining what the actor knows.

The present calculation retains that uncertainty. It also demonstrates why the
existing existential actor reachability payload cannot simply be complemented
to implement universal action justification.

## One absence query per actor slot

Assume one interpreted ledger with independent direct card domains and no
Routes, supplier minima, or actor-owned coupled relationships. Keep all actor
slots uncertain. The [earlier derivation](hgroup-ticket4-actor-cut-bounds.md#direct-actor-contexts-without-a-fixed-rest-witness)
establishes these predicates for a symbolic receiving hand X:

```text
H_v(X) = a complete ordinary actor assignment exists in interpretation v
E_v,s(X) = a live absence counterexample exists for actor slot s
H(X) = OR_v H_v(X)
K_s(X) = occupied_s AND H(X) AND NOT OR_v E_v,s(X)
```

An E witness uses the target's original semantic domain, makes that target a
useful-copy claimant, and excludes every other independent positive source of
the target's chosen identity. Omission changes only the target's direct fields;
reimposing its original domain and promoting it cannot weaken ordinary
constraints. Consequently E_v,s implies H_v in this stated fragment. Ordinary
support also implies support with the target's own direct evidence omitted.
These implications are not established for general Routes.

E need not be split into 25 pinned-target questions. For each identity j, let
S be the receiving hand's occurrence subset and A the actor's occurrence subset.
The ordinary local factor checks domains, physical copies, and strong useful
charges. The E_s factor additionally applies these conditions when s is in A:

- j is publicly live and belongs to s's original domain;
- s contributes a useful charge regardless of its original direct role;
- no other actor slot in A has independent positive evidence for j;
- no receiving slot in S or fixed visible card supplies independent positive j.

When s is not in A, that identity imposes no target-specific exclusion. Every
actor slot must eventually occur, so this conditional local rule covers every
possible target identity without selecting one in advance. The target's own
positive evidence never acts as another supplier.

## Exact forward transition and safe merging

For a fixed receiver occurrence history, each query carries a packed word W.
Bit U says that actor subset U can be assigned using the identities processed
so far. Initially only the empty subset is reachable. At identity j:

```text
W_next = union of bits (U union A)
         for reachable U and locally permitted A with U intersect A empty
```

At the end, test the full occupied actor subset. The same transition handles H
and every E_s. With at most five actor positions, one query's subset family fits
in one uint32. This bounds an individual word, not the complete calculation.

For symbolic receiver histories, the candidate's sufficient continuation key is:

```text
(used receiver subset,
 complete vector of H_v and E_v,s reachability words)
```

Equal keys have identical permitted future receiver occurrences, identical
actor-word successors, and identical terminal knowledge predicates. Therefore
their receiver-support provenance may be unioned after checking key equality.
The proof depends on fixed interpreted direct inputs and on carrying any other
receiver constraint's continuation state as part of the key. It does not permit
ignoring receiver-only retained evidence or interpretation provenance.

After the complete identity sweep, first establish K for every slot and then
apply the shared discard priority. Earlier slots may use different E witnesses;
requiring those witnesses to be the same actor hand would strengthen the rule.
The executable oracle exercises post-opening discards with no required Finesse.
It does not provide symbolic Early Game alternatives or response obligations.

Each local actor occurrence family is downward closed: deleting actor positions
cannot break a domain, upper quota, or target/source exclusion. Composition
preserves this property. Positive lower requirements and general coupled
constraints do not inherit this argument automatically. Downward closure is
useful structure, but is not proof of a sufficiently small number of simultaneous
receiver continuation keys.

Ordinary H has a stronger matching structure: split each identity's physical
positions into useful-eligible positions and the remaining weak-only positions.
E_s cannot generally use that same encoding. With target s and two weak positive
sources p,q all eligible for j, physical capacity three, and useful capacity one,
E_s permits {s} and {p,q} but forbids both {s,p} and {s,q}. This fails the
exchange property required by that matching structure. The unified E query needs
the occurrence exclusions; simply promoting a target in ordinary Hall grounding
does not implement it.

## Concrete counterexample to unioning actor payloads

Use three live identities D, R, G. Actor slot 0 is D and slot 1 is R; neither
has positive evidence. The target is non-Chop slot 1 and Chop is slot 0. One
receiver card is R/G with weak positive evidence for R. Remaining physical
capacities before accounting for this receiver are D=1, R=2, G=1; useful ceilings
are one each. There are no other positive sources.

With receiver R, slot 1 is Duplicated and is the preferred discard. With receiver
G, slot 1 has a live absence counterexample and is not discardable. Both receiver
histories have the same final used-slot subset. Their actor words are:

| Receiver | Ordinary H | Absence E_0 | Absence E_1 | Target discard follows |
|---|---|---|---|---|
| R | 15 | 15 | 3 | Yes |
| G | 15 | 15 | 15 | No |

The word 15 includes actor subsets empty, {0}, {1}, and {0,1}. The word 3
includes only empty and {0}, so it contains no complete E_1 counterexample.
OR-merging the two payloads gives (15,15,15); complementing that merged E_1
incorrectly rejects the valid R receiver as well. This is a literal semantic
counterexample, independent of any proposed storage or resource allowance.

In current source, `_cross_merge_bucket` and `_cross_bucket_step.complete_full`
in `grounding_support.py` union actor payloads for existential joint support.
That behavior remains valid for their existing existential consumers. A new
universal actor consumer needs the complete continuation distinction above;
it must not reinterpret those already-unioned words as per-receiver evidence.

## Exact unary lowering is a separate obligation

For unchanged base receiver constraints B and the full actor predicate F,
project each identity's accepted occurrence subsets:

```text
P_j(S) = exists X: B(X) AND F(X) AND occurrence_j(X)=S
```

Replacing F by the conjunction of these tables is exact under B precisely when
there is no X satisfying B, all P_j, and NOT F. This supplies an independent
correctness certificate for a proposed lowering; ordinary per-card marginals
cannot supply it. A second signature sweep could check this certificate in a
proof experiment. That is not an authorization for an extra production pass or
proof of the user's single-pass runtime requirement.

On certificate failure the full predicate must remain intact. For example,
`count_a=0 OR count_b=0` on two receiver slots with domains {a,b,c,d} cannot be
represented by arbitrary identity-local occurrence tables alone. The rejected
assignment (a,b) has individually accepted occurrences: a at slot 0 via (a,c),
b at slot 1 via (d,b), no c via (a,d), and no d via (c,b). Every exact unary
projection therefore admits their forbidden combination. Nor does a successful
certificate under current B prove that the lowered relation survives later
changes to B; that requires the later lifecycle proof.

## Executed evidence

Both scripts use only Python's standard library and were executed through uv.
Complete hands are enumerated only by the independent reference oracles, never
by the candidate occurrence transition. The candidate symbolic sweep uses an
unbounded dictionary for exact proof experiments; it is not production JAX code
and does not establish a fixed-capacity or fast runtime implementation.

```bash
uv run python /private/tmp/hgroup-ticket4-direct-actor-occurrence-oracle.py
uv run python /private/tmp/hgroup-ticket4-actor-signature-oracle.py
```

The independent per-slot oracle covers 1,200 models, 1–5 actor slots, 3–4
identities, 207,240 small complete reference worlds, 3,600 target queries, and
21,600 prefix closure checks. All comparisons pass. Of these models, 96 are
feasible and 29 target queries have an absence witness; infeasible cases also
check that empty knowledge cannot justify an action. Its result is
`/private/tmp/hgroup-ticket4-direct-actor-occurrence-oracle.json`.

The symbolic receiver sweep agrees with an independent ordinary/omitted/
promoted-world reference on 360 models with 1–3 actor slots, 1–3 receiver slots,
and 1–2 interpreted actor ledgers; 190 models admit a following discard for some
receiver hand. It also checks the concrete payload-union counterexample and the
mixed dead-R/live-G,B case: G/G and B/B are rejected, G/B and B/G survive, and
both marginal masks remain G/B. Its result is
`/private/tmp/hgroup-ticket4-actor-signature-oracle.log`.

Independent source review found the two calculation paths substantively
different. The symbolic-sweep oracle shares only the final discard-priority
helper with its reference, so it tests actor quantification and support rather
than independently re-proving the already established 4.03 hierarchy.

Script SHA256 values:

- Per-slot oracle: `73a244fd51f5729d20d654c29ea9c845b4073ae8671f2eb9766a3bbcddbde028`.
- Symbolic-sweep oracle: `f4352d0174537885d1be4dc0c935f5e2db7ccec10016544aad872dca18f6d270`.

## What this changes next

Use one ordinary query and one live-absence query per actor slot in the direct
actor calculation, rather than expanding all target identities into independent
queries. Preserve the complete query-word vector before any complement. Do not
add another singleton-target producer or rely on existential payload union.

Production integration still needs a bounded continuation representation and
the original observer-relative record provenance. General Routes, correlated
actor evidence, Finesse, and Early Game remain explicit 4.04 gaps. The persisted
full relationship language and repeated lifecycle proof remain later 4.05/4.06
work. No static width, full actor-engine completeness, native-history coverage,
memory result, timing result, or passing production mixed-target test is claimed.

## Original observer-bank provenance for the next integration

Source review identifies a concrete existing mapping, without joining the
receiving observer's row to the actual actor's private rows:

```text
(game, receiving variant r, modeled actor a)
    -> select_query_bank(state, game, r), modeled owner a
```

`grouped_grounding._repair_owner_queries` selects this bank once. Actor seat a
changes the hand geometry, not the record memberships. In
`promise_frames._frame_restrictions`, the selected row's guard applies only to
the outer receiver hand; the actor half receives public literal domains and
this same bank's local restrictions. Equal receiver/actor geometry invalidates
the second hand. The actual actor's classified discard facts remain the original
trust gate, not a predicate broadcast to every receiving hand X.

Preparation must preserve two different physical contexts. Receiver SELF can
use the receiver-visible actual actor hand to constrain X. The modeled actor
calculation must instead keep the actor's own hand uncertain, subtract only
other visible hands, and let symbolic receiver occurrences consume copies.
Receiver SELF marginal masks cannot replace its retained joint constraints.

For full Routes, ordinary semantic support S, target-omitted possible support P,
and target-omitted absence N have separate complete explanations. Union each
support over its own complete compatible choices before computing categories.
A complete Route choice is not a separate actor knowledge row on which to apply
lowest-slot priority. The direct implication used to simplify E is not a proof
that ordinary and omission witnesses may be identified for these contexts.

There is also an unresolved provenance obligation. Current occurrence/pair
readers select relationships owned by the outer receiver. Other seats' clauses
exist in the retained bank, but the current reader does not condition them on
counterfactual X for modeled actor knowledge. Copying actual actor guards or
actor-owned clauses could import evidence derived from the actual X; ignoring
them is likewise insufficient to claim complete actor knowledge. No explicit
receiver-to-counterfactual-actor ledger map is stored. This does not itself prove
that new persistent fields are necessary: sufficiency of the receiver bank's
logical conditions, or a concrete counterexample to it, remains to be established.

The source review and complete proposed preparation contract are recorded in
`/private/tmp/hgroup-ticket4-04-actor-provenance-map.md`. This narrows the next
implementation decision without advancing 4.05 or making a completeness claim.

## General actor support needs identity tags

The direct H/E simplification above requires its stated premises. For a general
interpreted ledger v and a fixed receiving possibility X, preserve ordinary
feasibility H_v and separate identity supports for each actor slot s:

- S_vs: ordinary semantic support.
- P_vs: support after omitting the target's own convention restrictions.
- N_vs: omitted-target support without an independent useful copy.

The existing `trash_semantics.identity_categories` and nonempty-support rule give:

```text
known_vs = occupied_s AND S_vs != 0
           AND (S_vs AND NOT (Trash OR (P_vs AND NOT N_vs))) == 0
has_actor = OR_v H_v
known_s = has_actor AND AND_v (NOT H_v OR known_vs)
```

Each support unions its own complete compatible explanations. Comparing these
identity sets does not require pairing ordinary and omitted complete actor
witnesses. An infeasible ordinary ledger cannot become an active actor
interpretation merely because its omitted query is feasible. Preserve H_v as
the activity mask before the universal reduction. Complete action reasons and
priorities still use the shared rule; these equations only establish its
known-discardability input.

Given already sufficient query continuation states (assigned actor subset U,
constraint residual q), carry reachability and a uint32 identity tag for each
tracked slot. At identity j, a permitted disjoint occurrence A advances to
(U union A, q'). Copy existing tags and add bit j to slots in A. Union tags
only at identical sufficient continuation states. By induction each tag names
exactly an identity on some reachable path with the same future continuations.
Accepting states therefore supply S, P and N independently. Keep reachability
separately because reachable prefixes can have no target tag yet.

Across different receiver histories, this entire collection of reachability
and tag tables belongs to the observer continuation key. Equal used receiver
subsets alone still do not permit unioning the actor payload before complement.
Any identity read by a later transition must occur in the sufficient residual;
a support tag by itself cannot preserve that correlation.

The independent finite-assignment reference in
`/private/tmp/hgroup-ticket4-tagged-actor-support-oracle.py` agrees on all 700
query-support comparisons across 100 models with 1–5 actor slots, three
identities, and 1–3 residual states. Its repeated terminal category formula is
not independent validation of category composition. These are support-algebra
checks for already compiled finite query constraints, not a production Route
compiler, a bounded observer-signature implementation, or completion of 4.04.

### Production check: ordinary support does not imply omitted support

The existing `grouped_grounding.repair_query_frame` seam confirms that S cannot
replace P for general Routes. The new focused regression
`test_actor_ordinary_support_does_not_imply_omitted_prompt_support` lives in
`test_discard_actor_knowledge.py` and passes. It preserves the same original
literal frame in both queries and checks no state or query overflow.

On an empty board, the modeled actor has p={R1,Y1}, s={R1}, q={R2,Y2}, r={R2}.
An R3 Route has two Prompt windows: [p,s] supplying R1, then [q,r] supplying R2.
Both original positions remain eligible in each window. Strong useful-copy
constraints exclude duplicate R1/R2 choices, so ordinary support is exactly
(Y1,R1,Y2,R2). The incidental Y1 makes the second window's Y2 prefix playable.
Omitting s removes the first stage's simulation and its incidental Y1 progress.
The later window then has no compatible explanation, and its complete support
is empty. Thus S_s={R1}, P_s=empty; zero absence cannot prove R1 duplicated.

The test uses a complete physical deck, explicit literal masks, and capacities
subtracting only the visible third hand. It establishes controlled stored-Route
query semantics, not a native clue history or the extra receiver SELF proof.
Independent source review found no fixture or query-contract defect.

Executed `uv run pytest tests/src/rl/conventions/h_group/test_discard_actor_knowledge.py
-q -k ordinary_support`: one selected test passed. The first test-file attempt
had a missing required fixture argument, corrected before the passing run;
that harness error is not a feature RED. The fixed-revision changed-size check
passed for 184 final-tree files. Logs are
`/private/tmp/hgroup-ticket4-actor-omission-regression.log` and
`/private/tmp/hgroup-ticket4-actor-omission-size.log`. No runtime source changed,
so no fresh protected-verifier result or performance result is claimed. The
mixed-target selected-action RED remains an unfinished 4.04 requirement.

## Receiver-only clauses omit modeled actor knowledge

A source-derived controlled example identified a missing input in the actor
reader. The production correction and its tested scope are recorded below;
this example does not claim an executed native clue history.

On an empty board, let Alice have two weak positive R1/Y1 cards, actually R1
and Y1, and Bob one weak positive R1/Y1 card x, actually Y1. Cathy makes a
trusted non-Chop discard of a separately known R1. Earlier Cathy cards are live
and not discardable; no required Finesse or opening restriction applies. Other
cards supply neither identity. The event's complete supplier condition is:

```text
Alice.first = R1 OR Alice.second = R1 OR Bob.x = R1
```

The previous `_retain_live_coverage` called `_observers_without_visible_source` before storing
own-hand clauses. Alice sees Bob's Y1 and gets an Alice-owned R1 coverage clause.
Bob sees Alice's R1 and gets no Bob-owned clause. The previous
`identity_relationships.occurrence_factors` selected only the outer receiver's
specialized clauses. Thus Bob's modeled-Alice query missed Alice's learned coverage when
symbolic x is Y1. Applying Alice's actual clause unconditionally fails in the
other direction: when symbolic x is R1, the earlier event needed no Alice
supplier, and her two cards may both be Y1. Rank-one multiplicities permit both
conditions even after Cathy's R1 discard.

The actor input must preserve `x_is_R1 OR Alice_R1_coverage`, evaluated on the
symbolic receiver occurrences. The actual x and Alice's actual clause cannot
replace that conditional fact. Receiver SELF constraints remain separate.
The selected bank still contains Alice's record, so this disproves sufficiency
of the current consumed receiver-only constraints, not sufficiency of all
existing state fields. Whether the necessary original condition can be
reconstructed from that full bank remains open within 4.04.

A stronger production case compares adding Bob's weak positive before versus
after Cathy's discard. At symbolic x=R1, Alice may have two Y1 only when Bob's
positive existed at the original event. A later positive cannot retroactively
change its supplier condition. The first temporary equality probe used a draw
of the third R1, making Bob's SELF R1 hypothesis impossible. Its identical-state
observation alone did not prove a usable actor-query counterexample.

## Original supplier conditions survive modeled visibility

The production regression `test_actor_query_preserves_positive_evidence_timing`
corrects that premise by drawing G1 from a complete deck and checking Bob's
SELF R1 feasibility before the modeled-Alice query. It advances Cathy's real
selected discard and checks original Follow, no Violation, and no overflow in
both histories. Before the correction the early-positive control passed, but
the late-positive case incorrectly allowed Alice's two Y1: a meaningful RED
at the existing `grouped_grounding.repair_query_frame` production seam.

The correction retains the full original supplier cohort across physical hands
in the existing four-word relationship record, before specializing visibility.
Each nonacting observer retains that condition even if an actually visible
supplier makes its immediate own-hand deduction vacuous. Five unused metadata
codes distinguish these clauses while preserving all older encodings. No new
state field or separate solver was added.

For required identity j, original cohort C, and one query occurrence subset U:

```text
allowed_j(U) = visible_original_supplier_j OR (U intersects hidden_original_C)
```

Both valid hidden halves of the query remain symbolic. Actual identity is read
only for original suppliers outside those halves; SELF's invalid duplicate half
cannot hide another visible hand. The clause intersects the existing packed
occurrence bank. This adds bounded source/slot algebra, not hidden-hand trials.
Public matching reveals satisfy the clause; nonmatching reveals remove only
that original source. An exhausted unsatisfied cohort remains a contradiction.
Later positive evidence and replacement draws cannot enter the original cohort.

Both timing cases now pass. RED and GREEN logs are respectively
`/private/tmp/hgroup-ticket4-actor-timing-red.log` and
`/private/tmp/hgroup-ticket4-actor-timing-green.log`. This establishes the two
controlled production histories, not full native-history reachability or the
general actor-elimination algorithm. Seven selected existing discard controls
pass, covering identification without a Prompt, supplier ambiguity and a later
connection, matching and nonmatching public removals, visible alternatives, and
both allocation-failure cases. Their log is
`/private/tmp/hgroup-ticket4-actor-timing-controls.log`. The changed-size check
passes for 184 final-tree files. Mandatory protected verification completed with
exit 1: zero games passed, four failed, 8,803 differences and zero replay errors.
The complete report is `/private/tmp/hgroup-ticket4-actor-timing-verifier.log`;
its 17,160 substantive lines have the same SHA256 recorded above. All 169
selected-action verdicts remain unchanged.

Root and independent reviews freshly checked all 3,442 card contexts, the
6,884 added fields, 1,845 category splits, 17 captured-witness corrections,
31 side warnings, 12 Minimum Value changes, and 14 other fields. All 45 saved
assignments across 23 choices and all 43 side/value contexts were revalidated.
No new unexplained change was found. Saved witnesses verify their captured
constraints; their unrestricted occurrence tables do not independently test
the new shared-coverage compiler. The focused timing tests and source review
supply separate evidence for that change. Fresh review artifacts use the
`/private/tmp/hgroup-ticket4-actor-timing-` prefix, with `category-audit.json`,
`agent-category.json`, `agent-other-fields.json`, and `agent-review.md` suffixes.

The protected verifier still fails; a clean pass is not claimed. The mixed-target
actor requirement, Route-aware S/P/N calculation, and full provenance integration
remain open. This correction completes a necessary input-history fix within
4.04; it does not complete that criterion or open a later one.

## Continuation simulation preserves existence, but can lose identity support

The next independent experiment treats each actor occurrence query as a finite
acyclic automaton. A state is its assigned actor-slot subset; an input letter
is one identity's receiver occurrence subset. Its transition assigns a disjoint
allowed actor occurrence. This neither enumerates receiver hands nor pairs
complete actor and receiver worlds in the candidate calculation.

At a fixed identity boundary, define a sufficient simulation relation U <= V:
every transition from U, for each receiver letter, has a transition from V whose
destination simulates the first destination. Terminal simulation is implication
of full-hand acceptance. Backward induction proves suffix-language inclusion.
Delete states with no accepting suffix, strict dominated states, and all but a
deterministic representative of each mutual-simulation class. The union language
of a reachability word is preserved. This is a sufficient normalization, not
complete language equivalence or a small bound on receiver continuation keys.

Applied independently to ordinary H and direct-fragment E channels, it preserves
their Boolean combination for every common receiver suffix. The independent
experiment checks 2,560 reach-word languages across forty arbitrary small local
factor models. Of those words, 1,491 change representation without changing
their language. A symbolic receiver sweep also agrees with separately written
complete-world semantics on 120 direct models; 65 admit a following discard.
The reference shares only the existing discard-priority helper with the sweep;
these checks do not independently revalidate rule composition.

This normalization alone is invalid for general actor identity tags. With one
actor slot, a prefix can leave it unassigned or assign identity 0. The suffix
can fill the unassigned slot with identity 1. Both prefix states have the same
existence language, but dropping the already-assigned state loses identity 0.
The executed tagged transitions change support from {0,1} to {1} while preserving
feasibility. A support-preserving continuation key must account for past labels
and labels that future transitions can generate; feasibility equivalence alone
cannot establish the general S/P/N calculation.

The script and result are `/private/tmp/hgroup-ticket4-actor-residual-simulation.py`
and `.json`, executed through `uv run python`. Independent source review found no
defect and confirmed the stated oracle boundaries. These are correctness results
for the next 4.04 calculation, not a runtime change, a width proof, a performance
result, or completion of the mixed-target production requirement.

## Executed canonical transition preserving ordinary and identity-tag outputs

The follow-up experiment supplies an exact continuation equality rule, not just
a proposed signature interface. Fix the identity boundary, used receiver subset,
query mode, and its complete identity-local factors. For each legal suffix z,
let B_z contain the actor subset states from which that suffix can complete the
hand. If T contains all distinct B_z, define:

```text
C_T(W) = ALL_ACTOR_STATES & ~union(B for B in T if (W & B) == 0)
```

W is contained in C_T(W). Added states cannot accept a rejected suffix, because
its whole B_z was excluded. Thus closure preserves the ordinary suffix language,
is idempotent, and gives equal words exactly for equal continuation languages.
This is stronger than pairwise simulation: several states in W can jointly
cover another state's language. Closure can add states, so C_T(0) need not be
zero. Terminal accepting-state membership, not a nonzero word, establishes H.

For identity support, retain a separate reachability word L_t for every tag
t=(actor slot, past identity). Normalize each L_t against ordinary suffix tests.
Normalize the main W against ordinary tests plus every future tag's suffix
tests B_z,t. Advance past words independently. Create tags at the current
identity from the pretransition main word, using only transitions that newly
assign that slot. Then normalize at the next boundary. Do not intersect a
past-tag word with normalized W; their representatives can contain different
states while preserving their separate output functions.

Induction follows the ordinary, future-tag, and newly emitted-tag predecessor
maps for the same receiver letter. It preserves each output for the same
suffix, so separate H/S/P/N modes can later be combined without merging their
counterexamples. It does not assume absence implies ordinary feasibility.

The executable constructs backward test families by distinct predecessor masks,
indexed by identity boundary and already-used receiver subset. It enforces
disjoint receiver occurrences and full receiver/actor terminal occupancy.
Its forward automaton merges only equal complete normalized signatures. The
candidate does not enumerate complete hands or suffix words. The independent
reference does enumerate tiny complete assignments, checks the original factor
tables directly, and compares every mode's feasibility and every actor slot's
identity support against the already compiled automaton.

Executed through `uv run python`, then independently rerun by root:

- 96 arbitrary, potentially nonmonotone local-factor models with three separate
  modes: 432 receiver inputs, including 338 with a feasible mode, all agree.
- Nine additional receiver inputs with positive useful-copy minima agree.
- Additional four- and five-slot actor cases exercise full actor-word geometry.
- Existence-only closure incorrectly adds two identities in the explicit
  tag example; the tagged construction preserves the exact singleton support.
- The controlled mixed dead-R/live-G,B model with separate ordinary and P/N
  modes accepts only G/B and B/G, rejecting G/G and B/B. This is not the
  production selected-action test or a native game history.

Independent source review found no defect. Input-factor construction and general
rule composition are not independently proved by this oracle. The script is
`/private/tmp/hgroup-ticket4-04-tagged-residual-closure.py`, SHA256
`b7ffcf1c463f287fac5322b173f53ceaec26401eedba08c8ede4695c49d0bbbb`.
Its proof, results, and root execution log use the same basename with `.md`,
`-result.json`, and `-root.log` suffixes.

**Remaining implementation obligation:** thirty-two bits per actor word do not
bound the number of backward tests or simultaneous receiver signatures. The
proof uses exact Python sets/dictionaries, not a fixed-shape production bank.
General local factors can distinguish individual actor states, so strict
compression cannot be assumed. No arbitrary capacity or truncation is justified.
The prototype also has backward preparation and forward construction; it does
not establish the required whole-pipeline single-pass implementation.

Production factor preparation, Route/nonlocal actor residuals, original ledger
provenance, symbolic Finesse/Early Game inputs, matching-witness reconstruction,
and the exact retained-output handoff remain open. No runtime file changed for
this experiment, no new protected-verifier result is claimed, and no criterion
was completed or advanced. This supplies a checked actor-output equivalence and
transition on which the current 4.04 implementation can build.

## Real matching witnesses alongside canonical actor outputs

The next executed experiment closes the witness-reconstruction gap for the
identity-local model above. A canonical word can contain states with no actual
prefix witness, so it must never supply a concrete matching assignment directly.
Instead, each merged receiver node keeps one coherent actual receiver prefix
and, for every mode, real actor prefixes indexed by used actor subset. At a fixed
receiver prefix, one real assignment per used subset is sufficient: all processed
factors already passed, and future local factors depend only on subsequent
occurrences and disjointness from the used positions.

When equivalent canonical keys merge, retain one entire receiver prefix together
with all of its mode-specific witness maps. Never choose different modes from
different receiver prefixes. Union receiver identity-support masks separately.
Equal keys have the same mode outputs for every common future receiver suffix,
so every unioned prefix remains valid under any accepted continuation. At the
terminal node, check full actor occupancy in the real witness map and compare
that existence with the canonical accepting bit. Validate returned assignments
directly against the original local factor tables.

`/private/tmp/hgroup-ticket4-actor-context-witnesses.py` was executed through
`uv run python`; its `.json` result reports PASS:

- 120 random models: 67 accepted, 985 real mode witnesses checked, 245 merges.
- The mixed-target, positive-minimum and tag-loss examples also pass.
- Added four- and five-slot actor examples each return a valid real witness,
  exercising the full actor-word geometry with physical copy limits and one
  receiver slot. These are not full two-hand H4/H5 cases.

The independent reference enumerates small complete assignments and compares
projected receiver support as well as returned-witness validity. The candidate
uses occurrence transitions, not complete-hand trials. The random predicate is
a controlled nonlinear combination of modes, not independent validation of the
entire discard hierarchy. One ordinary joint witness is returned, not a witness
for every supported identity. General nonlocal actor constraints need their
future-relevant residual state in the witness key; used subset alone is not
asserted sufficient for Routes. Practical width and runtime integration remain
open. Script SHA256:
`14c9bc238442b883d883f0070093fd9bb01f174c0182b4a93466a57596e77d98`.

## Executed obstruction to a purely conjunctive actor-output compiler

A controlled physical H4 example establishes why the complete actor producer
cannot emit only a conjunction of the current receiver factors. Let the actor's
first domain be R2/G2/B2, with R2 publicly Trash, followed by known-Trash R1
and two fixed live cards. Select the R1 discard. There are no independent
positive G2/B2 suppliers, no required Finesse, and Early Game is false. Each
of G2 and B2 has two copies available to actor and receiver together. The
receiver's four cards range over G2/B2/Y2/W2, with two copies of each available.

The actor's actual R2 remains a complete ordinary witness for every physically
feasible receiving hand X. An earlier-slot live counterexample exists precisely
when a G2 or B2 remains available. Thus the later discard follows exactly when:

```text
count_G2(X) <= 1 OR count_B2(X) <= 1
```

The six permutations of G2/G2/B2/B2 are rejected. For each rejected hand, every
single-identity occurrence pattern and every two-slot assignment also appears
in an accepted physical hand. Any conjunction of arbitrary identity-local and
binary-slot predicates accepting all good hands must therefore accept those
bad hands too. For every distinct-identity/color upper counter on any slot
subset and label subset, an accepted hand has at least the rejected hand's
count. Adding such upper counters cannot separate them either.

The independent finite reference in
`/private/tmp/hgroup-ticket4-actor-boolean-obstruction.py` enumerates complete
actor assignments to classify the discard, separately checks the Boolean count
formula, and verifies all these projection witnesses. Its executed `.json`
result is PASS: 204 physical receiving hands, 198 accepted, six rejected,
60 local projection checks and 1,536 upper-counter checks. Script SHA256:
`1299a3771ceae007bb66c0ac079cba5ca2f75d01201ef6229ca75dc20ae58fc5`.

This is a representation obstruction for one conjunctive bank, not for the
entire HSMState. Four disjunctive guards can express this particular H4 relation
as “some slot is outside G2/B2.” A single masked total-card count cut,
`count_{G2,B2}(X) <= 3`, also expresses it on this physical slice. That counts
copies, unlike the current distinct-identity/color counters. The obstruction
does not exclude such a richer conjunctive language or an equivalent Boolean
lowering; it rules out the current factor language. No general width bound
follows from either representation of this example, and no
native history or production integration is claimed. The next implementation
must preserve Boolean composition between identity conditions for the same X;
another singleton quota or pairwise-factor producer cannot complete 4.04.
Independent source review found no defect in either new experiment and confirmed
these limitations, including the single receiver slot in the H4/H5 witness cases.
No runtime source changed, no fresh protected-verifier result is claimed, and
4.04 remains unchecked.

## Forward Boolean consumption without backward test families

The next experiment executes synchronized receiver projection, rather than only
checking a supplied complete receiver input. For query mode m, identity boundary
i, used actor subset U and one receiver occurrence S, an actor existence atom
has this transition:

```text
E[m,i,U](S z) = OR over A disjoint U:
    local_factor[m,i](S,A) AND E[m,i+1,U union A](z)
```

At the terminal boundary, E is true exactly at full actor occupancy. To request
one actor identity tag, require its slot in A when that identity is processed.
For the complement of E, use the Boolean dual: AND over the negated legal
successors. Empty existential successor sets are false; their complements are
true. Receiver legality remains a separate shared gate, and original actor
existence remains explicit in predicates requiring nonempty actor knowledge.

An outer Boolean predicate over these atoms advances every branch with the same
S. The candidate sweeps identities forward, choosing occurrence subsets of the
remaining receiver slots. Each node retains `(used receiver subset, residual
formula)` plus projected receiver support and one real receiver prefix.
Flattening equal gates, deduplicating and sorting operands, folding constants,
and eliminating exact complementary operands give a sufficient syntactic key.
Equal keys share every future continuation, so their receiver support can union
while one coherent receiver prefix remains as a witness. The experiment uses
no backward test sets and no complete receiver-hand enumeration on its candidate
path. Independent reference code still enumerates tiny complete assignments.

Synchronization is necessary even for physical copies alone. One actor and one
receiver card have domains {a,b}, with one copy of each available. Actor support
for a holds only when the receiver has b; actor support for b holds only when
the receiver has a. Each query is separately satisfiable, but no receiver hand
makes both supports true. Projecting the two branches independently and then
ANDing their results invents a receiver possibility.

The frozen script `/private/tmp/hgroup-ticket4-04-alternating-consumption.py`
was executed by its author and independently by root through `uv run python`.
Root inspected the candidate/reference separation and Boolean simplifications.
The root result is saved in `-root.json` beside it:

- 576 physical domain/capacity models, actor and receiver widths one or two.
- 768 legal fixed receiver inputs: existence, every actor identity tag, tag
  complements and a mixed Boolean predicate agree with independent reference.
- 1,152 projected predicates: all feasibility results, receiver marginal masks
  and retained receiver witnesses agree; 143 projections are feasible.
- 89 equal-key merges; the observed peak of seven keys is a tiny-model result,
  not a general capacity justification or a performance measurement.

Script SHA256:
`9eb12e3bd3b65b07c27c80f4b855668fc97327c984a36d32e8ab6d72bb7e5f66`.
For an immutable outer formula, positive tagged derivatives are essentially ORs
of actor subset states and their negative forms are the dual ANDs. This connects
the circuit construction to the earlier raw reachability-word signatures; it
removes backward preparation but does not independently solve their width issue.

The implementation remains an exact dictionary-backed proof for physical domains
and capacities. It does not yet cover useful minima, shared supplier records,
general Route/NAND actor residuals, full discard hierarchy, or production JAX
integration. A concrete receiver witness here is not a full actor/receiver
matching witness; the separate witness experiment above handles that contract
for its local-factor model. The next 4.04 task is to establish a practical exact
representation of these synchronized obligations for production inputs and use
it in the shared calculation. No arbitrary key capacity or discarded branch is
authorized; no later criterion or performance work has begun.

## Production input correction: the original discarder must retain public evidence

The production regression
`test_original_discarder_models_the_receivers_learned_identity` isolates a
missing input to the shared actor query. Alice's original singleton non-Chop R2
discard teaches Bob that his saved R2/G2 card is R2. Bob's own canonical evidence
correctly reports R2, but a subsequent Alice-bank query modeling Bob still
reported R2/G2. Both hands remain hidden in that joint query; copying Bob's actual
R2 into it would conceal the defect. The new test checks original ambiguity,
the real trusted selected discard, Bob's actual deduction, and the subsequent
joint query through `grouped_grounding.repair_query_frame`.

The test was executed RED, failing only at the final modeled-support assertion:
2050 (R2/G2) instead of 2 (R2). Log:
`/private/tmp/hgroup-ticket4-public-actor-evidence-red.log`.

The cause is the scope of `_SHARED_COVERAGE`: the full original supplier cohort
was stored in nonacting recipient coordinates, but the reader treated its owner
as a private-knowledge premise. The current sole production writer establishes
a stronger contract. Shared direct memberships, public actor guards, no prior
actor relations, and the trusted publicly singleton live non-Chop discard prove
a necessary public condition: some original independent supplier has R2. The
condition does not depend on the receiving observer's private actual identity.
Its owner can remain an allocation coordinate without limiting applicability.

The implementation now makes `observer_bits` mark every physical seat for this
certified shared kind, and the occurrence reader applies it independently of
the selected observer. This reaches conditional-query dispatch, grouped repair,
and the existing no-actor-relations premise of the restricted discard producer.
That premise must see newly applicable public clauses; ignoring them would make
further restricted deductions uncertified. Ordinary occurrence, equality, count
and NAND records retain their original owner checks. The `shared=True` contract
now explicitly requires proof of public applicability, not merely suppliers in
multiple hands. Empty unsatisfied shared clauses keep their public scope.

Two independent source reviews found no defect and checked all applicability
gates, lifecycle cofactors and the physical test setup. The fix reuses existing
records and the shared occurrence solver; it introduces no search or alternate
semantic path. The new regression now passes through the production query and
selected-turn seams; its GREEN log is
`/private/tmp/hgroup-ticket4-public-actor-evidence-green.log`. Both existing
positive-evidence timing controls also pass; log:
`/private/tmp/hgroup-ticket4-public-actor-evidence-timing-controls.log`.
Seven supplier/lifecycle/allocation controls also pass; log:
`/private/tmp/hgroup-ticket4-public-actor-evidence-controls.log`.
Mandatory protected verification completed with exit 1: zero games passed,
four failed, 8,803 differences and zero replay errors. The complete report is
`/private/tmp/hgroup-ticket4-public-actor-evidence-verifier.log`. Its 17,160
substantive lines match the prior checkpoint, but equality is only a crosscheck.
Root freshly revalidated every reported category context, all selected verdicts,
the saved ordinary/absence witnesses, and the side/value contexts. Independent
review also covered the entire report and current source, with no new unexplained
change or actual regression found within that scope. No clean-pass claim is made.
This fixes one real actor-input omission, not the
full mixed-target actor engine; 4.04 remains open.

The scope correction also makes the existing restricted discard producer more
conservative: its no-actor-relations guard now sees unsettled public clauses for
every actor. Complete repeated-action inference still requires the general
engine; the patch must not be described as supplying it. The writer still needs
an enabled nonacting recipient coordinate in which to store the shared clause.

The fresh audit accounts for all 8,803 differences: 6,884 required category/note
schema additions, 1,845 category partitions, 17 captured-witness corrections,
31 side warnings, 12 Minimum Value changes and 14 other fields. All 169 selected
verdicts remain Follow=true/Violation=false. The 45 saved assignments (23 ordinary,
22 absence) across 23 choices were revalidated against their captured constraints;
they do not independently recompile current records, and their all-allowed
occurrence factors do not test the new public-clause behavior. The 10 focused
production test passes are separate evidence for this source correction.

Root artifacts use the prefix
`/private/tmp/hgroup-ticket4-public-actor-evidence-`: `category-audit.json`,
`agent-review.md`, `agent-category.json` and `agent-other-fields.json` preserve
the fresh review. Substantive report SHA256:
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.
The verifier used `uv run verify-hgroup` with a writable temporary JAX cache;
no compiler flags, approved files or comparator behavior changed. The final
changed-size check passes for 185 changed-tree files. No performance gates ran
and no acceptance checkbox advanced.

The accompanying [symbolic copy-cut derivation](hgroup-ticket4-symbolic-copy-cuts.md)
gives at most 64 feasibility cuts per independent H5 actor mode, including
positive useful-copy floors and tight-cut support for every actor identity.
Root reran its independent 3,900-mode oracle successfully. This is a formula-size
result for independent copy constraints, not a bound on the receiver frontier or
a replacement for shared-source, Route and nonlocal constraints.
