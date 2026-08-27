# Five-player Action-License rectangle-rank source audit

Status: independent read-only source audit, 2026-08-26. No protected test was
run. This note derives static ranks for the reviewed four-card ONTIC quotient;
it does not modify the production implementation, establish differential
parity, or establish latency.

## Verdict

**PASS, with a systems qualification.** For capacity-fit rows emitted by the
current selected-action call graph, the historical channel ranks are much
smaller than `L_s * 5 = 905`:

```text
historical Focused-Clue positive Follow          rank  5
historical Focused-Clue positive Violation       rank  1
historical Focused-Clue negative Violation       rank  5
historical Good-Touch positive Follow             rank  1
historical Good-Touch positive Violation         rank 34
historical Save-Principle positive Follow         rank  5
one historical Save Source                       rank  5
```

The Follow and Violation channels share primitive predicate sets. Splitting
the guarded pool into Finesse rank `1` and 2-Save rank `5`, and splitting a
Source into its shared 2-Save pool plus one merged ordinary-Save rectangle,
gives `45` explicit primitive rectangle descriptors per padded transition for
all channels:

```text
+ 1 Focused ordinary Follow
+ 1 Focused ordinary Violation
+ 1 Finesse guarded clause
+ 5 guarded 2-Save clauses
+ 1 Good-Touch Follow
+ 34 Good-Touch Violation rectangles
+ 1 ordinary Save-Principle Follow
+ 1 ordinary Save-Source rectangle
= 45
```

The separately reviewed historical fixed-point factorization queries only
Violation and Source masks; it may omit those three Follow-only direct
descriptors and use rank `42`. That reduction must not be confused with a
full public Follow/Violation representation. Current selected Follow remains
an explicit scalar channel.

The current selected clue itself needs no nonconstant pair join: the current
actor is the outer observer and clue giver, so every recipient card is visible
and fixed in the shared ONTIC base, guarded physical sets are absent, and the
explicit correlated-duplicate route is false. Current plays consume the
already-compiled historical Save-Source masks; current discards are scalar.

Grouped exact pair joins are therefore a sound prototype direction, but a
naive `vmap` over all `H=72` groups creates a `112,500,000`-byte `int32`
join result per family and per game before packing. The source result is
**retain the grouped algorithm, require root/pair tiling and immediate packing,
and benchmark the complete grouped history path**. The existing one-union
microbenchmark does not establish that systems result.

## 1. Scope, terminology, and authorities

This audit is scoped to:

- five players, live hand size `K_live=4`, padded schema hand width `K_h=5`;
- the capacity-fit rows emitted by the current protected selected-action call
  graph, not arbitrary schema-valid plans;
- the independently reviewed current-emitted four-card ONTIC frontier and
  rectangle-normalization results; and
- exact pointwise Follow/Violation semantics, including negative-row
  retraction and Source activation.

`AUDIT` is `docs/reference/hsm-runtime-complexity-audit.md`. Its decisive
anchors are §§7.5--7.8 (compilation, selection, activation), §§8.7--8.9
(work), §9.3 (historical repetition), and §10 (capacities and shapes).
Repository anchors used here are:

- `rules/clues/license_storage.py:11-101` and its four callers;
- `rules/clues/physical.py:19-337`;
- `rules/relationships/physical.py:89-325`;
- `rules/clues/focused_saves.py:135-207,210-254`;
- `rules/clues/context.py:234-319,335-437`;
- `rules/clues/outputs.py:28-60,131-269,422-483`;
- `rules/play_discard/plan.py:22-176,179-284`;
- `solver/action_licenses.py:11-190`;
- `solver/predicates.py:121-192,330-370`;
- `solver/activation.py:421-507`;
- `history/source_graph.py:48-98`;
- `history/interpretation.py:317-435,486-533`; and
- `solver/solve.py:452-497,719-749`.

The independently reviewed frontier proof establishes that, in every ONTIC
selected or historical exact root, all nonsingleton identities are confined to
the outer observer's at-most-four live cards. Its source construction also
establishes the fact used below one stage earlier: at a historical clue
boundary, the outer observer's own hand is the only hand whose cards can have
nonsingleton `outer_identity_domains`. See
`evidence/current/frontier-cardinality-lemma.md`, Lemmas 1--3.

Definitions:

- A **formal box rank** counts one nonempty full-universe box for a true
  constant condition.
- A **join rank** counts only nonconstant four-axis boxes sent to a pair join;
  constants are scalar enable bits and have join rank zero.
- A **writer opportunity** is an element of a fixed local Boolean opportunity
  vector. It is not necessarily a valid row.
- A **family proof capacity** is the number contributed by the existing
  capacity functions to the compact `L_s=181` bound. It is not a separately
  allocated subtable and need not be a tight valid-row maximum.
- A **selected-root count** is the raw `(root_boundary, action_id)` count before
  compaction. It is independently checked against `L_s`.

Every rectangle is four `uint32` identity masks, one per padded frontier axis.
A clause's signed unary atoms intersect the mask for their card's axis; atoms
on singleton cards become Boolean constants. This is pointwise exact on a
complete physical assignment. It does not discard exact deck-copy correlation,
which remains in the shared base mask.

## 2. Complete writer and consumer census

### 2.1 The three Action-License routes

**SOURCE FACT.** Repository-wide writer inspection finds exactly three routes.

1. `append_rule_licenses` stores Focused Clue, Good Touch, Save Principle, and
   MCVP rows. It writes null Decision, Guard, Source, required Sources, and
   Formula; it stores at most one predicate-set reference and forces its
   expected truth to true (`license_storage.py:31-101`).
2. `append_classification_licenses` stores only already-true Play/Discard
   contributions. They are positive and retain the empty table's null physical
   and semantic references (`solver/action_licenses.py:39-96`).
3. `_append_source_save_response_licenses` stores only positive
   `PLAY_RESPONSE` Violation rows. Each has one historical Source, at most one
   direct focus mask, and fields copied from one focused output
   (`play_discard/plan.py:31-176`).

The sole focused-interpretation writer writes null Decision and Guard
(`clues/outputs.py:455-481`). The ordinary/guarded output writer writes at most
one true-expected physical set and null Formula/Guard
(`clues/output_storage.py:56-104`). Thus capacity-fit Save-response rows have no
hidden Decision, Guard, required-Source, or Formula dimension.

### 2.2 Polarity census

**SOURCE FACT.** The only negative Action Licenses are the guarded Focused-Clue
rows. Every valid physical set creates the exact pair:

```text
positive Follow(set)
negative Violation(set)
```

(`clues/licenses.py:67-110`). There is no negative Follow and no negative
Source-sensitive row. All Good Touch, Save Principle, MCVP, resolved
Play/Discard, and Save-response rows are positive.

At activation, a classifier/kind is:

```text
asserted_union AND NOT retracted_union
```

and Follow is additionally cleared by that classifier's Violation
(`solver/activation.py:492-507`). A grouped compiler must therefore keep the
Focused positive-Violation and negative-Violation masks separate. Complementing
each negative rectangle, or mixing it into the positive union, is incorrect.

### 2.3 All nine classifiers

The six Violation-capable classifiers named by this audit are Focused Clue,
Good Touch, MCVP, Play Response, Early Game, and Trash Before Chop. The complete
nine-row public axis additionally includes three Follow-only families:

```text
Prompt Response, Finesse Response, Save Principle.
```

They are retained below so an optimized selected path does not preserve
Violation while silently losing Follow.

## 3. Exact five-player physical-set ranks

### 3.1 Allocated schema versus live geometry

**SOURCE FACT.** One clue allocates `5 * (MAX_PLAYERS + 1) = 30` physical-set
opportunities. Each table row has schema width five clauses by twenty atoms
(`clues/physical.py:19-24,166-226`; `solver/limits.py:5-8`). The two actual
variant families are:

- an owner-specific Finesse set, whose writer activates only clause zero; and
- one visible-copy 2-Save set per clue identity lane.

The live five-player geometry is smaller:

- four live cards per hand, although direct fields have padded width five;
- sixteen giver-visible cards, although a set has twenty atom slots;
- one chop at most in each non-giver hand; and
- only the outer observer's one hand can be nonsingleton at the clue boundary.

### 3.2 Finesse: at most one valid set and one rectangle per clue

**PROVED BOUND.** Across an entire historical clue, at most one Finesse
physical set can remain possible but unproven, and it has exactly one clause.

Proof. `finesse_uniqueness` creates one candidate clause per strictly-between
owner. The selected owner's Finesse-position card must MATCH the prerequisite;
every other eligible owner's card must EXCLUDE it
(`relationships/physical.py:89-143`). At one clue boundary, only the outer
observer's own hand can be nonsingleton. `finesse_card_by_owner` names one card
per owner, so at most one owner predicate is nonconstant.

If the clue recipient is the outer observer, that observer is excluded from
the strictly-between owner set. All owner predicates are fixed; every possible
unique-owner clause is proven and is rejected by `possible & ~proven`
(`relationships/physical.py:237-244`). If the recipient is not the outer
observer, the focused recipient card is visible/fixed, so only its one identity
lane can be valid. At most the outer observer's candidate-owner predicate can
make the unique-owner clause possible but unproven. Multiple fixed matching
owners make every uniqueness clause impossible; a unique fixed result without
an ambiguous competitor is proven. Therefore there is at most one valid
Finesse set in one lane, and `finesse_physical_predicates` stores it in clause
zero (`relationships/physical.py:274-325`).

Its clause has at most seven live atoms: one focus atom, up to three
strictly-between owner atoms, and up to three later prerequisite atoms. The
schema still scans twenty slots, but normalization yields one four-axis box.

### 3.3 Guarded 2-Save: at most five rectangles per clue

**PROVED BOUND.** The union of all valid guarded 2-Save sets from one historical
clue has join rank at most five.

`two_save_visible_copy_dnf` creates:

- one exact-one-copy clause; and
- one double-copy clause for each other visible chop

(`focused_saves.py:159-199`). `two_save_valid` additionally requires structural
2-Save meaning, including focus-on-chop, and possible-but-not-proven DNF truth
(`clues/physical.py:299-313`; `focused_saves.py:225-242`).

There are two exhaustive observer cases.

1. **Recipient equals outer observer.** The focus can have all five clue-named
   identities and is the sole ambiguous chop owner. All other players' chop
   identities are fixed. For a fixed identity lane, either no fixed other chop
   is that identity, making only the exact-one clause possible, or exactly one
   fixed other chop is that identity, making only its double clause possible.
   Two or more fixed matching chops make every alternative impossible. Hence
   at most one clause is possible per lane, for at most five lanes: rank `5`.
2. **Recipient differs from outer observer.** The focus is visible/fixed, so
   only one identity lane can survive. The outer observer's own chop can be
   ambiguous between matching and excluding that fixed identity. With no fixed
   other matching chop, both the exact-one and outer-chop double alternatives
   can be possible: rank `2`. Any fixed matching chop reduces this to at most
   one possible clause.

Thus the maximum is `max(5 * 1, 1 * 2) = 5`. A coarse reading of the schema's
five clauses per set would incorrectly produce `25` for five lanes.

Each active 2-Save clause has at most sixteen live signed atoms, one for every
giver-visible card. Fixed-card atoms reduce to constants; outer-hand atoms
produce the four rectangle masks.

### 3.4 Combined predicate-set pool

**PROVED BOUND.** One historical clue has:

```text
valid physical sets <= 5
total normalized physical-set rectangles <= 5
```

If recipient equals the outer observer, the maximum is five one-clause 2-Save
sets and no Finesse set. If recipient differs, there is only one focus identity
lane, with at most one one-clause Finesse set plus one at-most-two-clause 2-Save
set: at most two sets and three rectangles. Therefore the maximum over cases is
five sets/five rectangles, not the allocated thirty sets or the generic
`30 * 5 = 150` clause envelope.

### 3.5 Current selected clue has no guarded set

**PROVED BOUND.** For the current selected clue, outer observer equals current
actor equals clue giver. The focus is in another player's hand and is therefore
fixed. The giver is excluded from Finesse ownership, leaving no nonconstant
owner atom; every possible Finesse clause is proven. The giver-visible 2-Save
axis excludes the giver's own ambiguous hand, so its DNF is fully fixed and is
either proven or impossible. Both guarded variants require possible but not
proven. Hence zero physical sets are emitted for the current selected clue.

## 4. Exact Good-Touch ranks

### 4.1 Direct ordinary rows

`append_good_touch` has seven padded ordinary opportunities, but only four live
slots. Its possible valid rows are:

- one Follow conjunction over the focus, when new, and all non-trash newly
  touched side cards: at most four direct atoms, one rectangle;
- one focus Bad-Touch Violation: one rectangle; and
- one side-card Violation per newly touched nonfocus slot: at most three, each
  with at most focus plus side atoms, one rectangle.

The focus cannot be a side row, so the ordinary valid-row maximum is five, not
the capacity expression's `2 + hand_size = 6`. With nonsingleton outer-hand
domains, useful and bad masks may both be nonempty, so the Follow, focus
Violation, and three side Violations can all be valid.

### 4.2 Correlated duplicates

**PROVED BOUND.** A historical five-player clue emits at most thirty correlated
duplicate rows.

If recipient equals outer observer, candidate and outer hands are the same four
Stable Cards. `distinct_card` removes the diagonal. Let `n` be the number of
newly touched cards. A new-to-old ordered pair contributes `n(4-n)` and
`canonical_orientation` keeps one orientation for a pair of newly touched
cards, contributing `choose(n,2)` (`good_touch.py:285-299,363-383`). Hence the
card-pair count is

```text
n(4-n) + choose(n,2) <= 6, for 0 <= n <= 4.
```

Five clue identity lanes then give at most `6 * 5 = 30` rows. This also closes
the tempting counterexample in which a newly touched candidate is paired with
an older gotten card: those directed pairs are the first term, not extra pairs
beyond six.

If recipient differs from outer observer, every candidate recipient card is
fixed to the outer observer. Each of the four candidates therefore supports at
most one clue identity lane, while each of four outer-hand cards can remain
ambiguous: at most `4 * 4 = 16`. If giver equals outer observer, the explicit
`giver != outer_observer` gate makes the correlated route empty. The maximum is
therefore thirty.

Consequently a historical Good-Touch classifier has exact static bounds:

```text
positive Follow join rank       <=  1
positive Violation join rank    <=  1 focus + 3 side + 30 duplicate = 34
valid Action-License rows       <=  1 Follow + 34 Violation = 35
```

The local opportunity vector has `7 + 5*5*5 = 132` elements and the existing
family proof capacity is `86`; neither is the tight current-observer valid-row
maximum.

For the current selected clue, giver equals outer observer, so correlated rows
are absent and every recipient domain is fixed. The ordinary Follow cannot
coexist with a Bad-Touch row on any fixed required card. A fixed bad focus also
zeros `focus_good`, which prevents every side Violation row; otherwise at most
the three live nonfocus slots can emit side Violations. The current valid-row
maximum is therefore three Violation rows, and every condition is scalar after
fixed-card normalization (join rank zero).

## 5. Channel-by-channel row and rectangle audit

The following are current-emitted, five-player maxima. `+`/`-` are license
polarity, not logical truth. “Current” means the final selected root; “history”
means an accepted root evaluated by Mistaken Action resolution.

| Classifier | Kind/polarity | Current selected root | Historical root/source | Exact physical shape |
| --- | --- | ---: | ---: | --- |
| Focused Clue | Follow `+` | scalar, at most one row | join rank `<=5` | ordinary unary box OR guarded set union |
| Focused Clue | Violation `+` | scalar, at most one row | join rank `<=1` | ordinary focus unary box |
| Focused Clue | Violation `-` | absent | join rank `<=5` | same guarded set union as guarded Follow |
| Good Touch | Follow `+` | scalar, at most one row | join rank `<=1` | direct conjunction, at most four cards |
| Good Touch | Violation `+` | scalar, at most three rows | join rank `<=34` | focus/side direct boxes plus thirty duplicate boxes |
| Save Principle | Follow `+` | scalar, at most one row | join rank `<=5` | ordinary unary box OR a lane-filtered guarded-set union |
| MCVP | Follow or Violation `+` | one scalar row total when enabled | one scalar row total when enabled | mutually exclusive full-universe constants |
| Play Response | Follow/Violation `+` | scalar base plus active Source masks on a Play | scalar base plus active Source masks on a Play | per Source rank `<=5`; selected-root aggregate `<=180` (`<=144` when actor differs from outer) |
| Prompt Response | Follow `+` | scalar | scalar | no Violation writer |
| Finesse Response | Follow `+` | scalar | scalar | no Violation writer |
| Early Game | Follow or Violation `+` | scalar discard classification | scalar discard classification | no physical predicate |
| Trash Before Chop | Follow or Violation `+` | scalar discard classification | scalar discard classification | no physical predicate |

Focused Clue reaches at most eleven valid historical rows: five guarded sets
produce ten paired rows, and with all five conditional 2-Save lanes the peer
domain is empty so only the ordinary Violation row is valid. With fewer guarded
lanes, both ordinary domains can be nonempty but `2 + 2*4 = 10`. Save Principle
reaches at most five rows: five guarded lanes exclude an ordinary peer meaning;
with at most four guarded lanes, one ordinary row can bring the total back to
five. MCVP's two opportunities are mutually exclusive.

The rank-five Follow entries are clause, not merely row, bounds. When recipient
equals outer, every guarded set has one live clause and an ordinary row can
exist only when fewer than five guarded lanes exist, so the guarded-clause
count plus the ordinary-rectangle count is at most five. When recipient differs
from outer, §3 gives at most
one Finesse clause plus two 2-Save clauses; adding one ordinary rectangle is at
most four. The same case split applies to Focused Follow and to the
lane-filtered guarded part of Save-Principle Follow.

The per-family valid-row maxima are therefore:

| Clue family | Local opportunity axis | Existing family proof capacity | Historical valid rows, exact source bound | Current selected valid rows |
| --- | ---: | ---: | ---: | ---: |
| Focused Clue | 62 | 62 | 11 | 1 |
| Good Touch | 132 | 86 | 35 | 3 |
| Save Principle | 31 | 31 | 5 | 1 |
| MCVP | 2 | 2 | 1 | 1 |

The sum of independent historical family maxima is `52`; it is a safe static
family allocation, not a jointly attainable claim. The shared focus-bad mask
prevents Good Touch's focus Bad-Touch row and all five Save-Principle guarded
lanes from coexisting. A joint source-level upper is `51`. For the current
selected clue, the independent family sum is six, which is also the safe joint
upper recorded below. Attainability of all six scalar rows together is not
needed by the proposed rectangle layout, which allocates by
classifier/polarity.

## 6. Save-derived Source masks

### 6.1 One Source and its rank

`install_clue_sources` installs at most one nonliteral Source per accepted clue
transition and makes it available from the next boundary
(`history/source_graph.py:57-97`). A current clue has no Source because its
target equals the evidence boundary; historical focused interpretations copy
their transition's Source (`clues/outputs.py:450-480`).

Only focused meanings Five Save, Two Save, and Critical Save pass the response
filter (`play_discard/plan.py:41-52`). Guarded Finesse interpretations have
meaning Play and cannot enter a Save mask. The remaining rows are:

- ordinary Five/Two/Critical Save outputs, each a unary focus mask; and
- guarded 2-Save outputs, each the focus lane intersected with its 2-Save DNF.

All ordinary rows name the same focus Stable Card, so their OR is exactly one
unary rectangle whose mask is the bitwise OR of their identity masks.

For a rank-2 clue, let `g` be guarded 2-Save lanes, `a` indicate a nonempty
ordinary 2-Save output, and `c` indicate a nonempty Critical-Save output.
Guarded and ordinary 2-Save exclude one another on a lane
(`clues/action_plan.py:127-140`), while structural 2-Save requires noncritical
and Critical Save requires critical (`focused_saves.py:234-249`). Hence
`g+a+c <= 5`. Five Save is a disjoint rank-5-clue case.

Combining this lane partition with §3.3 gives:

```text
Source valid Save-response rows <= 5
Source formal/join rank         <= 5
```

When the historical recipient is the outer observer, each guarded lane has one
rectangle and `g+a+c<=5`. When recipient differs, the focus is fixed, so only
one lane exists; its guarded 2-Save has rank at most two and is exclusive with
an ordinary Save row. The global maximum remains five.

### 6.2 Per-play-root rank and selected capacity

A Save response applies only when the same Stable focus card is in the root
actor's current hand and the selected action is that card's Play. Card ownership
does not transfer, so every applicable Source at one play root has the same
recipient as that root actor.

- If root actor equals outer observer, each applicable Source can have five
  rows/rank five. The selected raw-row check `<=181`, together with at least one
  resolved base Play/Prompt/Finesse contribution, limits Source rows and
  rectangle rank to `180`.
- If root actor differs from outer observer, its focus is fixed to the outer
  observer, so each Source has at most one Save row of rank at most two. With
  `S<=72`, the root rank is at most `144`.

Thus `180` is a safe exact selected-root Source rectangle capacity. The better
layout does not rebuild those rectangles per play root: it compiles one
rank-five `S_s` mask per Source and uses chronological Stable-Card aggregation.

For the full, precompaction writer, `_append_source_save_response_licenses`
scans all `288` Focused Interpretation rows. That opportunity width is not a
supported selected-root rank. A raw selected count over `181` is compacted to
the first `181` rows and returns false from `_prepare_action_plan`
(`solver/solve.py:477-497`). Historical fixed-point proof consumes that status;
the final current classifier discards it (`solver/solve.py:734-749`). Any exact
replacement must preserve this fixed-capacity qualification or provide an
exact bounded fallback for the truncation behavior.

## 7. Patch-ready static constants and grouped layout

These constants are suitable for an isolated capacity-fit prototype. They are
not a request to patch protected production code.

```text
IDENTITY_COUNT                         = 25
FRONTIER_AXIS_COUNT                    = 4
PAIR_STATE_COUNT                       = 25**2 = 625
ASSIGNMENT_COUNT                       = 25**4 = 390625
WORD_COUNT                             = ceil(390625/32) = 12208

HIST_FOCUSED_FOLLOW_POS_RANK           = 5
HIST_FOCUSED_VIOLATION_POS_RANK        = 1
HIST_FOCUSED_VIOLATION_NEG_RANK        = 5
HIST_GOOD_TOUCH_FOLLOW_POS_RANK        = 1
HIST_GOOD_TOUCH_VIOLATION_POS_RANK     = 34
HIST_SAVE_PRINCIPLE_FOLLOW_POS_RANK    = 5
HIST_SAVE_SOURCE_RANK                  = 5
HIST_SAVE_SOURCE_ROW_COUNT             = 5

HIST_FINESSE_SET_PRIMITIVE_RANK        = 1
HIST_TWO_SAVE_SET_PRIMITIVE_RANK       = 5
HIST_SAVE_ORDINARY_PRIMITIVE_RANK       = 1
HIST_ALL_CHANNEL_PRIMITIVE_RANK         = 45
HIST_VIOLATION_SOURCE_PRIMITIVE_RANK    = 42

SELECTED_PLAY_SOURCE_RANK               = 180
HISTORICAL_NONOUTER_PLAY_SOURCE_RANK    = 144
HISTORICAL_CLUE_VALID_ROW_FAMILY_SUM    = 52
CURRENT_CLUE_VALID_ROW_JOINT_MAX        = 6
```

Recommended fixed inputs are heterogeneous rank families, not one padded
`[H,905,4]` tensor:

```text
focused_ordinary_f[H,1,4]        uint32
focused_ordinary_v[H,1,4]        uint32
finesse_set[H,1,4]               uint32
two_save_set[H,5,4]              uint32
good_touch_f[H,1,4]              uint32
good_touch_v[H,34,4]             uint32
save_principle_ordinary[H,1,4]   uint32
save_source_ordinary[S,1,4]      uint32
```

Compile exact grouped unions, then assemble without another rectangle join:

```text
guarded_union[r]    = finesse_set_union[r] OR two_save_set_union[r]
focused_rule_f[r]   = focused_ordinary_f[r] OR guarded_union[r]
focused_rule_v[r]   = focused_ordinary_v[r] AND NOT guarded_union[r]
good_rule_f[r]      = good_touch_f_union[r]
good_rule_v[r]      = good_touch_v_union[r]
save_rule_f[r]      = save_principle_ordinary_union[r]
                      OR union(rectangles whose guarded_save_valid bit is true)
source_mask[s]      = two_save_set_union[source_transition(s)]
                      OR save_source_ordinary_union[s]
```

The last equality uses the exact output census: every guarded Save response is
a guarded 2-Save output, and Finesse guarded outputs are Play meanings. Source
metadata and a transition-to-Source scatter must still be validated; do not
assume Source row ID equals transition ID.

For current selected Follow, no new physical join is needed for a clue or
discard. A current Play ORs the active chronological Source mask into its scalar
`PLAY_RESPONSE` channel. Prompt, Finesse, Save Principle, MCVP, Early Game, and
Trash Before Chop remain explicit scalar classifier bits so Follow semantics
and hierarchy are preserved.

## 8. `H=72`, `K=2` memory and work envelope

Here `K=2` means two supplied disabled-Source cuts from the separately reviewed
two-cut Mistaken specialization; it is not hand size. The unmodified current
fixed point can execute more passes. All byte counts below are logical payload,
not measured peak device allocation.

Base constants:

```text
A = 390625 assignments
W = 12208 uint32 words
one packed mask = W*4 = 48,832 bytes
H = S = 72
```

The final historical factorization payload remains:

```text
three base Violation channels: H*3*W*4 = 10,547,712 bytes
one mask per Source:            S*W*4   =  3,515,904 bytes
combined:                                  14,063,616 bytes (13.412 MiB)
```

The full-channel normalized primitive descriptor payload is:

```text
H * 45 rectangles * 4 masks * 4 bytes
= 51,840 bytes (50.625 KiB)
```

The Violation/Source-only historical fixed-point path may use
`H*42*4*4 = 48,384` bytes (`47.25 KiB`). Neither count includes the scalar
validity/membership bits that select which guarded sets feed Focused Follow,
Focused negative Violation, Save-Principle Follow, or a Source.

This excludes validity, group IDs, Stable Card metadata, Source mappings, and
normalization workspace.

For an exact pair join, one rectangle contributes to a `625 x 625` Boolean
outer product. Counting one integer multiply-accumulate per cell, the static
all-padded envelope is:

```text
all-channel duplicated ranks: H*(5+1+5+1+34+5+5)*625^2
                              = 1,575,000,000 MACs

all-channel shared primitives: H*45*625^2
                               = 1,265,625,000 MACs

Violation/Source-only primitives: H*42*625^2
                                  = 1,181,250,000 MACs
```

This is an operation envelope, not elapsed time. Invalid root/rank masks can
zero operands but do not by themselves prove backend work elimination.

For the rank-34 Good-Touch family, materialized Boolean left/right pair tables
are:

```text
2*H*34*625 = 3,060,000 bytes (2.918 MiB)
```

and the preceding `[H,34,4,25]` membership tensor is `244,800` Boolean bytes.
The dangerous object is the grouped `int32` join result:

```text
H*625*625*4 = 112,500,000 bytes (107.288 MiB) per game/family.
```

A leading game batch multiplies this transient. The implementation must tile
roots and/or pair coordinates, threshold and pack immediately, and verify
optimized HLO/buffer assignment plus measured peak memory. Merely wrapping the
single-union matmul in `vmap` is not acceptable for parallel training.

For two Source cuts, the chronological Stable-Card scan has the previously
reviewed envelope:

```text
K*(H+S)*W = 3,515,904 word gathers/updates
K*50*W*4  = 4,883,200 bytes of logical card-accumulator carry
K*H*W*4   = 7,031,808 bytes if every per-cut root Source mask is retained
```

The Source rectangles are compiled once; `K` affects only activation and
aggregation. Streaming root evaluation can avoid retaining the last array.

## 9. Capacity and malformed-state conditions

The rank constants apply directly only when all of these hold:

1. accepted-history compiler fit is true;
2. every evaluated selected root has raw row count `<=181` and direct physical
   width `<=4`;
3. each valid focused Save interpretation has an in-range valid paired focused
   output;
4. every clue row has at most one true-expected physical set and null
   Decision/Guard/Source/Formula/required Sources;
5. every Source row is a positive `PLAY_RESPONSE` Violation with one canonical
   historical Source;
6. every active physical atom is evidence-born and is fixed or one of the four
   frontier cards; and
7. no writer exists outside the census above.

Important failure behavior:

- clue license and physical-set appends are atomic on their own capacity
  checks (`license_storage.py:31-41`; `clues/physical.py:55-64,110-150`);
- Save-response append is atomic for its whole interpretation batch
  (`play_discard/plan.py:53-64,83-176`);
- resolved classification append can write a prefix while returning false
  because its `write` does not conjoin `within_capacity`
  (`solver/action_licenses.py:55-96`);
- output/provenance append and focused-interpretation append have separate
  capacity checks, so a valid interpretation can have `output_start=-1`; the
  later response writer then emits an unconditional Source violation; and
- current selected classification ignores the selected-root capacity Boolean.

An optimized capacity-fit route should reject these states before using the
specialization and invoke a separately exact, hard-bounded fallback. Silently
repairing partial rows, omitting orphan interpretations, or treating current
fit failure as false would not reproduce current observable behavior.

## 10. Counterexamples to tempting but wrong layouts

1. **`905` boxes are not the exact current rank.** It multiplies every compact
   row by the schema's five-clause width, although most rows are constant or one
   direct box, Finesse sets have one clause, and current observer geometry cuts
   the entire per-clue set pool to five rectangles.
2. **Thirty set opportunities are not thirty valid sets.** Only the outer
   observer's hand is ambiguous. Recipient-equals-outer eliminates Finesse and
   permits five one-clause 2-Save lanes; recipient-differs fixes the focus to one
   lane and permits at most a one-clause Finesse plus two-clause 2-Save.
3. **Good Touch is not eighty duplicate boxes.** Five identity lanes require
   recipient-equals-outer, where the two four-card axes are the same hand and
   canonical orientation leaves six unordered pairs: thirty rows. Distinct
   hands fix the recipient identity and give at most sixteen.
4. **A 2-Save license is not always one box.** With fixed focus and an ambiguous
   outer chop, exact-one and double-copy clauses can both remain possible, so a
   row can require two boxes even though the per-clue union is bounded by five.
5. **Negative Focused rows are not positive evidence.** Their union retracts
   the positive ordinary Violation. Compile positive and negative masks
   separately and complement only after intersecting the exact padded base.
6. **Source boxes are not per-root boxes.** The same clue Source can affect many
   later plays. Compile its rank-five mask once, key eligibility by Stable Card
   and chronology, and vary only its enabled bit across Source cuts.
7. **One union cannot mix groups.** A matmul that ORs rectangles from different
   roots, classifiers, polarities, or Sources destroys the public result even
   if its overall union is exact.
8. **A grouped matmul is not automatically batch-suitable.** Its packed output
   is small, but the unthresholded `[group,625,625] int32` result is over 107
   MiB per game at `H=72`.

## 11. Test evidence and remaining proof obligations

**SOURCE FACT.** Existing protected tests establish the retained topology and
compiler capacities (`test_capacity_proofs.py`), and scenario tests cover
ordinary 2-Save/Critical Save, Save Principle versus Bad Touch, static MCVP,
Trash Before Chop, direct Play Response, and Finesse behavior
(`test_workflow_scenarios.py`). They do not assert the five-player maximum ranks
derived here. No protected test was run for this audit.

Before these constants can authorize a finalist implementation, an isolated
prototype must:

1. census captured emitted rows and compare every per-family/per-source count
   with the constants above;
2. exhaustively enumerate reduced outer-hand domains to falsify the Finesse
   rank-one and 2-Save rank-five case split;
3. differentially compare scalar direct/DNF activation with normalized boxes,
   including mixed MATCH/EXCLUDE atoms and fixed false clauses;
4. force all six unordered recipient-hand pairs and five identity lanes for the
   thirty correlated duplicate maximum;
5. compare channel-duplicated and shared-primitive grouped joins bit-for-bit;
6. preserve negative retraction, Follow hierarchy, empty-base behavior, last
   packed-word masking, Source chronology, and both supplied Source cuts;
7. exercise current clue/play/discard and every historical actor/recipient
   relation to the outer observer;
8. inject every capacity/orphan/partial-write failure and require exact fallback
   behavior; and
9. measure tiled grouped joins, full history construction, Source aggregation,
   current selected output, batch makespan, and peak memory.

## Final disposition

The source audit approves the rank constants and the shared primitive layout
for a capacity-fit isolated prototype. It rejects `905`-rectangle-per-root
compilation and rejects an untiled all-root grouped matmul as a parallel JAX
design. This evidence changes no candidate to `FINALIST` or `QUALIFYING`:
current-emitted parity, grouped-history execution, failure fallback, and
end-to-end sub-second evidence remain unmeasured.
