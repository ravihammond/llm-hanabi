# Hidden terminal Prompt readers: bounded color-counter checkpoint

The main runtime now matches the frozen four-file source in
`/private/tmp/hgroup-ticket4-hidden-color-fields/candidate.sha256`. All eight
compiled memory cases and the isolated production/operator/control tests pass.
All four main-import production cases and the fixed-revision size check over
175 final-tree files pass. Required protected replay and its fresh complete audit
are finished: 8,803 differences, zero replay errors, and no clean pass. Full 4.24
remains open; this proves only the successor-only terminal-reader fragment.

## Production regression before implementation

`test_hidden_prefix_color_overflow.py` constructs a physically complete deck,
two hidden hands, and six normally inserted retained records. It makes no native
history claim. The hidden source/reader Route has six source color outcomes.
Two other-hand source pairs yield 21 leaves, and a same-key group has three
distinct Play/Finesse/Prompt roles on the same existing B2 supplier.

The preceding main checkpoint passes literal feasibility, insertion, and retained-role setup
checks, then fails the expected no-overflow assertion. A separate diagnostic
using the production decoder, without matching or a changed production cap,
counts exactly **378 outcomes**, with three base combinations and no plan
overflow. Its safety ceiling of 1,000 is not reached. Artifacts:

- `/private/tmp/hgroup-ticket4-hidden-prefix-red.log`
- `/private/tmp/hgroup-ticket4-hidden-color-counters/count_baseline.py`
- `/private/tmp/hgroup-ticket4-hidden-color-counters/count-baseline.log`

The isolated candidate passes all four production cases: overflow/support,
R1/Y1/G2 rejected, R1/R1/G2 accepted, and R1/Y1/R2 accepted. The last three pin
identities through grounding-only coverage records, leaving decoder domains
broad. The independent production-decoder diagnostic confirms **63 outcomes**,
three base combinations, and no plan overflow. These results are recorded in
`production.log` and `count-candidate.log` in the same candidate directory.

The first operator compatibility run failed before semantic execution because
an untyped bit-31 constant overflowed JAX's default int32 conversion. All marker
operations now use explicit uint32 operands. The four production passes above
use that corrected source, frozen in `candidate.sha256`. All **22 operator
oracle cases pass**, including the existing fifteen identity-counter cases and
seven new color cases. New cases cover same/future-color unary restrictions,
empty rank-five resets, merging reset histories with different actor supports,
mixed identity/color factors, and malformed descriptor rejection.

The three-player selected memory gate **fails** on this exact candidate:
701,320 temporary bytes versus the strict 700,000 ceiling. Arguments are 29,619,
outputs 7,700, aliases zero, and generated code 3,017,704 bytes. The preceding
integrated checkpoint uses 699,880 temporary bytes for this case. The candidate
remains isolated; other resource cases have not been run and integration is not
authorized by these results. Logs are `operator-all.log` and
`selected3-memory.log` in the candidate directory.

The exact production compiler capture reproduces 701,320 bytes. Its array
allocation extent is unchanged from the integrated checkpoint: maximum end
504,048 bytes, with 503,944 bytes in the union of assigned array offsets. The
tuple-pointer allocation extends to 701,320 rather than 699,880; its assigned
offset union grows from 190,104 to 191,624 bytes. These are allocation-offset
classifications, not sums of simultaneous liveness. Raw HLO and qualified
allocation reports are retained under each checkpoint's `evidence/` directory.
The capture used the enabled shared cache and is not a cold-compilation timing.

A second isolated candidate at
`/private/tmp/hgroup-ticket4-hidden-color-cofactor` removes the redundant
future-color cofactor block: its entries are exactly the current-color table
indexed by `reset[q]`. This saves 80 logical H5 bytes while keeping one packed
Context leaf. All 22 operator cases pass on this candidate. Selected P3 compiled
memory falls by exactly 80 bytes to **701,240**, still above the hard gate;
arguments/outputs/aliases are unchanged, generated code is 3,017,400 bytes.
Main runtime files were unchanged at this failed-candidate stage.

The next isolated copy, `/private/tmp/hgroup-ticket4-hidden-color-geometry`,
caches the fixed hidden cohort and source prefix length in unused color-mode
certificate bits. It retains decode-time computation of available identities.
The proof is that each Route starts with empty consumed-card flags, has its
unique source connector at stage zero, and consumes an identity-independent
original source window before its terminal reader. Thus both the source prefix
and pruned terminal cohort are fixed by preparation geometry. Color mode uses
bits 0..4 for the cohort and 5..7 for the length; fixed-reader mode retains its
original mandatory/forbidden meaning. Bits 10..15 retain enabled, independent,
and color-mode meanings. All four production cases pass on this version.
Independent source review checked the fixed-geometry equivalence, all payload
reads, preservation of current-domain A, and the stage-zero write gate; no
material defect was found. Exact source is frozen in `full-candidate.sha256`
and the complete delta against main in `integration.patch`. Selected P3 compiled
memory is **700,440 bytes**, an 800-byte reduction but still 440 bytes above the
strict gate. Arguments/outputs/aliases are unchanged; generated code is
3,006,536 bytes. This version also remains isolated.

A fourth copy, `/private/tmp/hgroup-ticket4-hidden-color-fields`, combines the
existing uint32 suffix-identity fields and unused-position fields into one
packed Context array. Direct lookup offsets preserve every table entry and
transition, while eliminating one invariant array pointer from nested loops.
All 22 operator cases pass on this representation-only candidate. Its exact
four-file source is frozen in `candidate.sha256`, with the complete main delta
in `integration.patch`. Selected P3 memory **passes at 699,416 bytes**, leaving
584 bytes of headroom; the table merge saves 1,024 compiled bytes. Arguments
are 29,619, outputs 7,700, aliases zero, generated code 3,005,936. All eight
player-count/operation memory cases now pass. The unchanged compiler
in the preceding geometry candidate also passes the six fixed-reader relation
cases and the existing fixed-reader overflow case.

The final isolated memory record is `all8-memory.json`, assembled from
`selected3-memory.log` and `remaining7-memory.log`. All compilations used the
existing CPU JAX 0.4.33 environment and enabled shared cache, serially. These
measurements establish memory for this source checkpoint, not cold timing or
the final Ticket 4 semantics.

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | selected | 26,602 | 6,895 | 655,240 | 0 | 2,999,568 |
| 3 | selected | 29,619 | 7,700 | 699,416 | 0 | 3,005,936 |
| 4 | selected | 30,488 | 8,117 | 617,144 | 0 | 2,759,800 |
| 5 | selected | 33,064 | 8,921 | 688,200 | 0 | 2,774,208 |
| 2 | catalogue | 14,197 | 28,213 | 513,352 | 0 | 2,065,088 |
| 3 | catalogue | 16,216 | 42,076 | 566,328 | 0 | 2,064,760 |
| 4 | catalogue | 16,885 | 55,401 | 442,456 | 0 | 1,833,864 |
| 5 | catalogue | 18,663 | 69,193 | 488,352 | 0 | 1,851,032 |

The final candidate also passes the added saturated color-radix boundary case,
so its operator evidence totals **23 passing cases**: the original 22-case run
plus `saturated-color.log`. That last oracle preserves the unique complete
physical witness with two saturated color factors while neutral incident cards
remain. Four existing cross-identity NAND oracle cases also pass on the same
source (`nand-oracle.log`).

Four retained-prefix controls pass on the exact integrated source: overlapping
live-prefix color rejection, omitted-focus separation, and visible/hidden
deferred-actor safeguards (`compatibility.log`). The final production file
passes both isolated and main imports (`production.log`, `main-production.log`),
and `count-candidate.log` reconfirms exactly 63 decoded outcomes for the frozen
source. The implementation adds no test-only branch, mode, or runtime entry
point; the public color descriptor helper is used by the production compiler.

## Protected replay and fresh review

The required main run, `/private/tmp/hgroup-ticket4-hidden-color-verifier.log`,
exits 1: zero games pass, four fail, with 8,803 differences and zero replay errors.
Its complete 17,160-line, 442,997-character report equals the previous
dependent-counter report byte for byte; SHA256 is
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.
Equality is a crosscheck, not blanket acceptance.

Root and an independent Ticket 4 agent freshly audited every contextual row:
6,884 schema additions, 1,845 Trash/Duplicated partitions, 17 witnessed category
corrections, 14 other justified fields, 31 side warnings, and 12 Minimum Value
changes. All 3,442 card contexts satisfy the checked invariants. All 169 selected
actions remain Follow without Violation; the only changed catalogue verdict is
the unselected B4 action at seed 0 boundary 46, action 5 versus selected action 7.

The review revalidates 45 saved assignments across 23 choices and rereads all
43 side/value contexts. The side cases comprise 25 dead-focus/dead-side cases,
two incompatible-focus cases, and four dead-focus/duplicate-side cases. All
twelve value diagnostics have a dead focus and live newly touched side; their
clues remain violations. The remaining fourteen fields comprise seven strict
Known-playable losses from retained dead alternatives, six independently
playable B4 corrections, and one removed giver-owned Y2 connection lacking the
separate Y1 supplier guarantee. No new unexplained row was found.

Fresh artifacts are `/private/tmp/hgroup-ticket4-hidden-color-category-audit.json`
and `/private/tmp/hgroup-ticket4-hidden-color-agent-review.md`. The latter
records the independent source/context checks and its own category artifact.
Saved assignments validate captured constraints; they do not certify the new
color compiler, resets, cached geometry, or query-mode guards. The production,
operator, and compatibility tests above supply separate evidence for those
changes. Protected fixtures and comparison code are unchanged. The clean-pass
requirement and full Ticket 4 closure remain unresolved.

## Small exact extension

Take a fixed two-stage Route in one observer hand:

- Source Prompt `[x,y,B1]`, only B1 eligible, on an empty board.
- Terminal Prompt `[q,B2]`, only B2 eligible.
- Visible B3 focus.

The hand `[x,y,B1,q,B2]` fits H5 and both windows have one native-shaped owner.
Give x/y broad rank-one domains (including B1 before attempt restriction), and
q broad rank-two domains (including B2 before eligibility selects its later
connector). Source available colors are A={R,Y,G,W}; q can use their rank twos.
Do not infer an executed native clue history from this controlled boundary.

For source prefix length m and terminal hidden prefix Q, restrict this fragment
to terminal identities that are the fixed immediate successors of the source's
optional playable identities. The source cards and Q must be disjoint after
original consumed-card handling. Then for an assignment X:

    exists T: colors(X on source union Q) subset T subset A, |T|=m
    iff |colors(X on source union Q)| <= m <= |A|.

The source uses its original playable ranks; Q uses their successor ranks.
Those unary restrictions and original current-domain available-color guard stay
explicit. A later terminal prefix has no additional success-set cardinality
guard and may contain weak duplicate identities.

In the example m=2, `(x,y,q)=(R1,Y1,G2)` must reject, while `(R1,R1,G2)` and
`(R1,Y1,R2)` pass. Every pair of the rejected tuple has an accepted extension,
so binary NAND alone cannot express this relation. A fixed M/F certificate also
cannot capture q's assignment-dependent mandatory color. The existing
identity-distinct counter would incorrectly count R1 and R2 as two values.

The prefix-union exclusion must cover BOTH source and Q cards against other
groups' dependent domain readers: the chosen source T changes Q's local masks.
Existing omission and observer/deferred certificate guards remain necessary.
Intermediate hidden prefixes with further dependent readers are outside this
fragment; their own available-set and padding effects are not captured here.

## One color-presence bit while scanning its ranks

For each factor keep its distinct-color count d and a Boolean s saying whether
this factor has already encountered the current color. At identity i's existing
occurrence-subset transition, let hit mean the selected subset intersects this
factor's cohort and i is one of its permitted source/successor identities.

    d' = d + (hit and not s)
    s' = s or hit

Reject d'>budget. Reset s to zero at the boundary between colors. Repeated
copies at one identity and source/successor occurrences of one color increment
exactly once. At a color boundary the permanent counter range is unchanged,
0..budget. Inside that color, s is real extra continuation information: it is
not generally determined by d and occupied positions. But `(0,true)` is
unreachable: the first counted hit sets s only after incrementing d. Therefore
the reachable states are `(0,false)` and `(d,false/true)` for 1<=d<=budget.
Encode them as `code=2*d-s`, with radix `2*budget+1`. Recover d as
`(code+1)//2` and s as `code&1`. A new counted hit increments an even code by
one, rejecting at d=budget; it leaves an odd code unchanged. A color boundary
adds one to an odd code, clearing s without changing d.

For budget two this gives five states, not the earlier loose six-state bound.
The rank-interior bit remains necessary, but its impossible combination need
not occupy the mixed-radix encoding.

The generic three-leaf `Counters` descriptor is unchanged. `color_mask()` marks
bit 31 of its identity-mask leaf; the low 25 bits still identify counted
identities, and bits 25..30 are invalid. Identity-mode radices remain `b+1`;
color-mode radices are `2*b+1`. Zero budgets become unary prohibitions, negative
budgets reject, absent positions are removed, and tautologies need no counter.
The final packed flags byte tests validity through bit zero separately from
the color-presence flag in bit one.

One packed byte Context stores increment patterns, successors, last-card
cofactors, color resets, carrier positions, remaining counts, and flags. Its
last-card table handles future colors by indexing the same table at `reset[q]`;
no duplicate future table is retained. The shared frontier's separate packed
uint32 field table contains identity suffixes followed by unused-slot masks.
Adjacent suffix XOR gives the removed per-identity fields exactly, because
each local coordinate denotes one singleton identity.

For a nontrivial positive factor on h distinct hidden cards, normalize away the
tautology budget>=h. Thus 1<=budget<=h-1. If whole factor cohorts are disjoint
in H<=5, at most two positive factors survive. One factor needs radix at most9;
two factors have maximum product `(2*1+1)*(2*2+1)=15`, attained by cohort sizes
two and three. Identity-distinct factors use the smaller radix budget+1, so a
mixture obeys the same bound. Four counter bits consequently suffice for such
a producer, with no actor residual axis. This alternative producer theorem
requires disjoint cohorts; the implemented preflight below does not assume it.

## Whole-cohort isolation is a new proof obligation

The isolated implementation keeps the existing conservative all-row radix
preflight, using `2*m+1` for a color factor and rejecting products above sixteen
before enabling dependent folds. It checks both P and Q against the existing
dependent-reader index for semantic independence. It does **not** rely on the
stronger disjoint-cohort proof below for capacity, and does not add a new reader
index. Shared terminal-only Q cards can therefore compose through the joint
counter when the conservative preflight fits. The following discussion records
what would be needed to replace that preflight with the stronger fifteen-state
producer theorem.

The CURRENT compiler's other-group reader index contains a source prefix when
it has a later dependency. It does not necessarily contain a terminal prefix Q.
Checking new whole-cohort SUBJECTS against that old index is insufficient:
two factors may share only their terminal reader q, with disjoint source cards.
Neither old source footprint detects that shared q.

For example let source sets be `{x1,x2}` and `{y1,y2}`, and let both terminal
prefixes be `{q}`. Each whole cohort has three cards although their union has
only five. Old source-only indexing sees no cross-group overlap. The two
budget-two raw radices multiply to25, so the disjoint-cohort argument cannot
justify fifteen. This is a set/encoding counterexample, not a claim that all25
states are jointly reachable or that this geometry has a native clue history.

For the fifteen-state bound, the INDEXED footprint must also contain every
potential factor's source AND terminal-reader cards, before choosing any folds.
A conservative implementation can index all original Prompt prefixes, including
terminal ones, while retaining the original noneligible dependent readers.
Consumed-card pruning only shrinks these potential sets. Query each whole
source+reader cohort against that min/max group-key index. If every indexed
reader has the same key as the source's group, no two certified factors from
different keys can share an original Stable Card ID. Stable frame mapping then
gives disjoint hidden cohorts. This does not rely on either proposed fold to
justify the other.

Same-key alternatives can overlap freely because one Route is selected per
key. The supported shape must still emit at most one factor per selected Route.
Group keys include the focus Stable Card ID as in the existing decoder;
sharing a numeric clue-group ID alone is not enough to invoke mutual exclusion.

Budget zero contributes only unary exclusion of counted nonmandatory colors;
its presence state is always false and it needs no positive radix. Fixed known
source/reader colors may be collected into M, subtracting their DISTINCT count
from the budget and excluding those colors from hits. Do not set s on an M
color: it is not a counted hit. Preserve the original source length, including
weak duplicate fixed originals, and the original padding/cardinality guards.
Alternatively keep a singleton hidden literal card in the cohort; this is
conservative and still satisfies the five-value bound. Hidden physical truth
must not be used to manufacture a fixed literal. Negative budgets reject, and
tautological factors disappear before applying the positive-factor bound.

## Composition with the existing NAND frontier

The safe successor-only fragment leaves EACH relevant card with at most one
fixed identity of each color, hence at most five identities. Different cards
using different ranks of a color do not weaken that premise. At an identity
cut and fixed occupied observer subset of size k, the combined NAND, d, and s
residual is a deterministic function of at most 5^k relevant histories. No
independent NAND/counter/presence cross product is permitted.

When at most one relevant observer card remains, cofactor the entire conjunction
onto that card's at-most-five remaining values. A candidate in the current color
increments a factor only if its s is false; a candidate in a future color starts
with s=false and increments normally. Intersect these accepted values with the
NAND and remaining-domain masks. The resulting nonempty unary mask has at most
31 possibilities, and both counter and presence state can be discarded. With no
relevant card remaining, retain only acceptance.

This establishes the same H5 per-occupancy capacities as the existing shared
engine: [1,5,25,125,31,1]. The extra bit changes raw key encoding, not this joint
reachable-signature bound. Forward support and witness recovery must use the
same transitions and cofactor, including rank-interior cuts.

## Empty-identity shortcuts must preserve color boundaries

The original `grounding_support._cross_empty_identity` shortcut required both
that only the empty occurrence is allowed and that the identity has no local
field. The candidate derives the latter check from equal adjacent suffixes in
the packed field table. `_cross_forward_step` then returns the entire boundary
unchanged, bypassing `_cross_transition`. `_cross_reverse_layer` likewise keeps
the previous graph rows and witness target unchanged. Those original predicates
are exact for identity-distinct counters, but not sufficient for color
presence state: rank five may have no possible incident value while its color
boundary must still clear seen bits left by rank one or two.

The candidate therefore disables this shortcut at rank-five boundaries when
normalized color factors are present. Even an empty occurrence passes through
the shared transition, last-card normalization, and canonical bucket deduplication.
A direct q mutation at block end is insufficient. For example `(d=1,s=false)`
and `(d=1,s=true)` with the same occupied subset and NAND fields both reset to
`(1,false)`. Their actor-subset reachability words must be unioned into one
canonical key. Leaving duplicate keys violates the sorted canonical lookup
contract and can lose support when a lookup finds only one duplicate's words.

Forward checkpoint construction and `_cross_rebuild_block` already share
`_cross_forward_step`; both must execute the same reset before saving their
color-boundary keys. Reverse support AND witness recovery must traverse the
same many-to-one reset edge through `_cross_reverse_tile` and the normal
destination lookup. Reset is not invertible: the witness must choose an actual
reachable incoming key, while backward support must reach every live predecessor.
Copying backward rows or merely clearing the witness target's q cannot do this.
No card is assigned on that empty edge, but its graph vertex can still change.
The new empty-rank-five and actor-support merge oracles exercise these paths
through public grounding repair; all 22 counter cases pass on the candidate.

Allowing a reader to choose BOTH a source's current rank and its successor rank
is a materially different fragment. It can give one card eight values across
four colors, violates the current five-local-value premise, and requires both
assignment-dependent mandatory and forbidden sets. For two five-value assigned
cards plus one eight-value card, the old history argument is 200, not125. This
does not prove 200 distinct continuations are realizable, but it invalidates
using the existing125 bound without a new proof. Such domains must remain
unsupported in the first extension.

## Separate easier extension

A source after deterministic earlier stages needs no new factor language:
seed the same fixed board and consumed IDs with those earlier stages, then use
the existing M/F certificate. Earlier hidden variable prefixes do not qualify.
This removes an arbitrary stage-zero restriction, but does not solve the hidden
reader relation above or provide a new full-query width/resource theorem.
