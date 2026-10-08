# Dependent live-prefix counters: integrated checkpoint

The exact seven-file counter extension is integrated after all eight standard
selected/catalogue resource cases passed. Selected temporaries peak at 699,880
bytes (120 bytes below the hard ceiling); catalogue peaks at 566,920 bytes.
Persistent fields are unchanged. Main color/absence cases and the complete
changed-tree size check pass. All seven main production cases pass. Protected replay exits 1 with 8,803
individually reviewed differences and zero replay errors; all 169 selected
verdicts remain Follow without Violation. A clean pass remains unmet. This is a limited fixed-reader fragment, not full Ticket 4
closure or a native-history claim.

## Production baseline

`test_dependent_prefix_overflow.py` inserts four two-card Prompt prefixes using
normal retained Route grammar. Two share a Blue connector in the observer hand,
and two share a White connector in the other hidden hand. Each has a later
visible R2 attempt. A fifth group has distinct PLAY and FINESSE explanations
sharing the same visible B2 supplier and B3 focus; it adds no physical supplier.
The complete deck and hidden frames are physically feasible.

Each pair has six structural color outcomes. Three lack red and fail before
later groups expand. Thus T1=6 and Tn=3+3*T(n-1), yielding 201 decoded leaves
per final-role explanation and 402 overall. The production repair regression
fails at its expected overflow assertion on the unchanged main runtime:
`/private/tmp/hgroup-ticket4-dependent-counters/red.log`.

An independent diagnostic called the original production choice decoder until
completion, without invoking the matching solver or its traversal cap. It
returned exactly `(402, 2, 2, False)`: decoded leaves, completed combinations,
base combination count, and base-plan overflow. Its fixed diagnostic safety
ceiling of 1,000 was not reached. Script and log:
`/private/tmp/hgroup-ticket4-dependent-counters/count_baseline.py` and
`/private/tmp/hgroup-ticket4-dependent-counters/count-baseline.log`.

The existing three-card relation regression separately passes three cases on
main: repeated non-red colors and red-containing assignments are accepted,
while three distinct non-red colors are rejected. See
[higher-arity relation proof](hgroup-ticket4-symbolic-prefix-obstruction.md).
The proposed factor must preserve that genuinely higher-arity behavior, rather
than only fixing the binary relation in the overflow example.

## Reviewed design

The reviewed design below is implemented through the integrated checkpoint
recorded at the end. It represents the genuinely higher-arity
baseline in `test_dependent_prefix_color_relation.py`; it is not restricted to
a two-card relation translated into NANDs.

## Descriptor and normalization

For each fixed-board factor, retain an observer-hand prefix subset P, a packed
identity mask J of colors that consume its remaining budget, and a budget l.
The predicate is

    sum over identities j in J of [occurrence(j) intersects P] <= l.

Each factor must have at most one playable identity per color, shared by all
its affected cards. Therefore each used color increments this sum exactly once
at its one identity transition. Different factors may use different fixed
playable identities. Do not apply this descriptor if one factor can encounter
two ranks of the same color: it would count that color twice.

For the original mandatory-color predicate, compile known visible/removed
prefix colors into the mandatory set M, check the static extension conditions
M subset A minus F and m <= |A minus F|, and set l=m-|M|. J contains the fixed
playable identities outside M. Per-card forbidden/playable restrictions remain
ordinary occurrence constraints. Preserve the lowering proof's exact original
available-color guard; do not recompute it from newly grounded marginals.

Normalize before allocating counter coordinates:

- Negative budget or a failed static extension guard is a false factor.
- A factor with empty affected P or empty effective J is true when l>=0.
- A budget at least a proved maximum number of counted colors is redundant.
  The number of affected occupied cards is a safe maximum; a tighter maximum
  may also include the number of effective counted identities.
- A zero budget forbids every j in J on every card in P. Intersect this into
  existing occurrence masks. Do not move it into earlier decoder input domains:
  that could change an intensional domain-union reader.
- Identical P,J factors may merge by minimum budget.

All remaining factors have l>=1 and radix r=l+1>=2. Enable this lowering only
when the exact product of radices is <=16. This implies at most four such
factors, rather than truncating a longer factor list. If the product does not
fit, preserve the original complete outcome traversal. The predicate is not
weakened and the query is not declared infeasible merely because it is outside
this operator's supported scope.

Use four padded factor coordinates, masks zero for inactive factors, radix one
and budget zero for their neutral counters. Mixed-radix strides encode spent
budgets as q in 0..15, with q=0 initially. Dead is separate from q: all sixteen
counter values can be live. The existing `_CROSS_EMPTY` key is still dead.

## Context tables

Reuse the existing local five-value coordinates for every card incident to
either a NAND or a count factor. The five-value domain premise applies to this
union. A broad card outside both relationships must remain nonincident.

Prepare these small tables once for the selected descriptor and query domains:

1. `increments[25, 2**H]`, uint8. Bit s is set iff identity j belongs to J_s
   and observer occurrence S intersects P_s. Multiple cards in one occurrence
   increment a factor only once.
2. `next_counter[16,16]`, uint8. Decode q's digits, increment the coordinates
   named by the four-bit pattern, and return the new encoded q. Return 16 if a
   budget is exceeded or q is outside the actual radix product. Padding factors
   cannot be incremented. This avoids four divisions in every tiled transition.
3. `last_allowed[16,H]`, uint8. For each q, remaining card r, and its five local
   identity coordinates t, set bit t iff that coordinate is present and
   `next_counter[q,increments[j_t,1<<r]] < 16`. This is the exact unary budget
   cofactor after assigning the only remaining incident card.
4. `carrier_shift[2**H]`, uint8: five times the index of the lowest assigned
   slot; define zero for the empty subset. `remaining_incident_count[2**H]`,
   uint8, counts valid incident cards outside each occupied subset.

`last_allowed` is not independently allowed to revive processed identities.
At identity i, intersect it with the existing `remaining_fields[i+1]` local
value mask, which represents identities strictly later than i. It is also
intersected with the current NAND-allowed local values. Absent local-value
padding contributes no bit. Existing physical/useful/occurrence restrictions
remain in the ordinary `allowed` bank and are checked on the actual transition.

At H=5 these five arrays contain 800+256+80+32+32=1,200 bytes. The descriptor
itself is tens of bytes; any retained local-value table adds at most 100 bytes
of uint32 values and can be shared with existing context preparation. This is
logical array payload only. Alignment, compiler widening, construction scratch,
loop carries, executable code, and overlapping lifetimes remain unmeasured.

## Key representation and mode

Keep the existing upper five occupied-subset bits and lower twenty-five NAND
field bits. Existing normalization clears each assigned card's five-bit field.
Store the four q bits in the lowest assigned card's vacated field. The fifth
bit stays zero. The carrier is a deterministic function of the occupied subset;
decode under the source subset and re-encode under the destination subset.

At an empty source subset, q is deterministically zero and requires no storage.
For inactive/padded `_CROSS_EMPTY` keys, choose a safe source subset before any
table gather and retain the explicit invalid flag; do not turn padding into a
real source by clamping its address.

Mode is determined by the SOURCE's remaining valid incident count:

- At least two: q is an active counter signature. Decode it and apply the
  current identity's increment pattern.
- Zero or one: the signature has already been reduced to a unary NAND-field
  cofactor or to true. Do not decode or reapply q in this mode.

The source-mode distinction is essential. A q=0 bit pattern after cofactor
conversion does not mean the old budgets were reset for later identities.
Their entire remaining effect is now the stored allowed/forbidden value mask.

After zero-budget normalization, an initial incident set of at most one card
makes every remaining positive-budget factor tautological: at most one counted
identity can be assigned. Thus the existing zero initial key is correct. Without
that normalization, initialize its unary cofactor explicitly instead; silently
using zero would lose a zero-budget prohibition.

## Shared transition

Use the same helper chain inside `_cross_transition` for forward and reverse:

1. Decode source subset, mode and q. Strip all assigned-slot fields before
   ordinary NAND interpretation.
2. If source mode has active counters, lookup q' for this identity and selected
   observer occurrence. Reject dead16. Otherwise preserve the existing unary
   cofactor without reapplying counters.
3. Run the existing NAND same-identity check, residual additions, processed-value
   removal and unused-slot normalization.
4. If the destination still has at least two incident cards, pack q' into its
   deterministic assigned-slot carrier.
5. If it has exactly one incident card and the SOURCE was counter-active,
   intersect that card's NAND-allowed future values with `last_allowed[q',r]`.
   Encode the complement as its ordinary forbidden field and discard q'.
   If the source was already unary, its current field already holds the entire
   cofactor and must simply continue through ordinary NAND processing.
6. If it has no incident cards, discard q. Every counter bound was already
   checked; no positive lower count remains to be discharged.

The existing check for an empty allowed-value set rejects a false unary
cofactor. The terminal key has no low payload, as before. Test actual valid
incident membership, not merely whether all H storage slots are occupied:
absent cards can make the terminal occupied subset proper.

The existing empty-identity shortcut remains valid if `identity_fields` now
includes all incident cards, including factor-only cards. If an identity has
only the empty permitted occurrence and no incident local-value coordinate,
it changes neither q nor the unary cofactor. Do not retain the old NAND-only
identity fields while adding count-only incident cards.

## Exactness and frontier capacity

While at least two incident cards remain, the NAND residual and spent-budget
vector are deterministic functions of the same past identity choices. For a
fixed occupied subset U with k positions, at most 5^k distinct signatures can
be reached when each incident card has at most five identities. Nonincident
cards contribute no relationship signature and do not invalidate this bound.
Thus no independent NAND-times-counter capacity multiplication is needed.

Once only one incident card remains, all future relationship behavior depends
only on its identity. Existing NAND restrictions and the budget transition
table therefore define exactly one subset of its at most five local values.
Equal such subsets have identical future relationship continuations. The empty
subset is dead, leaving at most 31 live signatures. With no incident cards
remaining there is one accepting signature. These reductions fit the existing
per-subset capacities [1,5,25,125,31,1] for H=5 and their existing smaller-H
geometry. At earlier reductions the past-choice bound still applies, so the
presence of up to31 possible masks does not exceed a smaller source-history cap.

This proof uses only Boolean relationship constraints on the observer hand.
Physical/useful capacities and existing occurrence factors still conjoin on
each full observer-plus-actor occurrence; they do not become counter predicates.
The actor reach word remains one bitset of actor occupied subsets. A second
hidden hand with its own counter signature cannot be silently added to that
word: it requires a separate composition proof and resource design.

## Support, witness, and public integration

Extend the existing private repair/occurrence descriptor path with an optional
normalized count-factor descriptor, rather than adding a second solver entry
point. The path is selected complete Route constraints -> `_repair_choice_support`
-> `copy_grounding.repair_grounding` -> `occurrence_identity_support`. A nonempty
descriptor activates the existing cross frontier even if every NAND row is zero.
The ordinary no-factor occurrence path remains unchanged.

`_repair_choice_support` must not reuse literal marginals while a nontrivial
descriptor is present. Ordinary and omission queries receive their own correctly
lowered descriptors. The lowerer must preserve the original outcome/certificate
proof; this operator does not itself justify eliminating outcome-sensitive
observer evidence or changing Route alternatives.

The same `_cross_transition` is already invoked by forward candidate generation
and reverse support reconstruction. Reusing it preserves the exact edge graph.
Backward-supported occurrences therefore have both a reachable prefix and an
accepting suffix under the combined predicates. Existing occurrence projection
and useful-copy promotion continue to consume that supported bank. Witness
construction follows those same accepted edges. Its traversal remains
deterministic, though added key metadata can change tie ordering; do not promise
byte-identical old witnesses unless separately established.

No persistent HSM fields or parallel `forward_*` subsystem are required.
Unsupported factor products, other-hand factors, and non-fixed color/rank
geometry remain on the old complete traversal without dropping constraints.

## Implementation boundaries and review obligations

The supplied source-size snapshot gives `grounding_support.py` 685 code lines
(115 headroom) and `grouped_grounding.py` 755 (45 headroom). Keep orchestration
changes small: optional descriptor threading and the literal-reuse guard should
not introduce a second copy of repair logic. The count-context builder and
key unpack/normalize helpers are cohesive additions to the existing grounding
implementation, with each callable below 50 code lines. Share local-value
preparation rather than compiling a second near-identical context.

Prefer a small counter-table builder, a signature unpack helper, and a
destination normalization helper around the existing transition. Do not hide
an oversized monolithic transition behind a new module or parallel engine.
If final size does not fit, move cohesive descriptor preparation into an
existing suitable module only after measuring the complete changed-tree count.

The baseline three-card test already proves the targeted higher-arity relation
at the production query seam. New validation must additionally exercise NAND
plus counts, multi-card same-identity increments, zero budgets, counter-product
fallback, initial one-incident queries, absent observer slots, and the switch
from counter mode to unary mode. The existing reverse-oracle and full selected
resource checks remain necessary. The execution evidence below records the subsequent isolated validation.

## Isolated execution evidence

The production overflow regression passes with its complete marginal, focus,
candidate, and matching-validity assertions (`green-overflow.log`). The three
higher-arity relation cases also pass (`green-color-relation.log`). The candidate
production decoder independently reports `(42, 2, 2, False)` for the same fixture
(`count-candidate.log`), compared with baseline `(402, 2, 2, False)`. All named
logs are under `/private/tmp/hgroup-ticket4-dependent-counters/`.

The shared operator has fifteen passing small exhaustive-oracle cases in
`test_occurrence_counters.py`. They cover H4/H5, overlapping factors and NANDs,
repeated identities, invalid saved-witness replacement, one-card cofactors,
absent slots, zero/negative budgets, useful-copy projection, all four positive
factors at radix product sixteen, and different budgets on broadcast frames.
The thirteen initial cases are in `operator-all.log`; the two added boundary
cases are in `operator-limits.log`. Oracle enumeration is test-only, with at
most 243 full assignments per case. These operator cases do not establish
compiler extraction or full Ticket 4 closure.

The seven isolated runtime files pass the official Python counting helpers:
copy grounding 347 code lines (largest callable 48), identity coverage 57 (30),
grouped grounding 764 (47), grounding support 710 (45), occurrence counters 101
(22), group choices 397 (48), and dependent prefix 126 (29).
`candidate.sha256` records their exact tested source hashes. Full final-tree
checking remains required after integration.

The two additional compiler controls pass on both unchanged main and isolated
candidate: a one-card source forced to R1 by mandatory red, and a three-card
source restricted to Y1/G1/W1 because the later visible R1 forbids red.
Logs are `baseline-mandatory-forbidden.log` and `green-mandatory-forbidden.log`.
Four retained-prefix controls also pass (`compatibility.log`): shared-reader
rejection, omitted-focus correlations, visible deferred suppliers, and hidden
actor deferral correlations.

## Implemented compiler scope

The current lowerer is intentionally narrower than the algebra above. The source
is stage zero, with a unique connector and a nonempty prefix wholly within the
observer hand. Every active prerequisite has a singleton required identity and
one connector. All active stages are live. Each later played original, after
consumption pruning, must be an exact constant outside both hidden frame hands.
Later prefix colors must be distinct, even for a terminal prefix where that
condition is conservative. Unsupported cases retain the existing traversal.

The plan stores one uint16 certificate per Route: five mandatory-color bits,
five forbidden-color bits, and an enable bit. Source availability is recomputed
from current decoder domains. The product preflight counts all eligible rows,
including alternative rows conservatively, before any source folds. No accepted
path can append more than four nontrivial positive factors. The emitted descriptor
is 36 logical bytes. Existing omission, observer-certificate, and deferred-actor
gates apply to both independent and dependent lowering.

Independent source reviews checked the shared transition capacity argument,
source/constant-reader extraction, complete-choice plumbing, saved-witness
validation, broadcasting, absence queries, and both literal-reuse guards. They
found no concrete defect in this supported fragment. This is not a proof of
actor-side factors, broader products, variable later readers, or full Ticket 4.
The first compiled-memory candidate fails the three-player selected gate at
707,160 temporary bytes (arguments 29,619, outputs 7,700, aliases 0, generated
code 3,002,336). The two-player selected case passes at 662,984 bytes and the
four-player selected case passes at 623,768. The complete eight-case results
are recorded below. The failing candidate is not integrated.

A second isolated candidate at
`/private/tmp/hgroup-ticket4-dependent-counters-narrow/src/rl` changes only three
dtype expressions in counter context construction. Four-bit increment patterns
and five-bit allowed-coordinate masks are reduced as uint8 instead of uint32.
Their OR values are bounded by 15 and 31, so this preserves exact semantics and
the existing uint8 result types. The logical H5 intermediate reductions are
12,800 to 3,200 bytes and 1,600 to 400 bytes, respectively. Compiler fusion and
lifetimes may differ; no compiled savings are claimed before measurement.
The second candidate has separate source hashes; its measured failure is recorded below.

## First complete resource attempt

The original isolated candidate finished all eight CPU resource cases with
seven passes and one failure. Three-player selected execution exceeds the
strict temporary ceiling; this candidate cannot be integrated. The exact
measurements from `all8-memory.log` are:

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | selected | 26602 | 6895 | 662984 | 0 | 2994904 |
| 3 | selected | 29619 | 7700 | 707160 | 0 | 3002336 |
| 4 | selected | 30488 | 8117 | 623768 | 0 | 2741872 |
| 5 | selected | 33064 | 8921 | 694824 | 0 | 2763632 |
| 2 | catalogue | 14197 | 28213 | 517984 | 0 | 2062016 |
| 3 | catalogue | 16216 | 42076 | 572448 | 0 | 2062464 |
| 4 | catalogue | 16885 | 55401 | 447920 | 0 | 1818048 |
| 5 | catalogue | 18663 | 69193 | 493992 | 0 | 1836608 |

The narrower candidate passes all fifteen operator-oracle cases
(`/private/tmp/hgroup-ticket4-dependent-counters-narrow/operator-all.log`). Its
three-player selected compilation was measured first. The first candidate
and its hashes remain intact for comparison; main runtime source is unchanged.

The narrow-dtype attempt also fails selected-three at exactly 707,160 temporary
bytes (arguments 29,619, outputs 7,700, aliases 0, generated code 2,999,808), despite
all fifteen behavioral oracle cases passing. Source-level intermediate sizes did
not predict the compiled high water. Neither candidate is integrated. Allocation
inspection is the next step; no further resource improvement is claimed.

## Allocation evidence after the failed dtype probe

Matched production captures reproduce exactly 690,400 bytes on main and
707,160 bytes on the narrow candidate. Raw serialized HLO, optimized text,
complete assigned-buffer maps, and summaries are preserved under
`evidence-baseline/` and `evidence-narrow/` in the first candidate directory.
`classify_allocation.py` follows each logical buffer's shape index in its HLO
instruction shape and distinguishes tuple storage using the verified XLA
TUPLE primitive value 13. It reports full assigned offsets, not a liveness sum.

| Assigned region | Main baseline | Narrow candidate | Extent increase |
| --- | ---: | ---: | ---: |
| Array region, starting at zero | 503,648 | 505,088 | 1,440 |
| Tuple region after the array region | 186,752 | 202,072 | 15,320 |
| Full temporary allocation | 690,400 | 707,160 | 16,760 |

The final tuple itself grows from 2,864 to 3,032 bytes. Most additional tuple
storage is earlier in the allocation. These full-offset facts explain why a
smaller logical array intermediate did not lower the complete compiled peak.
The baseline's partial heap trace is retained separately; the narrow capture
contains no such trace. Neither is substituted for the actual allocation size.

Source and optimized-HLO review found duplicated original reader preparation:
independent and dependent folding each call `_isolated_prefixes`, including its
reader sweep. A third candidate at
`/private/tmp/hgroup-ticket4-dependent-counters-shared/src/rl` is combining that
preparation. The shared inputs are original candidate/attempt coordinates,
history, keys, and membership; they do not depend on proposed fold flags.
The existing query safety check likewise uses original facts. Its gate can be
computed first, followed by one reader preparation, independent eligibility,
and dependent certification using those same original readers. No compiled
saving is claimed before the third candidate is measured.

The third candidate is frozen with one `fold_live_prefixes` preparation.
Its independent source review found equivalent inputs and eligibility order.
The production overflow regression and all five color-relation cases pass
(`overflow.log` and `color-relation.log` in the shared candidate directory).
All four existing query-mode controls also pass (`compatibility.log`).
The candidate hashes are frozen in `candidate.sha256`; the P3 resource result follows below.

The shared-preparation candidate also fails selected-three: 706,224 temporary
bytes, with 29,619 argument bytes, 7,700 output bytes, zero aliases, and 2,991,144
generated-code bytes. Sharing saves 936 temporary bytes, insufficient for the
hard gate. The next isolated probe packs the six prepared counter table leaves
into one byte vector with direct offset gathers. This targets nested control
tuple pointers; its logical payload is unchanged and savings are not assumed.

## Stronger bound for this compiler's chosen factors

A source certified by the current compiler is live stage zero, has one connector,
and has a later active stage. Its source prefix therefore appears in the original
reader footprint. Isolation rejects any source card read by a different group.
Consequently source cohorts selected from distinct groups are disjoint. Alternative
rows within one group may overlap, but decoding chooses one Route per group and
only stage zero appends a factor. Eligibility gates do not alter the reader proof.

A retained positive factor has `1 <= budget < popcount(cohort)`, so its radix
`budget + 1` is at most its cohort size. Within one H5 observer hand there can
therefore be at most two nontrivial chosen factors, with product at most six
(the partition 2+3); H4 gives at most four. Duplicate original IDs do not weaken
this argument because factor retention checks the packed cohort population.
This bound applies only to the current compiler, not arbitrary direct counter
clients or future hidden-reader extensions. The implemented all-row product
preflight remains conservative and has not been removed.

The packed candidate passes all fifteen shared operator cases
(`/private/tmp/hgroup-ticket4-dependent-counters-packed/operator-all.log`).
Its selected-three compiled memory result follows below. A source review identified one
additional production control needed before integration: weak-positive absence
must retain an active generated counter when excluding other identity suppliers.

The smallest hidden-reader example remains outside this implementation: source
`[x,y,B1]` followed by terminal hidden `[q,B2]`, with source rank-one domains
and reader rank-two domains in one H5 hand. Old outcome existence requires
at most two distinct colors across x,y,q. Thus R1/Y1/G2 rejects, while R1/R1/G2
and R1/Y1/R2 accept. Every pair of the rejected assignment has an accepted
extension, so pairwise NANDs are insufficient. An identity counter would also
miscount R1 and R2 as two distinct contributions. This identifies a concrete
future color-grouped predicate, not an implemented extension or closure proof.

The packed-table candidate fails P3 selected at 702,016 temporary bytes, with
29,619 arguments, 7,700 outputs, zero aliases, and 2,985,456 code bytes. Packing
saves another 4,208 temporary bytes compared with shared preparation, but the
strict gate still fails. Main runtime remains unchanged. Further reduction of
control-state storage is under source review.

## Production absence control

The additional `test_dependent_prefix_counter_survives_weak_positive_absence_query`
passes on unchanged main and the packed counter candidate. Its broad decoder
colors are unchanged; grounding-only records restrict x=Y1, y to Y1/G1, and z
to Y1/W1, with weak positive y/z records. Mandatory red padding permits exactly
YYY, YYW, and YGY. Thus another weak source always supplies x's Y1, and x has
zero useful/absence support despite retaining ordinary Y1 identity support.
Full marginals, useful masks, focus/candidate outputs, and the physical witness
are asserted. Logs are `baseline-absence.log` and `absence.log` in the packed
candidate directory.

A separate temporary mutation omitting only `counters` from
`identity_coverage.refine_absence`'s grounding call fails at precisely the useful
support assertion: x incorrectly receives Y1 (32) instead of zero. Its log is
`/private/tmp/hgroup-ticket4-dependent-counters-absence-mutation/absence.log`.
The production candidate and main runtime were not mutated.

## Packed prefix certificate candidate

`/private/tmp/hgroup-ticket4-dependent-counters-certificates/src/rl` starts from
the packed counter tables. Its one uint16 Route word now uses bits 11 through 14
for the four independent-stage flags, alongside the existing dependent proof
in bits 0 through 10. Independent eligibility is packed before dependent preflight
and explicitly preserved when that preflight rejects. Traversal reads individual
stage bits; only the local prefix-alternative check expands all stage flags.
This removes the separate Boolean plan leaf without changing eligibility.

All six color-relation/absence cases pass in `color-relation.log`. The source
helpers report 397 code lines/max 47 for group choices and 135/max 29 for dependent
prefix. The other five runtime files are unchanged from the packed candidate.
`candidate.sha256` records the complete seven-file checkpoint. All four compatibility
controls pass in `compatibility.log`; selected-three allocation is being measured
before integration.

The exact P3 selected capture for packed certificates reports 701,448 temporary
bytes, 29,619 arguments, 7,700 outputs, zero aliases, 2,984,024 generated-code
bytes, and 7,473 persistent bytes. This saves 568 temporary bytes but remains
above the strict ceiling. The capture uses the same reset key, seating, batch,
and production compile call as the resource test. CPU/JAX 0.4.33 and an enabled
shared cache are recorded; the 104.09-second capture preparation is not a cold
compilation measurement. Raw HLO and allocation evidence are under the candidate's
`evidence/` directory; `selected3-capture.log` records execution. No integration.

Allocation classification for this capture places arrays in [0,504,848) and
control tuples in [504,848,701,448). Compared with the 690,400-byte main baseline,
array extent increases 1,200 and tuple extent increases 9,848. The tuple occupied
offset union is 191,160 bytes; extent and occupied union are different measures.
The next source audit considers packing the separate Boolean NAND blocked table
into an unused high bit of the existing 25-bit addition fields. No saving is
claimed before measuring that source change.

## Shared NAND effect packing

The isolated `-effects` candidate combines the previous NAND additions and
blocked tables. Five observer fields occupy bits 0–24; bit 31 now stores the
blocked-edge flag after zero-budget counter exclusions have been included.
The shared transition checks that flag and explicitly strips it before merging
the additions into a destination. Both forward and reverse support use this
same edge predicate. This also affects ordinary NAND queries without counters,
so the existing independent complete-assignment oracle is required in addition
to the counter-specific tests. The changed grounding-support file has 716 code
lines and a largest callable of 45. Candidate hashes and exact patch are retained
in `/private/tmp/hgroup-ticket4-dependent-counters-effects/`.

The effect-packed candidate passes all four existing NAND assignment-oracle
parameters and all fifteen counter cases (`nand-oracle.log`, `operator-all.log`).
Its matched P3 allocation capture passes the strict temporary threshold at
699,880 bytes, leaving 120 bytes of margin. Full resource validation follows.

The official eight-case resource run has passed selected P2/P3/P4/P5 at
655,704 / 699,880 / 617,528 / 688,584 temporary bytes. Catalogue cases are pending in
`/private/tmp/hgroup-ticket4-dependent-counters-effects/all8-memory.log`.
This is an intermediate checkpoint, not final Ticket 4 resource acceptance.

## Integrated resource checkpoint

All eight cases in `all8-memory.log` pass on the exact integrated source hashes:

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | selected | 26602 | 6895 | 655704 | 0 | 2954552 |
| 3 | selected | 29619 | 7700 | 699880 | 0 | 2961696 |
| 4 | selected | 30488 | 8117 | 617528 | 0 | 2717960 |
| 5 | selected | 33064 | 8921 | 688584 | 0 | 2736208 |
| 2 | catalogue | 14197 | 28213 | 513816 | 0 | 2031496 |
| 3 | catalogue | 16216 | 42076 | 566920 | 0 | 2031592 |
| 4 | catalogue | 16885 | 55401 | 442920 | 0 | 1802512 |
| 5 | catalogue | 18663 | 69193 | 488832 | 0 | 1818984 |

The seven file hashes match the tested `candidate.sha256`; the original main
runtime hashes were checked before copying. Six main color/absence cases pass
in `main-color-relation.log`. The fixed-revision size check passes for 174 final-tree
files (`main-size.log`). Protected verifier execution and full fresh difference
review remain pending; no timing or full closure acceptance follows from these
resource results.

The integrated overflow test also passes (`main-overflow.log`). Required
`uv run verify-hgroup` is running into
`/private/tmp/hgroup-ticket4-dependent-counters-verifier.log`; a full fresh
semantic audit will follow its completion.

## Fresh protected verification and individual audit

`uv run verify-hgroup` completed with exit 1, zero games passed, four failed,
8,803 differences, and zero replay errors. The complete 17,160-line substantive
report has 442,997 characters and SHA256
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.
Its body equals the previous prefix-reader checkpoint; equality is only a
crosscheck. All 169 selected actions still Follow without Violation. The only
changed catalogue verdict remains seed 0 boundary 46 B4 action 5, with action 7 selected.

Root and an independent Ticket 4 agent freshly reviewed every changed context:
6,884 schema additions, 1,845 Trash/Duplicated partitions, 17 witness-supported
corrections, 14 other justified fields, 31 side warnings, and 12 Minimum Value
changes. The per-card checker covers 3,442 contexts with zero failed invariants.
All 45 saved assignments across 23 choices and all 43 side/value contexts were
revalidated. The other 14 fields preserve strict playable knowledge, permit an
independently known duplicated B4, and remove an unsupported giver-owned Y2
connection. No new unexplained difference was found.

Saved assignments validate captured constraints; they do not certify the current
compiler. The seven main production cases, fifteen counter oracles, four NAND
controls, and the absence mutation provide separate evidence for this extension.
The complete root category artifact is
`/private/tmp/hgroup-ticket4-dependent-counters-category-audit.json`; independent
review is `/private/tmp/hgroup-ticket4-dependent-counters-agent-review.md`.
The clean protected-pass requirement remains unmet. Live-prefix, Route, actor-
knowledge and closure obligations remain open; Ticket 5 has not started.

## Later fixed-reader sources: integrated extension

This subsequent slice extends the integrated
[hidden-terminal checkpoint](hgroup-ticket4-hidden-terminal-prefix.md).
No new persistent field, query-plan leaf, counter language, or traversal ceiling
is introduced. General live-prefix and Route traversal remain open.

For a unique active connector bit c, `c - 1` marks its earlier original slots.
The shared source selector finds the first active stage s whose attempted bits
intersect that mask. Inactive zero masks are explicitly excluded. Existing
all-active uniqueness checks reject multiple connectors; the actual-prefix
check rejects the no-prefix fallback and a prefix emptied by prior consumption.
Thus every earlier active stage has an empty original prefix. Preparation,
decoder dispatch, and factor insertion use the same selector.

Earlier stages supply only their selected connectors. Their stable IDs are
consumed before constructing the actual source prefix. Their prescribed identity
union C contributes to the source board through
`stage_unavailable_mask(state, row, s, plan.unavailable)`: this existing helper
already includes every earlier prescribed identity, including C. Every later
reader uses that helper again. An explicit duplicate C in the reader carry is
therefore unnecessary; incidental plays from later readers still remain carried.
Ordinary decoding and physical grounding continue to check earlier hidden
connectors. Certification never substitutes hidden physical truth.

Source isolation and independent-fold exclusion use index s. The fixed-reader
loop starts at s+1 with source consumption and its prescribed connector. The
existing membership, live-history, observer-only source, omission, certainty,
deferred-actor, and conservative all-row radix guards remain. At most one factor
is appended per chosen Route. Hidden-terminal color mode explicitly still
requires s=0, preserving its cached cohort and budget premise.

`test_later_source_prefix_overflow.py` uses a complete physical deck and normal
Route insertion. Adding an earlier singleton W1 to each observer source advances
its optional white identity to W2. The original query passes all setup checks
and fails specifically on overflow. The production decoder measures 402 leaves
before the extension and 42 afterward; no production ceiling changes. The
isolated candidate passes complete support, physical-witness, focus-mask, and
candidate-mask assertions. These are controlled retained records, with no claim
of a native clue history.

Two independent controls use a later visible W2 attempt. After an earlier W1,
playing optional white at the source makes that later attempt unsafe, so source
support must exclude W2. Source index one yields exactly R1/Y1/G1; index two,
after W1 and R1, yields exactly R2/Y1/G1. Both controls pass original traversal
and the isolated extension. A diagnostic mutation changes only certificate
playability to use the initial board: the index-one control then fails with
66,593 instead of 1,057, precisely the erroneous extra W2 bit. All other runtime
logic remains unchanged in that separate mutation copy.

The first candidate passes semantic checks but fails the strict memory gate:
P3 selected uses 700,216 temporary bytes, with arguments 29,619, outputs 7,700,
aliases zero, and generated code 3,016,160. Raw captures reproduce this result
and the main baseline's 699,416 bytes. Both have array maximum end 503,968 and
array offset union 503,864. Tuple offset union rises from 189,768 to 190,568,
and maximum end from 699,416 to 700,216. These describe allocation packing,
not sums of simultaneous live buffers.

A separate compact candidate gathers one selected ID per stage before consuming
it: `population_count(c - 1)` gives the singleton connector's slot. Inactive
gathers are clipped and never consumed; multiple connectors remain rejected.
Repeated IDs still set the same flag, preserving overlap pruning. It also removes
the redundant C calculation described above. Independent source review finds
both changes exact. All three production cases and four hidden-terminal controls
pass. P3 selected memory falls by 80 bytes to 700,136, still failing the strict
ceiling; generated code is 3,018,384 and the other categories are unchanged.
Static counts are 207 code lines / maximum callable 24 in `dependent_prefix.py`
and 398 / 47 in `group_choices.py`.

A third isolated candidate replaces the shared source selector's paired argmax
with a scalar minimum. Nonmatching stages contribute sentinel K; the minimum
modulo K preserves both the first matching stage and the all-false zero fallback.
This removes the need for an index/value reduction pair without changing the
source definition. All three production tests pass. All eight standard compiled
resource cases pass, with selected peak 699,816 bytes and catalogue peak 566,600.
Selected headroom is 184 bytes. Static source size is 208 / 24. The exact tested
two-file candidate is now integrated. Four hidden-terminal controls and six
main fixed-reader controls pass. All three main later-source tests pass; fresh
protected verification completed with 8,803 individually reviewed differences,
zero replay errors, and a report byte-identical to the preceding checkpoint.
This is not a clean pass. At the user's subsequent request, further memory and
speed work is deferred until all Ticket 4 features are implemented.

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | selected | 26602 | 6895 | 655640 | 0 | 3009784 |
| 3 | selected | 29619 | 7700 | 699816 | 0 | 3017640 |
| 4 | selected | 30488 | 8117 | 617624 | 0 | 2771960 |
| 5 | selected | 33064 | 8921 | 688680 | 0 | 2787000 |
| 2 | catalogue | 14197 | 28213 | 513624 | 0 | 2073832 |
| 3 | catalogue | 16216 | 42076 | 566600 | 0 | 2071528 |
| 4 | catalogue | 16885 | 55401 | 442808 | 0 | 1842568 |
| 5 | catalogue | 18663 | 69193 | 488704 | 0 | 1859392 |

The CPU JAX 0.4.33 runs use the existing enabled shared cache and unchanged XLA
settings. No cold-compile or synchronized-call timing claim follows. Persistent
fields are unchanged from 6,668 / 7,473 / 7,890 / 8,694 bytes for 2–5 players.

Evidence is retained under `/private/tmp/hgroup-ticket4-later-source-prefix/`,
`/private/tmp/hgroup-ticket4-later-source-compact/`, and
`/private/tmp/hgroup-ticket4-later-source-index/`; the separate mutation is under
`/private/tmp/hgroup-ticket4-later-source-board-mutation/`. The original failed
candidate and its raw allocation artifacts remain unchanged. Consumed-card
overlap and incompatible earlier connectors have source-level proofs here;
the current behavioral controls do not independently cover those boundaries.

## Unary actor sources

Fixed-reader sources may occupy either hidden hand when their mandatory-color
set is empty. For m actual unconsumed source cards, their distinct-color set U
always satisfies |U| <= m. The relation therefore consists entirely of the
existing unary A\\F restrictions, nonempty-domain checks, and extension check
m <= |A\\F|. No actor continuation summary or actor counter is introduced:
the counter budget equals m and its cohort has at most m members, making the
append condition false. The common source guard still rejects absent, visible,
and out-of-frame coordinates. The hidden-reader color certificate separately
requires an observer source and retains its original observer-reader checks.

`test_unary_actor_prefix_overflow.py` supplies a complete physical three-player
deck with four actor prefixes and distinct retained Route alternatives. Its
production query overflowed before the extension and passes afterward, checking
full support, focus and candidate arrays, physical capacity, and a witness.
Root and an independent agent reviewed the source reduction and consumption
premises. Evidence is in `/private/tmp/hgroup-ticket4-unary-actor-prefix/`.
The suggested 363-to-3 decoder-visit reduction is not measured. This extension
has no memory or timing measurement, following the feature-first instruction.
The zero-budget actor case is also integrated. When |M|=m, every source card
must use a mandatory color; existing unary masks enforce that condition and
the positive-budget append check prevents an actor counter. Preparation and
decoding consume the same earlier originals, so m cannot change between them.
`test_zero_budget_actor_prefix_overflow.py` failed on overflow before the change
and passes afterward with exact singleton support, focus/candidate outputs and
a physical witness. Root and independent source review found no defect. The
predicted 270-to-27 visit reduction is unmeasured. Proof and RED/GREEN logs are
under `/private/tmp/hgroup-ticket4-zero-budget-actor*`. Positive-budget actor
sources and general live-prefix traversal remain open.

Protected verification after both unary actor reductions completed with zero
replay errors and 8,803 differences (exit 1). The complete 17,160-line report,
`/private/tmp/hgroup-ticket4-unary-actor-verifier.log`, is byte-identical to the
preceding later-source report. Fresh row classification checked all 3,442 card
contexts and all 6,884 schema additions. All 169 selected verdicts remain
Follow=true/Violation=false; the only changed catalogue verdict remains the
unselected seed-0 boundary-46 B4 play. The audit also rechecked the 45 saved
assignments, 31 side-warning contexts, 12 Minimum Value contexts, and 14 other
fields. Saved assignments certify their captured constraints, not current
compilation. The separate actor-prefix production RED/GREEN cases test the
new compiler behavior. Protected acceptance remains open.
