# Criterion 4.04: exact actor state before receiver projection

Correctness investigation, 2026-10-03. The [master checklist](hgroup-tickets-4-5-checklist.md)
still stops at 4.04. These are executable mathematical prototypes, not production
integration or completion. No memory/timing gates ran. This extends the
[receiver cut circuit](hgroup-ticket4-receiver-cut-circuit.md).

## Prefer the existing packed actor-subset operation

For an identity-local mode m, let f_m,j(B,S) be the complete local predicate for
actor occurrence B and receiver occurrence S. Carry one word W_m whose bit U
means that the processed identities can occupy exactly actor subset U. Initially
only bit zero is set. At the next identity j and receiver occurrence S:

    W'_m = union of bit(U union B), for
           U in W_m, B disjoint U, and f_m,j(B,S).

There are at most 32 actor subsets. This is the existing disjoint-subset algebra
used by `grounding_support._cross_forward_words`; it does not enumerate actor
identity assignments. The same S advances every query mode. At the final identity,
the full occupied-actor bit is precisely that mode's existence predicate.
Compose H, ordinary support, omitted-target and absence results at this point,
with their original Boolean quantifiers.

The critical change in the proof consumer is its receiver key:

    (used_receiver_positions, tuple(W_m for every required mode),
     any receiver constraint residual)

Equal keys at the same identity boundary have identical possible suffixes:
each next word depends only on the previous word, the shared S and prepared local
tables. Induction proves equality of every terminal mode value, including under
NOT. Receiver marginal provenance may be unioned only at equal keys. Keep one
whole receiver witness and all of its actor witness banks together.

Do not OR unequal actor words after merging receiver prefixes. A literal
one-receiver/one-actor example has H(0)=H(1)=true, E(0)=true and E(1)=false.
H AND NOT E must retain receiver identity 1. Unioning receiver alternatives first
makes E true and wrongly rejects both. This is why the current existential
assignment consumer cannot supply universal actor knowledge unchanged.

The word needs at most 32 bits per mode, but the number of distinct tuples W
is still unproved for production. It is not bounded by the 32 actor subsets.
An observed dictionary size, or an arbitrary arena capacity, is not that proof.
Nonlocal actor constraints need additional actor state; they are not covered by
this identity-local theorem. Different counterexample modes may have different
actor witnesses at the SAME receiver possibility.

## Exact endpoint simplification of the cut circuit

The alternative cut-circuit consumer can restrict each future identity's truth
word to occurrences allowed by remaining receiver domains. Slots forced to that
identity must occur; other ineligible slots cannot occur. Constant true/false
terms then simplify their threshold without changing any legal suffix.

With one receiver slot left, each count cut has an empty-occurrence baseline.
Choosing identity j changes only its term, by -1, 0 or 1. After subtracting the
baseline, thresholds at most -1 accept every available identity; threshold zero
excludes falling terms; threshold one retains rising terms; larger thresholds
reject. Thus an entire Boolean formula becomes one identity mask through bitwise
AND/OR/NOT, without a separate solve for every candidate card identity.

With only two future identity labels a,b, their receiver occurrences satisfy
S_b = remaining_positions XOR S_a. Substituting this complement converts each
cut and its complete Boolean formula into one 32-bit occurrence table. One future
label is forced; no remaining receiver positions give a scalar empty suffix.
These reductions preserve whole predicates, not just individual card marginals.
They do not solve the interior with several cards and at least three labels.

## A verified but unnecessary larger per-mode layout

The partition-cut formula also admits fixed saturated counters. Share a cut by
its partial actor block family Q, not merely the union of its blocks. There are
Bell(M+1) such families: 203 at M=5. For q blocks occupying u actor positions,
accumulate neighborhood count capped at q and missing-mandatory count capped at
M-u+1. Every full partition uses thresholds no larger than these caps, so
saturation preserves every terminal comparison.

Static variable-width fields total 769 bits (25 uint32 words) at M=5. A verifier
checks actual cross-word packing, every prefix update and final feasibility.
This is an independent alternative proof, **not the chosen necessary runtime
layout**: the 32-bit reachability word above is simpler for the same local grammar.
Neither representation establishes a small number of receiver continuation states.
Optional dead-partition normalization has not been executed by that verifier.

## Executed evidence

Root ran these standard-library checks through `uv run python`; independent
Ticket 4 agents reviewed and reran the underlying constructions. Only validation
references enumerate complete tiny hands.

| Prototype | Verified scope |
|---|---|
| `hgroup-ticket4-actor-word-consumer.py` | 240 independent projection comparisons, including actor widths 0–5 and receiver widths 1–5; 103 accept. Forty models also check all 140 legal pinned receiver assignments. Literal union-before-complement control passes. |
| `hgroup-ticket4-receiver-cofactors.py` | The same 240 projection models preserve feasibility, every marginal and one coherent joint witness. Observed peak 26 versus 243 without normalization; these are observations, not bounds or timing results. |
| `hgroup-ticket4-cofactor-language-check.py` | Nine tiny models, 151 legal receiver assignments, four Boolean compositions and 3,020 pointwise residual checks. Raw, freshly normalized and incrementally normalized predicates match independent actor semantics. |
| `hgroup-ticket4-fixed-cut-state.py` | 360 random models and 18 saturation controls across actor widths 0–5, checking each identity prefix. Independent combinatorial counts confirm 203 partial families and 769 bits. |

All scripts and adjacent JSON results are under `/private/tmp/`. Both receiver
consumers explicitly check all four mixed GG/GB/BG/BB combinations against the
literal expected result **false, true, true, false**. This strengthens the earlier
cut prototype's marginal-and-one-witness checks, which alone did not establish
the whole accepted language. The original local mode tables remain unchanged
when pinning receiver domains; accepted cases have coherent actor witnesses.

An independent review harness checks all 16 two-mode and all 256 three-mode
Boolean truth tables across actor widths 0–3: 1,088 predicates over eight models.
Feasibility, every marginal and coherent witnesses agree with complete-assignment
references. Root inspected and reran this harness successfully. This checks
arbitrary Boolean composition of the prepared modes, not nested knowledge or
production mode preparation.

Frozen SHA256 identifiers for reproducibility:

    actor-word-consumer: 5ebb0c5334055d1967c5173486a70bb9d396f8fa884cb8b358eae107af5ac01e
    actor-word-review:   2229d1abcd6649f60c4fcce71e7d79f82f2739e8bbc132f04eabe5203f59b526
    receiver-cofactors:  bdd194f7838a1585f813d3c38e0083e80de5d187eaa22b4a8ba3e973382a8817
    cofactor-language:   4e2449fb9b92ac739e1e16d18e615b9f8b40760597a961dd529d9443effc4fa6
    fixed-cut-state:     3ce01d763f69279a7c930045e54db58fd7390ccc91ad00971491a31aaf457b9d

The fixed-revision changed-size check passes for 188 final-tree files. This is
routine repository validation, not a deferred memory/speed acceptance gate.

These are test grammars, not native HSM histories. The last production mixed-target
test remains RED as recorded in the receiver-cut document. No runtime source
changed during this investigation, so no new production GREEN is claimed.

## Production contract and next 4.04 work

The existing `grounding_support._prepare_occurrence_constraints` already prepares
the complete local bank: literal domains, valid slots, physical upper counts,
live strong-copy floors/ceilings and retained occurrence factors. At H5 with
receiver first, the ordinal is S | (B << 5); the packed bank is already
`local[j,B]`, a truth word over S. H4 and other occupied geometries need an explicit
coordinate remapping. Scalar visible-consistency and enabled gates remain separate.

Preparation belongs below `grouped_grounding.repair_query_frame`, sharing the
constraints currently prepared by `_repair_choice`. Ordinary, omitted, promoted
and absence modes must retain their real provenance. Omission changes promises
and guards; it is not just domain widening. Conditional positive exclusions can
reuse `identity_coverage.absence_occurrences`.

Preserve the original actor's evidence observer independently of geometric hand
order. Merely changing `variant_outer` to the receiver selects the wrong private
guards and retained relationships. Hide both hands before compiling capacities
and visible supplier facts, then explicitly remap all constraints. Actor-owned
NAND/counters remain actor nonlocal constraints after this remapping; they cannot
be silently treated as receiver-only residuals or omitted from the local bank.

Physical counts at most three and live useful ceilings at most one restrict local
tables, but coverage, equality, retained truth words and nonzero floors invalidate
general downward-closure assumptions. Those copy limits do not prove a practical
receiver frontier. Next work must carry complete actor constraints through this
shared preparation boundary and establish an exact allocatable receiver key,
without adding another guarded discard producer. Full Route alternatives and
original interpretation membership remain explicit obligations. 4.05 and later
criteria remain closed until the complete 4.04 behavior is implemented and verified.

## Production preparation follow-up

`grouped_grounding._prepare_choice` now returns one `_PreparedChoice` before any
assignment projection. The existing ordinary repair and positive-absence paths
both consume it. It preserves the original selected observer bank, omitted-mode
raw promises, guarded/candidate domains, strong flags, useful upper/lower bounds,
visible consistency, live identities, occurrence factors, pair exclusions and
identity/color counters. Geometry and the literal witness remain separate inputs;
attempt and response gates remain in `_repair_combination` at their existing point.
This extraction changes no convention rule or support union and does not activate
a partial discard producer. Independent source review confirms that all old
ordinary/absence inputs and reuse gates map unchanged to these fields.

The actor evidence review resolves the hand-order choice: preserve the original
actor row via `select_query_bank`, retain `variant_outer=actor`, and use the
receiving observer as modeled owner. Existing preparation then hides both hands
in **actor-first, receiver-second** order. Guards and own retained relationships
still apply to the actor; outside-copy and visible-supplier checks exclude both
hands. Receiver SELF remains an independent receiver predicate. In this layout,
the combined occurrence is `B | (S << hand_size)`; H4 requires explicit bit
extraction because a uint32 word contains two receiver subsets. This corrects
any implication that a receiver-first layout is required by the prototype.

Selecting the correct actor row preserves its provenance, but does not by itself
prove that every counterfactual receiver possibility has its complete family of
compatible actor interpretations. Do not replace that obligation with actual-X
SELF marginals, relabel the row, or assume all retained rows always apply.

## Actor-owned pair exclusions and counters

The next extension uses sets of full existing cross-identity keys, rather than
only used-actor subsets. A key carries the used subset, future forbidden fields
and any active distinct-identity/color counter information. For each fixed
receiver occurrence S, apply `_cross_transition` to every reachable actor key
and disjoint actor occurrence B, gated by the same complete local factor.
Conjoin terminal mode results only after reading each full-actor accepting key.
Witnesses must be retained per full key; different histories with the same used
subset can have different allowed continuations.

Under the existing supported premises (at most five identities per incident
actor card and supported counter normalization), `_cross_geometry` bounds the
number of actor keys at a fixed identity cut by 1,682 for H5 and 296 for H4.
For a used subset of size k the bound is `min(5**k, 31**(H-k))`: assigned
incident identities determine the history when several cards remain; final-card
normalization absorbs remaining counters into its nonempty future-value mask.
These are actor-key counts, not bounds on receiver sets of actor keys.

A common actor-key bank must be prepared from static actor literal eligibility
and actor-owned constraints, independent of receiver choices. Receiver-dependent
local factors then disable edges. Sorted row numbers in separately compacted
receiver prefixes are not common labels and cannot be merged as if they were.
Do not omit actor domain checks during common-bank construction: the existing
transition obtains those checks from the local factors, and its five-value proof
depends on them. Empty occurrences can still change state at color boundaries.

This source derivation covers actor-owned pairs/counters, not pairs crossing
actor and receiver positions or unsupported counter/domain premises. It also
does not establish a small receiver frontier, eliminate Route alternatives, or
complete 4.04. The shared production preparation now preserves these constraints
explicitly so the consumer cannot silently drop them.

Common-bank construction can run inside the single forward identity sweep:
derive the next common actor bank once, then advance every receiver state's mode
membership through that same edge map and the current local factor. Do not
rebuild the common labels separately for different receiver prefixes. The mode's
literal coordinates, pair descriptors and counter context must remain fixed
throughout; separately prepared modes may require separate common banks.

### Executed actor-state extension

`/private/tmp/hgroup-ticket4-actor-cross-universe.py` implements that interleaving
as a standard-library proof. Root inspected and reran it successfully through
`uv run python`. It covers 24 generated H1–H5 contexts and four fixed controls:
700 exact common-bank layer comparisons, 9,500 exact receiver-conditioned
reachable-set comparisons, and 24 H AND NOT E support comparisons (three accept).
Only independent references enumerate complete small actor assignments.
The fixed controls include absent padding, combined identity/color counters,
different keys with the same used subset, and an empty color-boundary transition
that merges two previously different keys. The candidate keeps common banks
inside its identity sweep; saved whole graphs exist only in validation helpers.

SHA256: `b3544891a7eedb81f1c9694b3ef2bacee041bc9b615a8a134040170b05eed7ba`.
The adjacent JSON stores results. H/E in this experiment share a cross-identity
context but have different local factors. It does not validate independently
prepared omission contexts, paired witness propagation, production JAX wiring,
receiver-frontier size or runtime resources.

### Production validation of shared preparation

Five existing production cases passed in two serial pytest processes:

- `test_discard_actor_knowledge.py`: ordinary versus omitted Prompt support,
  both positive-evidence timing cases, and original discarder modeling the
  receiver's learned identity. Log:
  `/private/tmp/hgroup-ticket4-prepared-choice-tests.log`.
- `test_dependent_prefix_color_relation.py`: the distinct-color counter survives
  weak-positive absence queries. Log:
  `/private/tmp/hgroup-ticket4-prepared-choice-counter-test.log`.

JAX is 0.4.33. The second process and verifier used a writable temporary compilation
cache after the first run reported nonfatal default-cache write warnings. This
was correctness validation, not compilation timing or a resource-gate run.

Mandatory `uv run verify-hgroup` finished with exit 1: **8,803 differences and
zero replay errors**, not a clean pass. Its complete substantive report is
unchanged from the prior public-actor-evidence checkpoint: 17,160 lines, SHA256
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.
Log: `/private/tmp/hgroup-ticket4-prepared-choice-verifier.log`.

Root reran the per-card and individual-context audit over the new report:
3,442 card rows and 6,884 field additions pass their category checks; all 169
selected Follow verdicts remain unchanged. The inventory remains 6,884 schema
additions, 1,845 category splits, 17 captured-witness rows, 31 side checks,
12 minimum-value checks and 14 other reviewed fields. Captured witnesses validate
their captured constraints; this does not independently recompile current
retained evidence. No newly changed report row was found. Audit artifacts use
`/private/tmp/hgroup-ticket4-prepared-choice-root-` prefixes. Protected files were
not changed, and no acceptance checkbox was advanced.
An independent Ticket 4 review processed the full report again, reconciled every
contextual difference, and found no new unexplained output; its review is
`/private/tmp/hgroup-ticket4-prepared-choice-agent-review.md`. Independent source
review also confirmed the actor-key bounds and single-sweep interleaving under
the fixed-context premises. These reviews do not complete the actor engine.

## Independent modes, witness coherence and final-card labels

The next proof gives every mode its own domains, occupied positions, local
factors and actor-owned pair/counter context. Common actor keys are constructed
once per mode at each identity boundary. Every receiver prefix uses that same
mode's transition map; independently prepared modes need not share a map.

`/private/tmp/hgroup-ticket4-actor-cross-mode-witnesses.py` passes 31 cases,
including all 16 two-mode Boolean predicates, 255 pinned receiver comparisons,
11,381 intermediate full-key witness checks and 70 terminal witness checks.
Root inspected and reran the proof; its adjacent JSON records these results.
The SHA256 is
`2bdc9eeafbe7ba1ea188170e349b82c9d1abb3a70e44508a69c57ea40bf37b33`.
The frozen cross-universe dependency retains the SHA256 recorded above.

Each receiver node keeps one real receiver prefix and one real actor prefix per
full key in each mode. Equal receiver keys merge receiver support masks, but
keep the entire receiver-plus-mode-witness bundle from one predecessor. Thus
every actor witness still belongs to the same receiver possibility. Different
mode witnesses may differ: two earlier-card counterexamples can require disjoint
actor hands while both hold for the same receiver. Separate absent actor slots
and an impossible ordinary mode with a feasible omitted mode are checked too.
This proves existence and coherent representative witnesses, not every actor
slot's identity support. The latter is needed before category reduction.

The independent final-receiver-card proof carries pending actor states P and
identity labels L[q] on actor keys q. At identity j, E is the empty-receiver
transition and C the final-slot transition. Its update is:

    L_next = E(L) OR (bit(j) * C(P))
    P_next = E(P)

Each mode's accepting actor key supplies a final receiver-identity mask. The
complete Boolean mode predicate is evaluated bitwise, then restricted by the
literal domain and the supplied exact receiver cofactor. This is one forward
sweep, with no reverse preparation or separately pinned candidate solves.
`/private/tmp/hgroup-ticket4-last-card-provenance.py` passes 240 random models
and seven controls, including actor widths zero through five and nonlocal
actor constraints. Root inspected and reran it. Its SHA256 is
`03792afa25f99e68f92f13827de94a2f87c5e84b44e40e07ccbded4fc17d53f8`.

This final mask becomes available only after traversing the remaining identities.
It does not immediately normalize earlier receiver prefixes, does not justify
merging them early, and does not bound the receiver frontier. The primitive
also does not yet return actor-support tags or matching witnesses.

## Conditional coarse receiver bound and its limits

An independent derivation bounds physically legal prefixes without enumerating
them. For a fixed used receiver subset of size k after i identities, define
P_0(0)=1 and P_0(k>0)=0. With deck capacities c_i=(3,2,2,2,1), repeated by color:

    P_(i+1)(k) = sum_{t=0..min(k,c_i)} choose(k,t) * P_i(k-t)

Every deterministic receiver residual is a function of its prefix, so its count
cannot exceed P_i(k). This is a counting proof, not permission to enumerate or
store complete hands. With exact *immediate* final-predicate normalization for
zero/one remaining receiver cards and one/two remaining identity labels, the
coarse total bound is 108,737 for H5 (boundary 22) and 9,516 for H4 (boundary 13).
Root independently evaluated the recurrence through `uv run python`; H5's last
three boundaries are 156, 6 and 1. The full derivation and assumptions are in
`/private/tmp/hgroup-ticket4-04-receiver-frontier-bound.md`.

These normalized capacities cover one scalar receiver acceptance predicate and
receiver supports with representative witnesses. Raw reachable-set equality
does not implement the assumed normalization. Additional actor support or Route
outputs require their own equivalence proof; candidate transition buffers and
mode payloads are not included. The final-card forward primitive above does not
supply the required immediate quotient. Consequently these numbers are not a
chosen production allocation, a practical small-state proof, or a performance
result. No memory/speed gate was run and no acceptance checkbox was completed.

The next 4.04 obligation is support-aware actor reduction: preserve ordinary,
omitted-target and independent-absence identity sets for the same receiver
possibility through the complete category and action predicates. Full production
mode preparation and an exact allocatable receiver representation remain open.

## Support-aware nonlocal actor modes

The tagged-support theorem already recorded in
[actor-context signatures](hgroup-ticket4-actor-context-signatures.md#general-actor-support-needs-identity-tags)
now has a one-forward-sweep extension over the full pair/counter actor keys.
Each mode keeps a map from reachable full actor key q to one uint32 identity
support mask per tracked actor slot. On an allowed occurrence B at identity j,
copy previously assigned slots' masks and set bit(j) for newly assigned slots.
Union actor support only when the destination full key is equal. Its future
transitions then apply to every contributing identity witness. Key presence
separately preserves reachability, including empty or not-yet-assigned hands.

The receiver continuation key includes this entire vector of mode maps. Actor
support is not an output-only payload that can be ORed across different receiver
prefixes. Receiver support can still merge at equal complete keys, while one
whole receiver and its actor witness banks remain together. These are raw
reachable states; do not apply existence-only canonical closure to the support
tags, because such closure can add states with no real prefix witness.

At fixed receiver possibility X and original actor interpretation v, let S_s
be ordinary support, P_s target-omitted possible support, N_s its independently
useful/absence support, and D the public Trash mask. When S is a subset of literal
Grounded support, the production category calculation is exactly:

    known_vs = occupied_s AND S_s != 0
               AND (S_s AND NOT D AND (NOT P_s OR N_s)) == 0

Keep nonempty ordinary actor feasibility H_v as the interpretation activity gate.
Establish each slot across the active interpretations before choosing the lowest
known-discardable slot. P/N modes have independent existential witnesses; neither
S subset P nor a shared S/P/N actor assignment is assumed. Required Finesse,
Early Game, qualifying alternatives and legality remain separate shared-rule
inputs. Every complete Route alternative within a mode must contribute at the
same X before taking complements or comparing the supports.

Source review adds a preparation requirement: N includes original target Prompt
eligibility, public usefulness and available useful-copy room, before alternative
unions. Marking a target strong must not rescue an original unsatisfied useful
floor. Positive-source absence refinement then preserves those constraints; it
does not promote the target again. The detailed source audit is
`/private/tmp/hgroup-ticket4-04-support-annotated-actor-keys.md`.

Root inspected and executed
`/private/tmp/hgroup-ticket4-actor-cross-support-tags.py`, SHA256
`9b7df1d77aa056ce8a68d03ee9ed0e72dde6594c4fbb60d3f199ce276e2e3f3f`.
All 15 cases pass, with 115 receiver inputs, 957 slot-support comparisons and
104 equal-key merges. For every receiver input, the verifier follows the ONE
unpinned consumer graph and checks all terminal mode existence/support outputs
against independent complete-assignment references. It also checks exact accepted
receiver language, separately pinned runs and coherent representative witnesses.

A deliberate reachability-only merge fails: it accepts both R1 and Y1 receiver
possibilities, while the correct support-aware key accepts R1 only. Equal reachable
actor keys do not imply equal actor identity support. The five-slot mixed-target
grammar independently checks the category quantifiers against complete witnesses
and accepts exactly **false, true, true, false** for GG, GB, BG, BB.

Unlike the earlier local tagged-closure experiment, this consumer has no backward
suffix preparation and covers independently prepared pair/counter contexts under
their existing supported premises. It still uses dictionary state banks. The
mode factors are supplied proof inputs, not native HSM mode preparation. It does
not implement arbitrary Route residuals or establish a production receiver
capacity. The selected-action mixed-target regression has not been fixed by
this proof, and 4.04 remains incomplete.

### Last-card support must retain actor/receiver associations

The final-receiver-card primitive now also carries actor support. Pending actor
keys retain per-slot actor-identity masks. Once the receiver card is assigned,
each full actor key carries L (its receiver-identity mask) and A[s,t] (receiver
identities having a real path with actor slot s equal to t). These are joint
support associations, not products of separate actor and receiver marginals.

An empty-receiver edge propagates the old A entries and pairs newly assigned
actor tags with the source's OLD L. A receiver-assignment edge pairs its identity
bit with both the old pending actor tags and any actor slots assigned on that
same edge. All reads come from the previous layer. These rules retain tags born
before, during or after the receiver assignment in one forward sweep.

The smallest control has one actor and one receiver card, identities a/b, and
one physical copy of each. Both marginal masks are a/b, but the only joint
associations are (receiver a, actor b) and (receiver b, actor a). Forming the
Cartesian product of marginals adds two impossible associations. The explicit
control checks this failure as well as a pre-existing pending tag, simultaneous
assignment, and zero actor cards.

Root read and reran `/private/tmp/hgroup-ticket4-last-card-tag-associations.py`:
240 random models, 720 independent modes and four controls pass. Every complete
actor-slot/identity versus receiver-identity association agrees with independent
small-assignment references. A separate literal S/P/N control establishes known
discardability only for the receiver identity supplying the ordinary target's
copy. SHA256:
`008217bb71c931bb5a6021da174eaec8c4c8ddda40ee69ac2cce2121619a4b66`.

The output is a mask per actor-support tag, so the same category formula can be
applied bitwise at each receiver identity before projection. General production
S/P/N preparation and action composition are not validated by these supplied
tables. This primitive supplies no tag-specific matching witnesses or immediate
earlier-prefix quotient. No runtime source changed; these proofs do not replace
the open production 4.04 work or its required protected-verifier checkpoint.

## Production target eligibility in absence factors

`identity_coverage.absence_occurrences` now accepts `target_identities`, an
optional packed eligibility mask on query axes. An identity occurrence containing
the queried target must satisfy this mask as well as independent-source absence.
An occurrence without that target remains unrestricted by target eligibility.
This lets a prepared actor mode express the comparison inside its local factors,
before projecting support; other cards retain their original domains and roles.
The existing `refine_absence` path now supplies its relevant identity ceiling
through this shared factor.

The old target-domain restriction is also retained in that caller. Pair/counter
geometry directly checks incident domain sizes to establish its finite-key
premises; it does not infer narrowed domains from occurrence factors. Omitting
the restriction would change which refinement calls meet that contract, even
though the complete permitted assignments were unchanged. Independent source
review found this contract risk; it was not a demonstrated native-game regression.

For one occupied target under production's zero-or-one useful-copy ceilings,
the raw N-mode preparation can use:

    positive_sources = where(original_promised, original_domains, weak_sources)
    eligible_N = raw_prompt_eligibility AND public_live
                 AND identities_with_positive_useful_capacity
                 AND NOT visible_weak_sources
    N_factors = original_occurrences AND absence_occurrences(
        target, positive_sources, valid, target_identities=eligible_N)

The query retains ORIGINAL domains (with target eligibility applied where
needed for its geometry), promised flags, physical limits, useful floors/ceilings,
pair exclusions and counters. A weak target has no other strong supplier at its
identity after the source exclusion, so positive useful capacity leaves room.
It still cannot satisfy an original strong floor. A strong target already pays
its original useful charge and needs no second charge. This is why promoting
the target and then checking floors is not an equivalent preparation.

This raw formula assumes one valid Stable-ID target and binary useful ceilings;
the existing multi-target pin contract is not a proof of multi-card promotion
semantics. Complete Route alternatives still union within each mode before
S/P/N comparison. Actual production `refine_absence` retains its existing
projected-baseline fallback contract; the new factor does not by itself replace
the native actor-context compiler. The full direct integration proposal is
`/private/tmp/hgroup-ticket4-native-absence-factor-preparation.md`, with an
independent source audit in
`/private/tmp/hgroup-ticket4-04-raw-absence-factor.md`.

Four new public `copy_grounding.repair_grounding` cases first failed because
the factor could not accept eligibility, then passed after the implementation.
They check an unmet original floor, an already-strong target, a separate valid
strong supplier, and an ineligible target. Exact support and matching outputs
are checked alongside feasibility. These are production factor-preparation
tests, not completion of universal actor reasoning or the mixed-target selected
regression. JAX is 0.4.33.

Three existing actor-query cases also pass: ordinary support versus omitted
Prompt support, and both positive-evidence timing cases. Their completed pytest
log is `/private/tmp/hgroup-ticket4-native-absence-tests.log`. Only one H-Group
pytest process ran at a time; no aggregate or performance tests were run.

Mandatory protected verification completed with exit 1: **8,803 differences and
zero replay errors**, with zero games passed and four failed. The entire
substantive report remains identical to the prepared-choice checkpoint: 17,160
lines, SHA256
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.
Log: `/private/tmp/hgroup-ticket4-native-absence-verifier.log`.

Root reran the complete per-card and individual-context audit. All 3,442 card
rows and 6,884 schema additions satisfy the category checks; all 169 selected
Follow verdicts are preserved. The inventory is unchanged: 6,884 schema additions,
1,845 category splits, 17 captured-witness rows, 31 side checks, 12 minimum-value
checks and 14 other reviewed fields. The 23 ordinary and 22 absence witnesses
validate captured constraints, not an independent recompilation of current
retained records. Audit artifacts use the prefix
`/private/tmp/hgroup-ticket4-native-absence-root-`. No new report row was found;
baseline equality does not establish a clean protected-verifier pass.

The only runtime file changed in this step is `identity_coverage.py`, SHA256
`4577473f38359bcfbb50a6f62b849e04111073b157dbea7f27a38153df46b712`.
The exact before-image is `/private/tmp/hgroup-ticket4-native-absence-before.py`.
Independent source review confirms the original refinement semantics and bounded
domain-geometry premises remain intact. The implementation contains no test-only
branch, alternate classifier, or new discard-specific producer. Native complete
mode assembly, actor reduction and the receiver representation remain unfinished.
The independent full-report review separately rematched all 14 remaining fields
to their original facts, reconciled all 8,803 contexts, and found no new unexplained
output. Its evidence and limits are recorded in
`/private/tmp/hgroup-ticket4-native-absence-agent-review.md`. The fixed-revision
changed-size check passes for 188 final-tree files, and `git diff --check` passes.
No acceptance checkbox advanced and no memory/speed gate ran.

## Native absence-mode assembly without a projected baseline

The next production step implements the raw formula above in
`identity_coverage.prepare_absence`. It returns target-restricted domains and
the original occurrence bank conjoined with exact source-absence factors. Raw
Prompt eligibility, public live identities, positive useful-copy capacity and
visible weak sources determine the target's allowed identities. Other hidden
strong and weak sources enter the conditional occurrence predicate. Preparation
does not solve assignments, promote the target, or read a projected support mask.

`absence_support` consumes that preparation through existing
`copy_grounding.repair_grounding`, retaining original strong flags, minima,
physical limits, and optional pair/counter constraints. An absent target or
disabled original frame returns zero support. The native contract is one valid
target per query with binary useful ceilings; SELF's second hand remains invalid
padding. Missing weak masks mean zero weak sources, and unspecified public-live
bits mean all identities. Native N contains only live target identities; public
Trash is supplied separately by the category calculation.

Both existing concrete callers now use the raw mode. In `convention_trash`,
ordinary P can still reuse literal support, but N is computed independently from
the original enabled frame and raw eligibility. The deliberately disabled P
repair on reused rows does not disable their N query. In `grouped_grounding`,
Stable IDs map raw target eligibility into the original joint frame. Every N
query uses the same `_PreparedChoice`, before complete-choice unions, and keeps
its original occurrence, pair and counter constraints.

These paths no longer compute duplicate masks merely to turn them back into an
absence baseline. The old `refine_absence` implementation and no-weak-source
shortcut are removed; strong-only and weak-positive queries use the same raw
preparation. Ordinary supported identities and the original matching remain the
ordinary outputs. The public copy-grounding duplicate API is unchanged.

Six new production grounding cases were RED because raw preparation did not
exist, then passed after integration. They check hidden weak coverage, closed
useful capacity, visible weak coverage, dead target eligibility, raw target
eligibility and an already-strong target. A separate strong C floor must survive
every accepted query. All four prior floor/eligibility controls also pass.
Existing target-support and literal-reuse oracle tests both pass, as do the
grouped visible-copy and infeasible-frame reuse controls. Eight positive-coverage
and complete-Finesse-alternative cases pass: one alternative lacking another
positive copy still prevents a false duplication deduction. Four actor-query
cases pass, covering ordinary versus omitted Prompt support, both positive-evidence
timings, and the original discarder modeling the receiver's learned identity.
The dependent-prefix counter case also passes through the weak-positive absence
query. These are 27 passing cases in serial, focused pytest invocations; logs
have the prefix `/private/tmp/hgroup-ticket4-raw-mode-`.

Independent review of all three changed runtime files found no defect under the
native one-target, binary-useful-ceiling contract. The review records exact source
and before-image hashes in `/private/tmp/hgroup-ticket4-raw-mode-source-review.md`.
It separately checks literal-reuse gating, unchanged ordinary witnesses, original
floors, pair/counter geometry, SELF padding, visible weak suppliers and absent
optional inputs. It does not certify production actor elimination or the remaining
receiver representation.

The protected verifier completed against this source with exit 1: zero games
passed, four failed, **8,803 differences and zero replay errors**. The complete
17,160-line substantive report has SHA256
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.
Root and an independent reviewer freshly processed every report context. All
169 selected verdicts remain unchanged; 3,442 card rows and 6,884 schema fields
satisfy the category checks. The 17 nonpartition rows match 23 ordinary and 22
absence captured witnesses; all 31 side checks, 12 minimum-value changes and 14
other fields were reconciled with original facts and documented semantics.
Artifacts use `/private/tmp/hgroup-ticket4-raw-mode-root-` and
`/private/tmp/hgroup-ticket4-raw-mode-agent-`; the independent review is
`/private/tmp/hgroup-ticket4-raw-mode-agent-review.md`. No new unexplained output
was found. Captured witnesses validate their saved constraints, not an independent
recompilation of current records. Identical output is not a clean verifier pass.

This establishes native preparation of N for an already selected complete
interpretation. It does not establish the complete family of actor interpretations
for counterfactual receiver possibilities, compile all Route alternatives into
the new actor consumer, or supply the fixed-shape receiver representation.
Those remain 4.04 work. The symbolic universal actor calculation has not yet
replaced the partial discard-retention producers.

After the verifier finished, root reran the production mixed-actor regression
on this exact source. It remains RED at the required relationship assertion:
GG/GB/BG/BB produce true/true/true/true rather than false/true/true/false. Original
actor support, all four pre-action receiver hypotheses, trusted Follow and no
overflow pass before that assertion. Log:
`/private/tmp/hgroup-ticket4-raw-mode-mixed-actor-test.log`.
This is the current failed end-to-end requirement, not a new regression caused
by the raw-mode step. No criterion advanced and no resource gate ran.

## Actor preparation must retain receiver-dependent supplier roles

The next source review found that an additional wrapper around the concrete
query would not finish native actor-mode preparation. The scalar
`repair_query_frame` already accepts an arbitrary omitted Stable Card ID:
an actor target can be omitted while the modeled owner remains the receiver.
Existing owner loops choose their own hand's targets, so they cannot simply be
reused as actor-target loops, but that is not a missing scalar omission API.

The substantive issue is that `conditional_finesse._supported_window` tests
candidate/domain intersections and `_compact_responses` establishes a supplier
when exactly one candidate is possible. `_frame_promises` then makes that card
strong. Fixing receiver X can change those decisions. Consequently the broad
joint frame's prepared strong flags cannot in general be reused as constants
for every actor context X, even after selecting a complete Route explanation.

Root executed a controlled production-seam probe with a complete physical deck:
actor seat 0 holds Y1/Y2/Y3/Y4/Y5; receiver seat 1 holds R1/G1/G2/G3/G4; visible
seat 2 holds R2/R1/G1/G1/W1. The board is empty. Actor slot 0 has a retained
strong Play meaning R1/Y1. A second retained Play Route has visible R2 focus and
a conditional-Finesse R1 window consisting of receiver slots 0 and 1. Those
receiver domains are both R1/G1; all other hidden positions are singleton.
The original actor membership is preserved and both hands are hidden before
counting the outside copies. This is controlled retained grammar, not a claimed
native clue history.

| Receiver input | Literal feasible | Query feasible | Actor slot 0 support |
|---|---|---|---|
| Broad R1/G1, R1/G1 | yes | yes | R1/Y1 |
| R1, R1 | yes | yes | Y1 |
| R1, G1 | yes | yes | Y1 |
| G1, R1 | yes | yes | Y1 |
| G1, G1 | no | no | empty |

All rows have no overflow. With two receiver R1, physical counts exclude actor
R1. With exactly one receiver R1, that card becomes the unique strong supplier,
so useful-copy constraints exclude the independently strong actor R1. Two G1
are physically impossible because two copies are already visible. Thus the union
over the entire feasible receiver language contains only actor Y1, while broad
preparation keeps R1/Y1 and returns an R1/RG matching. The actual Y1/RG context
remains valid. Omitting the unrelated original actor Y2 card produces the same
five results, confirming that omission ownership is not the cause.

The executed script is
`/private/tmp/hgroup-ticket4-conditional-supplier-root-probe.py`, SHA256
`fb08e9b9306af5b176ad5fdd131332b16059c4cb7d4a512a346d82c25cc2a038`;
its `.log` records all ten queries, support masks and complete matchings. Root
inspected the inputs and output and ran the script serially through `uv run`.
One jitted production repair serves all queries. Enumerating the four fixed
receiver cases is an offline reference check, not a proposed runtime algorithm.

This establishes noncommutativity of broad preparation and receiver conditioning;
it does not establish a defect in the intended ordinary joint-query contract.
The actor compiler must carry conditional supplier predicates into its symbolic
factors, including focus gates, original candidate order, omission and shared
Stable source IDs. For the singleton-identity window here, uniqueness is the
local condition `popcount(receiver_R1_occurrence & window) == 1`. General masked
windows and actor-owned candidates require their full context predicates;
another singleton-only discard producer would not finish 4.04.

The converse loss also occurs, so adding a stronger factor to an already prepared
joint query is insufficient. A second executed probe changes the visible hand to
R2/R1/G1/W1/W2 and makes receiver slot 1 literal G1; slot 0 remains R1/G1.
Broad preparation sees only slot 0 as a possible R1 supplier and forces it to R1,
leaving actor Y1. The fixed RG query agrees. But fixed GG is physically feasible,
has no possible R1 supplier, and retains actor R1/Y1 with both receiver cards G1.
All three queries are feasible without overflow, in both ordinary and unrelated
actor-target-omitted modes. The complete actual Y1/RG deck is still valid.

This six-query control is
`/private/tmp/hgroup-ticket4-conditional-supplier-zero-probe.py`, SHA256
`1475480dc4e5cde3f0e347dff48be12f961cb599d94cbde96e6376516c4882c7`;
its `.log` records the results. Root ran and inspected both probes. Native symbolic
preparation must therefore start before `project_pending` and `_frame_promises`
materialize receiver-dependent restrictions. Preserve unconditional raw masks,
strong flags, floors and retained factors; compile the conditional restrictions
and source roles as predicates rather than treating the broad `_PreparedChoice`
as a complete input. This replaces the proposed wrapper-only next step.

## Conservative receiver capacity is not a performance gate

For the deterministic support-tag recurrence above, an identity cut after c
identities and a fixed used receiver-slot subset U has at most `c**|U|` distinct
semantic signatures: each prefix on those slots determines one signature. Summed
over occupied receiver slots O, this gives `(c+1)**|O|`, hence at most `26**5`
for standard five-card hands. This proves a conservative count, not a small
working allocation; physical limits may tighten it. Full native transition
preparation remains an obligation before applying it to that production compiler.

An oversized but usable exact implementation can precede the later performance
gates. The current dense per-mode, per-full-actor-key support signatures do not
yet provide such a usable layout at this bound. Either a conservative usable
layout or an output-preserving online normalization is still needed. The earlier
conditional 9,516/108,737 bounds cannot size unnormalized raw-tag storage.
Keys must remain semantic continuation signatures with exact equality merging;
indexing receiver assignments and separately evaluating each is forbidden search,
even when the same combinatorial number is used as its allocation bound. No
memory or timing gate was run to establish these statements.

## Native actor SELF and a fixed-array predicate consumer

The calculation being compiled is actor SELF: semantic owner and outer observer
are both the actor. Receiver X is visible to that actor, even though X remains
symbolic in the compiler. The second hidden-hand half is invalid padding. The
earlier two-hidden-hand supplier probes establish noncommuting preparation for
those queries; they do **not** independently establish native actor-own S/P/N.
In particular, distinct-owner SELF inheritance is not a prerequisite layer of
the actor's own calculation. Receiver-visible candidate hits, first-supplier
selection, useful loads and response ownership must retain SELF semantics.

Root executed `/private/tmp/hgroup-ticket4-native-self-modes.py`: nine native
SELF cases pass, covering two receiver-window families and an actor-owned
conditional window. Ordinary support S, target-omitted P and source-absence N
are all read from fresh original literal frames. The actor-owned window's
candidate literal support changes from G1, to R1/G1, to R1 as X changes; this
requires response-role formulas to depend on whole literal actor knowledge.
The first family's GG input has four visible G1 copies and is excluded as
physically impossible, rather than being accepted through clamped capacities.
The script exports original state, raw pre-response mode inputs and full native
support to its `.inputs.json`. These are controlled complete-deck boundaries,
not claims of reachable clue histories.

`/private/tmp/hgroup-ticket4-mixed-self-inputs.py` additionally reads native
SELF S/P/N for the existing mixed-target production boundary. The four receiver
inputs GG/GB/BG/BB give target known-discardability false/true/true/false. Public
R2 is dead; missing B2 or G2 supplies an actor absence counterexample in GG or
BB respectively. The original actor bank and public literal evidence remain
the same for all four input queries.

The symbolic compiler at
`/private/tmp/hgroup-ticket4-symbolic-native-roles.py` compiles once per family:
literal actor support as Boolean nodes; raw conditional candidate/focus hits;
unique-position predicates; Stable Card requirement unions; strong/weak source
roles; and original S/P/N constraints. It then consumes all mode outputs in one
receiver occurrence sweep. All thirteen native cases match, including complete
ordinary and omitted actor support, not only the target mask. The mixed-target
addition caught and corrected the proof adapter's wrong Good Touch enum index;
no production enum or runtime source was changed.

The acyclic schedule is now explicit:

```
original physical L(X)
  -> original mode/Route and pre-response role formulas
  -> complete actor S/P/N formulas at the same X
  -> nonempty knowledge and universal action predicate
  -> one forward receiver occurrence projection
```

An integer-node Boolean graph shares these formulas without substituting whole
receiver hands. The initial algebra proof passes 75 models and 164 independent
receiver reference inputs. A subsequent fixed-residual proof at
`/private/tmp/hgroup-ticket4-fixed-symbolic-residuals.py` freezes the graph and
stores two bits per original node: false, true, or unresolved. Cofactoring folds
the original nodes and discards children hidden behind resolved parents; it
allocates no new graph nodes. Equal packed boundaries describe equal remaining
functions. One remaining receiver card is finished with identity-bitset Boolean
operations, with no separate solve for its possible identities. Its 39 models,
114 receiver inputs and 78 projection runs agree with independent references.
Inside/outside actor graph compilation separately reduces the conservative gate
bound to `(5+H)*E` plus input guards; this is graph construction, not another
receiver sweep. No claim about measured production size follows from this bound.

Root implemented and ran the fixed-array JAX counterpart:

- `/private/tmp/hgroup-ticket4-fixed-circuit-jax.py` lowers the reachable graph
  to immutable binary-gate arrays, packs sixteen node values per uint32, and
  executes cofactoring and unary completion with JAX loops.
- `/private/tmp/hgroup-ticket4-fixed-projection-jax.py` merges exact packed
  residuals through collision-checked hashing in one forward identity sweep.
  Support unions retain a separate coherent witness. Hashes are never treated
  as proof of equality. Zero/unary suffixes finish before frontier insertion.
- The allocation is a counting bound, not an observed peak or truncation:
  `Q = sum(C(H,k)*25**k for k=0..H-2)` for H>=2, with one initial slot for H=1.
  Only states with at least two unassigned occupied cards are stored. Two
  frontiers, packed node boundaries, hash slots, masks and witnesses all have
  explicit fixed shapes. This is a conservative feature implementation, not
  satisfaction of the later resource gates.
- The unpinned mixed-target projection passes and preserves both G2/B2 marginal
  masks, returning a coherent GB witness. Four independent input controls return
  false/true/true/false. Explicit valid masks distinguish absent cards from
  occupied empty domains; tests cover both and nonzero absent padding. The
  target predicate requires nonempty target support, preventing vacuous truth.

These JAX programs are **isolated compiler/consumer integration probes**. They
do not run through `HSM.step_selected`, and the main production mixed-target
retention regression is still RED. They must not be described as a production
GREEN or completion of 4.04. No runtime source changed in this checkpoint, so
the last protected verifier result remains the previously audited exit 1 with
8,803 differences and zero replay errors; it was not rerun for temporary probes.

## Complete-mode compiler and remaining production integration

`/private/tmp/hgroup-ticket4-complete-symbolic-modes.py` now joins the original
Route-family compiler, selected raw promise ledger, response preparation, and
retained-relation compiler. It starts before ChoicePlan, retains shared
row/connector/color/NAND selectors through complete actor paths, and existentially
abstracts them only at the terminal mode outputs. Quantifying each edge
independently would admit conflicting choices. No supplied native selected
ledger is required by this compiler.

Root executed these comparisons against native actor SELF queries:

- Fifteen original target S/P/N cases, including ordered Prompts where omitting
  an earlier connector invalidates a later prefix.
- Twenty-five actor-slot omissions across four mixed-target receiver contexts
  and one ordered-Prompt context. All ordinary/P support and target absence
  masks agree, not only the discarded target's Boolean classification.
- Forty-five omissions across nine retained-relation contexts: conflicting and
  allowed NANDs, other-owner isolation, supplied and unsupplied public shared
  coverage, equality, unary coverage and bundled copy limits. All ordinary/P
  existence and support plus target absence masks agree. Artifacts:
  `/private/tmp/hgroup-ticket4-native-relation-modes.{py,json,log}`.
- The fixed-array JAX receiver projection now consumes this complete-mode
  compiler's output and still returns false/true/true/false for GG/GB/BG/BB,
  preserves the unpinned marginals, and returns a coherent GB witness.

These are controlled production grammars, not reconstructed clue histories or
general native-grammar equivalence proofs. Original actor-family completeness is
an input obligation. Selector elimination still has an exponential worst-case
graph bound; the executed examples do not prove an allocatable general template.
The shape-only dynamic JAX builder at
`/private/tmp/hgroup-ticket4-shape-circuit-builder.py` has been source-reviewed,
but not executed. Its fixed local actor graph supports traced occurrence/fact
leaves and has at most 6,075 subset edges per mode. It does not solve general
Route-selector elimination. The complete-discard predicate draft reuses the
existing `discard_rule_facts`; symbolic final readiness and qualifying clue
Follow/MinimumValue/admission inputs remain missing. S/P/N alone cannot supply
those action facts.

### Production actor-family regression and rejected retention change

The new `test_actor_raw_family.py` exercises an actual selected transition from
controlled three-player grammar. Alice's R5 branch is dormant while Bob actually
holds the sole R5, but is possible when Bob's compatible hand instead holds B5.
Cathy plays R1 and draws R1; neither uncertain five is clued, revealed, moved or
consumed. Before the fix, Alice's counterfactual support shrank from R5/Y5 to Y5
at the test's final assertion. This remains a production RED on the retained code.

A proposed `retain_literal_variants` helper replaced current-SELF cleanup at both
selected-update callers and prospective clue admission. It reclaimed only empty
raw guards on occupied slots. The new regression and existing deferred-refinement
allocation regression passed; the changed-size check passed. This did not
establish a sound general change.

Root then found a source-level counterexample, independently confirmed: Alice's
strong R1/Y1 alternatives and Bob's visible strong R1 initially exclude Alice's
R1 branch by useful-copy uniqueness. After Bob publicly plays R1, R1 becomes
Trash and ceases consuming useful capacity. Keeping Alice's dormant R1 branch
without its historical condition can now reactivate it, erasing valid learned
Y1 knowledge. Reveal conditioning applies to Bob, not Alice; direct-fact cleanup
and an empty relationship bank preserve no historical exclusion. This violates
Ticket 2. Merely preserving raw rows is therefore unsound, not a completed fix.

The three runtime edits and associated ADR amendment were reverted, preserving
all pre-existing work. The attempted protected verifier was interrupted (exit
130) before a complete report and supplies no validation evidence. The raw-family
test is retained as unfinished RED coverage. A correct replacement must retain
and condition original compatibility predicates along with meaning payloads.

Neither earlier erased meanings nor original-family preservation is solved.
Own-card reveals still
prune with projected semantic support. Clue insertion and literal conditioning,
Route support narrowing, and unprojectable owner-action retirement also need
receiver-dependent conditions preserved. Keeping dormant parents alone cannot
reconstruct children that earlier clue production never inserted.

The production compiler needs complete original actor families with these
conditions retained, rather than widened privately pruned inputs. Full dynamic
compilation and selected-path integration remain open. No 4.04 completion or
later criterion is claimed; no memory/speed gate was run.

### Restored-production validation

After reverting the unsafe retention change, the raw-family file reports one
failure (the missing counterfactual branch) and one pass (preserving learned Y1
after Bob's strong R1 is played). The latter fixture was then strengthened:
Bob's own literal/positive identities are R1/B1, while Alice sees his actual R1.
It still passes through the selected interface. Public literal facts alone
therefore cannot replace the missing historical compatibility condition.

Fresh protected verification of the restored runtime completed with exit 1:
zero games passed, four failed, 8,803 differences and zero replay errors.
`/private/tmp/hgroup-ticket4-restored-family-verifier.log` contains the complete
report. Root and an independent reviewer freshly checked all 169 selected
verdicts, 3,442 card contexts, 45 saved assignments, 43 side/value contexts and
the remaining 14 fields. No new unexplained change was found; this is still a
failed verifier result. Saved assignments validate their captured constraints,
not the unresolved current actor-family compiler. The rejected change's aborted
run supplies no evidence. Runtime source is restored to its pre-attempt state;
the new regression tests, research updates and isolated compiler probes remain.
