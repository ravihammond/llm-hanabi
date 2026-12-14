---
status: accepted
amends:
  - "0021"
  - "0025"
  - "0026"
  - "0027"
  - "0028"
  - "0029"
  - "0031"
---

# HSM Uses a Small JAX Convention Tracker

The canonical H-Group Semantic Model at `src/rl/conventions/h_group` is a
forward event tracker in pure JAX arrays. It replaces the proof program whose
thousands of questions remained too expensive after search was removed.
Training, replay, inspection and profiling share its public initialization,
requested-classification and selected-update operations. JAXMARL is the sole
physical authority. There is one convention implementation, with no callbacks,
C++ implementation, separate CPU algorithm or alternate-solver fallback.

## State and bounded execution

Retain original suppliers, ordered clue alternatives, response progress,
evidence dependencies and each observer's knowledge separately. Public events
update those records; compact card facts are prepared once per boundary. Exact
ordinary matching computes all supported identities together. Shared supplier
certificates establish duplication without a separate solve per card. Never
multiply alternatives from different clue groups into complete interpretations.

Arrays hold 50 Stable Card IDs, 64 actual clue slots, at most five Play and five
Save alternatives per clue, four ordered prerequisite stages and five original
candidates per stage. Eight starting clue tokens, at most fifty discard refunds
and five rank-five bonuses permit at most 63 clues, deliberately overcounting
incompatible events. Responses allocate no additional clue record. Five possible
focus identities bound each clue's Play/Save alternatives; predecessor ranks
bound stages to four. Prompt hands have at most five candidates and blind windows
at most four. Capacity exhaustion is explicit operational failure, never silent
truncation. Identity masks use `uint32`; dependencies and original memberships
use two `uint32` words.

Apply four deduction rounds with SELF before foreign-owner scopes in each
round. Process clue groups chronologically. Candidate clues recompute affected
support and supplier readers, borrowing original roles, readiness and duplicate
facts. Freeze the selected verdict before learning from the public event.
Replacement draws cannot inherit an original card's obligations.

Prepare homogeneous jobs by game and calculation, with at most 128 active
workers per tile and reusable scratch space. A single tile uses the parallel
operation directly; larger queues refill the same bounded tile. Do not serialize
whole games or evaluate every costly action branch behind a vectorized
conditional. Charge the full schedule without assuming easy games or pruning.
Five-player logical budgets are 65 matching/cohort jobs for an ordinary turn,
148 for a clue with observer updates, and 160 for Early Game testing all 40
clues. The implemented clue schedule uses 144 jobs.

| Selected operation | Graph jobs | Record visits | Ten-alternative projections |
| --- | ---: | ---: | ---: |
| Ordinary play or discard | 65 | 16,960 | 8,000 |
| Clue | 144 | 38,528 | 18,304 |
| Early Game discard, all 40 candidate clues | 160 | 40,832 | 19,840 |

Record visits include chronological joins, supplier certificates, reservations,
observation passes and role projection. Each alternative applies four local
count passes; Play routes also read four stages and up to five candidates. Condition
projection includes at most 20-by-20 current-card comparisons. Event advancement
and new-clue construction have additional fixed reductions. Padding and inactive
workers are charged separately. These are operation bounds, not timings or
instruction counts. Work is polynomial in card dimensions and linear in groups,
requested clues and games.

Measured profiler calls return actual literal, semantic and cohort queue counts
from the selected-operation body, including inactive rows and padding. Training
receives only consumed state/verdict fields and does not allocate counters or
inspection projections. `scripts/check_hgroup_work_owners.py` guards numerical
ownership and queue geometry; runtime counters establish which waves executed.

## Knowledge, copy counts and suppliers

Accepted touch interpretations live in `touch_belief_masks`, separate from
physical restrictions, strength and dependencies. Original records retain their
observer scope and Stable Card IDs as usefulness changes. Derive current Good
Touch as owner support intersected with retained belief or factual positive
evidence, excluding Trash and Duplicated. Beliefs participate in owner action
classification and response learning, but never physical matching, mandatory
useful-copy counts or hidden supplier certificates. Named meanings remain
independent: a duplicate can retain its Play, Prompt or Finesse meaning.

Game-legal rejected clues can also retain compatible interpretations under
`interpreted`; `accepted` remains the factual-evidence gate. One small receiver
overlay is reduced during the existing final group projection, outside the four
deduction rounds. It retains current focus meanings and independent side
beliefs as ordinary identity sets. A shared decision accessor supplies perceived support,
Good Touch, protection and readiness to action rules and canonical inspection.
It never supplies matching restrictions, supplier certificates or copy guarantees.

For a surviving replacement focus, that accessor selects the receiver's current
Five, Two and Critical Save roles instead of combining them with earlier factual
Save roles. Use the final filtered focus domain, so a withdrawn interpretation
falls back to the original factual Saves. Keep any Play/Save overlap supplied by
the replacement itself. Independent Play, Prompt and Finesse duties retain their
existing merge and readiness rules; original records and supplier evidence are
unchanged. The selection uses the existing card arrays without another pass.

Named focus positivity follows the current original routes rather than an
unconditional touch-history union. Corrections release unanimous perceived
reservations without erasing side history. One public singleton-count reduction
withdraws inconsistent rejected promises locally; it is not another propagation
pass. Candidate literals filter the existing overlay against already-computed
Grounded support, without another chronological traversal or matching job.
Unsupported connection geometry supplies no new named meaning or speculative
response priority. Coherent retained connections continue through the existing
readiness rules. Conflicting rejected promises withdraw their dependent
permissions and reservations locally, preserving independent side knowledge and
older duties. Empty conventional interpretations use independent support or the
already-computed Grounded fallback; they do not make action decisions incomplete.
The existing final lane projection also checks rejected interpretations against
Grounded possibilities and their original connection geometry. It reuses the
same stage and physical-count calculation without importing factual useful-copy
promises. Compatibility preserves a possible reading; factual acceptance alone
allows its consequences to enter supplier evidence, restrictions or duties.
Disproving the last original connector withdraws its dependent focus meaning
and perceived reservation while retaining independent side beliefs. Successful
original completion and surviving original alternatives remain valid; a new
draw cannot substitute for an original connector. Original records stay intact
for later reconsideration, with no extra traversal, matching job or retained
state field.
Independent singleton Good Touch beliefs on other cards in the same owner hand
also account for identities in rejected interpretations. Remove those identities
from the receiver's new meanings; withdraw an empty meaning normally. Preserve
the target's independent useful beliefs so competing promises cannot make each
other expendable. The shared decision accessor recognizes a card as discardable
when every remaining possibility is Trash, Duplicated or accounted for this way.
Only positive literal clue history enables this additional belief-based discard
reason. Untouched cards keep ordinary physical-copy reasoning; a clued card
needs no surviving receiver interpretation to qualify for the fallback.
This belief judgment neither removes Grounded identities nor labels a sole
remaining copy Duplicated. Sources exclude receiver-derived meanings and the
target itself. Existing hand reductions compute coverage without another
matching job, inference pass or stored field, and current facts automatically
release it after corrections or departures.
Every game-legal clue still applies positive and negative literal information.
Public reveals and Stable Card IDs continue to govern departures and replacements.
Independent mistaken ordinary plays can veto response attribution but cannot
confirm connecting assumptions.

Within one clue, a response is semantically ready only when every compatible
alternative prescribes it. A Prompt in a Play alternative cannot grant permission
while a compatible Save leaves that supplier waiting. Independently established
playability remains a separate permission. Identity-conditioned inspection
readiness is diagnostic and cannot become unconditional action evidence.

A ready Finesse grants permission to play that original card without excluding
other actions. Each ready Finesse can Follow, including when several are ready;
ordinary plays, Prompts and the Prompt ambiguity exception retain their own
permissions. Clues and discards use their existing rules without a Finesse veto.
Trash-before-Chop ordering, independent duplicate discards and Early Game
alternative checks remain unchanged. An available Finesse play can therefore
still make an Early Game nonexpendable Chop discard violate.

Classification and diagnostics consume the same permission facts. Remove
Finesse blocking reasons and completeness shortcuts that depended on a certain
Finesse violation, while retaining positive Finesse response reasons and all
other rule evidence. The canonical snapshot keeps `required_finesse_cards` and
`prioritized_finesse_card_id` as legacy names for ready responses and existing
response order. Presentation calls these responses Ready Finesse; the ordering
metadata does not restrict action permission. Capture, full verification,
profiler presentation and live notes and verdicts continue through this one
snapshot, with numerical reasoning upstream and no JSON round-trip.

These permission rules supersede the compulsory Finesse action priority in
ADRs 0021, 0025, 0026, 0027 and 0029. They remove Boolean gates within existing
calculations and add no search, matching jobs, inference passes, retained state
or array dimensions. Keep the existing non-combinatorial work bounds and measure
runtime, since newly following actions can enable existing trusted learning.

Action classification permits a Prompt ambiguity exception for the receiver's
held clue focus. Identify supported waiting Prompt readings from the existing
roles and unfinished stages, then set those readings aside only for this
permission check. Every remaining Play reading must pass the existing readiness
checks, including its prerequisites and conditional response windows. At least
one must remain, and every surviving Save blocks the exception. Judge the action
from the acting player's information, including before the prompted player's
turn. A ready Finesse on another card does not veto this permission, and Prompts
remain optional.

Reuse the existing per-interpretation rows in the final projection to retain
three small identity masks: ready readings, blocking readings, and waiting Prompt
readings. Keeping blockers lets later information remove them without another
inference pass. Keep accepted masks with factual prepared knowledge and rejected
masks with receiver beliefs. Apply existing receiver precedence, correction,
retirement, withdrawal, and reset rules without combining unrelated clue groups.
Ordinary known-playability, supplier certificates, and universal readiness keep
their existing meanings.

A qualifying play has `violations=False` and `follows=True`. Its frozen Follow
verdict participates in normal trusted learning and Early Game alternative
checks, so it can make an Early Game discard violate. Permission itself neither
identifies the focus nor removes its Prompt interpretation. Public reveals and
departures continue to update normally. Shared play facts explain the same
following reason in diagnostics, and the existing canonical snapshot records it
without a new reporting schema or JSON round-trip.

The same per-interpretation permission masks also cover a conditional Finesse
fallback after its earlier response opportunities pass. This exception requires
the original focus to remain an enabled member of that stage's original window.
Use original IDs and enabled membership, ignoring padding; current literal
compatibility does not define the fallback. A later negative clue can exclude
the lower identity without disabling the original focus candidate.
In these qualifying windows, retain the higher identity while enabled original
suppliers remain present and compatible, even behind the response cursor.
Other conditional windows use the cursor for identity support as well as duties.
Set aside that higher wait only when a qualified, current lower focus reading
actually permits the stage's required identity and shares the original record
label and stage. A bounded bitmask reduction over those existing labels
performs the pairing without comparing every pair of alternatives. Saves,
unrelated geometry and other waiting readings remain counterexamples.

Reuse the current stage already calculated by role projection. Prepared
conditional notes also share that visit's original candidate compatibility;
roles and supplier guarantees retain their separate singleton and active-stage
filters. These consumers share temporary facts without another inference visit.

Later independent clues can still resolve the receiver's ambiguity. In seed 3,
the later Yellow clue establishes Alice's Y3, so her original boundary-40 play
still violates while Y2 waits. Replacing that clue with Donald's discard keeps
Y3/G3; with G2 actually played, the existing exception permits the play with
`follows=True`, `violations=False` without identifying the card as G3.

Contradictory convention assumptions trigger temporary scope simplification.
Reject an optional restriction atomically with its useful promise and dependent
evidence. If occupied-card consistency, semantic matching or final useful-copy
matching still fails, use that scope's already-computed Grounded support and
clear its current convention-derived permissions, useful-copy guarantees,
duties, conditions, reservations and supplier certificates. Literal facts,
physical-copy deductions and public Trash survive; original belief records
remain available for later reconsideration.

A foreign-owner contradiction simplifies only that observer/owner scope; a SELF
contradiction also simplifies its dependent owner scopes. Other observers retain
their independent knowledge.

One shared recovery operation serves ordinary preparation, conditioned clues,
compact actor calculations and projection. `ReadyFacts.simplified[B, observer,
owner]` records current-boundary decisions, including final useful-copy failure.
It starts false and is recomputed at each boundary. Sanitize saved SELF stages
and imported certificates so later passes cannot restore withdrawn premises.
Carry these decisions through the existing fixed passes without retrying any
matching job or searching for a preferred repair. Semantic contradictions no
longer set game-wide `unresolved`; physical-input inconsistency and capacity
exhaustion retain their operational status.

Original records remain intact for reconsideration after later public events.
Convention-dependent response learning cannot use assumptions withdrawn in the
relevant observer/actor scopes. Public reveals, departures and physical lifecycle
updates still apply. Existing action rules consume the simplified facts, retaining
Grounded-safe plays and ordinary discard priorities without inventing duties.

Retiring a role removes its promise, while a later independent strong touch
retains its own promise. Dead identities do not consume useful-copy capacity.
An accepted repeat clue freezes its verdict, then filters only newly
captured Play/Save alternatives whose original focus was already independently
duplicated. Literal information and prior records survive; no surviving new
meaning means no retirement of the older focus role.

Duplicate coexistence counts simple physical needs of uncertain cards. Two
original `{R3,R5}` cards need an R3 when only one R5 exists. One bounded visit
per original domain word counts independent nonsuppliers, subtracts other
identities' physical capacities and keeps the largest ambiguous-group lower
bound beside exact occupants and useful suppliers. Keep the occupied-copy guard
and never charge a supplier or certificate member twice. At most 20 visits occur
per scope; groups are not combined into joint assignments.

A permitted visible, convention-marked card supplies its actual duplicate
identity even when its receiver's useful interpretation excludes that identity.
Apply physical capacity to visible and hidden witnesses consistently. Independent
occupancy omits the target and evidence depending on it, and accounts for a
target already subtracted as visible. This distinguishes an established R3 made
redundant by another marked R3 from an impossible additional R3 in an unrelated
slot. Apply this guard to every target, including unknown cards in other hands;
a visible supplier cannot bypass it. Do not limit duplicate diagnostics to clued
targets.

Ordinary count donors preserve the visible original IDs behind their private
SELF singleton. Public-only and literal singletons remain independent. Direct
exhausted-copy deductions depend only on excluded identities; other ordinary
matching deductions conservatively retain every visible reader. Outer-hidden
count qualification requires original unary certainty or a permitted SELF
certificate: a privately narrowed physical domain alone is insufficient.
The unique live remainder of mixed live/dead support is not ordinary unary
certainty; an independently certified useful role remains a separate source.
Original semantic dependencies survive. The separately admitted useful-source
policy remains a bounded heuristic compatibility rule even where an exact
physical counterfactual would question independence; it is not a universal
qualified-source independence claim or a seed-specific exception.

All identity consumers share one witness rule. Visible identity or a complete
singleton domain suffices. A sole non-Trash identity within mixed support needs
an independently established useful-copy guarantee, cached from existing strong
evidence rather than Good Touch positivity. Removing Trash from a belief-only
`{B1,B3}` domain cannot certify a B3 connector.

An independently strong promise with one live identity beside historical Trash
can reserve that useful identity against another independently strong, uncertain
card. Apply the same bounded refinement used for active response duties: reject
target-dependent evidence, combine all exclusions, and require another live
target alternative to survive. Keep the source's dead/live identity uncertainty,
exact duplicate identities, and the last-copy Duplication guard unchanged. This
extends the admitted useful-promise policy, not physical count inference or
ordinary identity certainty. Weak touches and retired focus alternatives alone
cannot supply this reservation.

A clue may guarantee a useful identity while its supplier varies across that
clue's compatible meanings. Reduce those local alternatives and pass only their
shared guarantee and original dependencies to duplication. Original Prompt
duties qualify. An unknown Finesse needs independent original qualification
to establish a particular supplier. A live higher Finesse with an enabled
focus fallback can account for its prerequisite collectively, including after
an original supplier passes. When any reader is visible, export only that
prerequisite, and only if every compatible reading accounts for it through its
live focus or a qualifying fallback. Keep the original readers in the proof
and apply the usual spare-copy check to each outside target. If a qualifying
original can supply the prerequisite through an existing visible-copy proof
with no additional readers, that proof already covers the outside targets.
Reserve hidden capacity only for the remaining claims.
Retired, removed, stale, focus-dependent or target-dependent evidence cannot
supply the guarantee. A compatible Save is still a counterexample. A live focus
alternative cannot guarantee a useful supplier while a compatible retired
identity alternative remains; all remaining original possibilities must retain
the obligation. Independently admitted strong touch remains separate.

A later visible conditional supplier retains earlier compatible hidden originals
whose deferral certifies it. Those reader dependencies prevent indirect
self-duplication. An already completed, retired prerequisite can also retain a
certificate when an enabled original supplier is publicly revealed with its
required identity. Only the original five candidates qualify; absent unrevealed
cards, wrong reveals and replacement draws do not. Public facts from failed
actions preserve possible meanings without becoming trusted response evidence.

A retained explanation must agree with every occupied reader, including visible
cards when the observer's concealed hand is empty. Apply the same reader check
to ordinary and conditioned contexts, simplify inconsistent SELF and dependent
owner scopes, and withhold their withdrawn permissions and supplier packets.
Literal Grounded remains separate.

## Connections, responses and lifecycle

An eligible named Save takes precedence over a new Prompt, Finesse or unresolved
connecting demand for the same focus identity in each observer's information
scope. Build Save alternatives first, then admit a saved identity's Play route
only when every active prerequisite qualifies for the existing Play role. An
immediate Play has no prerequisites; inactive stage padding imposes no condition.
Existing Play dependencies remain eligible without an additional independent
identity guarantee. Preserve ordinary Play/Save ambiguity across identities and
earlier independent Prompt/Finesse obligations. The broader Save Principle
protection flag does not control connection admission.

Original ordinary permission and compatible prior Play/Finesse permissions
remain the default. Extend these permissions only when resolving a connection
for an exact focus identity with an eligible named Save. Such a route may use
the recipient's complete independent support after the actual clue, including
positive and negative literal deductions from the existing conditioning
calculation. The giver's visible identity or an assumed focus identity cannot
supply the owner's permission.

Traverse the existing four prerequisite stages in order. Keep an ordinary
prefix; a Prompt or missing supplier cannot justify promoting a later card.
Within that prefix, recipient-owned cards may use their post-clue ordinary
permission. Once a chosen recipient supplier newly qualifies, later ordinary
dependencies in other hands may complete the route. An unrelated possible card
cannot provide this extension to another selected supplier window. Non-Save
routes retain the original supplier-classification policy.

For each stage, advance only its colour through the route's earlier ranks;
other colours retain their current public playable ranks. The complete supported
domain, or the existing qualified Good Touch domain restricted by that support,
must be playable there. Do not remove earlier ranks from Good Touch merely
because the proposed route would complete them. Preserve the full identity
domain and actual public Trash facts.

Keep the giver's original self-knowledge, compatible prior Play/Finesse
permissions and existing identity witnesses. Knowing that `{G3,B3}` will be
playable after G2 does not prove which Three it is. The stage frontier never
changes a hidden supplier's identity certificate. Existing candidate eligibility,
Prompt ordering, focus exclusion and one-use original-card consumption remain
in force. The ordered traversal retains the same four stages and five focus
alternatives, using existing conditioned support. It adds no solver, inference
pass, matching job, history traversal or search dimension.

Apply this decision once in the shared connection builder before lower-focus
fallback, safety checks and qualification. Exclude rejected routes from both
valid and structurally possible alternatives, so they cannot reserve suppliers,
contribute unsafe or completion evidence, or return as unresolved connections.
They enter no retained records and cannot revive when a Save retires. This is a
fixed reduction over the existing five alternatives and four prerequisite stages;
it adds no matching jobs, propagation passes, retained fields or snapshot paths.

After connection safety and qualification, preserve existing ordinary Play/Save
overlaps. Resolving a new Save conflict can replace its Save meaning only when
the chosen recipient supplier needed the post-clue permission extension, and
every active prerequisite has both ordinary permission and an independent
matching supplier certificate in that information scope. An already established
connection does not trigger normalization of the Save label. Apply this rule
uniformly across Five, Two and Critical Saves. A merely possible ordinary
connection preserves the same-identity Save alternative:
an unknown playable One does not guarantee the colour needed by a saved Two,
as documented in [2 Save, Question 2](../h-group/2-save.md#the-2-save-question-2).
Actual clue deductions can establish a matching supplier; an assumed focus or
connector identity cannot. Reuse the existing per-stage independence flags to
identify certified routes. For recipient-owned suppliers, also require the
existing identity-witness predicate to certify the matching identity from the
recipient's complete actual-clue-conditioned knowledge, using actual public
Trash and existing useful-copy guarantees. The giver's visible physical card
does not supply that recipient certificate or eliminate the recipient's Save
uncertainty. When copies are alternatives, the same original must provide both
independence and the matching identity certificate. An unconditional unknown
copy cannot borrow identity evidence from another conditional copy. This adds
no inference pass or retained field.

For a newly resolved and certified ordinary route, retire the overlapping Save's
named role with the existing retirement flag and remove its identity from the
resolved Save mask.
Keep the Save alternative alive as independent factual identity evidence and a
counterexample to connecting assumptions. Deleting that alternative would make
an optional connector seem necessary, and could erase the saved focus when a
hypothetical supplier is later revealed as another identity. Existing focus
touch evidence and original-card lifecycle rules continue to apply.

Resolve these meanings once in the shared clue interpretation. Provisional Save
eligibility remains available for factual clue checks and protection: an
uncertified conditional Play must not invalidate an otherwise justified Save
clue. This reuses the existing distinction between a role and its retained
evidence, with no new retained state fields or inference pass. Prospective
catalogues, selected records, beliefs and canonical diagnostics consume the
resolved meanings from that same interpretation. Do not rerun admission or
rewrite earlier independent records; existing accepted-focus replacement and
retirement govern their lifecycle.

Within one clue's four prerequisite stages, any eligible sequence of ordinary
Prompts is permitted. One new forward Finesse is permitted only when every other
prerequisite is an independently established Play. A new Prompt cannot be mixed
with a new Finesse, and two new Finesses cannot be introduced by the same clue.
These limits count new obligations, not earlier earned duties: an independently
established pending Finesse may be reused as a Play while a later clue adds one
new Finesse.

For a proposed Finesse, certify the supplier windows already selected by the
ordinary stage traversal. Every selected original must already be protected and
have permission from its original knowledge, qualified Good Touch at that
same-colour stage, or established prior Play, Prompt or Finesse permissions.
Require a matching original identity witness and preserve every matching
original's condition; one independent copy cannot release another selected
conditional copy. Existing shared-copy independence remains available unchanged.
A missing supplier, unmarked deduction or newly required Prompt cannot supply
this certificate. Reuse candidate membership; do not select suppliers again,
drop candidates or reorder their windows. Certificates are temporary and can
adjust prerequisite roles only in the new Finesse and its matching lower reading.
Ordinary Direct/Prompt classification retains revision
`82cd7e0ebb262834c53a2fcae5074fc92da6f691`, with one additional reuse rule: an
existing Finesse with an independently witnessed identity, playable on the actual
stacks and not deferred, counts as an existing Play even when its owner's support
remains broader. This changes connection reuse, not permission to play. Prompt
reuse and Save refinement remain unchanged.
Prompts and Play stages reusing current original Finesses retain the reservation
of an older recipient supplier's identity against a fresh lower focus. Every
selected original in that Play stage must carry the matching current,
nondeferred Finesse duty. The builder and reservation use the same duty predicate;
ordinary Play stages keep their previous priority. The original qualification,
conditional-window and protected-focus checks still apply.

The existing stage traversal keeps one temporary established-prefix flag,
separate from Save refinement. Only an independently established prefix can
advance the certificate's same-colour playable frontier. Calculate the current
certificate before updating that flag; a missing or newly prompted stage closes
the prefix permanently. Later knowledge and Good Touch then use the actual
public stacks, while complete earlier Play/Prompt/Finesse permissions remain
available. Thus a new blind One cannot upgrade a later Two Prompt into a Play
to admit its own Three connection. The existing whole-chain admission gate
counts these independently justified stages, without another supplier selection
or inference pass.

Keep the original selected supplier while a blind replacement depends on new
certificates. When the proposal is unavailable or fails stage safety, restore
that supplier before the existing prefix safety traversal. A failed prefix also
restores the original geometry without declaring it safe; only surviving
proposals commit prerequisite role changes. Reuse the stored selection and
complete stack condition, with no second supplier selection or prefix pass.

An immediately playable blind card keeps the giver anchor. A delayed blind card
uses every recorded owner of the preceding same-colour rank: reduce their
receiver distances to one cutoff and require the blind player to act before the
receiver after every anchor. A receiver-owned prerequisite allows a full rotation.
Order the common window clockwise toward the receiver, preserving candidate
exclusions, Prompt/Save precedence and the one-new-Finesse limit.

The strict window is the sole timing rule, including when the receiver already
knows the focused rank or colour. For N players, the positive receiver distance
is `(receiver - owner - 1) % N + 1`. Reduce every recorded prerequisite owner to
the minimum distance and require a strictly smaller distance for the blind
player. Equality excludes playing a prerequisite and its blind successor on the
same turn. Thus Bob's established B2 cannot justify Bob's blind B3 after Emily
has already had her next turn, even when she knows her focus is B4. Cathy's W1
can justify Alice's blind W2 before Cathy's next turn with a focused W3.

Pack one candidate window in cyclic seat order. No focus-knowledge argument,
expanded-window backup or later ordinary-reading veto is needed. Ordinary
supplier safety restoration remains separate and unchanged. The cutoff reuses
existing candidate membership and needs no owner-by-candidate search, new
inference pass, matching job, capacity or retained field.

Keep immediate fallback behavior; if the observer knows the focus equals the
proposed delayed blind identity,
reject the higher interpretation, including its structurally possible reading.

Match lower/higher prefixes before prerequisite-role normalization, requiring
the same identities, roles, conditional flags, assumptions, independence and
ordered original candidates. The lower reading passes existing safety and
qualification with its original geometry. Only a matching higher Finesse that
survives those checks can attach the delayed conditional window; preserve the
lower reading's qualification flags. Both readings then retain their shared
prefix: W1 before conditional W2, or W1 before finesse W2 for W3. Existing
completion, readiness and nonresponse rules preserve that wait when W1 is
postponed. This adds no retained field, reporting path, inference pass, matching
job or capacity, and leaves earlier clue records and ambiguous responses intact.

A compatible original Play or Finesse alternative remains available in the
receiver's or observer's hidden hand before considering a new hidden Prompt.
Another supported Save identity does not erase that partial named meaning.
The giver's own supplier still requires an independent identity witness.
When only an inferred partial Play supplier in the observer's hidden hand
supports the connection, an eligible visible blind supplier keeps precedence
over that partial Play. An eligible ordinary Prompt always precedes a fresh
Finesse, including when the Prompt belongs to the observer's hidden hand. Apply
this priority for the giver, recipient and every observer; it does not itself
establish identity certainty or an unconditional response duty.
Receiver meanings and independently established suppliers retain their existing
treatment. An observer's partial named fallback cannot select a smaller response
window by skipping compatible originals that have independent useful-copy
guarantees but lack the required named permission. Preserve the original Prompt
window and order. This guard uses useful-copy guarantees, not Good Touch, and
establishes no new identity proof.

For identities not excluded by Save precedence, a supplier lacking ordinary
permission or a compatible prior Play/Finesse permits the ordinary Prompt reading.
A safe original Prompt attempt carries its available-rank word into the next
stage: Blue2 before Red2 can enable Blue3 before Red3, while a crossed Green3
cannot borrow that advance. Admission, scope support and independent supplier
readers share these safe advances, so an incidental Blue2 cannot manufacture a
later Red3 singleton.

An incidental Prompt attempt may also wait for an independently established
ordinary Play in another colour. Require current ordinary permission, or a
complete supported identity set covered by previously established ordinary Play
meanings, plus an independent matching identity guarantee. The incoming clue
and its proposed focus cannot establish their own outside supplier.

Attach compact wait words to the affected original attempts and share supplier
identities and provenance within their clue. Apply the same evidence during
admission and both existing prefix filters. Use a conservative packed-rank
heuristic: retain independently qualified originals for the wait and its lower
ranks; require every lower rank to remain covered or publicly played. Reject
harder delayed explanations without those individual certificates. Do not
reconstruct earlier chains or collect another set of ordinary permissions.
Keep the four stages and candidate limits, with no recursive traversal, search,
matching job or inference pass.

A hypothetical successful Y2 accounts for lower Yellow ranks when checking
future safety; it does not advance public stacks or permit a premature response.
Corrections, withdrawal and departures must remove stale wait evidence with its
dependent reading, without turning an ambiguous incidental card into a certain
connector. Successful completion of the actual matching Green prerequisite
ends that stage's incidental Yellow wait. Independent ordinary plays remain
available. These internal records leave the canonical snapshot schema and its
single reporting path unchanged.

The existing ordered prefix scan also identifies new useful-copy assumptions.
A safe matching Prompt prefix creates no new promise when every original newly
consumed by that stage already has an independent useful-copy guarantee. This
preserves legitimate routes through pairs of cards with strong useful
guarantees. Earlier stages keep their consumed originals unavailable; no card
can be spent twice.
Belief alone cannot supply the guarantee, and a prior named alternative remains
separate from proof that an identity holds unconditionally.

Each existing connection alternative temporarily marks hidden Prompt stages
that still require a new useful-copy assumption. When an observer models another
receiver, build Save alternatives before qualifying connections and reuse those
calculations. Admitted routes with independent support or the observer-visible
actual focus supply explanations after existing safety checks. Another
hypothetical route may establish a new hidden
Prompt only when every applicable actual-focus explanation requires the same
original response prefix. Compare required identities, roles, conditional flags
and ordered original candidate windows. Require a nonempty supporting Play
explanation; an applicable Save prevents unconditional reuse.

Retain compatible receiver interpretations without establishing their connecting
assumptions only within a bounded admission rule. An unsupported external
hypothesis may introduce a new useful-copy Prompt at the first prerequisite not
already supplied by an independently established Play. Carry the supplier's
existing `independent` flags through the temporary `Lane` while locating that
prerequisite in the original four-stage sequence. Earlier partial Play meanings
do not advance it. The ordered prefix scan still clears assumptions backed by
prior useful-copy promises, and prior named meanings remain reusable.

For example, an independently established R2 can precede a hypothetical R3
Prompt connecting to R4. A merely possible B2 Play cannot justify inventing a
later B4 Prompt for B5. This rule limits unsupported convention inference; it
does not assert that the rejected hypothetical cards cannot physically coexist.
Actual-focus explanations and hypotheses with the required shared source prefix
retain their existing qualification, including supported later Prompts. Apply no
blanket rank or chain-length limit.

Each admitted original Play route carries an `evidence_allowed` Boolean
separately from `alive` compatibility and conditional response windows. The
unsupported receiver hypothesis retains no permission to establish its assumed
connector. Admission freezes eligibility; later uniqueness or singleton
candidates cannot promote it. The prepared program packs eligibility into spare
lane-word bit 10; temporary admission flags add no retained route fields.

Apply recipient-supplier priority first to the source explanations, then to the
hypotheses. Only eligible evidence contributes priority reservations. A hypothesis
cannot eliminate its own supporting source.
Established connections and receiver SELF reasoning keep their existing
treatment. These are fixed reductions over the existing alternatives, without
route reconstruction, new matching jobs or combinations across clues.

The shared scope calculation tests each original route's hypothetical connector
restrictions for compatibility once. Before exporting an unqualified lane, restore
its pre-group nonfocus domains and clear its supplier certificates. Retain its
focus identity and compatibility. Ordinary and compact calculations use the same
rule. All compatible admitted alternatives remain in universal reductions,
including those that supply no response evidence. Focus meanings remain unions;
delayed identities do not become immediately ready merely by remaining possible.

Supplier roles, readiness, conditions, reservations, ordinary and Prompt source
certificates, and diagnostic certificates all honor eligibility. Independent
evidence survives in its original records. Side admission considers every
applicable receiver alternative without exporting hypothetical prerequisites.
Scope simplification withdraws current consequences together while preserving
the original records. The public canonical snapshot and reporting schema remain
unchanged.

Chronological focused Play roles replace earlier Prompt/Finesse labels on that
card while preserving original stage constraints and other candidates. Re-clue
retirement alone does not erase pending suppliers. Physical focus departure ends
its response duties and deferred conditions but preserves original supplier
constraints and learned identity evidence. A later wrong original reveal can
identify another original supplier without restoring the duty. Test physical
presence rather than the focus-role retirement flag.
Public death of a focus also retires its pending supplier stages, including
still-live prerequisites. Already certified identities survive; an unresolved
window cannot identify a supplier merely because another candidate leaves
after the focus dies.

A trusted response retains every original group that can explain it. An existing
Play stage competes with a newer Prompt/Finesse even though it issues no new
instruction. Only demonstrated duties with established connecting evidence enable
response learning; a Play alone
cannot choose an interpretation. An actual matching conditional response may
demonstrate its named prescription without prior proof of readiness. Keep the
original current-stage, first-candidate and identity checks. Selecting its higher
focus meaning requires frozen trusted success, no independent permission, one
explaining original group and another surviving supported local meaning.
Ordinary or untrusted copies cannot erase learned identity; concrete visible-focus
reads keep their stricter original guard. This is event-local attribution, not
reconstruction of combinations across clues.

A demonstrated original Finesse can correct another observer's hidden Prompt
for the same clue and prerequisite. Prepare the actor's response certificate
once, exporting only the original group, focus Stable Card ID and prerequisite
word. Independent ordinary permission in the actor's own scope withholds this
certificate, including copy deductions unavailable to another observer. In the
observer's existing response job, retain the separate ordinary-play veto
and count competing current prerequisites even when their Prompt windows omit
the played card. Only unique, trusted, successful attribution withdraws the
observer-owned Prompt stage; no actor focus identity or hidden domain is copied.

That same actor certificate can attribute a late conditional Finesse response
to an enabled, present, literally compatible original behind the observer's
cursor only when the stage retains its enabled original focus fallback.
Require the original group, focus, current stage and prerequisite to match,
while preserving trusted success, unique-group attribution and the observer's
ordinary-play veto. For these qualifying windows, public completion records that
original answer even if no unpassed candidate remains. Ordinary public-play
completion keeps its existing rules. Current duties and conditional notes
continue to use cursor-filtered membership; no cursor reset is needed.

Record this correction with bit 5 of the existing candidate-membership byte,
clearing its five enabled-position bits after ordinary public completion.
Original IDs, roles, equivalence labels and the actual answering ID remain.
Shared discharge releases the corrected constraint without certifying an answer
by an original candidate. Ordinary zero membership keeps its previous meaning.
Prepared and scalar readers use the same classification, so supplier evidence,
identity support and owner decisions agree. Other stages and supported focus
alternatives survive. This adds no retained arrays, matching jobs, inference
rounds or products of independent groups.

Establishing a deferred supplier narrows enabled original membership without
changing that window's conditional provenance. The supplier certificate alone
cannot select between competing clue groups or enable concrete visible-focus
filtering. Delayed forward response windows retain this same distinction.

Failure to prove an ordinary play in a foreign scope does not establish that
the actor needed a Prompt or Finesse. For an independently positive card, the
actor may see copies in the observer's concealed hand that exclude every
remaining nonplayable alternative. Use public and jointly visible copy counts,
pair-scoped Grounded domains, per-identity coverage and total hand capacity to
retain that possible ordinary explanation. These conservative bounds only
withhold response attribution; they do not prove a joint assignment or grant
play permission. SELF reasoning and public response completion remain unchanged.

Semantic nonresponse requires eligible connecting evidence and the frozen
trusted-action verdict for both
tentative Finesse elimination and conditional cursor advancement. Prospective
clue contexts assume a compliant pass; an actual violation cannot refute an
unseen explanation by presumed compliance.

A ready delayed Finesse has one separate refusal rule for observers other than
the acting player. Its higher focus interpretation may be withdrawn when the
original responder misses its available turn after every recorded ordinary
prerequisite was answered by an enabled original candidate. Use the frozen
current stage and exact ready identity; the prerequisite's own play cannot also
count as refusing its successor. Existing Finesse response ordering defers this
opportunity, and a successful matching public play completes the stage instead.
Apply withdrawal only to an accepted, qualified interpretation in usable scopes,
with its original focus still held and the actual verdict operationally resolved.
Preserve independent clues and the ordinary lower focus's conditional fallback.
The actual action retains its frozen ordinary verdict; a violating action still
supplies no new learning based on presumed compliance. When the last focus
interpretation ends in an observer's scope, use the ordinary literal fallback.

Skipping alone never withdraws the owner's supported established Finesse, even
when the chosen alternative independently violates a rule. Exclude SELF from
delayed-refusal withdrawal within the existing observer job. Other observers
retain their refusal rules, while the original card can remain marked and ready
when its owner's turn returns. Immediate established responses already survive
their owner's nonresponse; tentative elimination and conditional cursor progress
keep their existing readiness and trust guards. No new persistence mechanism or
restoration pass is needed: each observer retains their own original records.
This adds one observer comparison, without another job, record traversal or
inference pass. Public evidence can still invalidate the retained connection.

Public matching responses, wrong
original reveals, focus conditioning and departures still update independently
of trust. A successful external copy may retire a held focus's useful duty
without disproving that card's learned identity. Public response completion
remains recorded, dead roles retire through the shared lifecycle, and ordinary
copy counts still reject physically impossible identities.

## Touch and Save rules

Five, Two and Critical Saves share literal Chop eligibility. Unrelated known
Trash does not exclude these Saves or change clue focus. Trash-before-Chop
remains a discard priority; useful-focus, copy-count and class-specific Save
requirements remain in force. This supersedes the Save Principle reference's
introductory exclusion for an earlier known-Trash discard option.

Ordinary physical-copy guards remain in force. A sole remaining identity cannot
be classified as a duplicate of another card; independent evidence can exclude
it from the target, otherwise it remains physically possible. Rejected-clue
fallback uses existing mask reductions, record visits and deduction passes
without another matching job or solver. Capture, full verification, profiler
presentation and live consumers retain the same canonical snapshot.

Good Touch and Save Principle retain separate raw evidence. A necessary Save
exception permits an otherwise valid protective clue despite side Bad Touch,
so raw Good Touch violation evidence can coexist with a final Follow verdict.
It does not excuse a bad focus or an unsafe connection. A ready Finesse does not
veto the protective clue. The receiver keeps an accepted side interpretation without thereby
creating a physical restriction or useful-copy guarantee.

This rule agrees with the [Save Principle examples](../h-group/save-principle.md#violating-good-touch-principle)
and supersedes that document's introductory claim that side Bad Touch must
always make the final action violate.

Calculate public remaining-copy counts once per clue context and share them
between touch and Save calculations. A giver's certainly identified protected
card retains its exclusion. An ambiguous protected card excludes a possible
identity only while more than one physical copy remains. This applies equally
to fives and other ranks made critical by discards. Conservative Good Touch risk
for multiple-copy identities and ordinary physical-copy deductions remain intact.

Collective Two Saves reuse the original owned supplier certificate. Possible
protected contributors must already be playable before the clue; hypothetical
coverage is insufficient. A terminal Five needs a recognized completion or Save
meaning before its single-useful exception excuses dead sides. Ordinary
nonterminal Good Touch remains independent of focused-meaning recognition.

A stable focus may reserve one useful identity when every conditioned side
possibility is Trash, independently Duplicated or covered by the reservation.
Normally each fresh side must have been able to hold that identity before the
clue. Prior known Trash and previously gotten sides retain their own rules.

Waive only that prior eligibility check when the entire colour or rank has
exactly the reserved identity left and the focus has a recognized Play or Save
for it. Start with the whole literal clue and exclude permanent Trash and
independently guaranteed useful copies. A particular card's exclusions cannot
remove an otherwise useful identity from this calculation. Reuse existing
identity words and certificates. Keep all focus, copy, connection safety and
Chop protection checks.

For example, with Yellow at four, a yellow clue focusing a direct Y5 Play can
also touch a fresh card already known to be a non-Five. The clue reveals that
side as Trash because all lower yellows have played. It does not make the card
previously known Trash. A separate copy can be Duplicated only with independent
evidence and physical capacity for both copies. The receiver can judge a
clued side discardable without establishing either fact for every identity.

A newly touched side conflicts with a new blind prerequisite only when the
existing identity-witness rule establishes the matching identity. A hidden
side's broad possibility set alone cannot reject the higher Finesse reading.
Keep the separate conservative checks for previously protected cards, repeated
promises, self-supply and completed-stack exceptions.

A new multiple-touch clue cannot share one fresh copy reservation when its
canonical focus is an eligible original Finesse candidate in an older local
alternative. Inspect existing accepted records, supported focus identities,
original enabled candidates and pending stages. A conditional window needs one
eligible original; a self-supplying Play or departed/refuted focus does not
qualify. Re-clue retirement alone does not remove pending suppliers. This
qualification withholds only the redundant-side waiver; raw touch, independent
Save and complete-chain paths retain their rules. It does not assert complete
compatibility of arbitrary multi-stage records.

A fresh side touch preserves a waiting higher-rank possibility protected by an
already settled, still-live owned predecessor. For this conditional shortcut,
intersect the permitted side source, old protected possibilities and successors
of settled owned predecessors. Arbitrary old uncertainty cannot weaken a fresh
promise. Strip rank-five boundaries before shifting and exclude dead
predecessors. Visible sides use the permitted physical reader, hidden sides
use masked domains, and a concealed giver waiver never reaches other observers.

One shared touch-admission operation examines the at-most-ten original local
Play/Save alternatives. Withhold an unconditional new side promise if an
applicable alternative permits an expendable side, including a same-clue
duplicate, Save exception or completion exception. Empty compatible support
never proves usefulness. Withheld sides receive no new factual touch mask,
strength or dependency; literal clues and previous supported meanings survive.
Separately admit fresh receiver beliefs for a compatible interpreted Play/Save
meaning or an independently justified clean touch. Derive side beliefs from
conditioned receiver possibilities and the literal clue before duplication,
new focus reservations or observer-visible identity filtering. Equivalent sides
with equivalent receiver evidence keep equivalent interpretations. Visible
evidence can withhold a physical promise without erasing those beliefs or
narrowing the receiver's stored focus alternatives.

Current side usefulness also reuses the common reservation intersection across
the compatible original interpretations. An unqualified compatible reading
vetoes unanimity; an empty set of interpretations reserves nothing. Apply
this exclusion only while an accepted group has a present, nonretired useful
focus obligation. Keep each independent clue's allowed side contribution and
current named roles. The existing final group traversal retains one derived
owner-card exclusion word, applied after independent Good Touch sources and
duplication proofs. Original beliefs, physical domains and completed-stack
supplier certificates remain unchanged. Candidate previews and simplified
scopes clear the derived exclusion; actual boundaries recompute it in the
existing projection. This adds no inference rounds or matching jobs.

With no surviving focus alternative, create no reservation or focused duty.
Preserve an independently justified clean touch; otherwise keep literal and prior
knowledge. A sibling direct interpretation cannot make an exceptional side
unconditionally useful. Independently safe sides retain their touches, and the
valid focus remains separate from any rejected side promise.

## Shared preparation and inspection

Duplicate outputs cover only the requested owner's cards while the shared
calculation retains every permitted donor. Count identical physical-domain
groups in one bounded sweep. Combine matching original candidate IDs before
expanding response-role channels, since equal IDs name the same card. Temporary
owner/slot lookups use signed bytes for -1 through 4. The compact migration also
stores retained original candidate IDs and response IDs as signed bytes for -1
through 49, preserving their axes, all original slots, and lifecycle behavior.
Other retained IDs and counters keep their existing representations. These two
fields save 115,200 bytes of retained array payload per five-player game.

Prepared record geometry and packed route operands are temporary context data
shared across modeled owners, without an owner axis or persistent-state copy.
Geometry keeps original-answer and public-discharge flags separate and retains
all original reader and supplier provenance. Standard five-player/four-card
execution uses four current candidates; generic components and other topologies
retain five. Stored records always retain all five original candidate slots.

Local joins carry at most two concealed hands of mutable domains. Fixed visible
singleton-or-empty premises still participate in count and failure checks.
Packed capacity classes assume the standard deck's maximum of three copies;
other decks or visibility models require revisiting these bounds. Four local
closure passes, chronological groups, and four SELF-before-foreign rounds remain
unchanged. Sparse supplier stages preserve latest-stage overwrite semantics;
owner-only role outputs retain full-card diagnostics and dense local lane views.

Select each observer's immutable bank outside its modeled-owner calculation.
Worker tiles allow at most 128 nested scope jobs: five-player foreign advancement
uses 32 observers by four owners, while projection uses 25 by five. Geometry
preparation uses 32 observer jobs by four group bodies. Actor-only hypothetical
clues reuse their prepared context and four saved SELF stages, starting from
conditioned raw and grounded premises. Physical feasibility still gates every
result, including empty SELF; semantic inconsistency uses shared scope
simplification before publication or reuse.

Supported model checkpoints save policy parameters and training creates fresh
tracker state, so the record dtype change needs no model-checkpoint conversion.
Externally serialized whole-tracker snapshots need their own compatibility
policy. The [benchmark guide](../../tests/support/hgroup_benchmark/README.md)
records migration evidence separately from pending GPU training throughput.

Collect SIDE reservations and GROUP guarantees in one chronological walk with
separate accumulators and the SIDE-first merge afterward. Prepare touch inputs
once: preliminary connection/Save checks use known-side flags and useful words;
final copy-count, outside-bad and clean-touch checks run after meaning
recognition. Original known-Trash masks precede focus reservation. Use the
recognized meanings at the final stage to check terminal Fives and any
reservation that needs the exception to prior side eligibility.

The actor-only prospective clue profile starts from owner support directly.
Its sole observer is the giver, whose owner selection already replaces the
supplier-reader selection for every card. Preserve the shared visible-card mask
and independent-witness rules. Full-observer selected clues still prepare both
original and conditioned readers.

Pack current Stable Card IDs into the two-word membership representation once
per base preparation. Padding has no bit and replacement draws have distinct
IDs. Retained relations read those words with unchanged group acceptance and
public-discharge rules. Prepare ordinary SELF count certificates once from
immutable scope premises and reuse them through four deduction stages and
prospective SELF frames. A selected clue recomputes its recipient packet; other
observers retain theirs. Preserve source priority: previous certificates,
current established sources, then the ordinary packet, including equal-cost
evidence order. These packets are temporary context, not retained state.

The historical late-game visibility adapter behavior remains isolated: ordered
writes for empty hand slots may clear the last Stable Card destination. Preserve
that accepted source-view compatibility without changing physical matching,
public clue touches or retained facts. An empty source supplies neutral rule
evidence, never an invented violation. No seed, turn or recorded-answer branch
implements this behavior.

## Acceptance and consequences

All these rules are fixed local mask/count reductions over the declared records,
scopes and stages. They add no combinations across clue groups or independent
reasoning implementation. Unsettled interactions remain possible; semantic
contradictions simplify to usable knowledge and settled action masks. Changes
must preserve the declared work, capacities and four-round inference scope.

Required protected comparison covers every discovered approved game with no
ignored fields. Approved JSON, verifier and comparator remain unchanged. Record
baseline and final full comparisons and replay errors. Validate real terminal
extensions, selected/inspection agreement, observer isolation, original supplier
identity, resets, batch permutation, a two-game optimizer update and a
1,000-game batch on the destination training device. The compact migration uses
small CPU batches for correctness and forced-work singletons for CPU timing;
it does not establish that destination-device batch gate. Production cannot
consume captured semantic answers or
concealed-card shortcuts.

Explicit HSM compilation defaults to the CPU thunk runtime and 64 LLVM
code-generation partitions, preserving explicit user flags. This trades small
call dispatch cost for lower cold compilation cost without specializing game
contents. Cold initialization/update/inspection trace, lowering and backend
compilation must total less than 40 seconds with persistent cache reuse disabled.
The 30 ms turn target is a later optimization goal, not an achieved result.
The exact compact migration is a separately authorized implementation step:
report its full cold time and forced-work maximum even if the original targets
are missed. Completing the port does not claim those performance gates passed.

For the receiver-belief correction, the authorized comparison is one serial
before/after complete-game benchmark pair with identical workloads and compiler
settings. Report measured latency and work counts and investigate slowdowns.
This replaces the five-pair campaign for this correction; do not repeat the
separate cold-compilation campaign. The historical contract and measurements
below remain evidence for their original implementation.

The historical performance-preservation contract compares five fresh paired
complete-game runs of the accepted heuristic and candidate on the same
host/settings. Median paired mean-time and maximum-time ratios must be at most
1.05 and 1.10; report raw maxima without trimming. Measure training compilation,
whole-batch latency, actual state arrays, executable temporary buffers, compiler
RSS and process memory separately. The [benchmark guide](../../tests/support/hgroup_benchmark/README.md)
records commands, accepted measurements and provenance. The accepted CPU
baseline is 157.627 ms mean, 422.880 ms raw maximum and 28.704221 s median cold
compilation, with 271605 retained bytes per game. One warmed complete
1,000-game transition took 287.193688 s. No GPU timing or complete cross-clue
inference claim follows from these measurements.
