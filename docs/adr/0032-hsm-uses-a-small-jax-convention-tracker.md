---
status: accepted
amends:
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

Within one clue, a response is semantically ready only when every compatible
alternative prescribes it. A Prompt in a Play alternative cannot grant permission
while a compatible Save leaves that supplier waiting. Independently established
playability remains a separate permission. Identity-conditioned inspection
readiness is diagnostic and cannot become unconditional action evidence.

Useful-copy consistency retains contradictions. Two mandatory useful cards
forced to one live identity may empty their domains; never restore an excluded
last identity to avoid failure. The failed local scope supplies no new trusted
facts. Retiring a role removes its promise, while a later independent strong
touch retains its own promise. Dead identities do not consume useful-copy
capacity. An accepted repeat clue freezes its verdict, then filters only newly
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
duties qualify; an unknown Finesse needs independent original qualification.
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
to ordinary and conditioned contexts, propagate actual SELF failure to dependent
owners, and withhold failed permissions and supplier packets. Literal Grounded
remains separate.

## Connections, responses and lifecycle

A conditioned recipient retains a compatible original Play before considering
a hidden-own Self-Prompt fallback. Missing or incompatible original permission
still permits the ordinary Prompt reading. A safe original Prompt attempt
carries its available-rank word into the next stage: Blue2 before Red2 can enable
Blue3 before Red3, while a crossed Green3 cannot borrow that advance. Admission,
scope support and independent supplier readers share these safe advances, so an
incidental Blue2 cannot manufacture a later Red3 singleton.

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
instruction. Only demonstrated duties enable response learning; a Play alone
cannot choose an interpretation. An actual matching conditional response may
demonstrate its named prescription without prior proof of readiness. Keep the
original current-stage, first-candidate and identity checks. Selecting its higher
focus meaning requires frozen trusted success, no independent permission, one
explaining original group and another surviving supported local meaning.
Ordinary or untrusted copies cannot erase learned identity; concrete visible-focus
reads keep their stricter original guard. This is event-local attribution, not
reconstruction of combinations across clues.

Failure to prove an ordinary play in a foreign scope does not establish that
the actor needed a Prompt or Finesse. For an independently positive card, the
actor may see copies in the observer's concealed hand that exclude every
remaining nonplayable alternative. Use public and jointly visible copy counts,
pair-scoped Grounded domains, per-identity coverage and total hand capacity to
retain that possible ordinary explanation. These conservative bounds only
withhold response attribution; they do not prove a joint assignment or grant
play permission. SELF reasoning and public response completion remain unchanged.

Semantic nonresponse requires the frozen trusted-action verdict for both
tentative Finesse elimination and conditional cursor advancement. Prospective
clue contexts assume a compliant pass; an actual violation cannot refute an
unseen explanation by presumed compliance. Public matching responses, wrong
original reveals, focus conditioning and departures still update independently
of trust. A successful external copy may retire a held focus's useful duty
without disproving that card's learned identity. Public response completion
remains recorded, dead roles retire through the shared lifecycle, and ordinary
copy counts still reject physically impossible identities.

## Touch and Save rules

Collective Two Saves reuse the original owned supplier certificate. Possible
protected contributors must already be playable before the clue; hypothetical
coverage is insufficient. A terminal Five needs a recognized completion or Save
meaning before its single-useful exception excuses dead sides. Nonterminal Good
Touch remains independent of focused-meaning recognition.

A focus reservation excuses a fresh side only if that side could already have
held the reserved focus identity. Prior known Trash and previously gotten sides
retain their independent handling. First identifying an unrelated dead side
cannot retroactively make it previously known Trash. Chop protection still
judges the action independently.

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

A color-completion interpretation may excuse a side still possibly public
Trash. A sibling direct interpretation cannot turn that conditional excuse into
an unconditional useful-copy promise. Withhold the new side promise when the
permitted original source restricted by the literal clue still contains a dead
identity. Independently safe sides retain their touches; focus identities,
literals and original supplier reservations stay intact.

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
conditioned raw and grounded premises. Physical feasibility, occupied-card
consistency, and SELF failure still gate every result, including empty SELF.

Supported model checkpoints save policy parameters and training creates fresh
tracker state, so the record dtype change needs no model-checkpoint conversion.
Externally serialized whole-tracker snapshots need their own compatibility
policy. The [benchmark guide](../../tests/support/hgroup_benchmark/README.md)
records migration evidence separately from pending GPU training throughput.

Collect SIDE reservations and GROUP guarantees in one chronological walk with
separate accumulators and the SIDE-first merge afterward. Prepare touch inputs
once: preliminary connection/Save checks use known-side flags and useful words;
final copy-count, outside-bad and clean-touch checks run after meaning
recognition. Original known-Trash masks precede focus reservation; the Five
waiver is refined only at the final stage.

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
reasoning implementation. Unsettled interactions remain unresolved. Changes
must preserve the declared work, capacities and four-round inference scope.

Required protected comparison covers seeds 0/1/2: 151 selected actions and 154
snapshots with zero differences and no ignored fields. Approved JSON, verifier
and comparator remain unchanged. Run the installed verifier; seed 3's 20
differences remain informational, with no replay errors. Validate real terminal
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

Performance preservation compares five fresh paired complete-game runs of the
accepted heuristic and candidate on the same host/settings. Median paired
mean-time and maximum-time ratios must be at most 1.05 and 1.10; report raw
maxima without trimming. Measure training compilation, whole-batch latency,
actual state arrays, executable temporary buffers, compiler RSS and process
memory separately. The [benchmark guide](../../tests/support/hgroup_benchmark/README.md)
records commands, accepted measurements and provenance. The accepted CPU
baseline is 157.627 ms mean, 422.880 ms raw maximum and 28.704221 s median cold
compilation, with 271605 retained bytes per game. One warmed complete
1,000-game transition took 287.193688 s. No GPU timing or complete cross-clue
inference claim follows from these measurements.
