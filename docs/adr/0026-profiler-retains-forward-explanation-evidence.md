---
status: accepted
amends:
  - "0025"
amended_by:
  - "0029"
  - "0032"
---

# Profiler Retains Forward Explanation Evidence

ADR 0025 replaced replay-and-solve with one bounded forward classifier and
specified a masks-only Boundary Catalogue Inspection result. That wording was
too restrictive for the installed profiler: the classifier already computes
rule and meaning facts needed to explain its final masks, but the original
projection discarded them.

Boundary Catalogue Inspection may use a profiler-only rich projection of the
same shared classification calculation. The projection retains bounded current
facts used by that call: per-rule Follow and Violation masks; discard targets
and checks; clue focus, routes, checks, and focused meanings;
and capacity-overflow evidence. Current persistent meaning masks may also be
projected into reader-facing card-belief labels. These are forward-HSM facts,
not the output of a separate diagnostic solver.

The narrow interfaces remain unchanged. `evaluate_actions` still returns only
`HSMClassification`, and `step_selected` still returns only `HSMUpdate` plus
the next bounded state. Training cannot request, carry, or receive profiler
evidence. The profiler projection consumes the same classification evidence
and cannot rerun semantic evaluation for presentation. ADR 0032 specifies the
current bounded calculation and explicit diagnostic output profile.

Clue evidence includes a private Minimum Value Boolean independent of final
Follow. Both human and JSON reports expose that same universally reduced value
in every game phase. The classifier's Early Game gate consumes the same value;
presentation adds no second calculation or public classification mask.

Discard details expose independent Known Trash and Chop targets, followed by
three Checks: Trash Before Chop, Early Game, and Actions Available. Early Game
shows the public `early_game_active` phase; Actions Available shows the shared
`actions_available` predicate defined in ADR 0025. Both are factual Booleans,
including on known-Trash discards and after Early Game. A tick records truth,
not permission to discard. Targets and checks come from the same calculation
that determines Follow.

The original boundary JSON schema version 11 retains `early_game_active` and
`actions_available` as Booleans, with no companion availability count or list
of action IDs. It retains the removal of `early_game_blocked`,
`finesse_available`, and `save_available`. A finesse block is instead taken
from the existing `FINESSE_RESPONSE` violation evidence for that action.
Human and JSON reports expose this overriding reason while keeping factual
meanings such as Direct or Chop independent of final Follow.

ADR 0029 updates the current snapshot to `hsm-profiler-boundary-v12` while
preserving these semantic fields. The report publishes one canonical semantic
`result.snapshot` before formatting. It contains observer-relative hands,
stable card coordinates, physical and literal facts, Grounded and concrete
meaning sets, paired conditions, public board facts, and the complete action
catalogue with named rule flags and supporting checks. Identity sets use codes
such as `["R1", "Y2"]`; every supported card meaning is present, including empty
lists. Focus alternatives retain complete stable-card and seat/slot references.
The terminal and live consumers derive all convention facts solely from this
snapshot, including the observer evidence described below; terminal action rows
remain legal-only. Serialized reports do not duplicate the derived
`beliefs`, `actions`, `authority_hands`, or `game_state_rows` views.

Legal clue action records additionally retain one optional `meaning_identities`
object with nonempty `immediate_play`, `delayed_play`, `five_save`, `two_save`,
and `critical_save` sets. Missing entries mean empty sets; the object is absent
when all sets are empty and for illegal or non-clue actions. These masks come
from the same accepted analysis, filtered to active actor interpretations, and
also supply the existing meaning Booleans. Terminal parentheses render those
canonical sets, keeping immediate and delayed Plays distinct. No combined Play
set, formatted string, tick, or Route internal is added to JSON. Training's
narrow result and classification pipeline remain unchanged.

Run and display context, timings, state size, and Capacity Overflow remain
outside the semantic snapshot. Training's narrow interfaces are unchanged.

Conditional Finesse is a structured profiler annotation from the shared
response projection. It preserves a possible identity together with the Stable
Card ID whose nonresponse would establish the obligation. The terminal displays
the condition inline, such as
`Conditional Finesse: W1 if Donald does not play card 3`;
established owner meanings retain the `Finesse` label. The live viewer excludes
conditional records before collecting candidate identities or selecting a
marker. A card with only conditional evidence receives an explicit empty note,
clearing any obsolete marker, while independent established meanings remain
visible. Established owner finesses retain the existing marker and identity
notation, including while waiting for a prerequisite to become playable.
When a real semantic transition establishes a conditional finesse, the existing
snapshot-to-note path automatically supplies `Finesse` and the live marker;
presentation adds no promotion state or inference. Both consumers use shared
host-side presentation records that retain each identity's associated condition.
The annotation resolves the card number and player name from the referenced card's current hand
position and the report's seat mapping. Real transitions resolve conditions
from their original card references before removal; presentation must never
substitute an absent reference with Card 0, Card -1, or a replacement draw.

The canonical card's `conditions` list retains `meaning: finesse`, explicit
`identities`, and a `condition` object containing `kind: non_response`,
`card_id`, `seat`, and `hand_slot`. Projection and deduplication preserve each
identity/condition association across observer variants. Independently unioned
identity masks and blocker IDs cannot represent this meaning. The conditional
annotation does not establish unconditional identity knowledge, readiness, or a
required response: those existing canonical semantic fields remain unchanged.
Multiple displayed alternatives retain their separate
identity/condition associations.

Each canonical snapshot card may additionally contain a nonempty
`observed_finesse` identity list, for example
`{"card_id": 19, "observed_finesse": ["W1"]}`. The enclosing snapshot identifies
the observer; the card supplies its stable identity and current seat and hand
slot. A missing field means an empty observation set. Every nonempty observation
is recorded, including when the owner already has an established finesse. The
optional field belongs to the canonical snapshot schema and retains the existing
observer Finesse label and compact-note format.

Game capture records this same canonical snapshot, and the approved-game
verifier compares it in full. Observation evidence is not published in a
separate report field or supplied separately to presentation consumers. The
HSM computes results upstream; its fast execution paths do not serialize or
deserialize JSON. Retaining waiting observations may change `observed_finesse`
and the resulting `note_identities`; underlying knowledge, readiness and action
verdicts stay identical. Neither approved fixtures nor the verifier are changed
to hide those differences.

Boundary inspection retains visible Finesse interpretations from accepted,
compatible, evidence-qualified original routes. Each pending, nonretired
Finesse stage must have exactly one compatible visible candidate. A visible
focus counts when checking uniqueness but never receives a blind Finesse
annotation. Original stable IDs, enabled candidates and response cursors remain
authoritative. A matching visible card without a retained connection is
insufficient, and a replacement draw cannot inherit that connection.

The static inspection profile unions these visible interpretations without
requiring immediate playability, completed prerequisites or agreement across
every focus alternative. It does not turn them into supplier certificates.
The default source-proof profile retains its existing hidden-deferral checks,
agreement requirement and Save-counterexample veto. Inference continues to use
only that strict profile. Existing scope recovery and completeness reporting
also apply to the inspection result.

The original boundary projection supplies observations through the existing
profiler call. Inspection reuses the original window arrays and clue traversal,
and skips the strict hidden-deferral blocker calculation. It adds no retained
state, solver, traversal or asymptotic time or workspace cost. Its annotations
do not transfer knowledge to a modeled owner, impose a response, narrow hidden
cards, or change readiness. Ordinary and selected-action classification retain
their existing source-proof profile. Existing prospective clue resolution
continues to supply gotten status, focus, Good Touch, minimum value, and
connector reuse through its shared clue context; an annotation does not replace
that context.

In the seed-14 White connection, Cathy keeps W2/W3 for her clued card while
Alice's visible W2 receives the existing observer Finesse annotation and W2
note. Both survive Cathy postponing her W1. Alice's response still waits for
the existing prerequisite and readiness checks to permit W2.

ADR 0027's deferred-finesse establishment is a real selected-transition rule,
not an observation-label promotion. When the owner supplies the connection's
established prerequisite and bounded observer-safe evidence establishes the
remaining original supplier, ordinary retained routes express the owner's
known obligation. The canonical card then carries its existing `finesse` and
stage-gated readiness meanings. Gotten status, clue planning, and action
verdicts consume that same route-derived knowledge. No new snapshot field,
display category, JSON round-trip, or presentation inference is introduced;
genuinely conditional connections retain their existing representation.

Both presentation consumers read observations from the canonical card through
the shared adapter. The terminal labels the selected observer's
evidence separately, allowing both lines on the same card:

```text
Finesse (Donald’s observation): W1
Conditional Finesse: W1 if Donald does not play card 3
```

An established owner finesse or a retained visible observer finesse
qualifies for the live finesse marker. The example therefore supplies `[f][p1]`
in Donald's notebook, preserving white-to-purple notation and known-trash
precedence. A condition alone remains insufficient. The bridge targets the
report's observer notebook and sends an explicit empty note when no eligible
evidence remains, even if a conditional record survives. Observations follow
their original card through hand movement, disappear with their supporting
connection, and never transfer to replacement draws. Neither renderer nor
bridge infers observations or maintains promotion state.

Conditional and observed finesses add no identity-only CardNoteKind channel, stored note
string, ownership enumeration, or public training mask. The same bounded
response facts distinguish conditional meaning, established obligation, and
required response across semantic consumers. The Conditional Finesse logic uses
fixed array operations without new loops or search; existing update and
matching loops remain.

Conditional established Play and response evidence come from ADR 0032's shared
bounded reductions. There is no exception permitting products of Clue Group
alternatives; the profiler consumes those results without another evaluation
or presentation-specific solve.

This amendment does not permit replay-and-solve history, hypothetical
candidate states or transitions, global MCVP enforcement, hidden-card world search, a
second semantic implementation, a second semantic evaluation, or rich training
outputs.
Capacity overflow remains explicit operational evidence and cannot be turned
into a semantic classification.
