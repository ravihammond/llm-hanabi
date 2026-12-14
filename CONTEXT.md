# Hanabi Convention Reasoning

Hanabi convention reasoning describes what each player can infer about cards and which actions follow H-Group conventions.

## Language

**Grounded identity**:
An identity consistent with literal clues, public facts, and physical copy counts, before convention inferences are applied.
_Avoid_: Convention-supported identity

**Convention-supported identity**:
An identity that remains possible for the modeled player after literal knowledge and accepted convention inferences. A still-supported convention inference continues to exclude identities even when the card becomes duplicated.
_Avoid_: Actual identity

**Good Touch identity**:
An identity in the modeled owner's supported receiver beliefs or factual positive evidence that is neither Trash nor Duplicated. Current usefulness can change without rewriting the original interpretation. Good Touch alone does not establish a physical identity or a mandatory useful-copy guarantee.

A [Good Touch clue](docs/h-group/good-touch-principle.md#what-counts-as-trash)
can reveal expendable side cards when its unambiguous Play or Save focus
accounts for the last useful identity of the entire colour or rank.
Already played or permanently blocked identities and independently guaranteed
copies leave no further useful play. For example, if only G2 remains useful
among Twos, a Two clue focusing G2 can reveal a dead side already known
to be non-green. An uncertain B2 promise cannot establish that G2 is last.
The [side-card rule](docs/adr/0032-hsm-uses-a-small-jax-convention-tracker.md#touch-and-save-rules)
preserves the distinction between Trash and Duplicated identities.

**Receiver touch belief**:
The modeled recipient's interpretation of a positive clue, retained separately from factual acceptance, physical restrictions and useful-copy guarantees. A game-legal convention violation can leave a mistaken interpretation. Equivalent side cards with equivalent receiver evidence receive equivalent beliefs, even when an observer sees different actual identities. Independent side beliefs survive a focus correction; named focus beliefs depend on the surviving original meaning. Beliefs contribute to ordinary Good Touch, compact notes and owner action reasoning; they do not enter physical matching or certify hidden suppliers.

A surviving replacement focus interpretation supplies its current Five, Two and
Critical Save meanings in the shared decision view. Earlier factual Save evidence
remains recorded, but does not add superseded Save roles to that interpretation.
If the replacement is absent or withdrawn, the factual Save roles remain
available. Genuine Play/Save ambiguity in the replacement and independent
connecting duties retain their own meanings.

**Perceived reservation**:
A useful identity unanimously promised by a surviving receiver focus. It can make an original side card redundant in that owner's decisions without establishing an actual supplier. Literal correction releases the reservation while preserving the independent side belief. Contradictory promises withdraw their dependent reservations; unsupported connections create no speculative duty. Ordinary identity uncertainty remains an identity set rather than an incomplete calculation.

For an accepted clue, every compatible interpretation may account for the same
identity at different positions: a lower focus or a higher focus's prerequisite.
That shared reservation excludes the identity from the original side's current
Good Touch. It neither removes Grounded possibilities nor supplies independent
duplication evidence. Independent touch history and current named roles survive;
the exclusion ends when the supporting current obligation disappears.

**Good Touch play**:
A play justified by a nonempty Good Touch identity set whose members are all immediately playable. Duplicated alternatives and another card's ready Finesse do not veto this permission.

**Prompt ambiguity exception**:
A receiver may set aside supported waiting Prompt interpretations when deciding
whether to play the held clue focus. Using the acting player's information,
every remaining Play interpretation must pass the existing readiness checks,
including its prerequisites and response window. At least one must remain;
any surviving Save blocks this exception. It applies before or after the prompted
player's opportunity to respond, including while another card has a ready Finesse.
A qualifying play has `violations=False` and `follows=True`, with normal trusted
learning and Early Game alternative checks. Permission itself neither removes
the Prompt interpretation nor identifies the card. The Prompt remains optional,
and public reveals and original-card departures still update normally.
Later independent evidence may still resolve that ambiguity and change permission.

**Conditional Finesse fallback**:
A conditional Finesse retains passed suppliers for identity reasoning only when
its original window contains the original focus as an enabled candidate. This
structural fallback survives a later literal clue excluding the lower identity;
explicitly disabling that original candidate removes the exception. Other
conditional windows use the response cursor for identity reasoning too.
A qualifying window can retain the higher focus identity while a passed original
supplier remains present and compatible. A ready lower focus reading can permit
its play beside a waiting higher conditional Finesse only when both share the original
connection geometry, current stage and required identity. Saves and unrelated
waiting meanings still block this exception. A later trusted response by the same
original supplier can confirm the higher reading under the existing unique-clue
and independent-ordinary-play checks. Replacement cards inherit no response.

**Outside Prompt prerequisite**:
An earlier card in an ordered Prompt may wait for an independently established
ordinary Play in another colour. The helper must have ordinary permission now,
or have its complete supported identity set covered by existing ordinary Play
meanings, together with an independent guarantee of the matching identity.
The incoming clue cannot supply its own justification. A delayed helper keeps
its earlier prerequisites in its original record; borrowing it neither copies
that chain nor makes its future plays actual public progress.
Use a conservative rank-word check during existing inference: every lower rank
must be publicly played or covered by another captured independent original.
Do not reconstruct or re-evaluate the helper's old connection. A delayed chain
without those individual certificates receives no outside-wait permission.
Losing a necessary certificate withdraws the dependent reading without identifying
another card by elimination. Once the actual matching Prompt prerequisite
plays, its incidental outside wait no longer blocks that reading. Independent
ordinary plays remain available throughout.

**Rejected clue fallback**:
A game-legal convention violation always supplies its positive and negative
literal information. Coherent receiver interpretations survive. When no meaning
survives, retain independent knowledge and use already-computed Grounded wherever
withdrawn assumptions supplied the restrictions. Continue ordinary Trash,
Duplicated and usefulness classification without inventing a duty or making
action decisions incomplete. Physical inconsistency and capacity failures remain
operational errors.

**Possible receiver Play interpretation**:
A compatible reading admitted by the bounded convention rules in the modeled
receiver's information scope. An observer may retain a reading that depends on
their hidden connector without identifying that card or creating a duty. When
the observed action does not establish the connecting assumptions, a new
useful-copy Prompt may occur only at the first prerequisite not already supplied
by an independently established Play. Prior useful-copy promises and named
meanings remain usable. This limits unsupported inference; it does not classify
every excluded hypothetical assignment as physically impossible.
Rejected readings still require their original connections to remain possible.
Literal corrections and wrong original departures withdraw disproved focus
meanings and their perceived reservations, while preserving independent side
beliefs and earlier obligations. A replacement card cannot repair an old
connection merely by having the required identity.

**Save precedence**:
Known Trash elsewhere in the recipient's hand does not exclude a named Save.
Save eligibility uses literal Chop; Trash-before-Chop remains a discard priority.
An eligible named Save excludes a new Prompt, Finesse or unresolved connecting
demand for the same focus identity in the same information scope. Immediate
Plays and chains using ordinary Play dependencies remain possible, including
dependencies whose identities are still conditional. Existing ordinary Play/Save
overlaps remain intact. A new Save meaning is replaced only when resolving that
Save conflict newly establishes an ordinary route through a recipient deduction,
and every prerequisite has an independent matching supplier certificate in the
relevant information scope. This is not a normalization of existing meanings.
Mere ordinary play permission preserves same-identity Play/Save uncertainty:
an unknown playable One need not match a saved Two, as in
[2 Save, Question 2](docs/h-group/2-save.md#the-2-save-question-2).
For a recipient-owned supplier, the certificate must use the recipient's
complete knowledge after the actual clue. The giver seeing its physical colour
cannot erase uncertainty in the recipient's Save interpretation.
This distinction applies to every Save class. Independent knowledge after the
actual clue may establish a matching supplier; assuming a connecting identity
cannot.
The existing role-retirement flag removes the named Save while its independent
identity evidence and absence of a supplier demand remain factual alternatives.
Provisional Save eligibility still supplies factual clue justification. A
conditional Play cannot force its hypothetical connector to exist, or erase the
saved focus when that connector is later revealed as another identity.
A Save for one identity does not erase another identity's Play interpretation or
an obligation established by an earlier clue. Excluded connections are never
admitted as retained or unresolved alternatives, so later Save retirement cannot
revive them. Save Principle protection is broader than a named Save and does not
trigger this rule.

**Ordinary Play dependency**:
A connecting card with existing ordinary permission or a compatible prior Play
or Finesse permission. These original permissions remain the default. For an
exact focus identity with an eligible named Save, the tracker can also use the
recipient's independent knowledge after the actual clue. Positive and negative
literal deductions can provide that knowledge without creating a new Prompt.
The route must keep an ordinary prefix; after a chosen recipient supplier newly
qualifies, later ordinary dependencies in other hands may complete the route.
At each prerequisite, only that colour advances through the earlier ranks;
other colours retain their current public playable ranks. The complete supported
domain or qualified Good Touch domain must be playable there. Earlier ranks are
not removed from Good Touch merely because the proposed route would complete
them. The full identity domain and actual public Trash facts remain intact.
The giver keeps original self-knowledge and existing identity-witness requirements.
Permission to play an ambiguous card does not identify it, and a proposed focus
identity or response cannot supply its own independent justification.
This uses the existing four prerequisite stages and conditioned knowledge, with
no additional solver, matching job or history traversal. Resolved meanings feed
the unchanged canonical snapshot path.

**Finesse prerequisite**:
An already selected, protected supplier window whose original knowledge,
qualified Good Touch or prior permissions establish every candidate's permission
at the required same-colour stage, with matching original identity evidence
and no selected matching original conditional on another meaning. Existing
shared-copy independence remains unchanged. This certificate supports only a new
Finesse and its matching lower reading; ordinary meanings keep their existing
classification.
Advance the certificate's same-colour frontier only through independently
established preceding stages. A missing supplier or new Prompt stops that
advancement for the rest of the connection: a proposed new Finesse cannot make
a later Prompt count as an established Play. Complete earlier named permissions
remain available while waiting. Apply the one-new-Finesse and no-mixed-Prompt
limits to the whole connection using these independent classifications.

**Forward Finesse timing**:
The response window after every recorded owner of the immediately preceding
same-colour prerequisite, or after the giver when the blind card is already
playable. The blind player must act strictly before the receiver's next turn
after every anchor. A receiver-owned prerequisite allows a full rotation; a
blind player cannot use the turn spent playing their own prerequisite.
Reduce the recorded owners to the shortest positive distance to the receiver,
then retain only candidates with a smaller distance. Focus knowledge and actual
clue literals never enlarge this window. Unsupported proposals restore ordinary
supplier geometry and cannot attach lower response windows.

**Delayed lower reading**:
A lower focus interpretation sharing an admitted higher Finesse's original
prerequisite identities, candidates and evidence, followed by its conditional
response window. The shared prefix preserves the prerequisite wait without
granting the lower reading stronger connecting evidence.

**Established connecting evidence**:
Permission for an original Play interpretation to establish its connecting
assumptions. Admission qualifies this separately from receiver compatibility.
An unqualified reading remains a counterexample to unanimous response duties,
but cannot narrow other cards, certify suppliers, or learn from nonresponse.
Public reveals and departures still refine its original candidates. Becoming
the sole surviving reading does not promote it into established evidence.

**Independent identity guarantee**:
Evidence that a required identity holds across the relevant convention-supported possibilities. Visible identity or a complete singleton domain suffices. Reducing a mixed domain to its sole non-Trash identity additionally requires an independently established useful-copy guarantee. A giver relying on their own hidden card as a connector needs this evidence; Good Touch or permission to play alone is insufficient. A compatible prior Play or Finesse alternative can remain a conditioned connection without becoming an unconditional identity guarantee. A partial Play supplier available only in the observer's hidden hand remains a hypothesis, allowing an eligible visible blind supplier to take precedence over that partial Play. An eligible ordinary Prompt retains precedence over a fresh Finesse even in the observer's hidden hand; this priority is not an independent identity guarantee. A partial Play fallback must preserve the original Prompt window when other independently useful compatible originals lack the required named permission.

**Trusted action**:
An action classified as following conventions from the actor's pre-action knowledge, before deductions from observing that action. Violating or unclassified actions still reveal public facts but supply no new evidence based on presumed convention compliance. Convention-dependent learning cannot use assumptions withdrawn in the relevant observer/actor scopes.

**Inference from actions**:
Identity information an observer deduces about their own hidden cards from convention-compatible explanations of another player's trusted action. It can narrow possibilities or establish conditional relationships without transferring a Prompt to another card.

A trusted nonordinary Finesse response can also withdraw a mistaken Prompt on
the observer's own original cards. Attribute the response to one original clue
in both the actor's records and the observer's possible explanations. Match the
original focus and prerequisite without importing the actor's hidden identity
domains. Public completion then releases that supplier assumption while keeping
the supported focus and independent evidence. An ordinary external copy, an
untrusted response or ambiguous attribution cannot perform this correction.

**Bounded propagation**:
Four fixed passes apply proved consequences of retained relationships and
necessary connection conditions. Unresolved alternatives remain possible;
local consistency does not certify complete joint compatibility. The original
action verdict is frozen before learning. A full relationship bank skips the
new optional inference atomically while preserving prior evidence.

**Scope simplification**:
Temporary withdrawal of contradictory convention assumptions from one
observer/owner calculation, replacing its support with already-computed
Grounded knowledge. Its convention promises, duties and supplier evidence are
withdrawn together; SELF simplification also covers dependent owner scopes.
Original records remain available for reconsideration at later boundaries.
Simplification uses the existing fixed passes and does not make physically
valid games unresolved. Physical-input inconsistency remains an operational
failure.

**Duplicated identity**:
An identity currently redundant because another independently supported copy is available. A permitted visible, convention-marked card can establish that copy even when its owner's useful interpretation differs from its actual identity. Physical capacity must still permit the target and independent occupants to coexist, for every target whether clued or unclued. A visible supplier cannot bypass this guard. Duplication removes the identity from Good Touch without erasing supported identity information or other retained meanings.
The sole remaining copy of an identity cannot be Duplicated against another
card: independent evidence may exclude that identity from the target, while an
unproved alternative remains physically possible. Good Touch alone is insufficient
to identify the other card.
_Avoid_: Trash

**Trash identity**:
An identity permanently unusable because its rank has already been played or an unplayed prerequisite has no remaining copies. Successfully playing one copy makes any remaining copy Trash rather than useful again.
_Avoid_: Duplicated identity

**Known-discardable card**:
A card whose remaining possibilities are Trash, Duplicated, or already accounted
for by another card's independent singleton Good Touch belief in the same hand.
This last reason applies to positively clued cards, including clues with no
surviving interpretation; untouched cards retain the physical-copy rules.
It is a receiver decision, not physical duplication: a sole Five
can remain Grounded without granting a new useful interpretation. Existing useful
beliefs on the target remain protected, so two uncertain promises cannot make
each other discardable. Being expendable does not place every such card in the
same discard-priority order.

**Duplicate discard**:
A discard justified by established duplication, available independently of ordinary Trash-before-Chop priority. There is no ordering among duplicate discards, and their availability does not block an otherwise permitted ordinary Trash or Chop discard.

**Ordinary discard priority**:
The existing preference for known Trash before Chop, including the existing ordering among ordinary Trash cards. Duplicate discard options do not compete in this priority order.

**Ready finesse**:
An established permission to play an original Finesse card now. Every ready
Finesse can Follow, including when several are ready. Other plays, clues and
discards receive their ordinary convention verdicts; Early Game still considers
the available Finesse play when judging a nonexpendable Chop discard. A card
becoming expendable does not itself erase its Finesse meaning.

Skipping the response preserves the owner's supported original interpretation,
even if the chosen action violates another rule. Other observers keep their
existing refusal reasoning. The owner's marker remains available on later turns
while the original card and supporting connection remain valid; public reveals,
departures, completed ranks and contradictory evidence still update normally.
No replacement card inherits the original response.

For a delayed Finesse, another observer may withdraw the higher interpretation
after a missed available response once its recorded ordinary prerequisites were
answered by their original candidates. This uses readiness before the action:
playing a prerequisite does not also decline the next rank. Existing response
ordering still defers that observer's refusal opportunity. The actual action
keeps its frozen ordinary verdict, and independent clues and ordinary lower
readings survive. When no interpretation remains in that observer's scope,
ordinary rejected-clue fallback applies.

The canonical snapshot retains the legacy fields `required_finesse_cards` and
`prioritized_finesse_card_id`. They report ready responses and their existing
response order; they do not impose an exclusive action choice.

**Save Principle exception**:
Permission for an otherwise valid protective clue to touch Duplicated or Trash side cards. Raw Good Touch violation evidence can coexist with a final Follow verdict; the exception does not excuse a bad focus or an unsafe connection. A ready Finesse does not veto the protective clue. A foreseeable misplay from the receiver's Good Touch assumption does not by itself revoke this exception. [ADR 0032](docs/adr/0032-hsm-uses-a-small-jax-convention-tracker.md#touch-and-save-rules) states the current rule and supersedes the conflicting introduction in the Save Principle reference.

**Compact card note**:
A concise description that prioritizes legitimate Good Touch identities, then
established owner Finesse identities or upstream observer Finesse annotations,
then an ordinary Duplicated or Trash fallback. An observer annotation retains a
uniquely visible original Finesse candidate from a compatible, qualified
interpretation, including while its prerequisites wait or the focus remains
ambiguous. Its visible identity can supply the existing note and Finesse marker;
it does not identify a hidden candidate, establish a supplier proof, or grant a
response. Finesse readiness remains a separate fact.
Ordinary fallback identities come only from nonempty retained knowledge:
Duplicated requires a positive literal clue and exclusively Duplicated/Trash
possibilities, while Trash requires exclusively permanently useless
possibilities. An eligible fallback preserves every retained identity, including
Trash; duplication or discardability alone does not narrow identity. Other
diagnostic sets and negative clues cannot create positive notes or change action
obligations. Presentation consumes the canonical snapshot without adding another
interpretation.
_Avoid_: Complete diagnostic record

**Diagnostic identity category**:
A classification of grounded identities that may include identities excluded by convention inference. Profiler categories retain this broader scope even when a compact card note contains fewer identities.
_Avoid_: Compact card note
