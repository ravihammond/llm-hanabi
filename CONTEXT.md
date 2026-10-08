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
An identity positively inferred through Good Touch that remains useful. Duplicated identities are excluded from this category even when the underlying identity inference remains supported.

**Good Touch play**:
A play justified by a nonempty Good Touch identity set whose members are all immediately playable. Duplicated alternatives do not veto this permission, which remains subject to established action priorities.

**Independent identity guarantee**:
Evidence that a required identity holds across the relevant convention-supported possibilities. A giver relying on their own hidden card as a connector needs this guarantee for the required identity; permission to play that card alone is insufficient.

**Trusted action**:
An action classified as following conventions from the actor's pre-action knowledge, before deductions from observing that action. Violating or unclassified actions still reveal public facts but supply no new evidence based on presumed convention compliance.

**Inference from actions**:
Identity information an observer deduces about their own hidden cards from convention-compatible explanations of another player's trusted action. It can narrow possibilities or establish conditional relationships without transferring a Prompt to another card.

**Bounded propagation**:
Four fixed passes apply proved consequences of retained relationships and
necessary connection conditions. Unresolved alternatives remain possible;
local consistency does not certify complete joint compatibility. The original
action verdict is frozen before learning. A full relationship bank skips the
new optional inference atomically while preserving prior evidence.

**Duplicated identity**:
An identity currently redundant because another independently supported copy is available. Duplication removes the identity from Good Touch without erasing supported identity information or other retained meanings, regardless of which convention supplied the information.
_Avoid_: Trash

**Trash identity**:
An identity permanently unusable because its rank has already been played or an unplayed prerequisite has no remaining copies. Successfully playing one copy makes any remaining copy Trash rather than useful again.
_Avoid_: Duplicated identity

**Known-discardable card**:
A card established as expendable through Trash, Duplicated, or both. Being expendable does not place every such card in the same discard-priority order.

**Duplicate discard**:
A discard justified by established duplication, available independently of ordinary Trash-before-Chop priority. There is no ordering among duplicate discards, and their availability does not block an otherwise permitted ordinary Trash or Chop discard.

**Ordinary discard priority**:
The existing preference for known Trash before Chop, including the existing ordering among ordinary Trash cards. Duplicate discard options do not compete in this priority order.

**Required finesse**:
A convention obligation to play a finesse card that takes priority over other otherwise permitted actions. A duplicated card being expendable does not release this obligation.

**Save Principle exception**:
Permission for an otherwise valid protective clue to touch Duplicated or Trash side cards. A foreseeable misplay from the receiver's Good Touch assumption does not by itself revoke this exception.

**Compact card note**:
A concise description that prioritizes legitimate Good Touch identities and preserves independently established Finesse notes. A Duplicated fallback requires a positive literal clue and nonempty retained knowledge containing only Duplicated or Trash possibilities. A Trash fallback requires all retained possibilities to be permanently useless. Diagnostic possibilities alone and negative clue information cannot create these identity notes; excluded identities never return through a fallback. Selecting note identities does not alter Play, Prompt, or Finesse obligations.
_Avoid_: Complete diagnostic record

**Diagnostic identity category**:
A classification of grounded identities that may include identities excluded by convention inference. Profiler categories retain this broader scope even when a compact card note contains fewer identities.
_Avoid_: Compact card note
