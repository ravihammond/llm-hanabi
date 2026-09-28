---
status: accepted
amends:
  - "0025"
amended_by:
  - "0028"
---

# HSM Retains Bounded Observer Variants

The forward HSM uses one central safe projection over raw authority buffers.
Semantic modules receive only observer-relative candidate identities, literal
self-knowledge, current meanings, and public game facts.

Unresolved relationships are retained as at most 32 symbolic outer-observer
variants. Each variant stores an outer seat and a conjunction of hand identity
masks subject to exact copy-count and Hall feasibility. Early Game is instead
one public `early_game_active` bit per game, broadcast into transient safe
projections. It is not copied, compared, split, merged, or pruned with variants.
The HSM retains neither complete worlds nor replay history.

An accepted discard ends Early Game when the discarded card had no positive
literal clue before removal. This includes known-Trash and non-chop discards,
regardless of convention classification. A clued-card discard does not end
the phase, and reset restores it. This public lifecycle update survives
semantic allocation failure; it does not depend on surviving variants or
propagate any player's private knowledge.

Good Touch facts and Routes are stored once and tagged with `uint32` variant
membership. Sources are removed. Current Play, Save, Prompt, and Finesse
meanings are derived from compact Routes, so the runtime retains one semantic
level rather than duplicated provenance and meaning tables.

Connection prerequisites distinguish established Play dependencies from new
Prompt and Finesse obligations. Established Play depends on the modeled
owner's knowledge before the clue, not the giver's physical-card view, and
creates no Prompt minimum. One transient projection separates retained
meanings from actionable responses. Waiting stages and candidates can retain
meaning without being ready. A ready Prompt permits its play without blocking
other actions. Choosing another action defers surviving Prompt connections;
completion or contradictory evidence can still retire them. Only a required
Finesse blocks competing actions, scoped to the acting player. Choosing a Prompt
before a Finesse when interpreting a connection, and the order of Prompt
candidates, remain unchanged. Following Prompt and Finesse responses contribute
to Actions Available under ADR 0025, as do following clues meeting
Minimum Value, including Save Principle clues.
Successful intermediate dependencies advance the Route rather than completing
its focus. This adds no persistent state or public note kind.

A successful established Play prerequisite can establish its owner's deferred
finesse on a different original card. The original, observer-safe complete
explanations must agree on that owner's unique visible supplier; an earlier
unresolved blocker, competing visible supplier, unsupported connection, or
incomplete proof prevents establishment. A later hypothetical supplier in the
observer's hidden hand does not prevent this inference: the convention assumes
the owner knows the established deferred obligation. The finesse must have
been unready before the prerequisite play. Failed or unrelated plays, and a
prerequisite supplied by another owner, do not establish it.

The real transition narrows the existing original response window for only
the proven observer memberships. Stable card references, other prerequisites,
unrelated alternatives, and candidate positions remain intact. Ordinary
promise compilation then establishes the finesse, readiness, gotten status,
and reusable supplier evidence; neither presentation nor a separate belief
path promotes it. Refinement shares the existing atomic allocation and
overflow rollback and adds no persistent history or state fields.

Clue planning can reuse a conditional response when giving the clue passes the
actor's current response opportunity and leaves exactly one supported supplier
in the complete original window. Planning and real advancement share the same
opportunity predicate. Stable card references, observer membership, owner-safe
support, and other remaining candidates are preserved. A future prerequisite
cannot lose its opportunity early, and recipient self-fallback remains Play.

One compact, temporary clue context carries these resolved finesse identities
and remaining conditional identities in current hand order. Focus, gotten
status, Good Touch, Minimum Value, and established connector checks consume
the same clue-only projection.
During candidate inspection, resolved records cease to exclude independent
connector reuse only in this projection; stored paired records remain unchanged.
After a real selected transition resolves responses, checks support, and handles
overflow rollback, fully completed connections retain their focus, final meaning,
clue group, and observer membership with empty prerequisites and a reset cursor.
Partially completed chains retain their pending stages. Cleanup precedes variant
merging and adds no persistent history or state fields.
The projection reuses the existing assignment bank; it performs no hypothetical
transition or additional matching solve. Original boundary notes, readiness,
required responses, play/discard classification, and real lifecycle advancement
remain authoritative. Evaluating a clue creates no persistent obligation.

Candidate classification reduces per-variant evidence with universal Follow
and any established Violation. A selected transition advances public facts and
existing lifecycle state regardless of classification, but creates new
convention facts only for an outer observer whose variants all Follow.

Variant, fact, and Route allocation is atomic. If an exact distinction cannot
fit, the lane records sticky Capacity Overflow, returns `False/False`, and
commits no partial convention interpretation. Terminal reset clears overflow.
