# Retained coverage from trusted discards

This is the first implemented inference fragment, not the complete Ticket 4
predicate or final representation proof. The Alice/Bob production selected test
is green. Visible competing suppliers and alternative Known Trash/Chop reasons
preserve ambiguity in production tests. The separate
[discard-order equality operator](hgroup-ticket4-discard-equality.md) now uses
the same records and solver. General actor elimination, cross-identity
exclusions, and conditional Route inference remain open.

## Necessary condition

An originally following non-Chop discard must be known discardable under the
existing rules. If its pre-action public literal identity is singleton `j`,
and `j` is publicly live, another independent positive source must supply `j`.
An observer with no visible satisfying source learns that at least one of their
original hidden positive candidates has identity `j`.

The first fragment requires all applicable direct records to have full shared
observer membership, no active prerequisite-bearing Routes, nonempty actor
knowledge, actor guards adding nothing beyond raw public literal knowledge,
and no prior retained clause constraining the actor. A source-free receiver
assignment is then an actor-compatible absence counterexample. Coverage is
necessary, without being a complete sufficient discard predicate.

Source candidates come from the original target-omitted direct ledger: strong
promises and raw positive Good Touch intersected with local identity masks.
Displayed useful-only notes do not supply the premise. Visible alternatives
are checked through each receiving observer's safe view, explicitly excluding
that observer's own hidden hand. A visible satisfying source makes the clause
vacuous; an unsatisfied empty source set remains a contradiction.

Only original accepted Follow without Violation/overflow authorizes insertion.
The public reveal checks consistency with the original literal singleton; it
does not manufacture pre-action actor knowledge. Original verdicts are frozen.

## Representation and shared queries

`HSMState.relation_words` holds two uint32 words per clause: fifty source Stable
Card bits, five identity bits, three observer bits, and a coverage tag. Zero tag
means unused. All original sources of an observer's clause belong to that
observer's hand, regardless of later slot movement.

A physical card leaves a hand at most once and can teach the other `P - 1`
observers one coverage clause. Direct indexing therefore needs exactly
`50 * (P - 1)` possible records for this operator, without arbitrary pruning.
The array adds 400/800/1,200/1,600 bytes for two/three/four/five players. This
does not bound the complete future action predicate or additional operators.

Each clause restricts its identity's occurrence subsets to those intersecting
the original source positions. The temporary factors are reconstructed once
per grouped frame and intersected with every complete Route-choice factor
before the existing joint solver. Ordinary, target-omitted, promoted useful-copy,
and positive-absence calculations retain the same relationship. There is no
second solver or persistent dense factor bank. The clause adds no positive
promise, Prompt, Finesse, or readiness.

The shared query cache compares the clause bank. Relation-only self frames
enter joint repair even without pending Routes. Restricted recipient and actor
queries use the same observer-scoped clause membership. This last gate needed
a separate correction: ordinary marginal repair could otherwise admit an
assignment excluding the required identity from every original OR supplier.

The production clue test first reproduced that failure after Alice's trusted
discard: both of Bob's cards remained R2/G2, but his rank-three clue to Alice
lost delayed R3 despite his collectively guaranteed R2 supplier. After adding
retained clauses to the common restricted-query gate, the same test passes
without narrowing either marginal. Both cards are independently playable on
public R1/G1; their relationship supplies the stronger collective identity
guarantee. This does not equate mere play permission with connector certainty.
Logs: `/private/tmp/hgroup-ticket4-discard-or-connection-red.log` and
`/private/tmp/hgroup-ticket4-discard-or-connection-green.log`.

## Lifecycle, failure, and evidence

Before hand compaction, revealing `j` on an original source satisfies and removes
the clause. Revealing another identity removes only that disjunct. Replacement
draws have fresh Stable Card IDs and never enter the old source set. Clauses
belong to the observer across their interpretations and survive variant splits.

Insertion uses whole-game semantic rollback for shortened storage or conflicting
records. Public removal still conditions old clauses after rollback. The
zero-length synthetic bank edge requires a focused regression under 4.20.

The production selected test
`test_trusted_discard_identifies_saved_two_without_creating_prompt` first failed
with Bob's Save mask still `{R2,G2}`. It now passes: Bob learns R2, Good Touch and
compact notes become R2, duplication clears, and Prompt/Finesse/readiness remain
absent. Alice's original Follow and clear overflow are unchanged. Logs:
`/private/tmp/hgroup-ticket4-discard-current-red.log` and
`/private/tmp/hgroup-ticket4-discard-first-green.log`.

The multiple-supplier production cases preserve both R2/G2 marginals, use their
joint R2 guarantee for a later connection, and resolve the original OR after a
real G2 play. The remaining saved card becomes R2 and the draw inherits no role.
A separate matching-source test plays the actual R2: the clause is satisfied,
the remaining supplier correctly becomes G2 after physical R2 exhaustion, and
its new draw again inherits no evidence. Both reveal outcomes pass through real
selected advancement. Logs: `/private/tmp/hgroup-ticket4-discard-three-cases.log`
and `/private/tmp/hgroup-ticket4-satisfied-discard-clause.log`.

Alternative explanations, repeated actions, and rollback need further production
tests. Full resources, profiling, batching, and the complete bounded actor
predicate remain unfinished.
