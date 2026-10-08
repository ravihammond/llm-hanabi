# Ticket 4.03: shared discard rule composition

The [master checklist](hgroup-tickets-4-5-checklist.md) requires strict numeric
completion order. This work stays within 4.03. It centralizes the executable
discard rule, without claiming complete actor-relative inference or advancing
4.04–4.56.

## Exact rule and its inputs

For a fixed observer possibility X, let H mean nonempty compatible actor
knowledge. Let K[s] mean that occupied actor slot s is known discardable across
that knowledge. Trash and Duplicated can justify different supported identities
of the same card. Each earlier slot's failure to be known discardable can have
a different counterexample; no common counterexample is required.

For an authority-legal occupied discard d, positional Chop c, established
required Finesse F, public Early Game E, and qualifying alternative availability A:

```text
known_choice = K[d] AND every earlier occupied s has NOT K[s]
chop_choice  = (d = c) AND every occupied s has NOT K[s]
follows      = H AND NOT F AND
               (known_choice OR (chop_choice AND NOT (E AND A)))
```

A names one qualifying play or clue established across actor interpretations.
Different interpretations merely having different alternatives does not suffice.
Authority legality, active actor interpretations and capacity handling remain
external gates. Empty actor knowledge and overflow cannot establish Follow.

## One production calculation

`discard_semantics.discard_facts` retains the existing whole-hand lowest-slot
calculation and literal positional Chop. `discard_rule_facts` composes:

| Result | Calculation |
|---|---|
| Follow evidence | Known discardable target OR Chop |
| Discard-order violation | NOT existing lowest-slot/Chop priority |
| Alternative evidence needed | Chop AND NOT known discardable AND Early Game |
| Early Game violation | Alternative evidence needed AND qualifying alternative available |

The same helper serves `semantic_model._variant_rules`,
`_needs_discard_alternatives`, and `_apply_early_game_check`. The first caller
supplies false opening inputs because availability is calculated afterward.
The last caller supplies the resulting availability. No action is reinterpreted
by a second classifier.

Required Finesse remains an authoritative veto in `_response_rule_bits`, and
`rule_hierarchy.reduce_hierarchy` retains violation precedence. A ready Prompt
alone supplies no discard veto. Known-discardable Chop is exempt from the opening
restriction. Existing action-kind, legality, active-row and overflow gates stay
at their original callers.

The helper performs only fixed elementwise Boolean operations. It creates no
worlds, retained records, search, callbacks, or test-specific runtime path.
This local fact does not establish the work bound of its input calculations.

## Acceptance boundary and subsequent obligations

The actual-actor classifier still broadcasts established discard facts into
observer rows. The inference producer still implements only restricted proved
fragments. This change does not close the mixed Trash/G2/B2 actor-knowledge RED
or prove an exact bounded representation for its general predicate. Criterion
4.03 concerns the complete shared discard rule; 4.04 must calculate its H, K, F
and A inputs for observer-relative compatible actor knowledge. Criteria 4.05–4.07
must establish representation, closure and bounds. An independent source audit
found no further missing discard reason or caller condition after the correction
below. The focused tests, required verification review and size check are now
complete, establishing 4.03. None of the subsequent obligations is discharged
by closing this rule-composition criterion; the next work is strictly 4.04.

## Validation of the extraction checkpoint

This is a behavior-preserving extraction, not a new behavior RED/GREEN claim.
Existing public classifier tests cover known-discardable Chop, required Finesse
and Prompt in both phases, valuable Save/Play alternatives, and illegal discards.
The before/after logs are `/private/tmp/hgroup-ticket4-discard-rules-before.log`
and `/private/tmp/hgroup-ticket4-discard-rules-after.log`. All 12 selected cases
passed before and after the extraction. Independent source review also confirmed
equivalent gating and broadcasting in all three callers. The fixed-baseline size
check passed for 182 final-tree files; `git diff --check` passed.

The mandatory protected verifier completed with exit 1: zero games passed,
four failed, 8,803 differences and zero replay errors. Its full report is
`/private/tmp/hgroup-ticket4-discard-rules-verifier.log`. All 17,160 substantive
lines match the preceding unary-actor report, with SHA-256
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.

Fresh evidence audits preserve all 169 selected Follow/Violation verdicts and
individually classify every difference: 6,884 schema fields, 1,845 category
partitions, 17 saved-witness corrections, 14 other fields, 31 side warnings and
12 Minimum Value changes. All 3,442 category contexts were rechecked against
public facts. All 45 saved assignments across 23 choices and all 43 side/value
contexts were revalidated. Saved assignments validate captured constraints, not
the unfinished actor compiler. Report equality is a crosscheck, not blanket
semantic acceptance; the protected run still fails its clean-pass requirement.
An independent agent repeated the complete semantic audit and source review;
its record is `/private/tmp/hgroup-ticket4-discard-rules-agent-review.md`.
No memory/speed measurements or optimization were performed.

## Complete reasons for one qualifying alternative

The production test `test_discard_alternative_reasons.py` confirmed an Early
Game failure. Alice's blue-clued card has two active knowledge interpretations:
one knows B1, and one retains B1/B3 with a ready B1 Prompt beside an independent
Save alternative. With no clue tokens and no other established plays, playing
this same card has an ordinary reason in the first interpretation and a Prompt
reason in the second. The complete physical deck and projected support/readiness
premises are checked before classification. This is controlled stored-Route
grammar, not a claim that this precise state was replayed from a native history.

Before the correction, querying `[Chop, play]` returned Follow `[true, false]`.
The required result is `[false, true]`: one fixed play is justified throughout
the actor's knowledge, so Early Game blocks Chop. The RED log is
`/private/tmp/hgroup-ticket4-mixed-alternative-red.log`.

`semantic_model._reduce_variants` now resolves hierarchy and exceptions within
each interpretation, then establishes Follow across actor interpretations:

```text
Follow = has_actor AND every active interpretation has
         (some Follow reason AND no unexcused violation)
Violation = some active interpretation has an unexcused violation
```

Reordering the two OR reductions leaves Violation unchanged. The nonempty actor
guard and final overflow suppression also remain unchanged. Existing per-rule
diagnostics still report whether that particular rule holds universally; their
OR need not equal overall Follow when the legitimate reason differs by view.
No observer worlds, search, or retained state were added.

The original production case now passes, recorded in
`/private/tmp/hgroup-ticket4-mixed-alternative-green.log`. All three same-file
cases pass, including different action IDs and the real selected discard, in
`/private/tmp/hgroup-ticket4-mixed-alternative-controls.log`. The control uses two
physical B1 cards: one interpretation knows slot three playable, and the other
Prompts slot four. No one action is established, so Chop remains available.
All 12 existing discard-rule regression cases also pass in
`/private/tmp/hgroup-ticket4-mixed-alternative-regression.log`. The fixed-baseline
size check passes for 183 final-tree files. The new protected run completed:
`/private/tmp/hgroup-ticket4-mixed-alternative-verifier.log` exits 1 with 8,803
differences and zero replay errors. All 17,160 substantive lines match the
extraction checkpoint, including its report SHA-256. Fresh root and independent
audits rechecked every difference class and its individual saved evidence,
including all 169 selected verdicts, 3,442 card contexts, 45 assignments, 43
side/value contexts and 14 other fields. No new unexplained change was found.
The independent review is
`/private/tmp/hgroup-ticket4-mixed-alternative-agent-review.md`.

This establishes the shared predicate correction and its regression evidence,
not a clean protected-verifier pass or complete Ticket 4. The later clean-pass,
actor-calculation, representation, closure and resource obligations remain open.
