---
status: accepted
amends:
  - "0025"
---

# Profiler Retains Forward Explanation Evidence

ADR 0025 replaced replay-and-solve with one bounded forward classifier and
specified a masks-only Boundary Catalogue Inspection result. That wording was
too restrictive for the installed profiler: the classifier already computes
rule and meaning facts needed to explain its final masks, but the original
projection discarded them.

Boundary Catalogue Inspection may use a profiler-only rich projection of the
same `_classify_action_matrix` call. The projection retains bounded current
facts used by that call: per-rule Follow and Violation masks; discard targets
and checks; response rows; clue focus, routes, checks, and focused meanings;
and capacity-overflow evidence. Current persistent meaning masks may also be
projected into reader-facing card-belief labels. These are forward-HSM facts,
not claims of parity with the archived exact solver.

The narrow interfaces remain unchanged. `evaluate_actions` still returns only
`HSMClassification`, and `step_selected` still returns only `HSMUpdate` plus
the next bounded state. Training cannot request, carry, or receive profiler
evidence. The profiler projection invokes `_classify_action_matrix` exactly
once and cannot rerun semantic evaluation for presentation.

Clue evidence includes a private Minimum Value Boolean independent of final
Follow. Both human and JSON reports expose that same universally reduced value
in every game phase. The classifier's Early Game gate consumes the same value;
presentation adds no second calculation or public classification mask.

Discard details expose independent Known Trash and Chop targets, followed by
Checks rather than Priority. The displayed Early Game flag is the candidate's
`early_game_blocked` value: true means the opening rule blocks this discard.
It is not the per-game `early_game_active` phase. Known-Trash discards are
exempt from that check even when an unclued Trash discard ends the phase.
Targets and checks are retained from the calculation that determines Follow.

Blocked Finesse and Blocked Save are informational metrics only. The former
describes an available Finesse response; the latter describes an available
Save Principle clue to another player, not a Save note on the discarded card.
Neither metric feeds discard classification or its eligible alternatives.
Prompt and Finesse plays and Save Principle clues are excluded from those
alternatives even when another meaning also applies to the same action.

This amendment does not permit replay-and-solve history, hypothetical
candidate states or transitions, global MCVP enforcement, exact search, a
second semantic implementation, a second semantic evaluation, or rich training
outputs.
Capacity overflow remains explicit operational evidence and cannot be turned
into a semantic classification.
