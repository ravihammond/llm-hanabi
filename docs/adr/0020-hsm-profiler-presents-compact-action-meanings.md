---
status: accepted
amends: 0016
amended_by:
  - 0021
  - 0022
---

# HSM Profiler Presents Compact Action Meanings

ADR 0021 supersedes this record's one-based card coordinates, combined clue
detail row, `Veto` label, and card-identity coloring inside explanations. Its
complete action ordering, header classifications, and same-run projection
remain in force.

ADR 0022 supersedes this record's header-only presentation of illegal actions.

This decision changes only the completed profiler's `ACTIONS` section. `RUN
CONTEXT`, `GAME STATE`, `HSM CARD BELIEFS`, and `TECHNICAL APPENDIX` retain
their existing contracts.

`ACTIONS` repeats only the current actor's name. Its complete Canonical Action
catalogue orders discards before plays and then colour and rank clues grouped
by recipient. Card positions are one-based display coordinates. Headers use
`Discard card X (ID)`, `Play card X (ID)`, and `Clue Value to Name (ID)`.
Illegal actions remain header-only. A legal header alone owns the final
hierarchy-resolved `✓ FOLLOWS` or `✗ VIOLATES` classification; no suffix is
invented when neither Boolean is established.

Each legal action exposes only fixed action-local Boolean meanings. A detail
`✓` means that meaning or rule-follow check is established, while `✗` means it
is not established; a detail cross is not independently a convention
violation.

- A discard has `Target` values for Known trash and Chop from HSM Semantic
  Evidence, followed by `Checks` values for Trash before chop and Early Game
  from their rule-follow masks.
- A play has one `Responses` row containing Play, Prompt, and Finesse from
  their rule-follow masks.
- A clue has a `Focus` row containing Play, 5 Save, 2 Save, and Critical Save
  from the focused-meaning mask, followed by a `Veto` row containing Good
  Touch and Save Principle from their rule-follow masks. MCVP is appended only
  when its enabled rule can affect the action.

Same-run fixed-shape telemetry retains the compiler's action-indexed selected
clue HSM Hand Slot. The profiler does not perform a second semantic
calculation. For a legal clue, the renderer combines its recipient and focus
slot with the already materialized authority-hand Physical Truth Overlay to
show the one-based card position and parenthesized Physical Card Identity.
The overlay remains display-only and does not alter HSM meaning.

Detail values remain comma-separated. Terminal layout wraps plain rows before
styling and indents continuation content two spaces beyond the row's existing
indentation. Interactive output colours every tick green and every cross red,
colour-clue words in their corresponding colours, and rank-clue values white.
Existing card-shorthand styling continues to colour parenthesized Physical
Card Identities. Redirected and no-colour output retains every literal word
and glyph.
