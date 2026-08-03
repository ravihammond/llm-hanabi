---
status: accepted
amends: 0020
amended_by: 0022
---

# HSM Profiler Exposes Play Connections and Urgent Protection

The HSM profiler's `ACTIONS` section uses zero-based HSM Hand Slots for
discard, play, and clue-focus card positions. Rank clue values remain
one-based. One blank report row separates the actor from the action catalogue.

Every legal clue has four indented explanation rows: `Focus`, `Meaning`,
`Play via`, and `Checks`. `FocusedMeaning` remains limited to Play, 5 Save,
2 Save, and Critical Save. Direct, Prompt, and Finesse describe how the Play
meaning was established and are retained as exact action-level HSM Semantic
Evidence. `PLAY_READY` supplies Direct, while `PLAY_PROMPT` and
`PLAY_FINESSE` supply the two connected interpretations. The profiler derives
these rows from the existing same-run result and performs no second semantic
calculation.

Indented `ACTIONS` explanation text is dim gray in an interactive terminal,
including parenthesized Physical Card Identities. Only detail ticks and crosses
retain green and red status colors. Action headers and their final `FOLLOWS` or
`VIOLATES` classifications retain their existing prominent styling.

Save Principle represents urgent protection. A candidate clue follows Save
Principle exactly when it is authority-valid, focuses and newly touches the
recipient's pre-clue chop, the focus was not already literally clued or gotten
by a surviving Connection Obligation, the focus is not known Trash, the
recipient has no known-Trash discard, and the focus has a direct,
Prompt-connected, or Finesse-connected Play meaning or a supported 5 Save,
2 Save, or Critical Save meaning.

Good Touch independently classifies the quality of every newly touched card;
it does not decide whether the focus has a Play or Save meaning. Save
Principle may be established alongside side-card Bad Touch, but it never
neutralizes that independent violation. The ordinary violation-wins hierarchy
therefore keeps the final action violating whenever Good Touch fails. A merely
visible, unclued second copy does not by itself make the focus a Bad Touch or
remove urgent protection.

This decision supersedes ADR 0020's one-based card coordinates, combined clue
detail row, `Veto` label, and card-identity coloring inside explanation rows.
It preserves ADR 0020's complete action ordering, header ownership of final
classification, fixed-shape same-run projection, and display-only Physical
Truth Overlay.

ADR 0022 subsequently narrows the displayed catalogue to authority-legal
actions while preserving the complete fixed-shape calculation underneath.
