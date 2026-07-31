---
status: accepted
amends: 0016
---

# HSM Profiler Presents Compact Multi-Hand Beliefs

The completed HSM profiler report uses a deliberately minimal authority
snapshot. `GAME STATE` contains the authority turn, board, fireworks,
discards, one internal separator, and physical hands. Replay Boundary,
completed-action, final-round, authority-explanation, and hand-format rows
remain available through the shared complete renderer but are omitted from
the profiler presentation.

`HSM CARD BELIEFS` presents every player's modeled knowledge of their own hand
beneath the one selected outer HSM Debug Perspective. The action catalogue and
classifications remain exclusively those of the current actor. Every displayed
card coordinate is its zero-based HSM Hand Slot. A parenthesized Physical Card
Identity is a display-only Physical Truth Overlay and does not enter semantic
calculation or change a Candidate Identity Mask.

Profiler telemetry retains the acting-player `CardNotes` and adds a fixed-shape
`MAX_PLAYERS × MAX_HAND_SIZE` modeled-self-belief projection. Unused player and
hand rows are structurally masked. Each valid player row is solved from that
player's already compiled Knowledge Frame inside the selected outer observer's
possible worlds. Accepted historical annotations are retained; meanings that
arise only from actions the current actor could take now are excluded.

Every valid card displays its exact comma-separated Candidate Identity Mask.
Only nonempty convention annotations are shown. Ready Play and Waiting Play
suppress a fully redundant Play annotation, and play/save annotations suppress
a fully redundant Good Touch annotation. The terminal renderer wraps identity
lists at comma boundaries, emphasizes hand and card headings, buffers internal
blank rows, and discards blank rows before panel footers.

Boundary inspection remains one diagnosis-free semantic evaluation. Additional
Knowledge Frame and matching work contributes to the same-run counters, and all
profiler telemetry remains fixed-shape. ADR 0017's read-only Replay Boundary
contract and ADR 0018's factored complete-action catalogue remain unchanged.
