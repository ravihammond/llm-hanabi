---
status: superseded
superseded_by: "0024"
---

# HSM Profiler Explains the Complete Action Space

ADR 0024 supersedes this record. ADR 0023 first removed its shared-result and
policy-proposal design. Boundary Catalogue Inspection still explains every
authority-legal action from the same action-local solves, but policy proposals,
selected-action projection, public result/telemetry schemas, and fixed report
layout are no longer supported contracts.

ADR 0017 supersedes this record's policy-selected compact projection and
target-turn execution. Its complete-action catalogue, explanation layout,
fixed-shape telemetry, and reader-facing presentation decisions remain in
force.

The HSM profiler presents one human-first explanation of the observer's
beliefs and every action available at the analyzed turn. This decision
supersedes the selected-action-only report layout and command vocabulary in
ADR 0015. It retains ADR 0015's same-run, fixed-shape, saturating telemetry,
bounded optional search-choice detail, and prohibition on materializing
diagnosis worlds.

ADR 0018 supersedes this record's installed two-player execution scope and
global all-action semantic reduction. Its complete-action presentation and
same-run fixed-shape telemetry decisions remain in force.

ADR 0020 supersedes this record's play-first ordering, verbose action names,
repeated action context, and generic calculation funnel. Its complete-action
scope and authoritative header classifications remain in force.

ADR 0021 supersedes the remaining one-based card coordinates and dense clue
explanations while preserving this record's complete-action scope.

ADR 0022 preserves complete-action calculation while limiting the displayed
`ACTIONS` catalogue to authority-legal actions.

At the time of this decision, the installed profiler retained its existing
two-player execution scope. ADR 0018 subsequently parameterized that scope.
Players have stable names by game turn order—Alice, Bob, Cathy, Donald, and
Emily—so the same mapping remains defined as the underlying HSM topologies
evolve. Every report identifies the observer, current actor, and complete
named turn order for its game. The action catalogue is actor-relative and
ordered as plays, discards, then colour and rank clues grouped by each
recipient in turn order. Every action retains its canonical numeric ID.

An unavailable action occupies one dim line containing its human description,
ID, and `ILLEGAL`. Every legal action expands the same calculation funnel:
sub-convention checks; Good Touch and Save checks; priority and allowed
exceptions; and the final convention result. Relevant checks, evidence, and
remaining alternatives are retained. Non-applicable checks collapse to one
dim line. Following and violating actions use restrained green and red
markers, respectively. A legal action for which neither Boolean result is
established remains uncoloured and receives no invented classification.

The profiler's one exact calculation aggregates classifications for the
complete action space while also projecting the policy-selected compact
outcome. It compiles complete action-plan capacity but uses a
diagnosis-free result path: no `HSM Diagnosis`, correlated physical world, or
full-diagnostic payload is materialized. Ordinary training retains its
selected-action plan and output. Profiler-only telemetry carries the legal
action set, aggregate all-action classifications, applicable rule checks,
public game state, aggregate card notes, bounded work counters, and the
optional bounded search-choice ledger.

Successful output has five major sections in this order:

1. run context and observer;
2. the synchronized authority `GAME STATE`, including physical hands as debug
   truth in the shared compact evaluator notation;
3. observer-relative `HSM CARD BELIEFS`, with each card's evidence beside it;
4. the complete `ACTIONS` catalogue; and
5. a technical appendix containing every execution, timing, calculation-work,
   and resource measurement retained by the previous report.

The authority snapshot and evaluator share one compact renderer. It includes
turn, Replay Boundary, score, tokens, deck count, fireworks, physical discards,
final-round state, current player, Seat Order, physical hands, Literal Hints,
and JAXMARL card possibilities without exposing undealt Deck Order. Physical
hands are authority/debug truth; the following HSM beliefs remain
observer-relative and are not probabilities. Every displayed card uses `R1`,
`Y2`, `G3`, `W4`, or `B5` shorthand. Interactive output colours those symbols
after wrapping and width calculation while redirected and no-colour output
retains the symbols alone.

Technical groups explicitly name `HSM SEARCH`, `HSM CARD FEASIBILITY`,
`HSM REUSE AND SCHEDULING`, and `JAX/XLA TIMING`. Same-run rates retain their
source counts and denominators. The profiler also publishes a versioned
JSON-ready comparison result containing coordinates, counts, rates, capacity,
timings, and any unplayed policy proposal.

The installed command exposes optional search detail as
`--show-search-choices`. Help, live progress, failures, supervision evidence,
and completed output use reader-facing language. Interactive output uses one
thin Unicode panel per major section, blue structure, bold white titles and
important values, green follow results, red violations, and dim gray metadata,
illegal actions, and non-applicable checks. Rows wrap safely at 80 columns and
use available space on wider terminals. Text labels and symbols carry every
meaning; colour is never the sole signal.

Failures publish no partial card belief or action classification. They retain
available timing, partial calculation-work, resource, cleanup, and privacy-safe
error evidence in the technical appendix using the same plain-English
hierarchy.
