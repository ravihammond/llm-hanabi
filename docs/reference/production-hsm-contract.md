# Production HSM contract

The production H-Group Semantic Model (HSM) is an authority-neutral deep
module. Its public Python surface is `obl.obl_train.hsm`. Training,
evaluation, and live diagnostics must use the same `evaluate_hsm` operation
and the same `HSMResult`; workflow-specific semantic evaluators and result
types are not part of the contract.

## Configuration identity

`VERIFIER_TYPE: legacy-h-group-flat` explicitly selects the existing flat
verifier and preserves its partial convention list, masks, metrics, and reward
configuration. `VERIFIER_TYPE: h-group` is reserved exclusively for the
production replay-and-solve HSM and remains unavailable until the atomic
cutover gate. A configuration cannot combine fields from these two families.

The production semantic profile is selected independently of reward shaping,
constraint learning, and policy features:

```yaml
VERIFIER_TYPE: h-group
HSM_SEMANTIC_PROFILE: level-1
HSM_ENABLE_MCVP: false
```

`level-1` with MCVP disabled is profile ID 1. Enabling the independently
selectable Minimum Clue Value Principle (MCVP) produces profile ID 2. MCVP is
disabled by default.

### Legacy reproduction and migration

Checked-in flat-verifier experiments, evaluation configurations, and checkpoint
fixtures use `legacy-h-group-flat`. That route is reproduction-only: it retains
the historical partial-convention, reward-mix, opportunity/not-followed,
resolved-classifier, injection, and convention action-masking surfaces. Those
fields do not configure the production HSM.

Historical configuration containing `VERIFIER_TYPE: h-group` is ambiguous until
its provenance is established. Migrate it to `legacy-h-group-flat` only when it
is known to have been produced by the flat verifier. Otherwise retain or add
artifact/schema provenance that identifies its producer before choosing a route.
The runtime deliberately rejects canonical `h-group` before cutover and rejects
mixed legacy and production fields; it never guesses an implementation from
legacy fields.

## Fixed axes

The schemas cover standard two-to-five-player Hanabi and use canonical
padding. Their fixed bounds are five players, five HSM Hand Slots, 25 Physical
Card Identities, 49 Canonical Action IDs including NOOP, 50 Stable Card IDs,
108 Canonical Transitions, and 109 Replay Boundaries. The semantic output axes
contain nine HSM Classification Rows, four focused meanings, and six HSM
Semantic Evidence flags.

An `HSMResult` contains observer-relative card notes, complete bounded Play
connections, Prompt/Finesse obligations, final and per-rule follow/violation
masks, focused meanings, evidence, exact trusted/relaxed status, relaxed
sources, and solver/capacity diagnostics. Final follow and violation masks are
disjoint but not complementary. Neutral legal actions are valid output, and
acting-player NOOP is always neutral.

All compiled-path fields are numeric JAX arrays in registered pytrees. Literal
clue knowledge remains in the Observer Replay Projection and is not duplicated
as semantic card notes.

## Public operations and scenarios

An implementation supplies four operations through `HSMImplementation`:

1. initialize an Archive Generation from a Boundary-0 physical game;
2. record an accepted, turn-advancing, non-NOOP Canonical Transition;
3. admit an authority-validated Grounded Repair; and
4. evaluate an archive at a target Replay Boundary, an equal-or-later evidence
   Replay Boundary, one perspective player, one legal-action mask, and one
   semantic profile.

`ArchiveReplaySpine` implements Boundary-0 initialization, deterministic
accepted-transition replay, generation-scoped boundary lookup, dense Grounded
Repairs, and observer-relative chronological knowledge compilation. Its
`evaluate_hsm` path projects hand structure and complete positive and negative
literal clue knowledge without exposing hidden self identity or future archive
events. The transient compiler emits boundary/player Knowledge Frames, latent
Identity decisions, observer and ontic restrictions, copy cardinalities, and
guarded Counterfactual Post-Clue restrictions for every legal candidate clue.
The exact solver monotonically propagates finite decisions, three-valued guards,
typed identity relations, and general cardinalities. It enforces standard-deck
copy feasibility by retaining only card--Identity edges that participate in a
complete capacitated matching, and answers `POSSIBLE`/`KNOWN` by exact
assumption/refutation subsolves in the owning Knowledge Frame. Candidate
verification independently rechecks the compiled constraints, while optional
query-cache hits require exact-key equality and a disabled or full cache falls
back to uncached work. Level-1 rule output and canonical-route wiring arrive in
later tickets without changing the public operation boundary; the production
route remains gated until that work passes the atomic cutover gate.

`ChronologicalScenario` is the normative behavioral format. It contains a
Boundary-0 game, a fixed-shape chronological transition sequence, one declared
evaluation request, and one complete expected `HSMResult`. `run_scenario`
builds the archive and records every transition only through the public
operations, then compares every result leaf. Scenarios never seed private
compiler rows, solver state, or incremental semantic memory.
