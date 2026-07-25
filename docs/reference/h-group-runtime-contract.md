# H-Group runtime contract

The canonical H-Group Semantic Model (HSM) is an authority-neutral deep
module. Its public Python surface is `obl.obl_train.conventions.h_group`. Training,
evaluation, and live diagnostics must use the same `evaluate_hsm` operation
and the same `HSMResult`; workflow-specific semantic evaluators and result
types are not part of the contract.

## Configuration identity

`VERIFIER_TYPE: legacy-h-group-flat` explicitly selects the existing flat
verifier and preserves its partial convention list, masks, metrics, and reward
configuration. `VERIFIER_TYPE: h-group` selects only the canonical
replay-and-solve HSM. A configuration cannot combine fields from these two
families.

The H-Group semantic profile is selected independently of reward shaping,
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
fields do not configure the canonical HSM.

Historical configuration containing `VERIFIER_TYPE: h-group` is ambiguous until
its provenance is established. Migrate it to `legacy-h-group-flat` only when it
is known to have been produced by the flat verifier. Otherwise retain or add
artifact/schema provenance that identifies its producer before choosing a route.
The runtime rejects mixed legacy and canonical fields and never guesses an
implementation from legacy fields. A canonical HSM defect is fatal: no legacy
result, neutral substitute, or stale cache can supply a policy decision, reward,
metric, or RCPO update, and there is no automatic fallback.

## Fixed axes

The schemas cover standard two-to-five-player Hanabi and use canonical
padding. Their fixed bounds are five players, five HSM Hand Slots, 25 Physical
Card Identities, 49 Canonical Action IDs including NOOP, 50 Stable Card IDs,
89 Canonical Transitions, and 90 Replay Boundaries. Per-topology generated
manifests tighten those history axes to 89/90, 80/81, 79/80, and 72/73 for two
through five players. The 108/109 shape exists only in the explicitly named
unreachable-history superset manifest. The semantic output axes contain nine
HSM Classification Rows, four focused meanings, and six HSM Semantic Evidence
flags.

An `HSMResult` contains observer-relative card notes, complete bounded Play
connections, Prompt/Finesse obligations, final and per-rule follow/violation
masks, focused meanings, evidence, exact trusted/relaxed status, relaxed
sources, and solver/capacity diagnostics. Final follow and violation masks are
disjoint but not complementary. Neutral legal actions are valid output, and
acting-player NOOP is always neutral.

All compiled-path fields are numeric JAX arrays in registered pytrees. Literal
clue knowledge remains in the Observer Replay Projection and is not duplicated
as semantic card notes.

## Environment runtime

`HGroupWrapper` owns one Archive Generation per environment lane. Reset
initializes the archive without evaluating semantics. Step projects the
authority legal-action mask, evaluates exactly the acting policy's selected
action in selected-action mode, and detaches an Action-Time Classification
Record before recording the accepted Canonical Transition. Terminal
auto-reset replaces the Archive Generation without retaining diagnostic
results in rollout state.

The wrapper publishes raw `hsm_follow` and `hsm_violation` values for the
acting agent and does not alter authority actions, legal masks, rewards, or
successful environment transitions. Reward shaping, constraint costs, and
learning behavior remain caller-owned. A typed HSM failure publishes no
classification, metric, cost, reward, or advanced transition.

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
back to uncached work. Level-1 rule output and canonical routing use this same
public operation boundary.

`ChronologicalScenario` is the normative behavioral format. It contains a
Boundary-0 game, a fixed-shape chronological transition sequence, one declared
evaluation request, and one complete expected `HSMResult`. `run_scenario`
builds the archive and records every transition only through the public
operations, then compares every result leaf. Scenarios never seed private
compiler rows, solver state, or incremental semantic memory.

## CPU release-acceptance gate

Development and release acceptance run in the repository's pinned CPU JAX
environment; no accelerator gate applies. Run the focused gate after every HSM
semantic, structural, routing, training-consumer, evaluation-adapter, or live
diagnostic change, and before a release or canonical-route change:

```console
uv run python -c "import jax; print('JAX:', jax.__version__, jax.devices())"
uv run pytest tests/obl/obl_train/conventions/h_group/test_api.py -q
uv run pytest tests/obl/obl_train/conventions/test_configuration_routes.py -q
uv run pytest tests/obl/obl_train/constraints/test_adaptive_constraint_smoke_config.py -q
uv run pytest tests/hanabi_live/test_hsm_diagnostics.py -q
uv run python -m compileall -q src tests
```

Run at most one explicitly relevant H-Group test file per pytest process; do
not collect the full H-Group directory while its resource guardrail is active.

The canonical `h-group` route is all-or-nothing. Any invalid input, grounded
inconsistency, capacity or manifest violation, unresolved exact work, or JAX
composition failure stops publication. `legacy-h-group-flat` remains available
only for explicit reproduction runs and is never a recovery path for canonical
HSM execution.
