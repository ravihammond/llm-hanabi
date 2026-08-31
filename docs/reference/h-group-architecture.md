# H-Group architecture

[ADR 0025](../adr/0025-forward-hsm-replaces-replay-and-solve-runtime.md), as
amended by [ADR 0026](../adr/0026-profiler-retains-forward-explanation-evidence.md)
and [ADR 0027](../adr/0027-hsm-retains-bounded-observer-variants.md), is the
current architectural authority. The production H-Group Semantic Model
(HSM) is a bounded, forward-only convention transducer shared by training and
the installed `hsm-profiler` command.

## Public interface

The package exports `HSM`, `HSMState`, `HSMClassification`, `HSMUpdate`,
`HGroupRuntime`, and `HGroupTrainingState`. `HSM` has three operations:

| Operation | Input coordinate | Result |
| --- | --- | --- |
| `initialize` | batched reset authority state | one bounded `HSMState` per game |
| `evaluate_actions` | current state, pre-action authority, `[B,A]` action IDs, and `[B,A]` legal mask | Follow, Violation, and capacity-overflow masks |
| `step_selected` | current state, real pre/post authority states, one selected action per lane, legality, and reset mask | selected classification plus next `HSMState` |

Training and both profiler workloads use the same forward classifier. There is
no parallel profiler semantics implementation.

Boundary inspection has one command-private `_evaluate_actions_profiled`
projection. It calls the same private classifier once and returns its ordinary
`HSMClassification` together with bounded rule and meaning evidence for the
report. It is not exported by the package and does not alter either training
operation.

`evaluate_actions` does not create hypothetical post-action states and its
narrow result contains masks only. `step_selected` classifies from the
pre-action state, then advances convention state from the one real authority
transition.

## Persistent state

`HSMState` keeps only stable current-hand card IDs, at most 32 symbolic
outer-observer variants, compact membership-tagged Good Touch facts and
Routes, and a sticky capacity-overflow bit. Public and literal authority facts,
inverse card locations, and current Route projections are derived transiently.
There are no Sources, dense persistent meaning tables, physical identity
tables, event logs, or checkpoint archives.

`authority.py` is the information firewall. Its safe projection applies one
hiding rule for outer observer `O` modeling subject `S`: owner `O` uses the
variant guard, owner `S` uses modeled self-knowledge, and other owners use
visible physical identities. Semantic modules never receive raw authority.

Facts and Routes carry `uint32` membership in the shared variant pool. Route
owner, kind, candidate, and priority are derived from its cursor and static
plan. Equal exact guarded relations may converge; equal marginals alone are
not sufficient for merging.

No replay history or search exists in the runtime HSM. It does not contain a
solver, feasible-world enumeration, archive generation, chronology validator,
diagnostic verifier, or MCVP rule. Prefix traversal in the profiler is caller
orchestration: each recorded action is applied as a real authority transition
and folded into the same forward state used by training.

## Topology-specialized compilation

Two through five players compile separately:

| Players | Hand size | Action width | NOOP ID |
| ---: | ---: | ---: | ---: |
| 2 | 5 | 21 | 20 |
| 3 | 5 | 31 | 30 |
| 4 | 4 | 39 | 38 |
| 5 | 4 | 49 | 48 |

The player count, hand size, and action width are static for a compiled
executable. Game lanes within that topology remain batch-native.

Candidate classification keeps native batch, action, and variant axes and
broadcasts only the safe projection. Follow is universal across active actor
variants; Violation is existential before hierarchy resolution. A selected
call reuses that actor analysis, evaluates the other outer observers only for
the real action, and commits Follow-gated semantics atomically. Public
transition and existing Route lifecycle effects still advance for violating
or unclassified real actions.

Persistent capacity remains 32 variants. Selected execution uses an exact
10-row transient graph while slots 10–31 are empty and selects the full 32-row
graph in the same compiled dispatch as soon as any higher slot is live. The
committed 5p profiler histories peak at ten live variants; other games retain
the exact full-capacity fallback rather than truncating or merging a guard.

## Workflow boundaries

| Workflow | HSM call | What the workflow owns |
| --- | --- | --- |
| selected-action training | one `step_selected` call for the environment batch | acting-player Follow/Violation/overflow metrics and violation cost |
| Boundary Catalogue Inspection | real-prefix `step_selected` calls, then one `[1,A]` profiled classifier call | legal-action display, current beliefs and explanations, timings, and JSON/text presentation |
| Selected Rollout Timing | one compiled batched `step_selected` call per synchronized turn | corpus execution, per-turn HSM duration, terminal checks, and summary |

The boundary report omits illegal actions. For a legal action, `False/False`
is the implicit unclassified state; there is no `Unknown` field. Capacity
overflow is explicit and never presented as a semantic classification. Its
belief section projects all hands from the same classifier call; host-only
Physical Truth Overlay labels are formatting data, not semantic inputs.

The runtime source under `src/obl/obl_train/conventions/h_group/` contains only
the forward machine, semantic update modules, bounded schemas, training
adapter, and small profiler. The replaced replay-and-solve implementation is
an unsupported archive with no production import, entry point, or compatibility
guarantee.

See the [runtime contract](h-group-runtime-contract.md), [profiler CLI](hsm-profiler-cli.md),
[timing contract](hsm-profiler-selected-rollout-timing.md), and [Preset Game
Corpus contract](hsm-profiler-preset-game-corpus.md).
