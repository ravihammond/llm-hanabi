# H-Group integration boundaries

This reference characterizes the integration state before issues #193 and #194
disconnect unsupported HSM consumers under PRD #185. The machine-readable
inventory is
[`h-group-integration-boundaries.json`](h-group-integration-boundaries.json).
Issue #191 does not perform either disconnection and introduces no future-red,
skipped, or quarantined test.

## Retained training boundary

JAXMARL is Game Authority for headless training. The retained consumer is
`make_production_step`, reached through the production wrapper composition
`ConventionRewardLogWrapper(HGroupWrapper(JAXMARL Hanabi))`. `HGroupWrapper`
classifies the already-selected authority-legal action. The acting-player
result supplies the adaptive-constraint cost path; the minimal replacement
result remains only hierarchy-resolved Follow and Violation, including the
valid neither case.

The tiny adaptive-constraint training smoke in
`test_adaptive_constraint_smoke_config.py` is retained and rewritten in the
later minimal-result slice if its current rich wrapper payload disappears. It
must continue to cross rollout, acting-player cost, controller update, and
actor optimization rather than becoming a direct HSM solver test.

## Evaluation boundary and target

Evaluation currently reaches HSM through production compositions, not a single
outer wrapper type:

| Route | Current composition, outside to inside | Outcome owned by #193 |
| --- | --- | --- |
| Folder, self-play, cross-play | evaluation entry → `HGroupWrapper` → JAXMARL | Run raw authority and policy only. |
| Proxy evaluation | proxy entry → `LogWrapper` → `HGroupWrapper` → JAXMARL | Remove HSM construction, execution, metrics, and sidecars through the nested stack. |
| Belief-model evaluation | belief entry → `LogWrapper` → `BaseConventionRewardWrapper` → JAXMARL | Do not substitute or discover HSM through wrapper-type shortcuts. |
| Training-triggered evaluation | training schedule → self/cross or belief entry → the applicable stack above | The schedule may evaluate policy and score, but performs zero HSM work. |

Folder rendering, saved evaluation, self-play, cross-play, proxy, belief-model,
and training-triggered evaluation of an HSM-trained checkpoint will preserve
raw authority state, policy actions, scores, and reports while constructing no
HSM implementation, executing no HSM decision, and publishing no HSM
convention metric or performance sidecar. The #193 RED test must enter through
one of these real nested compositions; checking only `isinstance(outer_env,
HGroupWrapper)` is not evidence of disconnection.

## Live boundary and target

Hanabi.live remains Game Authority for live play. The fast normal-session CLI
smoke imports the play route, starts the stack boundary, creates a Single Game,
submits an accepted random-bot action, writes the resulting Saved Replay, and
shuts down with HSM debug disabled. The opt-in Compose browser smoke additionally
creates and joins a real game, observes progress, and advances it. The normal
route imports, starts, joins, advances, and shuts down when diagnostic modules
are absent. It does not import, construct, poll, cache, or update HSM
diagnostics. Live configurations that request HSM debug are rejected as
unavailable; no compatibility calculation mode replaces the disconnected
pathway.

## Willflame boundary

The real Willflame Bot is the external Hanabi.live partner managed by
`DockerComposeWillflameRuntime`. Its roster configuration (`kind: willflame`,
`convention: h-group`, and Level 1) produces a native Willflame client command
and remains supported.

The synthetic comparison path is a separate callback contract exposed by
`run_willflame_comparison`. It translates an HSM scenario and compares two
synthetic masks; it does not start, configure, join, or advance a real
Willflame Bot. Issue #193 deletes that synthetic runtime and its test while
retaining the Compose-managed external bot and raw cross-play behavior.

## Characterization and validation

The JSON inventory names the behavior nodes that establish each current seam.
The nested proxy characterization resets the production
`LogWrapper(HGroupWrapper(JAXMARL Hanabi))` composition and observes the inner
HSM Archive State initialized at Replay Boundary zero. The evaluation and
synthetic comparison characterizations are intentionally green descriptions of
current behavior. Issues #193 and #194 own their own RED tests for zero-HSM
evaluation and diagnostic-free live reachability, respectively. No #191
assertion reaches a private compiler, solver, or source string, and no production
fake, callback, mode, or environment switch is added.
