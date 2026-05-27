# PRD: Count-Only Constrained RL for Resolved Hanabi Convention Violations

## Problem Statement

The current Hanabi training code can reward or penalize convention-related behavior, but it does so through per-convention verifier outputs and per-convention reward mixing. That is not suitable for constrained RL experiments over h-group convention following because mutually exclusive clue interpretations can be falsely counted as violations of each other.

For example, a clue that is validly explained as a critical save should not also be penalized as a failed play clue, failed 5-save, or failed 2-save. Likewise, a valid play clue should not be punished as a failed save clue. The current per-verifier union-broken semantics cannot represent this resolved combined convention system.

The user wants to train 2-player Hanabi using IPPO plus high entropy as the development baseline, with convention costs handled as a single scalar explicit-violation cost suitable for fixed-lambda, RCPO/PPO-Lagrangian, and PI/PID-Lagrangian constrained RL. The first version should be modular, testable, and wired into the existing OBL/IPPO training paths without implementing full long-term h-group obligation memory.

## Solution

Build a modular count-only convention-cost system around a new resolved convention-action classifier. The classifier will examine the pre-action environment state and environment-legal action mask, then classify each legal action as convention-compatible, explicitly convention-violating, or neutral under the configured convention families.

The reward shaping path will become explicit through a reward shaping mode:

- `r_mix`: preserve legacy reward-mix behavior.
- `adaptive_constraint`: shape reward with a single adaptive convention-violation penalty.
- `none`: optional if straightforward, meaning no convention reward shaping.

When adaptive constrained RL is enabled, the per-step raw cost is always:

`raw_cost_t = 1[chosen_action in resolved_violating_actions]`

The shaped cooperative reward is:

`shaped_reward_t = env_reward_t - lambda * raw_cost_t`

The same scalar cost is repeated to both agents for cooperative learning, but controller measurements count only actual acting-player decisions, not duplicated team reward rows.

The controller will support exactly:

- `fixed_lambda`
- `rcpo`
- `pi`
- `pid`

The controller objective will be configurable as:

- `global_rate`
- `conditional_rate`
- `balanced_max`

All three normalized objective metrics must always be logged, regardless of which objective drives lambda.

The first implementation is scoped to 2-player Hanabi and the current JAX verifier path. It must explicitly exclude prompt and longer-term obligation tracking from v1.

## User Stories

1. As a Hanabi RL researcher, I want a single resolved convention cost, so that constrained RL sees one scalar cost and one lambda.
1. As a Hanabi RL researcher, I want mutually exclusive clue interpretations resolved before costing, so that valid critical saves are not punished as failed play clues.
1. As a Hanabi RL researcher, I want valid play clues not to be punished as failed save clues, so that the cost reflects the combined convention system.
1. As a Hanabi RL researcher, I want GTP treated as an orthogonal veto, so that a clue valid under a main interpretation can still be penalized if it touches trash.
1. As a Hanabi RL researcher, I want chop discard rules treated separately from clue interpretation rules, so that discard violations are handled cleanly.
1. As a Hanabi RL researcher, I want known-trash discard to take priority over chop discard, so that discarding chop while known trash is available counts as an explicit violation.
1. As a Hanabi RL researcher, I want neutral legal actions to remain neutral for unconfigured convention families, so that partial convention experiments are meaningful.
1. As a Hanabi RL researcher, I want `followed`, `not_followed`, and `explicit_violation` to be mutually exclusive, so that diagnostics are easy to interpret.
1. As a Hanabi RL researcher, I want explicit violations to be costed even when no positive convention action was available, so that illegal attempts are not gated away.
1. As a Hanabi RL researcher, I want `not_followed` logged but not costed, so that missed opportunities can be studied without driving constrained RL.
1. As a Hanabi RL researcher, I want `convention_available` logged, so that I can measure when a legal convention-compatible action existed.
1. As a Hanabi RL researcher, I want `explicit_violation_available` logged, so that I can measure when a legal action would have explicitly violated convention.
1. As a Hanabi RL researcher, I want the controller denominator opportunity `O` to count acting states with compatible or violating actions, so that conditional rates use resolved opportunity semantics.
1. As a Hanabi RL researcher, I want `T`, `O`, and `V` counted only on acting-player decisions, so that duplicated team reward rows do not distort controller metrics.
1. As a Hanabi RL researcher, I want reward shaping repeated to both players, so that cooperative learning remains aligned with team reward semantics.
1. As a Hanabi RL researcher, I want fixed-lambda shaping, so that I can compare adaptive constrained RL against a static penalty baseline.
1. As a Hanabi RL researcher, I want RCPO/PPO-Lagrangian updates, so that lambda can increase when normalized cost exceeds the target.
1. As a Hanabi RL researcher, I want PI-Lagrangian updates, so that I can use proportional and integral control without derivative noise.
1. As a Hanabi RL researcher, I want PID-Lagrangian updates, so that I can experiment with derivative feedback after the simpler controllers are stable.
1. As a Hanabi RL researcher, I want PID anti-windup, so that the integral term cannot grow forever while lambda is saturated.
1. As a Hanabi RL researcher, I want the PID derivative to use only real previous rollout measurements, so that derivative feedback is not based on fake initialization.
1. As a Hanabi RL researcher, I want all controller internals logged, so that lambda behavior can be debugged after training.
1. As a Hanabi RL researcher, I want adaptive constrained RL to fail fast if legacy reward shaping is also active, so that experiments are not accidentally confounded.
1. As a Hanabi RL researcher, I want policy action masking disabled for adaptive constrained RL, so that violations remain observable.
1. As a Hanabi RL researcher, I want count-only costs in v1, so that the cost remains CMDP-style and works with black-box or evaluation policies.
1. As a Hanabi RL researcher, I want the same constrained reward path applied to real and OBL fictitious rollouts, so that every reward used for training is shaped consistently.
1. As a Hanabi RL researcher, I want the constrained system wired into the main OBL/IPPO and IPPO/HDR paths, so that the experiments work where the existing training code runs.
1. As a Hanabi RL researcher, I want AH2AC2 paths left alone for v1, so that the initial implementation does not overreach into a different training stack.
1. As a Hanabi RL researcher, I want high-entropy IPPO settings preserved, so that constrained RL experiments start from the intended ZSC/inter-seed cross-play baseline.
1. As an implementation agent, I want the resolver to expose simple action masks and scalar diagnostics, so that controller and wrapper code do not duplicate convention logic.
1. As an implementation agent, I want the controller to be a deep module with a small state interface, so that fixed, RCPO, PI, and PID behavior can be tested independently.
1. As an implementation agent, I want reward shaping mode validation centralized, so that invalid config combinations fail before JIT compilation.
1. As an implementation agent, I want tests for the resolver masks and controller updates, so that training changes can be made with confidence.

## Implementation Decisions

- Build v1 on the current JAX verifier path, not the richer h-group semantic-memory implementation.
- Support only 2-player Hanabi for v1. Fail fast if adaptive constrained RL is requested for another player count.
- Add an explicit top-level reward shaping mode with exactly one active mode.
- Keep legacy `r_mix` behavior unchanged when reward shaping mode is `r_mix`.
- In adaptive constrained mode, use only count-based explicit-violation cost.
- Remove probability-mass cost from v1 entirely.
- Use pre-action state and environment-legal actions to classify actions.
- Compute raw cost after the chosen action is known.
- Shape reward inside the shared convention reward wrapper, not separately in each training loop.
- Pass the current controller lambda into the wrapper step when adaptive constrained mode is active.
- Repeat the scalar constrained penalty to both players’ rewards.
- Expose an acting-player info field so controller aggregation can count one decision per environment step.
- Aggregate controller metrics using `decision_mask = is_acting_player * (1 - done)`.
- Treat main clue interpretation as a mutually exclusive union over play, critical save, 2-save, and 5-save.
- Explicitly exclude prompt from v1, even though prompt code exists.
- Treat GTP as an orthogonal veto for clue compatibility.
- Treat chop as the discard rule path.
- Use existing known-trash discard logic if available, but apply the stricter priority rule in the resolver: when any environment-legal known-trash discard exists, only known-trash discards are compatible and all other legal discards are explicit violations.
- If no clue-family or GTP convention is configured, legal clue actions are neutral.
- If no chop convention is configured, legal discard actions are neutral.
- Neutral does not mean followed.
- Define `followed = chosen_action in compatible_actions`.
- Define `explicit_violation = chosen_action in violating_actions`.
- Define `not_followed = convention_available and not followed and not explicit_violation`.
- Define `convention_available = any(compatible_actions)`.
- Define `explicit_violation_available = any(violating_actions)`.
- Define opportunity for conditional controller metrics as `any(compatible_actions) or any(violating_actions)` on acting-player decisions.
- Adaptive constrained mode must fail fast if legacy reward shaping or action-masking shaping configs are active.
- Require policy convention injection disabled in adaptive constrained mode.
- Require convention action loss masks disabled in adaptive constrained mode.
- Require convention action masking coefficient to be zero in adaptive constrained mode.
- Store controller state outside Flax model parameters.
- Controller state includes lambda, PID integral, previous selected objective, and a `has_prev_j` flag.
- Controller methods are `fixed_lambda`, `rcpo`, `pi`, and `pid`.
- `fixed_lambda` validates `0 <= INITIAL_LAMBDA <= MAX_LAMBDA` and never updates lambda.
- RCPO updates lambda with the selected normalized objective error and clamps to `[0, MAX_LAMBDA]`.
- PI uses proportional and integral terms with derivative disabled.
- PID uses proportional, integral, and derivative terms.
- PID derivative is zero on the first real controller update and uses only differences between real rollout measurements thereafter.
- PID integral uses anti-windup: if integral gain is positive, cap the integral based on max lambda and epsilon; if integral gain is zero, keep integral unused.
- Controller objective can be `global_rate`, `conditional_rate`, or `balanced_max`.
- Always log global, conditional, and balanced normalized metrics regardless of selected objective.
- The target is always `J_C <= 1`.
- Defaults:
  - `ALPHA_COND = 0.05`
  - `ALPHA_GLOBAL = 0.01`
  - `EPS = 1e-8`
  - `INITIAL_LAMBDA = 0.0`
  - `MAX_LAMBDA = 100.0`
  - `RCPO_LR = 0.01`
  - `PID_KP = 0.05`
  - `PID_KI = 0.005`
  - `PID_KD = 0.0`
- High-entropy IPPO development baseline uses entropy coefficient 0.05 for 2-player Hanabi and GAE lambda 0.9. The referenced paper reports entropy coefficient 0.05 for 2P-4P Hanabi and 0.08 for 5P Hanabi, with GAE lambda 0.9 and related PPO settings already closely reflected in the base config.
- Wire adaptive constrained mode into the main OBL/IPPO training path and the IPPO/HDR path.
- Leave AH2AC2 training paths out of v1.

## Testing Decisions

- Test external behavior of the resolver, not private implementation details.
- Resolver tests should assert masks and chosen-action flags for configured convention sets.
- Controller tests should assert state transitions, selected objective behavior, clamping, and PID anti-windup.
- Wrapper tests should assert reward shaping mode behavior, diagnostics, and compatibility with legacy reward shaping.
- Config validation tests should assert invalid mixed shaping modes fail before training.
- Existing convention tests provide prior art for focused convention behavior and h-group helper testing.
- New tests should prefer small synthetic states or existing fixture patterns over running full training.
- Good resolver tests include:
  - critical save compatible action is not a play violation.
  - play clue compatible action is not a save violation.
  - GTP-bad play clue is an explicit violation.
  - legal neutral action is not followed and not violating when no compatible convention action exists.
  - neutral action becomes not_followed when another compatible action exists.
  - known-trash discard has priority over chop discard.
  - chop discard is compatible when no known-trash discard is available.
  - no clue conventions configured leaves clue actions neutral.
  - no chop configured leaves discard actions neutral.
- Good controller tests include:
  - fixed lambda validates and remains unchanged.
  - RCPO increases, decreases, and clamps lambda correctly.
  - PI uses no derivative term.
  - PID first update has zero derivative and later updates use real previous measurement.
  - PID integral caps when saturated.
  - selected objective drives lambda while all metrics are computed.
- Good wrapper tests include:
  - adaptive constrained mode subtracts lambda times explicit violation from both players.
  - adaptive constrained mode leaves reward unchanged when no violation occurs.
  - `is_acting_player` info has exactly one active row per environment step.
  - diagnostics expose followed, not_followed, explicit_violation, convention_available, explicit_violation_available, raw cost, and opportunity.
- Training-loop tests, if added, should be smoke-level and targeted, not full-suite regression.

## Out of Scope

- Probability-mass convention cost.
- CVaR objectives.
- Smooth balanced-max objective.
- Separate lambdas per convention.
- Separate cost functions per convention exposed to RL.
- Prompt conventions.
- Finesse conventions.
- Delayed-play obligation tracking.
- Future must-play or response obligations.
- Full h-group semantic-memory integration into training.
- Multi-player support beyond 2-player Hanabi.
- AH2AC2 training path integration.
- Docker-specific validation.
- Full training regression or performance claims.
- Changing evaluation-only proxy scripts except where needed to avoid breakage.

## Further Notes

- The first implementation should preserve the existing legacy training behavior by default.
- Adaptive constrained mode should be opt-in through explicit config.
- The resolver should be treated as the main deep module: it encapsulates convention resolution behind stable masks and chosen-action diagnostics.
- The controller should be treated as a second deep module: it turns rollout metrics into a lambda update without depending on Hanabi details.
- Count-only cost is deliberately chosen for v1 because it is cleaner CMDP-style constrained RL, easier to test, easier to log, and independent of policy logits.
- The official h-group Markdown docs remain the semantic target for future work, but v1 should only classify current-step explicit convention legality using currently implemented verifier logic.
