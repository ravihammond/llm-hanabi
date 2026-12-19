# Five-player MaxEnt and HSM feedback

The [fresh five-player results](README.md#best-verified-fresh-deals) measure
a frozen policy with separate HSM feedback. The [JAX + Pallas tracker](pallas.md)
still exceeds the requested GPU latency. The [rollout costs](README.md#cost-of-a-training-rollout)
are projections. These measurements keep the raw reward unchanged.

The [direct IPPO MaxEnt preset](../../../../src/rl/config/ippo_maxent.yaml)
inherits [1,024 environments and 128 steps](../../../../src/rl/config/base.yaml).
Set `ENV_KWARGS.num_agents=5`. Ordinary IPPO sets
[`ACTING_PLAYER_ONLY` to false](../../../../src/rl/models/agent.py).
The existing [HSM runtime](../../../../src/rl/conventions/h_group/training.py)
supports this geometry with four cards per seat. The
[pipeline recipe](../../../../src/rl/pipeline_configs/ippo_maxent.yaml)
has different policy and entropy settings. The [measurements](README.md)
use the direct preset with fixed policy weights.

| Goal | Additional configuration | Effect |
| --- | --- | --- |
| Plain IPPO | `VERIFIER_TYPE=none`, `REWARD_SHAPING_MODE=none` | Raw Hanabi reward |
| Observe HSM | `VERIFIER_TYPE=h-group`, `REWARD_SHAPING_MODE=none` | Separate feedback and raw reward |
| Penalize violations | `VERIFIER_TYPE=h-group`, `REWARD_SHAPING_MODE=adaptive_constraint`, `CONSTRAINT_CONTROLLER=fixed_lambda`, `INITIAL_LAMBDA=0.1` | Deduct 0.1 once per team violation |
| Adaptive constraint | [HSM RCPO preset](../../../../src/rl/config/ippo_maxent_hsm_rcpo.yaml) with five seats | Adaptive violation costs in the actor objective |
| Add 0.1 for Follow | Requires a change to the [configuration validator](../../../../src/rl/training/configuration.py) and reward calculation | No bonus is enabled in these timings |

## What a positive bonus would change

The timed policy followed 30,032 times, violated 24,154 times and had 127
neutral decisions in 54,313 live turns. There were no unresolved decisions
or capacity overflows. Awarding 0.1 per Follow would have added **2.933
undiscounted points per game** on these decisions. A policy trained on this
reward could favor longer games. A fixed violation penalty gives a different
incentive. Neutral and incomplete decisions must earn zero bonus.

A minimal implementation would reuse the selected action's
[`update.follows`](../../../../src/rl/training/environment.py) and broadcast
one team bonus over the five actor rows before computing PPO targets.
Leave raw episode reporting and evaluation unchanged. Select this mode
explicitly, keep the existing modes unchanged, and handle ordinary IPPO
first. OBL constructs imagined rewards separately and needs an explicit
replay decision. Keep terminal decisions and exclude padding. Test shuffled
seat order, resets, opening turns, final turns, incomplete decisions, team
broadcast, disabled shaping, raw returns and a real optimizer update.

## What to measure

The [metric selector](../../../../src/rl/metrics/selection.py) supports these
settings for five-player HSM.

```yaml
METRICS:
  train: [policy_entropy, value_loss, clip_fraction, episodes_completed, episode_return_mean, env_reward, hsm_follow, hsm_violation, hsm_unresolved, hsm_capacity_overflow]
  eval: [self_play_score, perfect_game_rate, bomb_out_rate, games_completed]
  system: [steps_per_second, evaluation_seconds, remaining_hours]
```

Add mean game length, mean bonus per game and Follow by action type when
testing a bonus. A policy can raise its overall Follow rate simply by
giving more clues. Track the unresolved and overflow rates separately.
For constraints include `constraint_T`, `constraint_O`, `constraint_V`,
`violation_rate`, `constraint_objective` and `constraint_multiplier`.
The [constraint code](../../../../src/rl/constraints/adaptive.py)
excludes the pre-step done flag, including opening moves after a reset.
Raw HSM rates include opening moves.

Keep the [current conventions](../../../../src/rl/conventions/h_group/rule_hierarchy.py)
for the first experiment. They already cover focus, play responses, Prompts,
Finesses, Good Touch, saves, Early Game and discards. First audit repeat
clues. An [existing test](../../../src/rl/conventions/h_group/test_tracker_minimum_value.py)
demonstrates Follow despite failing Minimum Clue Value. Inspect examples
offline before adding a new training rule. That avoids extra alternative
action evaluations in every measured step.
