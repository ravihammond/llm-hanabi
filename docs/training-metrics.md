# Training and evaluation metrics

Set `METRICS` in the experiment YAML before starting a run. For example, this
configuration measures deployment quality without collecting optimiser diagnostics.

```yaml
METRICS:
  train: []
  eval: [self_play_score]
  system: []
LOG_INTERVAL: 1000
EVAL_NUM_GAMES: 5000
EVAL_GAME_SEED: 1000000
FINAL_EVAL_GAME_SEED: 2000000
GREEDY_EVAL: true
```

In a resolved configuration, an omitted phase or an empty list disables that
phase. Use `METRICS: {}` in a frozen file to disable all optional measurements.
Hydra merges mappings with the preset, so override each inherited list you want
to clear. Pipeline overrides can replace the whole `METRICS` mapping or change
one phase with a dotted key such as `METRICS.eval`. Unknown, duplicate and
incompatible names fail before tracing. Resume uses the frozen selection.

The MaxEnt preset requests self-play and cross-play scores, policy entropy,
value loss, clip fraction and steps per second. The HSM RCPO preset keeps
its existing training-only game budget and adds the violation rate, constraint
objective and multiplier. To measure that actor on deployment games as well,
set `METRICS.eval=[self_play_score,cross_play_score]`. No preset enables plots.

The training commands accept Hydra overrides after the preset name. For
example, to report only the self-play score from MaxEnt training, use

```sh
uv run python -m rl.training.train ippo_maxent 'METRICS.train=[]' 'METRICS.eval=[self_play_score]' 'METRICS.system=[]'
```

The cloning command uses its own `bc` preset, so pass overrides directly
after `uv run python -m rl.training.bc`. Use `--config-file` or `--resume`
on its own when reusing saved settings.

Single-stage pipelines use the trainer identified by the frozen settings on
both launch and resume. Use a single trial for cloning and enable
`save_last_policy` for recurrent HDR so the pipeline can find the completed
model. The pipeline maps shared settings such as `WANDB_MODE`, `SEED` and
`EVAL_NUM_GAMES` to the recurrent trainer's `wandb_mode`, `seed` and
`num_test_envs`. Without a training seed, recurrent HDR inherits the seed
from the reference actor. Multi-level pipelines alternate a belief model
and an OBL actor. Run cloning sweeps through the cloning command.

## When results appear

PPO, OBL, belief and standard HDR training publish at most one row per
`LOG_INTERVAL` completed updates, including the final partial period. For
example, 35 updates with an interval of 33 give rows at 33 and 35. A checkpoint
between reports saves the partial sums. Resuming finishes a pending evaluation
before taking another training action.

The horizontal coordinate is `environment_steps = UpdateStep × NUM_ENVS ×
NUM_STEPS` per independent policy. Policies have separate weights and optimiser
states. Each selected curve uses the pooled eligible observations unless the
name denotes an individual policy, pair or latest controller state.

Empty reports create no rows. Durable checkpoint progress and completion still
appear in recovery metadata and the W&B run summary. W&B's own machine
telemetry is independent of application metrics. If you open a W&B run in
Python before calling a trainer, its mode must match `WANDB_MODE`. Call
`run.finish()` before switching modes or resuming a tracked run.

## Evaluation games

Each roster plays the same `EVAL_NUM_GAMES` deals on every evaluation. Their
Game Seeds begin at `EVAL_GAME_SEED` plus the optional `EVAL_GAME_INDEX`.
The range must be disjoint from the initial training games. Greedy deployment
is the default. Set `GREEDY_EVAL: false` to evaluate a sampling policy.
For short checks, `DEBUG_EVAL: true` replaces the game count with
`DEBUG_EVAL_NUM_ROLLOUTS` (10 by default). Recurrent HDR always uses
`num_test_envs`.

| `METRICS.eval` names | Observations |
| --- | --- |
| `self_play_score`, `self_play_by_policy` | Mean score across self-play games, or separate means indexed by policy |
| `games_completed`, `perfect_game_rate`, `bomb_out_rate` | Completed self-play games, fraction reaching the maximum score, fraction losing the final life |
| `perfect_games`, `zero_score_games` | Number of perfect games and number ending on zero. A game can end on zero with lives left. |
| `score_min`, `score_median`, `score_max` | Extrema and median across all self-play games. A fixed count per possible score lets the median pool multiple rosters. |
| `policy_score_min`, `policy_score_max` | Lowest and highest self-play mean across independent policies |
| `score_std`, `policy_score_std` | Population standard deviation across individual self-play games, or across the self-play means of at least two policies |
| `cross_play_score`, `cross_play_by_pair` | Mean across ordered mixed rosters, or each focal actor and partner separately |
| `held_out_score` | Mean across trained actors paired with the explicit `EVAL_PARTNERS` list of compatible actor safetensors files |
| `played_card_neither_known`, `played_card_colour_known`, `played_card_rank_known`, `played_card_fully_known` | Fractions of self-play card plays in four exclusive categories, using the acting player's information before the play |
| `action_matrix` | One self-play clue-to-action heatmap per policy. The labels require two players, five cards per hand, five colours and five ranks. |
| `cross_play_matrix` | One score heatmap with a self-play diagonal and ordered mixed pairs |

Append `_by_policy` to any `played_card_` metric to publish an individual
curve for each actor. For example, `played_card_rank_known_by_policy` uses each
actor's own number of plays as its denominator. An actor that played no cards
has no point for that period.

Cross-play requires at least two independent policies. For three to five players
set `TRAIN_PAIRWISE_XP: true` to budget one focal actor and copies of one
partner. Otherwise mixed rosters are omitted. Four policies with both score
curves and pairwise play use 16 rosters, or 80,000 games at the default count.
Held-out evaluation adds one roster per actor and listed checkpoint only when
requested. Recovery checks partner files against their original SHA-256 hashes.

For an independent final assessment, use the same network settings as the
trained policy. Point `ACTOR_CRITIC_FOLDER` at a folder containing **only the
checkpoints you want to compare**. Each safetensors file counts as one policy.
You can override a Hydra preset or provide a resolved YAML file containing the
folder and selected metrics.

```sh
uv run python -m rl.evaluation.eval ippo_maxent ACTOR_CRITIC_FOLDER=outputs/policies 'METRICS.eval=[self_play_score,score_std]'
uv run python -m rl.evaluation.eval --config-file assessment.yaml
```

This command uses `FINAL_EVAL_GAME_SEED` with the same count and index. It
rejects overlap with validation or known initial training deals. No extra test
games run during training. The separate checkpoint-folder command retains its
explicit game coordinates and raw samples for standard errors.

Both plain and HSM-trained actors play raw Hanabi during policy evaluation.
Requests for convention verdicts in `eval` are unsupported. The HSM supplies
training feedback upstream. Capture, verification, profiling and live convention
reports continue to use the canonical snapshot.

## Training diagnostics

The Hanabi score already accumulates the team's raw rewards. On the final
move the trainer adds the last raw reward to the previous score before the
environment resets. This includes the score reversal when a team loses its
last life. No extra per-seat return or length counters travel with the
learner. Constraint penalties affect learning separately.

| `METRICS.train` names | Aggregation |
| --- | --- |
| `env_reward`, `episodes_completed`, `episode_return_mean` | Raw reward per turn, number of completed games, mean completed return. Each environment counts once across seats. Empty windows omit the mean. |
| `policy_loss`, `policy_entropy`, `ratio`, `approx_kl`, `clip_fraction` | Weighted by the policy objective's eligible actor rows |
| `value_loss`, `total_loss` | Weighted by eligible critic rows and by optimiser minibatches respectively |
| `bc_kl_loss` | HDR divergence from the frozen cloning actor |
| `ratio_0` | Recurrent HDR policy ratio on the first minibatch of each update, before the optimiser changes the actor |
| `belief_loss`, `count_loss`, `belief_entropy` | Belief training only, over equally sized minibatches |
| `valid_percentage_hands`, `entropy_legal`, `entropy_count` | OBL sampled hands, using the existing fictitious rollout |
| `hsm_follow`, `hsm_violation`, `hsm_unresolved`, `hsm_capacity_overflow` | HSM feedback per real turn |
| `constraint_T`, `constraint_O`, `constraint_V` | Controller counts of eligible decisions, opportunities and violations |
| `violation_rate`, `constraint_opportunity_rate` | Pooled V/T and O/T. A window with zero eligible decisions omits these rates. |

For adaptive training, `constraint_objective` and `constraint_multiplier` report
the latest threshold-normalised objective and updated multiplier, averaged
across policies. Other selectable controller fields are `controller_method`,
`constraint_objective_error`, `constraint_global_rate`, `constraint_conditional_rate`,
`constraint_balanced_max`, `lambda_before_update`, `lambda_raw_after_update` and
`lambda_clamped_after_update`. RCPO supports `rcpo_lr`. PI and PID support
`pid_integral`, `pid_derivative`, `previous_selected_objective` and `has_prev_j`.

`METRICS.system` supports `steps_per_second` per policy, `evaluation_seconds`
for scheduled games and `remaining_hours`. Training throughput excludes
evaluation. The first period includes compilation.

## Checkpoint selection

Recurrent HDR compares each incoming policy on `num_test_envs` fixed deals
with its greedy deployment actor and continues training from its optimised
successor. Select `evaluated_update` to identify the evaluated version. It is
one less than `UpdateStep`. For final testing, use a copy of the YAML saved
alongside the exported weights, set `ACTOR_CRITIC_FOLDER` to the selected
policy directory and pass the YAML to `--config-file`. The saved network
dimensions are sufficient even when the original cloning model has moved.

Behavioural cloning learns from recorded games, so its `SEED` and `NUM_ENVS`
reserve no training deals. Validation and final deals must still be disjoint.
The exported policy keeps the recurrent and feedforward inputs it trained with.
Cloning reports once per completed `epoch`. Choose `loss`,
`accuracy` and `non_noop_accuracy` in `train` and their `validation_` counterparts
in `eval`. Accuracy pools valid labels. The historical `best_val_acc` checkpoint
criterion gives each validation batch equal weight. Single-policy self-play
statistics and `best_sp_mean` follow `EVAL_SELF_PLAY_INTERVAL`. Set it to zero
and clear those names to skip self-play. Cloning has no `system` curves.
Hidden checkpoint scores still drive selection. A sweep must include its
`SWEEP_FITNESS` in `METRICS.eval`. When `SAVE_PATH` is null and no validation
metric is selected, the trainer uses just the filtered validation batch count
to preserve the dropout and recovery schedule. It skips validation replay.

## Reading older runs

Existing W&B histories remain unchanged. For new exports read each row's
`UpdateStep` or `environment_steps` instead of assuming 1,003 updates between
scores. The historical MaxEnt export names map as follows.

| Historical key | New key |
| --- | --- |
| `Avg SP` | `eval/self_play_score` |
| `Avg XP` | `eval/cross_play_score` |
| `Min SP`, `Max SP` | `eval/policy_score_min`, `eval/policy_score_max` |
| `SelfPlay/0` | `eval/self_play_by_policy/0` |
| `CrossPlay/0_with_1` | `eval/cross_play_by_pair/0_with_1` |
| `0_eval/OnlyRank` | `eval/played_card_rank_known_by_policy/0` |

Frozen YAML without `METRICS` translates the old `XP_LOGGING` budget into score
curves. An explicit selection takes precedence. Plots always require opt-in.
Use the original code revision to resume an existing training allocation.
The recovery check still requires matching source, devices and frozen settings.
Exported inference weights can be evaluated separately.

## Adding a metric

Start with a test in [tests/src/rl/metrics](../tests/src/rl/metrics) that
selects just the new name. Register it with the compatible measurements in
[selection.py](../src/rl/metrics/selection.py) or, for a cloning batch, in
[cloning.py](../src/rl/metrics/cloning.py).

Keep the calculation next to the facts it needs. For example,
`perfect_game_rate` shares the terminal score with `self_play_score` and the
perfect-game count with `perfect_games` in
[episodes.py](../src/rl/metrics/episodes.py). A per-turn observation belongs
in [behaviour.py](../src/rl/metrics/behaviour.py) so it can use the existing
game loop. For a training rate, accumulate its numerator and reuse the
eligible count in [training.py](../src/rl/metrics/training.py). Omit the
rate when that count is zero.

Check that selecting related measurements together preserves their values
and that clearing the selection removes the optional counters. The host
reporter already handles scalar names, coordinates and W&B recovery.
