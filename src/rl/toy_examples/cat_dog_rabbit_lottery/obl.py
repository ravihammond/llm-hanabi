"""Sampled NumPy belief hierarchies for the retained animal lottery example."""

from rl.toy_examples.cat_dog_rabbit_lottery.q_learning import (play_game, plot_q_values, plot_xp_matrix,
                         NUM_ANIMALS, NUM_P1_OBS, O2_DUMMY)
import numpy as np
import os


def get_belief(q_hierarchy, T, bail_p1, bail_p2, bias, sample, level,
               p_lottery=0.5, r_lottery=5.0, p_ticket=0.5, reveal_reward=-5):
  """Estimate player two's belief over the six hidden animal/ticket states.

  Args:
      q_hierarchy: Sequence of player-one/player-two Q-table pairs by hierarchy level.
      T: Multiplier applied to action values before softmax sampling.
      bail_p1: Reward when player one bails out.
      bail_p2: Reward when player two bails out.
      bias: Probability that a dog signal is replaced with signal zero.
      sample: Whether to sample a hierarchy level for each belief rollout.
      level: Highest available hierarchy level, or fixed level when sampling is off.
      p_lottery: Probability that a ticket triggers the signal-one lottery bonus.
      r_lottery: Joint reward bonus when the lottery fires.
      p_ticket: Probability that player one receives a lottery ticket.
      reveal_reward: Reward assigned when player one reveals the animal.

  Returns:
      Array of shape [7, 6] containing normalized, Laplace-smoothed counts.
  """

  # Start with one count per hidden state, then count episodes where player two acts.
  belief = np.zeros([2 * NUM_ANIMALS + 1, NUM_P1_OBS]) + 1   # Laplace prior
  for _ in range(10000):
    this_level = np.random.randint(level + 1) if sample else level
    q1 = q_hierarchy[this_level][0]
    q2 = q_hierarchy[this_level][1]
    _, _, _, info = play_game(
        q1, q2, T, 0.0, 0, bail_p1, bail_p2, bias, [0, 0],
        p_lottery=p_lottery, r_lottery=r_lottery, p_ticket=p_ticket,
        reveal_reward=reveal_reward)
    o2, state, has_lottery = info
    if o2 != O2_DUMMY:   # P2 actually acted
      hidden = has_lottery * NUM_ANIMALS + state
      belief[o2, hidden] += 1

  # Normalize each observation row after collecting its hidden-state counts.
  belief = belief / np.sum(belief, axis=1, keepdims=True)
  return belief


def get_OBL_policy(n_levels, T=1, epsilon=0.3, step_size=0.1, n_episode=40000,
                   bias=0.01, bail_p1=1.0, bail_p2=0.5, reveal_reward=-5,
                   p_lottery=0.5, r_lottery=5.0, p_ticket=0.5):
  """Build a lottery OBL hierarchy from optimistic initial action values.

  Args:
      n_levels: Number of hierarchy updates after the initial level.
      T: Multiplier applied to action values before softmax sampling.
      epsilon: Probability of choosing a uniformly random action.
      step_size: Learning rate for the tabular action-value updates.
      n_episode: Number of training episodes for each learned policy pair.
      bias: Probability that a dog signal is replaced with signal zero.
      bail_p1: Reward when player one bails out.
      bail_p2: Reward when player two bails out.
      reveal_reward: Reward assigned when player one reveals the animal.
      p_lottery: Probability that a ticket triggers the signal-one lottery bonus.
      r_lottery: Joint reward bonus when the lottery fires.
      p_ticket: Probability that player one receives a lottery ticket.

  Returns:
      Hierarchy of Q-table pairs and matching training/evaluation reward arrays.
  """

  # Keep the initial optimistic level, then learn each successor from its belief.
  opt_init = 10
  sample   = False

  q1 = np.zeros([NUM_P1_OBS, NUM_ANIMALS + 2]) + opt_init   # [6, 5]
  q2 = np.zeros([2 * NUM_ANIMALS, NUM_ANIMALS + 1]) + opt_init  # [6, 4]
  q_hierarchy = [[q1, q2]]
  res_s       = [[np.zeros(n_episode), np.zeros(n_episode)]]

  game_kw = dict(p_lottery=p_lottery, r_lottery=r_lottery, p_ticket=p_ticket,
                 reveal_reward=reveal_reward)

  for level in range(n_levels):
    q1_l   = np.zeros([NUM_P1_OBS, NUM_ANIMALS + 2]) + opt_init
    q2_l   = np.zeros([2 * NUM_ANIMALS, NUM_ANIMALS + 1]) + opt_init
    belief = get_belief(
        q_hierarchy, T, bail_p1, bail_p2, bias, sample, level,
        **game_kw)

    res      = np.zeros(n_episode)
    res_test = np.zeros(n_episode)
    for i in range(n_episode):
      q1_l, q2_l, r, _ = play_game(
          q1_l, q2_l, T, epsilon * (1 - i / n_episode), step_size,
          bail_p1, bail_p2, bias, [1, 1], belief=belief, **game_kw)
      res[i] = r
      _, _, r_test, _ = play_game(
          q1_l, q2_l, 10, 0, 0, bail_p1, bail_p2, bias, [0, 0],
          **game_kw)
      res_test[i] = r_test

    q_hierarchy.append([q1_l, q2_l])
    res_s.append([res, res_test])

  return q_hierarchy, res_s


if __name__ == "__main__":
  n_levels  = 5
  n_seeds   = 5
  n_trials  = 100
  T         = 0.5
  epsilon   = 1.0
  step_size = 0.01
  n_episode = 100000
  bias      = 0.0

  configs = [
      # (bail_p1, bail_p2, reveal_reward, p_lottery, r_lottery, p_ticket)
      (1.0, 0.5, -5,  0.5,  5.0, 0.5),
      (1.0, 0.5, -5,  0.5, 15.0, 0.5),
      (1.0, 0.5, -5,  0.9,  5.0, 0.5),
  ]

  for bail_p1, bail_p2, reveal_reward, p_lottery, r_lottery, p_ticket in configs:
    tag = (f"rev{reveal_reward}_abail{bail_p1}_bbail{bail_p2}"
           f"_plot{p_lottery:.1f}_rlot{r_lottery:.0f}_ptick{p_ticket:.1f}")
    results_dir = os.path.join("./results/obl", tag)
    os.makedirs(results_dir, exist_ok=True)
    print(f"\n=== {tag} ===")

    all_hierarchies = []
    all_res_s       = []
    for seed in range(n_seeds):
      print(f"  Training seed {seed + 1}/{n_seeds} ...")
      q_hierarchy, res_s = get_OBL_policy(
          n_levels, T=T, epsilon=epsilon, step_size=step_size,
          n_episode=n_episode, bias=bias,
          bail_p1=bail_p1, bail_p2=bail_p2, reveal_reward=reveal_reward,
          p_lottery=p_lottery, r_lottery=r_lottery, p_ticket=p_ticket)
      all_hierarchies.append(q_hierarchy)
      all_res_s.append(res_s)

    for level in range(n_levels + 1):
      level_dir = os.path.join(results_dir, f"level_{level}")

      agents = [
          (all_hierarchies[s][level][0],
           all_hierarchies[s][level][1],
           all_res_s[s][level][0],
           all_res_s[s][level][1])
          for s in range(n_seeds)
      ]

      XPs = np.zeros([n_seeds, n_seeds])
      for i in range(n_seeds):
        for j in range(n_seeds):
          for _ in range(n_trials):
            _, _, r_xp, _ = play_game(
                agents[i][0], agents[j][1], 10, 0, 0,
                bail_p1, bail_p2, bias, [0, 0],
                p_lottery=p_lottery, r_lottery=r_lottery, p_ticket=p_ticket,
                reveal_reward=reveal_reward)
            XPs[i, j] += r_xp
      XPs /= n_trials

      title = f"OBL  level={level}  {tag}"
      plot_q_values(agents, save_dir=level_dir, filename="q_values.png",  title=title)
      plot_xp_matrix(XPs,   save_dir=level_dir, filename="xp_matrix.png", title=title)
      print(f"  Level {level} saved to {level_dir}/")
