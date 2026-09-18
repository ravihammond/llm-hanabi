"""Retained cat/dog/rabbit q learning example."""

import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.ndimage import gaussian_filter1d

# P1:[Obs] x[Actions] = [Cat | Dog | Rabbit] x [Sig0 | Sig1 | Sig2 | Show | Bail]
# P2:[Obs] x[Actions] = [Cat(show) | Dog(show) | Rabbit(show) | Sig0 | Sig1 | Sig2] x [Guess Cat | Guess Dog | Guess Rabbit | Bail]

NUM_ANIMALS      = 3
P1_BARRIER_ACTION = NUM_ANIMALS      # 3 - P1 removes barrier, P2 sees true state
P1_BAIL_ACTION    = NUM_ANIMALS + 1  # 4
P2_BAIL_ACTION    = NUM_ANIMALS      # 3
SIGNAL_OFFSET     = NUM_ANIMALS      # P2 obs for signals start at index 3
O2_DUMMY          = 2 * NUM_ANIMALS  # 6 - dummy obs when P1 bails (never indexed into q2)


def softmax(q, T):
  """Normalize the action logits into a probability distribution.

  Args:
      q: Action values or logits for the policy being normalized.
      T: Multiplier applied to the shifted action values.

  Returns:
      Action probabilities with the same shape as the input.
  """

  # Shift the logits before exponentiating, then normalize their weights.
  q = q - np.max(q)
  q = np.exp(T * q)
  return q / np.sum(q)

def get_action(q, T, epsilon):
  """Choose an action using the example's exploration policy.

  Args:
      q: Action values or logits for the policy being normalized.
      T: Inverse temperature multiplying the action values.
      epsilon: Probability of choosing a uniformly random action.

  Returns:
      Selected action index.
  """

  # Make the exploration or greedy choice before returning the policy action.
  if np.random.rand() < epsilon:
    return np.random.randint(len(q))
  q = softmax(q, T)
  a = np.argmax(np.random.multinomial(1, pvals=q))
  return a

def entropy(pi):
  """Compute the policy entropy used by this example.

  Args:
      pi: Action probabilities.

  Returns:
      Scalar entropy objective.
  """

  # Use the existing probability weighting to form the entropy objective.
  return -np.sum(pi * np.log(pi + 1e-8))

def _resolve_second_player_turn(q2, o2, T, epsilon, train, bail_p2, r, belief, state):
  """Sample the second player action and compute both reward targets.

  Args:
      q2: Second player Q table, indexed by observation and action.
      o2: Observation received by the second player.
      T: Inverse temperature multiplying the action values.
      epsilon: Probability of choosing a uniformly random action.
      train: Two flags selecting which players receive Q-value updates.
      bail_p2: Reward when the second player bails out.
      r: Task reward accumulated before the second player acts.
      belief: Conditional animal probabilities for each second-player observation.
      state: Hidden animal index for the current episode.

  Returns:
      The observed Q row, action, task reward, and fictitious reward.
  """

  # Let the second player act, then keep the true and belief-based rewards separate.
  q2_val = q2[o2]
  a2 = get_action(q2_val, T, epsilon * train[1])

  if a2 == P2_BAIL_ACTION:  # P2 bails
    r += bail_p2
    r_fic = r
  else:
    r_fic = r
    if a2 == state:
      r += 10   # correct guess
    else:
      r -= 10   # wrong guess

    # OBL fictitious reward
    if belief is not None:
      probs = belief[o2]
      state_fict = np.argmax(np.random.multinomial(1, pvals=probs))
      if a2 == state_fict:
        r_fic += 10
      else:
        r_fic -= 10
    else:
      r_fic = r

  return q2_val, a2, r, r_fic


def play_game(q1, q2, T, epsilon, step_size, bail_p1, bail_p2, bias, train,
              belief=None, alpha_ent=0.0, r_mix=0.0, conv=None, reveal_reward=-5,
              signal_penalty=0.0):
  """Play one episode and apply the requested table updates.

  Args:
      q1: First player Q table, indexed by hidden animal and action.
      q2: Second player Q table, indexed by observation and action.
      T: Inverse temperature multiplying the action values.
      epsilon: Probability of choosing a uniformly random action.
      step_size: Step size used for the policy or Q-value update.
      bail_p1: Reward when the first player bails out.
      bail_p2: Reward when the second player bails out.
      bias: Probability of replacing a dog signal with signal zero.
      train: Two flags selecting which players receive Q-value updates.
      belief: Conditional animal probabilities for each second-player observation.
      alpha_ent: Weight of the entropy term in the update.
      r_mix: Signed convention reward added to the task reward.
      conv: Convention name controlling the signal reward.
      reveal_reward: Reward added when the first player reveals the animal.
      signal_penalty: Reward adjustment for signalling when the animal is dog.

  Returns:
      The policy tables, task reward, and second-player observation/animal pair.
  """

  # Draw the hidden animal and first action before resolving the second player.
  state = np.random.randint(NUM_ANIMALS)  # 0=cat, 1=dog, 2=rabbit
  q1_val = q1[state]
  a1 = get_action(q1_val, T, epsilon * train[0])
  r = 0

  if a1 == P1_BAIL_ACTION:  # P1 bails
    r = bail_p1
    error = r - q1_val[a1]
    if train[0] > 0:
      q1[state][a1] += error * step_size
    o2 = O2_DUMMY

  else:
    r_conv = 0
    if a1 < NUM_ANIMALS:  # P1 sends cheap talk (signal 0/1/2)
      o2 = a1 + SIGNAL_OFFSET  # 3, 4, or 5
      # biased channel: with prob `bias`, if state==1 (dog) the signal becomes signal 0
      if (np.random.rand() < bias) and (state == 1):
        o2 = SIGNAL_OFFSET  # signal 0

      if state == 1:  # dog: apply signal penalty
        r_conv += signal_penalty

      if conv == "dog-signal-2":
        # positive reward for correctly signalling dog (a1==1 when state==1)
        # negative reward for wrongly signalling dog when it's cat or rabbit (a1==1, state==0,2)
        if a1 == 1 and state == 1 and r_mix > 0:
          r_conv = r_mix
        elif a1 == 1 and state != 1 and r_mix < 0:
          r_conv = r_mix
      elif conv is not None:
        raise ValueError(f"Invalid conv: {conv}")
    

    elif a1 == P1_BARRIER_ACTION:  # P1 removes barrier — P2 sees true state
      o2 = state
      r = reveal_reward

    q2_val, a2, r, r_fic = _resolve_second_player_turn(
        q2, o2, T, epsilon, train, bail_p2, r, belief, state)

    if train[0] > 0:
      error = r + r_conv - q1_val[a1]
      q1[state][a1] += error * step_size
      if alpha_ent > 0.0:
        pi1 = softmax(q1[state], T)
        H1 = -np.sum(pi1 * np.log(pi1 + 1e-8))
        q1[state] += alpha_ent * (-T * pi1 * (np.log(pi1 + 1e-8) + H1))
    if train[1] > 0:
      error = r_fic - q2_val[a2]
      q2[o2][a2] += error * step_size
      if alpha_ent > 0.0:
        pi2 = softmax(q2[o2], T)
        H2 = -np.sum(pi2 * np.log(pi2 + 1e-8))
        q2[o2] += alpha_ent * (-T * pi2 * (np.log(pi2 + 1e-8) + H2))

  return q1, q2, r, [o2, state]


# Q1: [NUM_ANIMALS, NUM_ANIMALS+2] = [3, 5]
# Q2: [2*NUM_ANIMALS, NUM_ANIMALS+1] = [6, 4]

def get_SP_agent(alpha_ent=0.0, conv=None, r_mix=0.0, signal_penalty=0.0):
  """Train one self-play pair and record training and evaluation rewards.

  Args:
      alpha_ent: Weight of the entropy term in the update.
      conv: Convention name controlling the signal reward.
      r_mix: Signed convention reward added to the task reward.
      signal_penalty: Reward adjustment for signalling when the animal is dog.

  Returns:
      Both trained policy tables and their training/evaluation reward histories.
  """

  # Initialize both tables, then alternate training with the existing evaluation step.
  q1 = np.zeros([NUM_ANIMALS, NUM_ANIMALS + 2]) + 10  # [3, 5]
  q2 = np.zeros([2 * NUM_ANIMALS, NUM_ANIMALS + 1]) + 10  # [6, 4]
  T = 1
  epsilon = 0.3
  step_size = 0.1
  bail_p1 = 1.0
  bail_p2 = 0.5
  bias = 0.01
  n_episode = 10000
  res      = np.zeros(n_episode)
  res_test = np.zeros(n_episode)
  for i in range(n_episode):
    q1, q2, r, _ = play_game(q1, q2, T, epsilon * (1 - i * 1.0 / n_episode),
                              step_size, bail_p1, bail_p2, bias, [1, 1],
                              alpha_ent=alpha_ent, r_mix=r_mix, conv=conv,
                              signal_penalty=signal_penalty)
    _, _, r_test, _ = play_game(q1, q2, 10, 0, step_size, bail_p1, bail_p2, bias, [0, 0],
                                signal_penalty=signal_penalty)
    res[i]      = r
    res_test[i] = r_test
  return q1, q2, res, res_test


def train_and_evaluate_SP(n_seeds, n_trials, kwargs):
  """Train independent pairs and evaluate every cross-play pairing.

  Args:
      n_seeds: Number of independently trained policy pairs.
      n_trials: Number of evaluation games per policy pairing.
      kwargs: Keyword arguments forwarded to self-play training.

  Returns:
      The mean score matrix and mean score over distinct-seed pairings.
  """

  # Train each pair first so every matrix entry uses the same final policies.
  agents  = []
  rewards = []
  for _ in range(n_seeds):
    q1, q2, res, res_test = get_SP_agent(**kwargs)
    agents.append([q1, q2])
    rewards.append([res, res_test])
  average = 0.0
  XPs = np.zeros([n_seeds, n_seeds])
  for i in range(n_seeds):
    for j in range(n_seeds):
      for _ in range(n_trials):
        _, _, r_test, _ = play_game(agents[i][0], agents[j][1], 10, 0, 0, 1.0, 0.5, 0.01, [0, 0])
        XPs[i, j] += r_test
        if i != j:
          average += r_test
  XPs_sp  = XPs / n_trials
  average = average / (n_trials * (n_seeds * (n_seeds - 1)))
  return XPs_sp, average


def _mark_policy(ax, q):
  """Mark each maximizing action and annotate the Q values.

  Args:
      ax: Matplotlib axes on which to mark each greedy action.
      q: Action values or logits for the policy being normalized.

  Returns:
      None. The supplied axes are updated in place.
  """

  # Walk the observation rows and highlight the action with the largest value.
  from matplotlib.patches import Rectangle
  for row in range(q.shape[0]):
    col = int(np.argmax(q[row]))
    ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1,
                            linewidth=2, edgecolor='white', facecolor='none'))
  vmin, vmax = q.min(), q.max()
  span = (vmax - vmin) if vmax != vmin else 1.0
  for row in range(q.shape[0]):
    for col in range(q.shape[1]):
      norm = (q[row, col] - vmin) / span
      color = "white" if norm > 0.6 else "black"
      ax.text(col, row, f"{q[row, col]:.1f}",
              ha="center", va="center", fontsize=9, color=color)


def plot_q_values(agents, save_dir, filename="qvalues.png", title=""):
  """Save the two player table heatmaps for each trained seed.

  Args:
      agents: Policy-table pairs with their training and evaluation reward histories.
      save_dir: Directory receiving the saved figure.
      filename: Filename of the saved figure within save_dir.
      title: Unused title argument retained for the plotting interface.

  Returns:
      None. The figure is saved to the requested directory.
  """

  # Label the observation and action axes before drawing each policy table.
  import matplotlib.gridspec as gridspec

  q1_obs     = ['Cat', 'Dog', 'Rabbit']
  q1_actions = ['Sig0', 'Sig1', 'Sig2', 'Show', 'Bail']
  q2_obs     = ['Cat(show)', 'Dog(show)', 'Rabbit(show)', 'Sig0', 'Sig1', 'Sig2']
  q2_actions = ['Guess Cat', 'Guess Dog', 'Guess Rabbit', 'Bail']

  n_seeds = len(agents)
  fig = plt.figure(figsize=(4 * n_seeds, 7))
  gs = gridspec.GridSpec(2, n_seeds, figure=fig, hspace=0.35, wspace=0.3)

  for s, (q1, q2, _, _) in enumerate(agents):
    ax = fig.add_subplot(gs[0, s])
    im = ax.imshow(q1, vmin=-10, vmax=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    _mark_policy(ax, q1)
    if n_seeds > 1: ax.set_title(f'Q1 seed {s}', fontsize=9)
    ax.set_xticks(range(len(q1_actions))); ax.set_xticklabels(q1_actions, rotation=30, ha='right', fontsize=8)
    ax.set_yticks(range(len(q1_obs)));     ax.set_yticklabels(q1_obs, fontsize=8)
    if s == 0: ax.set_ylabel('Obs')

    ax = fig.add_subplot(gs[1, s])
    im = ax.imshow(q2, vmin=-10, vmax=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    _mark_policy(ax, q2)
    if n_seeds > 1: ax.set_title(f'Q2 seed {s}', fontsize=9)
    ax.set_xticks(range(len(q2_actions))); ax.set_xticklabels(q2_actions, rotation=30, ha='right', fontsize=8)
    ax.set_yticks(range(len(q2_obs)));     ax.set_yticklabels(q2_obs, fontsize=8)
    if s == 0: ax.set_ylabel('Obs')

  os.makedirs(save_dir, exist_ok=True)
  plt.savefig(os.path.join(save_dir, filename), bbox_inches='tight', pad_inches=0.1)
  plt.close()


def plot_xp_matrix(XPs, save_dir, filename="xp.png", title=""):
  """Save the score matrix with self-play and cross-play statistics.

  Args:
      XPs: Cross-play score matrix with first-player rows and second-player columns.
      save_dir: Directory receiving the saved figure.
      filename: Filename of the saved figure within save_dir.
      title: Optional title supplied by the caller.

  Returns:
      None. The figure is saved at the caller's requested location.
  """

  # Draw the score matrix, then summarize its diagonal and cross-play entries.
  n_seeds = len(XPs)
  fig, ax = plt.subplots(figsize=(6, 5))
  if title:
    fig.suptitle(title, fontsize=10)
  im = ax.imshow(XPs, vmin=-10, vmax=10)
  fig.colorbar(im, ax=ax, fraction=0.046)
  ax.set_xlabel('P2 seed')
  ax.set_ylabel('P1 seed')
  ax.set_xticks(range(n_seeds))
  ax.set_yticks(range(n_seeds))

  sp_vals = np.diag(XPs)
  xp_mask = ~np.eye(n_seeds, dtype=bool)
  xp_vals = XPs[xp_mask]
  sp_mean, sp_sem = sp_vals.mean(), sp_vals.std() / np.sqrt(len(sp_vals))
  if len(xp_vals) > 0:
    xp_mean, xp_sem = xp_vals.mean(), xp_vals.std() / np.sqrt(len(xp_vals))
    ax.set_title(f'SP: {sp_mean:.1f}±{sp_sem:.1f}   XP: {xp_mean:.1f}±{xp_sem:.1f}')
  else:
    ax.set_title(f'SP: {sp_mean:.1f}')

  os.makedirs(save_dir, exist_ok=True)
  plt.savefig(os.path.join(save_dir, filename), bbox_inches='tight')
  plt.close()


if __name__ == "__main__":
  results_dir = "./results/q_learning"
  os.makedirs(results_dir, exist_ok=True)

  # alpha_ent_values   = [0.0, 0.1, 0.5, 0.75, 1.0, 1.25, 1.5, 2.5, 5.0, 10.0]
  # conv_values        = [None, "dog-signal-2"]
  # r_mix_values       = [-10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0]
  # signal_pen_values  = [0.0, -5.0, -10.0]
  alpha_ent_values = [0.0]
  conv_values      = [None]
  r_mix_values     = [0.0]
  signal_pen_values = [-6.0]
  n_seeds  = 1
  n_trials = 100

  for signal_penalty in signal_pen_values:
    for conv in conv_values:
      r_mix_sweep = r_mix_values if conv is not None else [0.0]
      for r_mix in r_mix_sweep:
        for alpha_ent in alpha_ent_values:
          conv_str = conv if conv is not None else "none"
          sp_str   = f"_sp{signal_penalty:.0f}" if signal_penalty != 0.0 else ""
          save_dir = os.path.join(results_dir, f"alpha{alpha_ent}", f"conv_{conv_str}{sp_str}")
          filename = f"rmix{r_mix:.2f}.png"
          title    = f"alpha_ent={alpha_ent}  conv={conv_str}  r_mix={r_mix:.2f}  sp={signal_penalty:.0f}"
          print(f"Training: {title}")

          # Train n_seeds agents
          agents = []
          for _ in range(n_seeds):
            q1, q2, res, res_test = get_SP_agent(alpha_ent=alpha_ent, conv=conv, r_mix=r_mix,
                                                  signal_penalty=signal_penalty)
            agents.append((q1, q2, res, res_test))

          # Compute XP matrix
          XPs = np.zeros([n_seeds, n_seeds])
          for i in range(n_seeds):
            for j in range(n_seeds):
              for _ in range(n_trials):
                _, _, r_xp, _ = play_game(agents[i][0], agents[j][1], 10, 0, 0, 1.0, 0.5, 0.01, [0, 0],
                                          signal_penalty=signal_penalty)
                XPs[i, j] += r_xp
          XPs /= n_trials

          stem = filename.replace('.png', '')
          plot_q_values(agents, save_dir=save_dir, filename=f"{stem}_q.png",  title=title)
          plot_xp_matrix(XPs,   save_dir=save_dir, filename=f"{stem}_xp.png", title=title)
