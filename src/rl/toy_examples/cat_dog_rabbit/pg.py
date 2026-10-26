"""Retained cat/dog/rabbit pg example."""

import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.ndimage import gaussian_filter1d

# Policy gradient (REINFORCE) version of the cat/dog/rabbit game.
# Instead of Q-tables, each agent maintains logit tables θ1, θ2.
# Policy:  π(a|s) = softmax(θ[s])
# Update:  θ[s] += α * r * (e_a - π(·|s))   [REINFORCE log-prob gradient]
# Entropy: θ[s] += α_ent * (-π * (log π + H)) [same closed-form as Q-learning version]

# θ1: [Obs] x [Actions] = [Cat | Dog | Rabbit] x [Sig0 | Sig1 | Sig2 | Show | Bail]
# θ2: [Obs] x [Actions] = [Cat(show) | Dog(show) | Rabbit(show) | Sig0 | Sig1 | Sig2]
#                        x [Guess Cat | Guess Dog | Guess Rabbit | Bail]

NUM_ANIMALS       = 3
P1_BARRIER_ACTION = NUM_ANIMALS      # 3
P1_BAIL_ACTION    = NUM_ANIMALS + 1  # 4
P2_BAIL_ACTION    = NUM_ANIMALS      # 3
SIGNAL_OFFSET     = NUM_ANIMALS      # P2 signal obs start at index 3
O2_DUMMY          = 2 * NUM_ANIMALS  # 6


def softmax(logits):
  """Normalize the action logits into a probability distribution.

  Args:
      logits: Policy logits in the example's established action ordering.

  Returns:
      Action probabilities with the same shape as the input.
  """

  # Shift the logits before exponentiating, then normalize their weights.
  logits = logits - np.max(logits)
  e = np.exp(logits)
  return e / np.sum(e)


def get_action(logits, greedy=False):
  """Choose an action using the example's exploration policy.

  Args:
      logits: Policy logits in the example's established action ordering.
      greedy: Whether to choose the maximum-probability action without sampling.

  Returns:
      Selected action index.
  """

  # Make the exploration or greedy choice before returning the policy action.
  pi = softmax(logits)
  if greedy:
    return int(np.argmax(pi))
  return int(np.argmax(np.random.multinomial(1, pvals=pi)))


def _simulate(theta1, theta2, bail_p1, bail_p2, bias, conv, r_mix, greedy=False):
  """Sample one episode and retain the fields needed by REINFORCE.

  Args:
      theta1: First player policy logits, indexed by hidden animal and action.
      theta2: Second player policy logits, indexed by observation and action.
      bail_p1: Reward when the first player bails out.
      bail_p2: Reward when the second player bails out.
      bias: Probability of replacing a dog signal with signal zero.
      conv: Convention name controlling the signal reward.
      r_mix: Signed convention reward added to the task reward.
      greedy: Whether to choose the maximum-probability action without sampling.

  Returns:
      Animal, first action/probabilities, task/convention rewards, second observation,
      second action/probabilities, and the second-player reward.
  """

  # Resolve the first action before constructing the second player observation.
  if conv not in (None, "dog-signal-2"):
    raise ValueError(f"Invalid conv: {conv}")
  state = np.random.randint(NUM_ANIMALS)
  pi1   = softmax(theta1[state])
  a1    = get_action(theta1[state], greedy=greedy)
  r = 0; r_conv = 0

  if a1 == P1_BAIL_ACTION:  # P1 bails
    return state, a1, pi1, bail_p1, 0, O2_DUMMY, -1, None, bail_p1

  if a1 < NUM_ANIMALS:  # cheap talk
    o2 = a1 + SIGNAL_OFFSET
    if np.random.rand() < bias and state == 1:
      o2 = SIGNAL_OFFSET
    if conv == "dog-signal-2":
      if state == 1 and a1 == 1 and r_mix > 0: r_conv = r_mix
      elif state == 0 and a1 == 1 and r_mix < 0: r_conv = r_mix
  elif a1 == P1_BARRIER_ACTION:  # barrier removed
    o2 = state
    r  = -5

  pi2 = softmax(theta2[o2])
  a2  = get_action(theta2[o2], greedy=greedy)
  if a2 == P2_BAIL_ACTION:  # P2 bails
    r += bail_p2
  else:
    r += 10 if a2 == state else -10

  return state, a1, pi1, r, r_conv, o2, a2, pi2, r  # r_fic = r (no OBL)


def _batch_update(theta1, theta2, traj, step_size, alpha_ent):
  """Apply the existing per-observation REINFORCE update in place.

  Args:
      theta1: First player policy logits, indexed by hidden animal and action.
      theta2: Second player policy logits, indexed by observation and action.
      traj: Episode tuples containing states, actions, probabilities, and rewards.
      step_size: Step size used for the policy or Q-value update.
      alpha_ent: Weight of the entropy term in the update.

  Returns:
      None. Both policy tables are updated in place.
  """

  # Collect the batch fields, then update each player using its observation baseline.
  states = np.array([t[0] for t in traj])
  a1s    = np.array([t[1] for t in traj])
  r1s    = np.array([t[3] + t[4] for t in traj], dtype=float)  # r + r_conv
  o2s    = np.array([t[5] for t in traj])
  a2s    = np.array([t[6] for t in traj])
  r2s    = np.array([t[8] for t in traj], dtype=float)          # r_fic
  N = len(traj)

  for s in range(theta1.shape[0]):
    mask_s = states == s
    if not np.any(mask_s): continue
    V1  = np.mean(r1s[mask_s])
    pi1 = softmax(theta1[s])
    for a in range(theta1.shape[1]):
      mask_sa = mask_s & (a1s == a)
      if not np.any(mask_sa): continue
      A    = np.mean(r1s[mask_sa]) - V1
      grad = -pi1.copy(); grad[a] += 1
      theta1[s] += step_size * (np.sum(mask_sa) / N) * A * grad
    if alpha_ent > 0.0:
      H = -np.sum(pi1 * np.log(pi1 + 1e-8))
      theta1[s] += alpha_ent * step_size * (-pi1 * (np.log(pi1 + 1e-8) + H))

  for o in range(theta2.shape[0]):
    mask_o = o2s == o
    if not np.any(mask_o): continue
    V2  = np.mean(r2s[mask_o])
    pi2 = softmax(theta2[o])
    for a in range(theta2.shape[1]):
      mask_oa = mask_o & (a2s == a)
      if not np.any(mask_oa): continue
      A    = np.mean(r2s[mask_oa]) - V2
      grad = -pi2.copy(); grad[a] += 1
      theta2[o] += step_size * (np.sum(mask_oa) / N) * A * grad
    if alpha_ent > 0.0:
      H = -np.sum(pi2 * np.log(pi2 + 1e-8))
      theta2[o] += alpha_ent * step_size * (-pi2 * (np.log(pi2 + 1e-8) + H))


def play_game(theta1, theta2, step_size, bail_p1, bail_p2, bias, train,
              belief=None, alpha_ent=0.0, r_mix=0.0, conv=None, greedy=False):
  """Evaluate one episode without updating either policy table.

  Args:
      theta1: First player policy logits, indexed by hidden animal and action.
      theta2: Second player policy logits, indexed by observation and action.
      step_size: Unused compatibility argument for the shared episode interface.
      bail_p1: Reward when the first player bails out.
      bail_p2: Reward when the second player bails out.
      bias: Probability of replacing a dog signal with signal zero.
      train: Unused compatibility argument for the shared episode interface.
      belief: Unused compatibility argument for the shared episode interface.
      alpha_ent: Unused compatibility argument for the shared episode interface.
      r_mix: Signed convention reward added to the task reward.
      conv: Convention name controlling the signal reward.
      greedy: Whether to choose the maximum-probability action without sampling.

  Returns:
      The policy tables, task reward, and second-player observation/animal pair.
  """

  # Sample the episode once, then return the original policy tables with its score.
  state, a1, pi1, r, r_conv, o2, a2, pi2, r_fic = _simulate(
    theta1, theta2, bail_p1, bail_p2, bias, conv, r_mix, greedy=greedy)
  return theta1, theta2, r, [o2, state]


def get_SP_agent(alpha_ent=0.0, conv=None, r_mix=0.0, batch_size=256):
  """Train one self-play pair and record training and evaluation rewards.

  Args:
      alpha_ent: Weight of the entropy term in the update.
      conv: Convention name controlling the signal reward.
      r_mix: Signed convention reward added to the task reward.
      batch_size: Number of sampled episodes per empirical policy update.

  Returns:
      Both trained policy tables and their training/evaluation reward histories.
  """

  # Initialize both tables, then alternate training with the existing evaluation step.
  theta1 = np.zeros([NUM_ANIMALS, NUM_ANIMALS + 2])      # [3, 5] — uniform init
  theta2 = np.zeros([2 * NUM_ANIMALS, NUM_ANIMALS + 1])  # [6, 4]
  step_size = 0.01
  bail_p1   = 1.0
  bail_p2   = 0.5
  bias      = 0.01
  n_updates = 2000
  res      = np.zeros(n_updates)
  res_test = np.zeros(n_updates)
  for i in range(n_updates):
    traj = [_simulate(theta1, theta2, bail_p1, bail_p2, bias, conv, r_mix)
            for _ in range(batch_size)]
    _batch_update(theta1, theta2, traj, step_size, alpha_ent)
    res[i]      = np.mean([t[3] for t in traj])
    _, _, r_test, _ = play_game(theta1, theta2, 0, bail_p1, bail_p2, bias, [0, 0], greedy=True)
    res_test[i] = r_test
  return theta1, theta2, res, res_test


# ── Plotting ──────────────────────────────────────────────────────────────────

def _mark_policy(ax, theta):
  """Mark the maximizing action in every policy row.

  Args:
      ax: Matplotlib axes on which to mark each greedy action.
      theta: Policy logit table, indexed by observation and action.

  Returns:
      None. The supplied axes are updated in place.
  """

  # Walk the observation rows and highlight the action with the largest value.
  from matplotlib.patches import Rectangle
  for row in range(theta.shape[0]):
    col = int(np.argmax(theta[row]))
    ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1,
                            linewidth=2, edgecolor='white', facecolor='none'))


def plot_q_values(agents, save_dir, filename="logits.png", title=""):
  """Save the two player logit heatmaps for each trained seed.

  Args:
      agents: Policy-table pairs with their training and evaluation reward histories.
      save_dir: Directory receiving the saved figure.
      filename: Filename of the saved figure within save_dir.
      title: Optional title supplied by the caller.

  Returns:
      None. The figure is saved to the requested directory.
  """

  # Label the observation and action axes before drawing each policy table.
  import matplotlib.gridspec as gridspec

  t1_obs     = ['Cat', 'Dog', 'Rabbit']
  t1_actions = ['Sig0', 'Sig1', 'Sig2', 'Show', 'Bail']
  t2_obs     = ['Cat(show)', 'Dog(show)', 'Rabbit(show)', 'Sig0', 'Sig1', 'Sig2']
  t2_actions = ['Guess Cat', 'Guess Dog', 'Guess Rabbit', 'Bail']

  n_seeds = len(agents)
  fig = plt.figure(figsize=(4 * n_seeds, 8))
  if title:
    fig.suptitle(title, fontsize=12)
  gs = gridspec.GridSpec(2, n_seeds, figure=fig, hspace=0.5, wspace=0.4)

  for s, (t1, t2, _, _) in enumerate(agents):
    ax = fig.add_subplot(gs[0, s])
    im = ax.imshow(t1, vmin=-10, vmax=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    _mark_policy(ax, t1)
    ax.set_title(f'θ1 (P1) seed {s}')
    ax.set_xticks(range(len(t1_actions))); ax.set_xticklabels(t1_actions, rotation=30, ha='right', fontsize=7)
    ax.set_yticks(range(len(t1_obs)));     ax.set_yticklabels(t1_obs, fontsize=7)
    if s == 0: ax.set_ylabel('Obs')

    ax = fig.add_subplot(gs[1, s])
    im = ax.imshow(t2, vmin=-10, vmax=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    _mark_policy(ax, t2)
    ax.set_title(f'θ2 (P2) seed {s}')
    ax.set_xticks(range(len(t2_actions))); ax.set_xticklabels(t2_actions, rotation=30, ha='right', fontsize=7)
    ax.set_yticks(range(len(t2_obs)));     ax.set_yticklabels(t2_obs, fontsize=7)
    if s == 0: ax.set_ylabel('Obs')

  os.makedirs(save_dir, exist_ok=True)
  plt.savefig(os.path.join(save_dir, filename), bbox_inches='tight')
  plt.close()


def plot_training_curves(agents, save_dir, filename="curves.png", title=""):
  """Save smoothed training and evaluation reward curves.

  Args:
      agents: Policy-table pairs with their training and evaluation reward histories.
      save_dir: Directory receiving the saved figure.
      filename: Filename of the saved figure within save_dir.
      title: Optional title supplied by the caller.

  Returns:
      None. The figure is saved to the requested directory.
  """

  # Draw each seed on shared axes so training and evaluation remain comparable.
  fig, ax = plt.subplots(figsize=(8, 4))
  if title:
    fig.suptitle(title, fontsize=10)
  for s, (_, _, res, res_test) in enumerate(agents):
    ax.plot(gaussian_filter1d(res,      sigma=40), color='blue', alpha=0.4,                label='train' if s == 0 else None)
    ax.plot(gaussian_filter1d(res_test, sigma=40), color='red',  alpha=0.4, linestyle='--', label='test'  if s == 0 else None)
  ax.set_xlabel('Episode')
  ax.set_ylabel('Reward')
  ax.legend(fontsize=6, ncol=2)
  os.makedirs(save_dir, exist_ok=True)
  plt.savefig(os.path.join(save_dir, filename), bbox_inches='tight')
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
  xp_mean, xp_sem = xp_vals.mean(), xp_vals.std() / np.sqrt(len(xp_vals))
  ax.set_title(f'SP: {sp_mean:.1f}±{sp_sem:.1f}   XP: {xp_mean:.1f}±{xp_sem:.1f}')

  os.makedirs(save_dir, exist_ok=True)
  plt.savefig(os.path.join(save_dir, filename), bbox_inches='tight')
  plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
  results_dir = "./results/pg"
  os.makedirs(results_dir, exist_ok=True)

  # alpha_ent_values = [0.0, 0.1, 0.5, 0.75, 1.0, 1.25, 1.5, 2.5, 5.0, 10.0]
  # conv_values      = [None, "dog-signal-2"]
  # r_mix_values     = [-10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0]
  alpha_ent_values = [0.0, 0.01, 0.05, 0.1]
  conv_values      = [None]
  r_mix_values     = [0.0]
  n_seeds  = 10
  n_trials = 100

  for conv in conv_values:
    r_mix_sweep = r_mix_values if conv is not None else [0.0]
    for r_mix in r_mix_sweep:
      for alpha_ent in alpha_ent_values:
        conv_str = conv if conv is not None else "none"
        save_dir = os.path.join(results_dir, f"alpha{alpha_ent}", f"conv_{conv_str}")
        stem     = f"rmix{r_mix:.2f}"
        title    = f"alpha_ent={alpha_ent}  conv={conv_str}  r_mix={r_mix:.2f}"
        print(f"Training: {title}")

        agents = []
        for _ in range(n_seeds):
          t1, t2, res, res_test = get_SP_agent(alpha_ent=alpha_ent, conv=conv, r_mix=r_mix)
          agents.append((t1, t2, res, res_test))

        XPs = np.zeros([n_seeds, n_seeds])
        for i in range(n_seeds):
          for j in range(n_seeds):
            for _ in range(n_trials):
              _, _, r_xp, _ = play_game(agents[i][0], agents[j][1], 0, 1.0, 0.5, 0.01, [0, 0], greedy=True)
              XPs[i, j] += r_xp
        XPs /= n_trials

        plot_q_values(agents, save_dir=save_dir, filename=f"{stem}_logits.png", title=title)
        plot_xp_matrix(XPs,          save_dir=save_dir, filename=f"{stem}_xp.png",     title=title)
        plot_training_curves(agents, save_dir=save_dir, filename=f"{stem}_curves.png", title=title)
