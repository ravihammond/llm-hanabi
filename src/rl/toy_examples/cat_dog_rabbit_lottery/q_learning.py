"""NumPy self-play and plotting for the retained animal lottery example."""

import numpy as np
import matplotlib.pyplot as plt
import os

# cat_dog_rabbit_lottery:
# Alice (P1) observes BOTH the animal state AND a binary_flag (has_lottery).
# P1 obs index: has_lottery * NUM_ANIMALS + state   (0..5)
#   0=cat_no, 1=dog_no, 2=rabbit_no, 3=cat_yes, 4=dog_yes, 5=rabbit_yes
# P1 actions: [Sig0 | Sig1 | Sig2 | Show | Bail]
#
# Lottery mechanic:
#   If P1 plays Sig1 (action 1) AND has_lottery==1:
#     with prob p_lottery → both players receive r_lottery bonus; P2 still guesses the animal
#     with prob 1-p_lottery → lottery doesn't fire; game continues normally
#
# P2 obs (unchanged): [Cat(show)|Dog(show)|Rabbit(show)|Sig0|Sig1|Sig2] x [GuessCat|GuessDog|GuessRabbit|Bail]
# P2 does NOT observe the lottery ticket.
#
# Q1: [NUM_P1_OBS, NUM_ANIMALS+2] = [6, 5]
# Q2: [2*NUM_ANIMALS,  NUM_ANIMALS+1] = [6, 4]
# belief (OBL): [2*NUM_ANIMALS+1, NUM_P1_OBS] = [7, 6]  (o2 → hidden-state distribution)

NUM_ANIMALS       = 3
NUM_P1_OBS        = 2 * NUM_ANIMALS   # 6
P1_BARRIER_ACTION = NUM_ANIMALS       # 3 – P1 removes barrier; P2 sees true state
P1_BAIL_ACTION    = NUM_ANIMALS + 1   # 4
SIGNAL_1_ACTION   = 1                 # lottery trigger
P2_BAIL_ACTION    = NUM_ANIMALS       # 3
SIGNAL_OFFSET     = NUM_ANIMALS       # P2 obs for signals start at index 3
O2_DUMMY          = 2 * NUM_ANIMALS   # 6 – sentinel when P2 does not act


def softmax(q, T):
  """Convert action values into a normalized sampling distribution.

  Args:
      q: Action values for one observation.
      T: Multiplier applied to action values before softmax sampling.

  Returns:
      Probabilities in the same action order as q.
  """

  # Center the values before exponentiating to keep the normalization stable.
  q = q - np.max(q)
  q = np.exp(T * q)
  return q / np.sum(q)


def get_action(q, T, epsilon):
  """Choose an exploratory action or sample the softmax policy.

  Args:
      q: Action values for one observation.
      T: Multiplier applied to action values before softmax sampling.
      epsilon: Probability of choosing a uniformly random action.

  Returns:
      Integer index of the chosen action.
  """

  # Draw the exploration decision before sampling the selected action branch.
  if np.random.rand() < epsilon:
    return np.random.randint(len(q))
  return np.argmax(np.random.multinomial(1, pvals=softmax(q, T)))


def play_game(q1, q2, T, epsilon, step_size, bail_p1, bail_p2, bias, train,
              belief=None, p_lottery=0.5, r_lottery=5.0, p_ticket=0.5,
              reveal_reward=-5):
  """Play one lottery episode and update the enabled Q-tables.

  Args:
      q1: Player-one action values indexed by hidden state and action.
      q2: Player-two action values indexed by observation and action.
      T: Multiplier applied to action values before softmax sampling.
      epsilon: Probability of choosing a uniformly random action.
      step_size: Learning rate for the tabular action-value updates.
      bail_p1: Reward when player one bails out.
      bail_p2: Reward when player two bails out.
      bias: Probability that a dog signal is replaced with signal zero.
      train: Two update flags, one for each player.
      belief: Optional player-two belief rows used to sample fictitious hidden states.
      p_lottery: Probability that a ticket triggers the signal-one lottery bonus.
      r_lottery: Joint reward bonus when the lottery fires.
      p_ticket: Probability that player one receives a lottery ticket.
      reveal_reward: Reward assigned when player one reveals the animal.

  Returns:
      Updated q1 and q2, joint reward, and [o2, state, has_lottery].
      The observation is O2_DUMMY when player one bails out.
  """

  # Draw the hidden animal and ticket before choosing player one's action.
  state       = np.random.randint(NUM_ANIMALS)
  has_lottery = int(np.random.rand() < p_ticket)
  obs1        = has_lottery * NUM_ANIMALS + state   # P1's Q-table row
  q1_val      = q1[obs1]
  a1          = get_action(q1_val, T, epsilon * train[0])
  r = 0

  # ── Lottery fire ──────────────────────────────────────────────────────────
  if a1 == SIGNAL_1_ACTION and has_lottery == 1 and np.random.rand() < p_lottery:
    r = r_lottery  # joint bonus; game continues, P2 still guesses the animal

  # ── P1 bails ──────────────────────────────────────────────────────────────
  if a1 == P1_BAIL_ACTION:
    r = bail_p1
    if train[0] > 0:
      q1[obs1][a1] += (r - q1_val[a1]) * step_size
    return q1, q2, r, [O2_DUMMY, state, has_lottery]

  # ── P1 signals or shows ───────────────────────────────────────────────────
  if a1 < NUM_ANIMALS:   # cheap-talk signal (0/1/2)
    o2 = a1 + SIGNAL_OFFSET   # 3, 4, or 5
    # biased channel: dog's signal 0-ed out with prob bias
    if (np.random.rand() < bias) and (state == 1):
      o2 = SIGNAL_OFFSET
  else:                  # a1 == P1_BARRIER_ACTION → reveal true state
    o2 = state
    r  = reveal_reward

  # ── P2 acts ───────────────────────────────────────────────────────────────
  q2_val = q2[o2]
  a2     = get_action(q2_val, T, epsilon * train[1])

  if a2 == P2_BAIL_ACTION:
    r    += bail_p2
    r_fic = r
  else:
    r_fic  = r   # base before ±10 (used for fictitious reward baseline)
    r     += 10 if a2 == state else -10

    if belief is not None:
      # Sample hidden state (has_lottery * NUM_ANIMALS + state) from belief
      probs       = belief[o2]   # shape [NUM_P1_OBS] = [6]
      hidden_fict = np.argmax(np.random.multinomial(1, pvals=probs))
      state_fict  = hidden_fict % NUM_ANIMALS
      r_fic      += 10 if a2 == state_fict else -10
    else:
      r_fic = r

  # Apply each enabled update using the real or fictitious reward assigned above.
  if train[0] > 0:
    q1[obs1][a1] += (r - q1_val[a1]) * step_size
  if train[1] > 0:
    q2[o2][a2]   += (r_fic - q2_val[a2]) * step_size

  return q1, q2, r, [o2, state, has_lottery]


# ── Self-play training ────────────────────────────────────────────────────────

def get_SP_agent(p_lottery=0.5, r_lottery=5.0, p_ticket=0.5,
                 bail_p1=1.0, bail_p2=0.5, bias=0.01, reveal_reward=-5):
  """Train a self-play pair and record training and evaluation rewards.

  Args:
      p_lottery: Probability that a ticket triggers the signal-one lottery bonus.
      r_lottery: Joint reward bonus when the lottery fires.
      p_ticket: Probability that player one receives a lottery ticket.
      bail_p1: Reward when player one bails out.
      bail_p2: Reward when player two bails out.
      bias: Probability that a dog signal is replaced with signal zero.
      reveal_reward: Reward assigned when player one reveals the animal.

  Returns:
      Both final Q-tables and the per-episode training and evaluation rewards.
  """

  # Start both players optimistically, then anneal exploration over episodes.
  q1        = np.zeros([NUM_P1_OBS, NUM_ANIMALS + 2]) + 10
  q2        = np.zeros([2 * NUM_ANIMALS, NUM_ANIMALS + 1]) + 10
  T         = 1
  epsilon   = 0.3
  step_size = 0.1
  n_episode = 10000
  res       = np.zeros(n_episode)
  res_test  = np.zeros(n_episode)

  for i in range(n_episode):
    q1, q2, r, _ = play_game(
        q1, q2, T, epsilon * (1 - i / n_episode), step_size,
        bail_p1, bail_p2, bias, [1, 1],
        p_lottery=p_lottery, r_lottery=r_lottery, p_ticket=p_ticket,
        reveal_reward=reveal_reward)
    _, _, r_test, _ = play_game(
        q1, q2, 10, 0, step_size, bail_p1, bail_p2, bias, [0, 0],
        p_lottery=p_lottery, r_lottery=r_lottery, p_ticket=p_ticket,
        reveal_reward=reveal_reward)
    res[i]      = r
    res_test[i] = r_test

  return q1, q2, res, res_test


def train_and_evaluate_SP(n_seeds, n_trials, kwargs):
  """Train independent self-play pairs and measure their cross-play.

  Args:
      n_seeds: Number of independently trained policy pairs.
      n_trials: Number of evaluation episodes for each policy pairing.
      kwargs: Keyword arguments forwarded to self-play training and evaluation.

  Returns:
      Mean reward matrix and the mean reward across distinct seed pairings.
  """

  # Train each seed before pairing its first player with every second player.
  agents  = []
  rewards = []
  for _ in range(n_seeds):
    q1, q2, res, res_test = get_SP_agent(**kwargs)
    agents.append([q1, q2])
    rewards.append([res, res_test])

  # Evaluate each ordered pairing after every seed has finished training.
  XPs = np.zeros([n_seeds, n_seeds])
  xp_avg = 0.0
  for i in range(n_seeds):
    for j in range(n_seeds):
      for _ in range(n_trials):
        _, _, r_xp, _ = play_game(
            agents[i][0], agents[j][1], 10, 0, 0,
            kwargs.get('bail_p1', 1.0), kwargs.get('bail_p2', 0.5),
            kwargs.get('bias', 0.01), [0, 0],
            p_lottery=kwargs.get('p_lottery', 0.5),
            r_lottery=kwargs.get('r_lottery', 5.0),
            p_ticket=kwargs.get('p_ticket', 0.5))
        XPs[i, j] += r_xp
        if i != j:
          xp_avg += r_xp
  XPs    /= n_trials
  xp_avg /= n_trials * n_seeds * (n_seeds - 1) if n_seeds > 1 else 1
  return XPs, xp_avg


# ── Plotting ──────────────────────────────────────────────────────────────────

def _mark_policy(ax, q):
  """Outline the greedy action in each heatmap row.

  Args:
      ax: Matplotlib axes containing the action-value heatmap.
      q: Action-value matrix with one observation per row.

  Returns:
      None.
  """

  # Find each row's largest action value and outline that cell in white.
  from matplotlib.patches import Rectangle

  for row in range(q.shape[0]):
    col = int(np.argmax(q[row]))
    ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1,
                            linewidth=2, edgecolor='white', facecolor='none'))


def plot_q_values(agents, save_dir, filename="qvalues.png", title=""):
  """Save both players' Q-table heatmaps for every seed.

  Args:
      agents: Per-seed tuples of both Q-tables and training/evaluation reward arrays.
      save_dir: Directory in which to save the figure.
      filename: Filename for the saved figure.
      title: Optional title shown above the figure.

  Returns:
      None.
  """

  # Label the hidden-state and observation rows before arranging the panels.
  import matplotlib.gridspec as gridspec

  q1_obs     = ['Cat(no)', 'Dog(no)', 'Rabbit(no)',
                'Cat(yes)', 'Dog(yes)', 'Rabbit(yes)']
  q1_actions = ['Sig0', 'Sig1', 'Sig2', 'Show', 'Bail']
  q2_obs     = ['Cat(show)', 'Dog(show)', 'Rabbit(show)', 'Sig0', 'Sig1', 'Sig2']
  q2_actions = ['Guess Cat', 'Guess Dog', 'Guess Rabbit', 'Bail']

  n_seeds = len(agents)
  fig = plt.figure(figsize=(4 * n_seeds, 10))
  if title:
    fig.suptitle(title, fontsize=12)
  gs = gridspec.GridSpec(2, n_seeds, figure=fig, hspace=0.6, wspace=0.7)

  for s, (q1, q2, _, _) in enumerate(agents):
    ax = fig.add_subplot(gs[0, s])
    im = ax.imshow(q1)
    fig.colorbar(im, ax=ax, fraction=0.046)
    _mark_policy(ax, q1)
    ax.set_title(f'Q1 seed {s}')
    ax.set_xticks(range(len(q1_actions)))
    ax.set_xticklabels(q1_actions, rotation=30, ha='right', fontsize=7)
    ax.set_yticks(range(len(q1_obs)))
    ax.set_yticklabels(q1_obs, fontsize=7)
    if s == 0:
      ax.set_ylabel('Obs (state, lottery)')

    ax = fig.add_subplot(gs[1, s])
    im = ax.imshow(q2)
    fig.colorbar(im, ax=ax, fraction=0.046)
    _mark_policy(ax, q2)
    ax.set_title(f'Q2 seed {s}')
    ax.set_xticks(range(len(q2_actions)))
    ax.set_xticklabels(q2_actions, rotation=30, ha='right', fontsize=7)
    ax.set_yticks(range(len(q2_obs)))
    ax.set_yticklabels(q2_obs, fontsize=7)
    if s == 0:
      ax.set_ylabel('Obs')

  # Create the destination, write the complete figure, and release its resources.
  os.makedirs(save_dir, exist_ok=True)
  plt.savefig(os.path.join(save_dir, filename), bbox_inches='tight')
  plt.close()


def plot_policy(agents, save_dir, filename="policy.png", title="", T=1.0):
  """Save softmax-policy heatmaps for both players and every seed.

  Args:
      agents: Per-seed tuples of both Q-tables and training/evaluation reward arrays.
      save_dir: Directory in which to save the figure.
      filename: Filename for the saved figure.
      title: Optional title shown above the figure.
      T: Multiplier applied to action values before softmax sampling.

  Returns:
      None.
  """

  # Use the same row and action labels as the Q-table plots.
  import matplotlib.gridspec as gridspec

  q1_obs     = ['Cat(no)', 'Dog(no)', 'Rabbit(no)',
                'Cat(yes)', 'Dog(yes)', 'Rabbit(yes)']
  q1_actions = ['Sig0', 'Sig1', 'Sig2', 'Show', 'Bail']
  q2_obs     = ['Cat(show)', 'Dog(show)', 'Rabbit(show)', 'Sig0', 'Sig1', 'Sig2']
  q2_actions = ['Guess Cat', 'Guess Dog', 'Guess Rabbit', 'Bail']

  n_seeds = len(agents)
  fig = plt.figure(figsize=(4 * n_seeds, 10))
  if title:
    fig.suptitle(title, fontsize=12)
  gs = gridspec.GridSpec(2, n_seeds, figure=fig, hspace=0.6, wspace=0.7)

  for s, (q1, q2, _, _) in enumerate(agents):
    pi1 = np.array([softmax(q1[i], T) for i in range(len(q1))])
    pi2 = np.array([softmax(q2[i], T) for i in range(len(q2))])

    ax = fig.add_subplot(gs[0, s])
    im = ax.imshow(pi1, vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046)
    _mark_policy(ax, q1)
    ax.set_title(f'π1 seed {s}')
    ax.set_xticks(range(len(q1_actions)))
    ax.set_xticklabels(q1_actions, rotation=30, ha='right', fontsize=7)
    ax.set_yticks(range(len(q1_obs)))
    ax.set_yticklabels(q1_obs, fontsize=7)
    if s == 0:
      ax.set_ylabel('Obs (state, lottery)')

    ax = fig.add_subplot(gs[1, s])
    im = ax.imshow(pi2, vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046)
    _mark_policy(ax, q2)
    ax.set_title(f'π2 seed {s}')
    ax.set_xticks(range(len(q2_actions)))
    ax.set_xticklabels(q2_actions, rotation=30, ha='right', fontsize=7)
    ax.set_yticks(range(len(q2_obs)))
    ax.set_yticklabels(q2_obs, fontsize=7)
    if s == 0:
      ax.set_ylabel('Obs')

  # Create the destination, write the complete figure, and release its resources.
  os.makedirs(save_dir, exist_ok=True)
  plt.savefig(os.path.join(save_dir, filename), bbox_inches='tight')
  plt.close()


def plot_xp_matrix(XPs, save_dir, filename="xp.png", title=""):
  """Save the cross-play reward matrix with self-play statistics.

  Args:
      XPs: Square matrix of mean rewards for player-one/player-two seed pairings.
      save_dir: Directory in which to save the figure.
      filename: Filename for the saved figure.
      title: Optional title shown above the figure.

  Returns:
      None.
  """

  # Display the seed pairings, then summarize diagonal and off-diagonal rewards.
  n_seeds = len(XPs)
  fig, ax = plt.subplots(figsize=(6, 5))
  if title:
    fig.suptitle(title, fontsize=10)
  im = ax.imshow(XPs)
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

  # Create the destination, write the complete figure, and release its resources.
  os.makedirs(save_dir, exist_ok=True)
  plt.savefig(os.path.join(save_dir, filename), bbox_inches='tight')
  plt.close()


if __name__ == "__main__":
  results_dir = "./results/q_learning"
  os.makedirs(results_dir, exist_ok=True)

  n_seeds  = 3
  n_trials = 100

  # Sweep over lottery reward and probability
  configs = [
      dict(p_lottery=0.5, r_lottery=5.0,  p_ticket=0.5, bail_p1=1.0, bail_p2=0.5,
           bias=0.01, reveal_reward=-5),
      dict(p_lottery=0.5, r_lottery=15.0, p_ticket=0.5, bail_p1=1.0, bail_p2=0.5,
           bias=0.01, reveal_reward=-5),
      dict(p_lottery=0.9, r_lottery=5.0,  p_ticket=0.5, bail_p1=1.0, bail_p2=0.5,
           bias=0.01, reveal_reward=-5),
  ]

  for cfg in configs:
    tag = (f"plot{cfg['p_lottery']}_rlot{cfg['r_lottery']}"
           f"_ptick{cfg['p_ticket']}")
    save_dir = os.path.join(results_dir, tag)
    title    = (f"p_lottery={cfg['p_lottery']}  r_lottery={cfg['r_lottery']}"
                f"  p_ticket={cfg['p_ticket']}")
    print(f"Training: {title}")

    agents = []
    for _ in range(n_seeds):
      q1, q2, res, res_test = get_SP_agent(**cfg)
      agents.append((q1, q2, res, res_test))

    XPs = np.zeros([n_seeds, n_seeds])
    for i in range(n_seeds):
      for j in range(n_seeds):
        for _ in range(n_trials):
          _, _, r_xp, _ = play_game(
              agents[i][0], agents[j][1], 10, 0, 0,
              cfg['bail_p1'], cfg['bail_p2'], cfg['bias'], [0, 0],
              p_lottery=cfg['p_lottery'], r_lottery=cfg['r_lottery'],
              p_ticket=cfg['p_ticket'], reveal_reward=cfg['reveal_reward'])
          XPs[i, j] += r_xp
    XPs /= n_trials

    plot_q_values(agents, save_dir=save_dir, filename="q_values.png", title=title)
    plot_policy(agents,   save_dir=save_dir, filename="policy.png",   title=title)
    plot_xp_matrix(XPs,   save_dir=save_dir, filename="xp_matrix.png", title=title)
    print(f"  Saved to {save_dir}/")
