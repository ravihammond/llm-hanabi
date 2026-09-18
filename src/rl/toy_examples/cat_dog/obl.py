"""Retained cat/dog obl example."""

from rl.toy_examples.cat_dog.q_learning import play_game, plot_q_values, plot_xp_matrix
import numpy as np
import os


def get_belief(q_hierarchy, T, bail_p1, bail_p2, bias, sample, level,
               conv_aware=None, reveal_reward=-5):
    """Build conditional animal beliefs from the preceding policy level.

    Args:
        q_hierarchy: Previously trained Q-table pairs indexed by belief level.
        T: Inverse temperature multiplying the action values.
        bail_p1: Reward when the first player bails out.
        bail_p2: Reward when the second player bails out.
        bias: Probability of replacing a dog signal with signal zero.
        sample: Whether to sample a previous level for each belief episode.
        level: Highest previous level available to belief estimation.
        conv_aware: Convention override for the inferred belief.
        reveal_reward: Reward added when the first player reveals the animal.

    Returns:
        Animal probabilities for each second-player observation.
    """

    # Count-based belief initialised to 1 to avoid zeros.

    # Collect or compute the observation evidence before applying the convention override.
    belief = np.zeros([5, 2]) + 1
    for i in range(10000):
        this_level = np.random.randint(level + 1) if sample else level
        q1 = q_hierarchy[this_level][0]
        q2 = q_hierarchy[this_level][1]
        _, _, _, obs_state = play_game(
            q1, q2, T, 0.0, 0, bail_p1, bail_p2, bias, [0, 0],
            reveal_reward=reveal_reward,
        )
        belief[obs_state[0], obs_state[1]] += 1
    belief = belief / np.sum(belief, axis=1, keepdims=True)
    if conv_aware == 'dog-signal1':
        belief[3] = np.array([0., 1.])
    return belief


def get_OBL_policy(n_levels, T=1, epsilon=0.3, step_size=0.1, n_episode=40000,
                   bias=0.01, bail_p1=1.0, bail_p2=0.5, reveal_reward=-5,
                   conv_aware=None, intervene=False):
    """Build successive policy levels using the preceding level's belief.

    Args:
        n_levels: Number of belief-response levels after the initial policy.
        T: Inverse temperature multiplying the action values.
        epsilon: Probability of choosing a uniformly random action.
        step_size: Step size used for the policy or Q-value update.
        n_episode: Number of training episodes at each policy level.
        bias: Probability of replacing a dog signal with signal zero.
        bail_p1: Reward when the first player bails out.
        bail_p2: Reward when the second player bails out.
        reveal_reward: Reward added when the first player reveals the animal.
        conv_aware: Convention override for the inferred belief.
        intervene: Whether to replace the first trained level with the fixed policy.

    Returns:
        Policy-table hierarchy and per-level training/evaluation reward histories.
    """

    # Start from the untrained tables and append each completed response level.
    opt_init = 10
    sample   = False

    q1 = np.zeros([2, 4]) + opt_init
    q2 = np.zeros([4, 3]) + opt_init
    q_hierarchy = [[q1, q2]]
    res_s       = [[np.zeros(n_episode), np.zeros(n_episode)]]

    for level in range(n_levels):
        if intervene and level == 0:
            # Fixed intervention policy for level 1 — skip training entirely.
            # Q1 [Cat/Dog] x [Sig0, Sig1, Show, Bail]
            q1_l = np.array([
                [0., 0., 5., bail_p1],  # Cat
                [0., 0., 5., bail_p1],  # Dog
            ])
            # Q2 [Cat(show), Dog(show), Sig0, Sig1] x [Guess Cat, Guess Dog, Bail]
            q2_l = np.array([
                [10., 0.,  bail_p2],  # Cat(show): correct=Cat
                [0.,  10., bail_p2],  # Dog(show): correct=Dog
                [0.,  0.,  bail_p2],  # Sig0 (light bulb): no guess signal
                [0.,  0.,  bail_p2],  # Sig1 (light bulb): no guess signal
            ])
            res      = np.zeros(n_episode)
            res_test = np.zeros(n_episode)
        else:
            q1_l = np.zeros([2, 4]) + opt_init
            q2_l = np.zeros([4, 3]) + opt_init
            belief = get_belief(
                q_hierarchy, T, bail_p1, bail_p2, bias, sample, level,
                conv_aware=conv_aware, reveal_reward=reveal_reward,
            )
            res      = np.zeros(n_episode)
            res_test = np.zeros(n_episode)
            for i in range(n_episode):
                q1_l, q2_l, r1, _ = play_game(
                    q1_l, q2_l, T, epsilon * (1 - i / n_episode),
                    step_size, bail_p1, bail_p2, bias, [1, 1], belief,
                    reveal_reward=reveal_reward,
                )
                res[i] = r1
                _, _, r_test, _ = play_game(
                    q1_l, q2_l, 10, 0, 0, bail_p1, bail_p2, bias, [0, 0],
                    reveal_reward=reveal_reward,
                )
                res_test[i] = r_test
        q_hierarchy.append([q1_l, q2_l])
        res_s.append([res, res_test])

    return q_hierarchy, res_s


if __name__ == "__main__":
    n_levels  = 5
    n_seeds   = 5
    n_trials  = 100
    T         = 0.5
    # T         = 1e2
    epsilon   = 1.0
    step_size = 0.01
    n_episode = 100000
    bias      = 0.0
    conv_aware = None   # None or 'dog-signal1'
    intervene  = False  # True: use fixed intervention init for level 1

    game_configs = [
        # (bail_p1, bail_p2, reveal_reward)
        (1.0, 0.5, -5),
        # (1.0, 1.0, -3),
        # (1.0, 1.0, -8),
    ]

    for bail_p1, bail_p2, reveal_reward in game_configs:
                ca_str      = f"_ca{conv_aware}" if conv_aware is not None else ""
                iv_str      = "_iv" if intervene else ""
                game_tag    = f"rev{reveal_reward}_abail{bail_p1}_bbail{bail_p2}{ca_str}{iv_str}"
                results_dir = os.path.join("./results/obl", game_tag)
                os.makedirs(results_dir, exist_ok=True)
                print(f"\n=== {game_tag} ===")

                # ── Train n_seeds OBL hierarchies ────────────────────────────
                all_hierarchies = []
                all_res_s       = []
                for seed in range(n_seeds):
                    print(f"  Training seed {seed + 1}/{n_seeds} ...")
                    q_hierarchy, res_s = get_OBL_policy(
                        n_levels, T=T, epsilon=epsilon, step_size=step_size,
                        n_episode=n_episode, bias=bias,
                        bail_p1=bail_p1, bail_p2=bail_p2,
                        reveal_reward=reveal_reward, conv_aware=conv_aware,
                        intervene=intervene,
                    )
                    all_hierarchies.append(q_hierarchy)
                    all_res_s.append(res_s)

                # ── Per-level: Q-value plots + XP matrix ─────────────────────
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
                                    agents[i][0], agents[j][1],
                                    10, 0, 0, bail_p1, bail_p2, bias, [0, 0],
                                    reveal_reward=reveal_reward,
                                )
                                XPs[i, j] += r_xp
                    XPs /= n_trials

                    title = f"OBL  level={level}  {game_tag}"
                    plot_q_values(agents, save_dir=level_dir, filename="q_values.png",  title=title)
                    plot_xp_matrix(XPs,   save_dir=level_dir, filename="xp_matrix.png", title=title)
                    print(f"  Level {level} saved to {level_dir}/")
