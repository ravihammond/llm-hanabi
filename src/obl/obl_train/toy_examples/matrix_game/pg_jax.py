import os
from functools import partial

import jax
import jax.numpy as jnp
import flax.linen as nn
import matplotlib.pyplot as plt


M = jnp.array([
    [3, 0, 0],
    [0, 3, 0],
    [0, 0, 2],
], dtype=jnp.float32)
# M = jnp.array([
#     [2, -2, 1],
#     [-2, 2, 1],
#     [1, 2, 1],
# ], dtype=jnp.float32)


class MLPPolicy(nn.Module):
    width: int
    depth: int
    n_actions: int = 3

    @nn.compact
    def __call__(self):
        x = jnp.array([1.0])
        for _ in range(self.depth):
            x = nn.Dense(self.width, kernel_init=nn.initializers.he_normal())(x)
            x = nn.relu(x)
        logits = nn.Dense(self.n_actions, kernel_init=nn.initializers.he_normal())(x)
        return nn.softmax(logits, axis=-1)


@partial(jax.jit, static_argnames=("model_1", "model_2"))
def J(model_1, params_1, model_2, params_2):
    pi_1 = model_1.apply(params_1)
    pi_2 = model_2.apply(params_2)
    return pi_1 @ M @ pi_2

def entropy(pi):
    return -jnp.sum(pi * jnp.log(pi + 1e-10))


@partial(jax.jit, static_argnames=("model_1", "model_2", "num_updates"))
def gradient_ascent_exact(
    rng,
    model_1,
    model_2,
    num_updates,
    learning_rate,
    ent_coef,
    anneal_learning_rate,
):
    rng_1, rng_2 = jax.random.split(rng)
    params_1 = model_1.init(rng_1)
    params_2 = model_2.init(rng_2)

    def loss_1(p1, p2):
        pi_1 = model_1.apply(p1)
        pi_2 = model_2.apply(p2)
        return pi_1 @ M @ pi_2 + ent_coef * entropy(pi_1)

    def loss_2(p1, p2):
        pi_1 = model_1.apply(p1)
        pi_2 = model_2.apply(p2)
        return pi_1 @ M @ pi_2 + ent_coef * entropy(pi_2)

    grad_1 = jax.grad(loss_1, argnums=0)
    grad_2 = jax.grad(loss_2, argnums=1)

    def update_step(carry, _):
        params_1, params_2, lr = carry
        g1 = grad_1(params_1, params_2)
        g2 = grad_2(params_1, params_2)
        new_params_1 = jax.tree.map(lambda p, g: p + lr * g, params_1, g1)
        new_params_2 = jax.tree.map(lambda p, g: p + lr * g, params_2, g2)
        new_lr = lr * (1 - anneal_learning_rate / num_updates)
        return (new_params_1, new_params_2, new_lr), (new_params_1, new_params_2)

    _, (params_1_hist, params_2_hist) = jax.lax.scan(
        update_step,
        init=(params_1, params_2, learning_rate),
        length=num_updates,
    )
    return params_1_hist, params_2_hist


if __name__ == "__main__":
    width = 4
    depth = 1
    num_updates = 5000
    learning_rate = 0.1
    anneal_learning_rate = 1.0
    num_seeds = 16
    ent_coefs = jnp.linspace(0.0, 10.0, 11)

    model_1 = MLPPolicy(width=width, depth=depth)
    model_2 = MLPPolicy(width=width, depth=depth)

    seed_rngs = jax.random.split(jax.random.PRNGKey(0), num_seeds)

    def run(rng, ent_coef):
        return gradient_ascent_exact(
            rng, model_1, model_2, num_updates, learning_rate, ent_coef, anneal_learning_rate
        )

    # vmap over seeds (inner) then ent coefs (outer)
    run_v = jax.vmap(jax.vmap(run, in_axes=(0, None)), in_axes=(None, 0))
    params_1_hist, params_2_hist = run_v(seed_rngs, ent_coefs)

    # take final params: each leaf has shape (n_ents, n_seeds, num_updates, ...)
    final_params_1 = jax.tree.map(lambda x: x[:, :, -1], params_1_hist)
    final_params_2 = jax.tree.map(lambda x: x[:, :, -1], params_2_hist)

    apply_1 = jax.vmap(jax.vmap(model_1.apply))
    apply_2 = jax.vmap(jax.vmap(model_2.apply))
    pi_1 = apply_1(final_params_1)  # (n_ents, n_seeds, 3)
    pi_2 = apply_2(final_params_2)

    results_dir = "./results/matrix_game"
    os.makedirs(results_dir, exist_ok=True)

    n_cols = int(jnp.ceil(jnp.sqrt(num_seeds)))
    n_rows = int(jnp.ceil(num_seeds / n_cols))
    n_actions = pi_1.shape[-1]

    for e_idx in range(len(ent_coefs)):
        ent_coef = float(ent_coefs[e_idx])
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2, n_rows * 2))
        axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]
        for s_idx in range(num_seeds):
            ax = axes_flat[s_idx]
            probs = pi_1[e_idx, s_idx]
            ax.bar(range(n_actions), probs)
            ax.set_ylim(0, 1)
            ax.set_xticks(range(n_actions))
            ax.set_title(f"seed {s_idx}", fontsize=8)
            for a in range(n_actions):
                ax.text(a, float(probs[a]) + 0.02, f"{float(probs[a]):.2f}",
                        ha="center", va="bottom", fontsize=6)
        for s_idx in range(num_seeds, len(axes_flat)):
            axes_flat[s_idx].axis("off")
        fig.suptitle(f"player 0 policy, ent_coef = {ent_coef:.3f}")
        plt.tight_layout()
        path = os.path.join(results_dir, f"pi0_ent_{ent_coef:.3f}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Figure saved to {path}")

    # XP matrix: J(seed_i's pi_1, seed_j's pi_2) for each ent_coef
    def xp_value(p1, p2):
        return model_1.apply(p1) @ M @ model_2.apply(p2)

    xp_grid = jax.vmap(jax.vmap(jax.vmap(xp_value, in_axes=(None, 0)), in_axes=(0, None)))
    xp_matrix = xp_grid(final_params_1, final_params_2)  # (n_ents, n_seeds, n_seeds)

    vmax = float(jnp.max(jnp.diag(M)))
    for e_idx in range(len(ent_coefs)):
        ent_coef = float(ent_coefs[e_idx])
        fig, ax = plt.subplots(figsize=(max(6, num_seeds * 0.6), max(5, num_seeds * 0.6)))
        mat = xp_matrix[e_idx]
        im = ax.imshow(mat, vmin=0, vmax=vmax, cmap="viridis")
        fig.colorbar(im, ax=ax)
        ax.set_xlabel("seed (player 2)")
        ax.set_ylabel("seed (player 1)")
        ax.set_xticks(range(num_seeds))
        ax.set_yticks(range(num_seeds))
        ax.set_title(f"XP matrix, ent_coef = {ent_coef:.3f}")
        for i in range(num_seeds):
            for j in range(num_seeds):
                v = float(mat[i, j])
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v < vmax / 2 else "black", fontsize=6)
        plt.tight_layout()
        path = os.path.join(results_dir, f"xp_ent_{ent_coef:.3f}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Figure saved to {path}")
