"""Select small, additive training statistics at the point their inputs exist."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from rl.metrics.selection import (
    CONTROLLER,
    DECISION_COUNTS,
    HSM_FEEDBACK,
    OBL_METRICS,
    POLICY_METRICS,
)

# One denominator per population, even when several curves share it.
_WEIGHTS = {
    **dict.fromkeys(OBL_METRICS, "samples"),
    **dict.fromkeys(HSM_FEEDBACK, "turns"),
    "episode_return_mean": "episodes_completed",
    "env_reward": "turns",
    "violation_rate": "constraint_T",
    "constraint_opportunity_rate": "constraint_T",
    "policy_entropy": "actor_count",
    "policy_loss": "actor_count",
    "clip_fraction": "actor_count",
    "ratio": "actor_count",
    "ratio_0": "first_actor_count",
    "approx_kl": "actor_count",
    "value_loss": "critic_count",
    "bc_kl_loss": "actor_count",
    "total_loss": "minibatches",
    "belief_loss": "minibatches",
    "belief_entropy": "minibatches",
    "count_loss": "minibatches",
}
# The numerator of a fraction is still an exact count until the final report.
_COUNTS = set(_WEIGHTS.values()) | HSM_FEEDBACK | DECISION_COUNTS | {"clip_fraction"}
_SOURCES = {
    "violation_rate": "constraint_V",
    "constraint_opportunity_rate": "constraint_O",
    "controller_method": "controller_method_code",
    "constraint_objective": "constraint_selected_objective",
    "constraint_multiplier": "lambda_clamped_after_update",
}
_LATEST = {_SOURCES.get(name, name) for name in CONTROLLER}


def policy_totals(
    names,
    mask,
    critic_count,
    ratio,
    log_ratio,
    clip,
    *,
    actor_count,
    total_loss,
    policy_loss,
    value_loss,
    entropy,
    kl_loss=None,
):
    """Reduce requested diagnostics using the actor and critic's own masks.

    Args:
        names: Static training measurements.
        mask: Actor rows with a genuine choice.
        critic_count: Number of critic targets used by the objective.
        ratio: New policy probability divided by the behaviour probability.
        log_ratio: Difference of the corresponding log probabilities.
        clip: PPO clipping threshold.
        actor_count: Number of decisions used by the policy objective.
        total_loss: Combined optimization objective.
        policy_loss: Clipped actor loss over eligible decisions.
        value_loss: Clipped critic loss over eligible value targets.
        entropy: Entropy over eligible decisions.
        kl_loss: Optional divergence from the frozen cloning policy.

    Returns:
        Requested totals and one shared count per population.
    """
    # Keep the optimisation reductions unchanged. Pool their means by sample size.
    selected = names & (POLICY_METRICS | {"bc_kl_loss"})
    if "ratio_0" in names:
        # The initial comparison uses the same ratio sums as the epoch mean.
        selected = selected | {"ratio"}
    if not selected:
        return {}
    weights = {_WEIGHTS[name] for name in selected}
    counts = {}
    if "actor_count" in weights:
        counts["actor_count"] = actor_count
    if "critic_count" in weights:
        counts["critic_count"] = critic_count
    if "minibatches" in weights:
        counts["minibatches"] = 1

    losses = dict(
        total_loss=total_loss,
        policy_loss=policy_loss,
        value_loss=value_loss,
        policy_entropy=entropy,
        bc_kl_loss=kl_loss,
    )
    totals = {
        key: losses[key] * counts[_WEIGHTS[key]] for key in selected & losses.keys()
    }
    if "clip_fraction" in selected:
        totals["clip_fraction"] = (mask & (jnp.abs(ratio - 1) > clip)).sum()
    if "ratio" in selected:
        totals["ratio"] = (ratio * mask).sum()
    if "approx_kl" in selected:
        totals["approx_kl"] = (((ratio - 1) - log_ratio) * mask).sum()
    return totals | counts


@dataclass(frozen=True)
class TrainingMetrics:
    """A static selection shared by the rollout, optimisation and host runner."""

    names: frozenset[str]
    num_envs: int

    @property
    def needs_entropy(self) -> bool:
        """Whether the report needs the policy's action entropy."""
        # The algorithm can still require entropy for regularization.
        return "policy_entropy" in self.names

    @property
    def needs_kl(self) -> bool:
        """Whether the report needs the frozen partner's divergence."""
        # A nonzero HDR coefficient also requires this quantity.
        return "bc_kl_loss" in self.names

    @property
    def counters(self) -> set[str]:
        """Selected source fields and their shared denominators."""
        # Rates reuse the same counters when raw totals are also requested.
        sources = {_SOURCES.get(name, name) for name in self.names}
        return sources | {_WEIGHTS[name] for name in self.names if name in _WEIGHTS}

    def empty(self, devices=None):
        """Create scalar device counters or wide host totals for one period.

        Args:
            devices: Number of independent policies, or None inside an update.

        Returns:
            Zero totals with the selected metric structure.
        """
        # Each compiled block lasts at most 32 updates. Wider host counters
        # preserve exact counts across many blocks and checkpoint restores.
        keys = self.counters
        if devices is None:
            return {
                key: jnp.int32(0) if key in _COUNTS else jnp.float32(0) for key in keys
            }
        return {
            key: np.zeros(devices, np.int64 if key in _COUNTS else float)
            for key in keys
        }

    def episode_facts(self, scores, team_reward, completed):
        """Keep only the requested facts before automatic game resets.

        Args:
            scores: One physical score per game before the move.
            team_reward: One raw reward per game from the Hanabi authority.
            completed: One terminal flag per game for this move.

        Returns:
            Selected facts for this turn, each counted once per game.
        """
        # Hanabi adds the raw reward to its score, including the reversal on
        # the last lost life. The returned state may already hold a fresh deal.
        facts = {}
        if "env_reward" in self.names:
            facts["env_reward"] = team_reward
        if self.names & {"episode_return_mean", "episodes_completed"}:
            facts["returned_episode"] = completed
        if "episode_return_mean" in self.names:
            facts["returned_episode_returns"] = scores + team_reward
        return facts

    def reduce(self, losses, info, controller=None, belief=None):
        """Collapse the selected scalar outputs of the minibatch scans.

        Args:
            losses: Per-minibatch totals across all epochs.
            info: Game outcomes and any per-player feedback in roster order.
            controller: Existing adaptive controller measurements.
            belief: Diagnostics from sampling fictitious hands.

        Returns:
            One set of contributions from this optimiser update.
        """
        # Collapse the epoch and minibatch axes before the next rollout. Only
        # the first minibatch of the first epoch sees the unmodified actor.
        counters = self.counters
        totals = {
            key: jnp.sum(value) for key, value in losses.items() if key in counters
        }
        if "ratio_0" in self.names:
            totals["ratio_0"] = losses["ratio"][0, 0]
            totals["first_actor_count"] = losses["actor_count"][0, 0]

        # A partially played game has a score, but contributes no final return.
        if self.names & {"episode_return_mean", "episodes_completed"}:
            done = info["returned_episode"][:, : self.num_envs]
            totals["episodes_completed"] = done.sum()
            if "episode_return_mean" in self.names:
                returns = info["returned_episode_returns"][:, : self.num_envs]
                totals["episode_return_mean"] = jnp.where(done, returns, 0.0).sum()
        if "env_reward" in self.names:
            rewards = info["env_reward"][:, : self.num_envs]
            totals["env_reward"] = rewards.sum()
            totals["turns"] = rewards.size

        # HSM projects one verdict onto the acting row. Sum across seats,
        # counting only one turn per game, including the first turn after reset.
        for name in self.names & HSM_FEEDBACK:
            totals[name] = info[name].sum(dtype=jnp.int32)
            totals["turns"] = self.num_envs * info[name].shape[0]

        # Each OBL diagnostic covers the same sampled hands from the real rollout.
        for name in self.names & OBL_METRICS:
            totals[name] = belief[name].sum()
            totals["samples"] = belief[name].size
        # Pool decision counts but keep the actual latest controller update.
        if controller:
            for key in counters & DECISION_COUNTS:
                totals[key] = jnp.asarray(controller[key], jnp.int32)
            for key in counters & _LATEST:
                totals[key] = jnp.asarray(controller[key], jnp.float32)
        return totals

    def combine(self, totals, values):
        """Combine consecutive updates or chunks in their original order.

        Args:
            totals: Contributions through the previous update.
            values: Contributions from the completed update or chunk.

        Returns:
            New totals, including when restored counters are read-only.
        """
        # Use the same operation on the device and for the wider host counters.
        return {
            name: values[name] if name in _LATEST else total + values[name]
            for name, total in totals.items()
        }

    def report(self, totals):
        """Compute aggregate curves after pooling all eligible samples.

        Args:
            totals: Host totals in policy order for the completed period.

        Returns:
            Measurements with a defined denominator.
        """
        # Independent actors keep separate state. Pool only their measurements.
        result = {}
        for name in sorted(self.names):
            key = _SOURCES.get(name, name)
            values = np.asarray(totals[key])
            weight = _WEIGHTS.get(name)
            if name == "controller_method":
                from rl.constraints.adaptive import CONSTRAINT_CONTROLLERS

                result[name] = CONSTRAINT_CONTROLLERS[int(values.flat[0])]
            elif name == "has_prev_j":
                result[name] = bool(values.all())
            elif key in _LATEST:
                result[name] = float(values.mean(dtype=float))
            elif weight is None:
                result[name] = values.sum().item()
            elif count := np.sum(totals[weight]):
                result[name] = float(values.sum() / count)
        return result
