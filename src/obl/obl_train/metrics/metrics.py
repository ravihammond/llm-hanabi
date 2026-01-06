"""Metric definitions and registry for self-play evaluation.

This module defines a plugin-style metric system for evaluating agents and
belief models during self-play. Metrics are implemented as small classes that
operate on JAX-compatible state. During evaluation, each metric receives a
`MetricsData` struct at every environment step and accumulates whatever
statistics it needs.

To add a new metric, implement a subclass of :class:`MetricBase`, decorate
it with :func:`register_metric`, and add its ``name`` to the metric list in
your config.
"""

import jax
import jax.numpy as jnp
from flax import struct
from typing import Any, Dict, Tuple, Type

@struct.dataclass
class MetricsData:
    """Container for data passed to metrics at each environment step.

    Metrics can selectively use whichever fields they need. All fields should
    be JAX arrays or PyTrees composed of arrays so that this structure is
    compatible with JAX transformations.

    Attributes:
        env_state: Environment state *before* the step. This is typically a
            wrapper-specific state (e.g. ConventionEnvState) and may itself
            be a PyTree.
        fict_env_state: Fictitious environment state produced by
            the belief model's sampled hand for this step. This is the
            same type as the underlying env_state.env_state and is used
            by belief-related metrics to assess correctness.
        next_env_state: Environment state *after* the step.
        obs: Raw observations *before* the step. Shape and structure depend on
            the specific environment, but are typically a dict keyed by agent.
        actions: Integer-encoded actions taken by all agents at this step.
            Shape: ``(num_agents,)``.
        reward: Scalar reward for this step, usually ``reward["__all__"]``.
        done: Boolean scalar indicating whether the episode terminated after
            this step (i.e. ``dones["__all__"]``).
        info: Info dictionary returned by the environment. For the
            :class:`UnitConventionRewardWrapper`, this includes convention
            statistics such as ``"convention_applies"``.
        step_index: Integer index of the current step within the episode,
            starting at 0.
    """

    env_state: Any
    fict_env_state: Any
    next_env_state: Any
    obs: Any
    actions: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray
    info: Dict[str, Any]
    step_index: jnp.ndarray


class Metrics:
    """Base class for self-play evaluation metrics.

    Each metric instance is responsible for maintaining its own internal
    state (a PyTree of JAX arrays) over time. During evaluation, metrics
    are updated once per environment step via :meth:`update_state` and then
    aggregated across episodes before being converted to a dictionary of
    scalar results.

    Subclasses must set:

    * ``name``: A unique string identifier used in config lists.
    * ``keys``: A tuple of output metric names that this metric produces.

    Subclasses must implement:

    * :meth:`init_state`
    * :meth:`update_state`
    * :meth:`compute_dict`
    """

    #: Unique string identifier for this metric.
    name: str = "base_metric"
    #: Output metric keys produced by this metric.
    keys: Tuple[str, ...] = tuple()

    def init_state(self, config: Dict[str, Any]) -> Any:
        """Initialises metric state for a single episode.

        This method must be JAX-friendly: it should allocate arrays and
        PyTrees composed of arrays only.

        Args:
            config: Experiment configuration dictionary or OmegaConf object.

        Returns:
            Metric state PyTree for a single episode.
        """
        raise NotImplementedError

    def update_state(self, state: Any, data: MetricsData) -> Any:
        """Updates metric state given a single environment step.

        The implementation must be side-effect free and solely use JAX
        operations so that it can be traced and transformed by JAX.

        Args:
            state: Current metric state for this episode.
            data: :class:`MetricsData` describing the transition.

        Returns:
            Updated metric state.
        """
        raise NotImplementedError

    def finalise_episode(self, state: Any) -> Any:
        """Converts per-episode state into a per-episode summary.

        In many cases, the per-episode summary is simply the final state
        itself and the default implementation returns ``state`` unchanged.
        Override this method if a metric needs to post-process its state
        before aggregation (e.g. converting counters to rates).

        Args:
            state: Final metric state for a single episode.

        Returns:
            Per-episode summary state.
        """
        return state

    def aggregate_episodes(self, batched_state: Any) -> Any:
        """Aggregates per-episode summaries across the episode batch.

        The default implementation computes the mean across episodes for
        every leaf in the PyTree, which is appropriate for many metrics
        that track sums or averages per episode.

        Args:
            batched_state: Metric state for all episodes, where each leaf
                has a leading dimension of size ``num_eval_episodes``.

        Returns:
            Aggregated metric state across episodes.
        """
        return jax.tree_map(lambda x: x.mean(axis=0), batched_state)

    def compute_dict(self, aggregated_state: Any) -> Dict[str, float]:
        """Converts aggregated metric state into a dictionary of scalars.

        This method runs on the host (CPU) after JAX computation has
        finished. It should convert JAX arrays to Python floats and return
        a dictionary mapping metric names to values.

        Args:
            aggregated_state: Aggregated metric state for this metric,
                typically produced by :meth:`aggregate_episodes`.

        Returns:
            Dictionary of scalar metric values.
        """
        raise NotImplementedError


# Global registry mapping metric names to instances.
METRIC_REGISTRY: Dict[str, Metrics] = {}


def register_metric(name: str):
    """Class decorator that registers a MetricBase subclass under a given name.

    Usage:
        @register_metric("return")
        class ReturnMetric(MetricBase):
            keys = ("return",)

    Args:
        name: The string key used in config and in METRIC_REGISTRY.

    Returns:
        A class decorator.
    """
    def decorator(cls: Type[Metrics]) -> Type[Metrics]:
        instance = cls()

        # Optionally keep the name on the instance/class for introspection
        instance.name = name
        cls.name = name  # type: ignore[attr-defined]

        if name in METRIC_REGISTRY:
            raise ValueError(f"Duplicate metric name registered: {name}")
        METRIC_REGISTRY[name] = instance
        return cls

    return decorator


class MetricsSuite:
    def __init__(self, metric_names, config):
        self.config = config
        metrics = []
        for name in metric_names:
            try:
                metric = METRIC_REGISTRY[name]
            except KeyError as exc:
                raise ValueError(
                    f"Unknown metric '{name}'. Available metrics: {list(METRIC_REGISTRY.keys())}"
                ) from exc
            metrics.append(metric)
        self.metrics = tuple(metrics)

    def init(self):
        return tuple(m.init_state(self.config) for m in self.metrics)

    def update(self, states, data):
        return tuple(m.update_state(s, data) for m, s in zip(self.metrics, states))

    def finalise(self, states):
        return tuple(m.finalise_episode(s) for m, s in zip(self.metrics, states))

    def aggregate(self, batched_states):
        return tuple(m.aggregate_episodes(bs)
                     for m, bs in zip(self.metrics, batched_states))


@register_metric("return")
class ReturnMetrics(Metrics):
    """Tracks the total (shaped) return per episode and its mean across episodes."""
    keys = ("return",)

    def init_state(self, config: Dict[str, Any]) -> jnp.ndarray:
        return jnp.array(0.0, dtype=jnp.float32)

    def update_state(self, state: jnp.ndarray, data: Metrics) -> jnp.ndarray:
        return state + data.reward

    def compute_dict(self, aggregated_state: jnp.ndarray) -> Dict[str, float]:
        return {"return": float(aggregated_state)}


@register_metric("episode_length")
class EpisodeLengthMetrics(Metrics):
    """Tracks the episode length (number of steps) and its mean across episodes."""
    keys = ("episode_length",)

    def init_state(self, config: Dict[str, Any]) -> jnp.ndarray:
        return jnp.array(0, dtype=jnp.int32)

    def update_state(self, state: jnp.ndarray, data: MetricsData) -> jnp.ndarray:
        # Increment length for every step until termination.
        return state + jnp.array(1, dtype=jnp.int32)

    def compute_dict(self, aggregated_state: jnp.ndarray) -> Dict[str, float]:
        # Default aggregation is the mean across episodes.
        return {"episode_length": float(aggregated_state)}


@register_metric("actor_convention")
class ConventionStatsMetrics(Metrics):
    """Tracks convention application and adherence statistics.

    This metric expects the environment to be wrapped by
    :class:`UnitConventionRewardWrapper`, which populates the following
    keys in the ``info`` dict (each a per-agent array of shape
    ``(num_agents,)``):

    * ``"convention_applies"``
    * ``"convention_played"``
    * ``"convention_broken"``
    * ``"convention_action_taken"``

    The metric accumulates these quantities over all steps and episodes
    and reports average rates.

    Outputs:

    * ``"conv_applies_rate"``: Fraction of steps where the convention applied.
    * ``"conv_played_rate"``: Fraction of convention-action steps where
      the convention was correctly played.
    * ``"conv_broken_rate"``: Fraction of convention-action steps where
      the convention was broken.
    * ``"conv_action_taken_count"``: Mean number of times a convention
      action was taken per episode.
    """

    keys = (
        "conv_applies_rate",
        "conv_played_rate",
        "conv_broken_rate",
        "conv_action_taken_count",
    )

    def init_state(self, config: Dict[str, Any]) -> jnp.ndarray:
        # [applies_sum, played_sum, broken_sum, action_taken_sum, steps]
        return jnp.zeros(5, dtype=jnp.float32)

    def update_state(self, state: jnp.ndarray, data: MetricsData) -> jnp.ndarray:
        info = data.info

        # Each of these is broadcast to num_agents in UnitConventionRewardWrapper.
        applies = info["convention_applies"].mean()
        played = info["convention_played"].mean()
        broken = info["convention_broken"].mean()
        action_taken = info["convention_action_taken"].mean()

        delta = jnp.array(
            [applies, played, broken, action_taken, 1.0], dtype=jnp.float32
        )
        return state + delta

    def compute_dict(self, aggregated_state: jnp.ndarray) -> Dict[str, float]:
        s = aggregated_state
        steps = s[4] + 1e-10
        action_taken = s[3] + 1e-10

        return {
            "conv_applies_rate": float(s[0] / steps),
            "conv_played_rate": float(s[1] / action_taken),
            "conv_broken_rate": float(s[2] / action_taken),
            "conv_action_taken_count": float(s[3]),
        }


@register_metric("hint_action_frequency")
class HintActionFrequencyMetrics(Metrics):
    """Tracks how often hint actions are selected.

    This metric is useful both for policy evaluation and for belief-model
    training diagnostics, as hint frequency often correlates with how much
    information is being communicated between agents.

    It assumes that actions are encoded as integers where a contiguous
    range of indices correspond to hint actions. These indices can be
    configured via the following config keys:

    If these keys are not provided, the metric defaults to zeros and has
    no effect.
    """

    keys = ("hint_action_freq",)

    def init_state(self, config: Dict[str, Any]) -> Dict[str, jnp.ndarray]:
        start = 10
        end = 20
        return {
            "count_hint": jnp.array(0.0, dtype=jnp.float32),
            "count_total": jnp.array(0.0, dtype=jnp.float32),
            "hint_start": jnp.array(start, dtype=jnp.int32),
            "hint_end": jnp.array(end, dtype=jnp.int32),
        }

    def update_state(self, state: Dict[str, jnp.ndarray], data: MetricsData):
        start = state["hint_start"]
        end = state["hint_end"]

        def _update_with_hints():
            # actions shape: (num_agents,)
            is_hint = jnp.logical_and(
                data.actions >= start, data.actions < end
            ).astype(jnp.float32)
            return {
                **state,
                "count_hint": state["count_hint"] + is_hint.mean(),
                "count_total": state["count_total"] + 1.0,
            }

        # If hint range is not configured, keep state unchanged.
        valid_range = jnp.logical_and(start >= 0, end > start)
        return jax.lax.cond(valid_range, _update_with_hints, lambda: state)

    def compute_dict(self, aggregated_state: Dict[str, jnp.ndarray]) -> Dict[str, float]:
        count_hint = aggregated_state["count_hint"]
        count_total = aggregated_state["count_total"] + 1e-10
        return {"hint_action_freq": float(count_hint / count_total)} 


