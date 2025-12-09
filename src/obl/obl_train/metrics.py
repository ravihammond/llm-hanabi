"""Metric definitions and registry for self-play evaluation.

This module defines a plugin-style metric system for evaluating agents and
belief models during self-play. Metrics are implemented as small classes that
operate on JAX-compatible state. During evaluation, each metric receives a
`MetricData` struct at every environment step and accumulates whatever
statistics it needs.

To add a new metric, implement a subclass of :class:`MetricBase`, decorate
it with :func:`register_metric`, and add its ``name`` to the metric list in
your config.
"""

from typing import Any, Dict, Sequence, Tuple, Type

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class MetricData:
    """Container for data passed to metrics at each environment step.

    Metrics can selectively use whichever fields they need. All fields should
    be JAX arrays or PyTrees composed of arrays so that this structure is
    compatible with JAX transformations.

    Attributes:
        env_state: Environment state *before* the step. This is typically a
            wrapper-specific state (e.g. ConventionEnvState) and may itself
            be a PyTree.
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
    next_env_state: Any
    obs: Any
    actions: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray
    info: Dict[str, Any]
    step_index: jnp.ndarray


class MetricBase:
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

    def update_state(self, state: Any, data: MetricData) -> Any:
        """Updates metric state given a single environment step.

        The implementation must be side-effect free and solely use JAX
        operations so that it can be traced and transformed by JAX.

        Args:
            state: Current metric state for this episode.
            data: :class:`MetricData` describing the transition.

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
METRIC_REGISTRY: Dict[str, MetricBase] = {}


def register_metric(cls: Type[MetricBase]) -> Type[MetricBase]:
    """Class decorator that registers a MetricBase subclass.

    The decorated class must define a unique ``name`` attribute. An
    instance of the class is constructed immediately and stored in
    :data:`METRIC_REGISTRY`.

    Example::

        @register_metric
        class ReturnMetric(MetricBase):
            name = "return"
            keys = ("return",)
            ...

    Args:
        cls: The metric class to register.

    Returns:
        The same class, for decorator chaining.
    """
    instance = cls()
    name = instance.name
    if name in METRIC_REGISTRY:
        raise ValueError(f"Duplicate metric name registered: {name}")
    METRIC_REGISTRY[name] = instance
    return cls


def make_metric_suite(metric_names: Sequence[str], config: Dict[str, Any]):
    """Builds a static suite of metrics from a list of metric names.

    The returned functions are pure and JAX-friendly. They close over a
    tuple of metric instances whose membership and order are determined
    by ``metric_names`` and therefore remain fixed for the duration of
    the run.

    Args:
        metric_names: Sequence of metric names to include in the suite.
        config: Experiment configuration, passed to each metric's
            :meth:`init_state`.

    Returns:
        A 5-tuple ``(metrics, init_all, update_all, final_all, aggregate_all)``:

        * ``metrics``: Tuple of metric instances in the order specified.
        * ``init_all()``: Returns a tuple of per-metric states for one episode.
        * ``update_all(states, data)``: Updates all metric states for one step.
        * ``final_all(states)``: Converts per-metric states into per-episode
          summary states.
        * ``aggregate_all(batched_states)``: Aggregates batched per-episode
          states across episodes for each metric.
    """
    metrics = []
    for name in metric_names:
        try:
            metric = METRIC_REGISTRY[name]
        except KeyError as exc:
            raise ValueError(
                f"Unknown metric '{name}'. Available metrics: {list(METRIC_REGISTRY.keys())}"
            ) from exc
        metrics.append(metric)
    metrics = tuple(metrics)

    def init_all():
        return tuple(m.init_state(config) for m in metrics)

    def update_all(states, data: MetricData):
        new_states = []
        for m, s in zip(metrics, states):
            new_states.append(m.update_state(s, data))
        return tuple(new_states)

    def final_all(states):
        return tuple(m.finalise_episode(s) for m, s in zip(metrics, states))

    def aggregate_all(batched_states):
        return tuple(
            m.aggregate_episodes(bs) for m, bs in zip(metrics, batched_states)
        )

    return metrics, init_all, update_all, final_all, aggregate_all


@register_metric
class ReturnMetric(MetricBase):
    """Tracks the total (shaped) return per episode and its mean across episodes."""

    name = "return"
    keys = ("return",)

    def init_state(self, config: Dict[str, Any]) -> jnp.ndarray:
        return jnp.array(0.0, dtype=jnp.float32)

    def update_state(self, state: jnp.ndarray, data: MetricData) -> jnp.ndarray:
        return state + data.reward

    def compute_dict(self, aggregated_state: jnp.ndarray) -> Dict[str, float]:
        return {"return": float(aggregated_state)}


@register_metric
class EpisodeLengthMetric(MetricBase):
    """Tracks the episode length (number of steps) and its mean across episodes."""

    name = "episode_length"
    keys = ("episode_length",)

    def init_state(self, config: Dict[str, Any]) -> jnp.ndarray:
        return jnp.array(0, dtype=jnp.int32)

    def update_state(self, state: jnp.ndarray, data: MetricData) -> jnp.ndarray:
        # Increment length for every step until termination.
        return state + jnp.array(1, dtype=jnp.int32)

    def compute_dict(self, aggregated_state: jnp.ndarray) -> Dict[str, float]:
        # Default aggregation is the mean across episodes.
        return {"episode_length": float(aggregated_state)}


@register_metric
class ConventionStatsMetric(MetricBase):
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

    name = "convention_stats"
    keys = (
        "conv_applies_rate",
        "conv_played_rate",
        "conv_broken_rate",
        "conv_action_taken_count",
    )

    def init_state(self, config: Dict[str, Any]) -> jnp.ndarray:
        # [applies_sum, played_sum, broken_sum, action_taken_sum, steps]
        return jnp.zeros(5, dtype=jnp.float32)

    def update_state(self, state: jnp.ndarray, data: MetricData) -> jnp.ndarray:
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


@register_metric
class HintActionFrequencyMetric(MetricBase):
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

    name = "hint_action_frequency"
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

    def update_state(self, state: Dict[str, jnp.ndarray], data: MetricData):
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

@register_metric
class NewMetric(MetricBase):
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

    name = "new_metric"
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

    def update_state(self, state: Dict[str, jnp.ndarray], data: MetricData):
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


@register_metric
class BeliefHandQualityMetric(MetricBase):
    """
    Tracks belief-model diagnostics during evaluation.

    This metric expects the per-step `MetricData.info` dict to contain:
      * "valid_percentage_hands": scalar float – fraction of envs whose
        sampled hand/deck was globally valid at this step.
      * "entropy_learned_BM": scalar float – mean entropy of the belief
        model's legal-card distribution at this step.

    It then:
      * accumulates sums over steps,
      * converts them to per-episode means in `finalise_episode`, and
      * averages across episodes in `aggregate_episodes`.
    """

    # Name used in config lists, e.g. BELIEF_EVAL_METRICS:
    #   - valid_percentage_hands
    name: str = "belief_hand_quality"
    # Output keys that will appear in the final metric dict.
    keys: Tuple[str, ...] = ("valid_percentage_hands", "entropy_learned_BM")

    def init_state(self, config: Dict[str, Any]) -> Dict[str, jnp.ndarray]:
        # Running sums + step count for a single episode.
        return {
            "sum_valid": jnp.array(0.0, dtype=jnp.float32),
            "sum_entropy": jnp.array(0.0, dtype=jnp.float32),
            "count": jnp.array(0.0, dtype=jnp.float32),
        }

    def update_state(self, state: Dict[str, jnp.ndarray], data: MetricData
                     ) -> Dict[str, jnp.ndarray]:
        """
        Accumulate per-step belief diagnostics.

        We assume that when this metric is enabled, `data.info` contains
        the two scalar entries "valid_percentage_hands" and
        "entropy_learned_BM". If for some reason they are missing, we
        treat them as zero for that step.
        """
        # Extract scalars from info; default to 0.0 if missing.
        valid = data.info["valid_percentage_hands"]
        entropy = data.info["entropy_learned_BM"]

        # Convert to JAX arrays (in case they arrive as Python floats).
        valid = jnp.asarray(valid, dtype=jnp.float32)
        entropy = jnp.asarray(entropy, dtype=jnp.float32)

        return {
            "sum_valid": state["sum_valid"] + valid,
            "sum_entropy": state["sum_entropy"] + entropy,
            "count": state["count"] + 1.0,
        }

    def finalise_episode(self, state: Dict[str, jnp.ndarray]
                         ) -> Dict[str, jnp.ndarray]:
        """
        Convert running sums into per-episode means.

        This runs *inside* JAX, so we keep everything as arrays.
        """
        denom = jnp.maximum(state["count"], 1.0)
        mean_valid = state["sum_valid"] / denom
        mean_entropy = state["sum_entropy"] / denom
        return {
            "valid_percentage_hands": mean_valid,
            "entropy_learned_BM": mean_entropy,
        }

    # We can keep the default `aggregate_episodes`, which just averages
    # these per-episode means across the episode batch.

    def compute_dict(self, aggregated_state: Dict[str, jnp.ndarray]
                     ) -> Dict[str, float]:
        """
        Convert aggregated JAX arrays to plain Python floats for logging.
        """
        return {
            "valid_percentage_hands": float(aggregated_state["valid_percentage_hands"]),
            "entropy_learned_BM": float(aggregated_state["entropy_learned_BM"]),
        }
