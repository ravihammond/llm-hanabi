from typing import Any, Dict
import jax.numpy as jnp
from typing import Any, Dict, Tuple

from metrics import Metrics, MetricsData, register_metric

@register_metric("belief_hand_quality")
class BeliefMetrics(Metrics):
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
    # Output keys that will appear in the final metric dict.
    keys: Tuple[str, ...] = ("valid_percentage_hands", "entropy_learned_BM")

    def init_state(self, config: Dict[str, Any]) -> Dict[str, jnp.ndarray]:
        # Running sums + step count for a single episode.
        return {
            "sum_valid": jnp.array(0.0, dtype=jnp.float32),
            "sum_entropy": jnp.array(0.0, dtype=jnp.float32),
            "count": jnp.array(0.0, dtype=jnp.float32),
        }

    def update_state(self, state: Dict[str, jnp.ndarray], data: MetricsData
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
            "belief_valid_hands": float(aggregated_state["valid_percentage_hands"]),
            "belief_entropy": float(aggregated_state["entropy_learned_BM"]),
        }

