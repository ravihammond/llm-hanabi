from typing import Any, Dict
import jax
import jax.numpy as jnp
from typing import Any, Dict

from metrics import Metrics, MetricsData, register_metric
from obl.obl_train.constants import ACTION_TYPE_MAP
from obl.obl_train.utils import convention_to_str

@register_metric("belief_conventions")
class BeliefConventionsMetrics(Metrics):
    """Tracks belief correctness and convention usage per convention.

    For each convention index k (corresponding to config["CONVENTIONS"][k]),
    we estimate:

        belief_k_success =
            P( card at convention action slot (in belief-fictitious state)
               has the correct type
               | convention_action_taken, convention_index = k )

    where "correct type" means:
      - If the convention’s action type is "P" (play), the card in the
        convention’s action slot is playable.
      - If the convention’s action type is "D" (discard), the card in that
        slot is safely discardable.

    We also track:

        belief_k_seen_rate =
            (# steps where the convention action was taken)
            / (# steps in episodes using convention k)

    All logic is implemented inside this class; we do not call any external
    verifier utilities.
    """

    # Placeholder; actual keys are generated in compute_dict per convention.
    keys = ("belief_conventions",)

    def init_state(self, config: Dict[str, Any]) -> Dict[str, jnp.ndarray]:
        """Initialise running sums for all conventions."""
        self._config = config
        conventions_list = list(config["CONVENTIONS"])
        num_conventions = len(conventions_list)

        # Precompute action type (P or D) and action slot index per convention.
        action_type_ids = []
        action_slot_indices = []
        for _hint_type, _hint_slot, action_type_str, action_slot in conventions_list:
            action_type_ids.append(ACTION_TYPE_MAP[action_type_str])
            action_slot_indices.append(action_slot)

        # Store as JAX arrays for use inside jitted code.
        self._action_types = jnp.array(action_type_ids, dtype=jnp.int32)
        self._action_slots = jnp.array(action_slot_indices, dtype=jnp.int32)

        # Keep the raw convention specs to build human-readable names on host.
        self._conventions = tuple(conventions_list)

        zeros = jnp.zeros((num_conventions,), dtype=jnp.float32)

        return {
            # Sum over timesteps of: (convention_action_taken * belief_correct)
            "correct_when_played_sum": zeros,
            # Sum over timesteps of: convention_action_taken
            "played_count_sum": zeros,
            # Sum over timesteps of: 1 (for every step under that convention)
            "step_count_sum": zeros,
        }

    def _belief_card_has_correct_type(
        self,
        hanabi_state,
        convention_index: jnp.ndarray,
    ) -> jnp.ndarray:
        """Return 1.0 if the card at the convention slot has the correct type.

        Correct type means:
          - playable if action type == "P"
          - discardable if action type == "D"
        in the *belief-sampled* Hanabi state.
        """
        convention_index = jnp.asarray(convention_index, dtype=jnp.int32)

        action_type_id = self._action_types[convention_index]   # 0 = Play, 1 = Discard
        action_slot_index = self._action_slots[convention_index]

        # Current player index from one-hot.
        current_player_index = jnp.nonzero(
            hanabi_state.cur_player_idx, size=1
        )[0][0]

        # Card at the convention action slot in current player's hand.
        # player_hands: (num_players, hand_size, num_colors, num_ranks)
        card_tensor = hanabi_state.player_hands.at[
            current_player_index, action_slot_index
        ].get()  # (C, R)

        card_color_index, card_rank_index = jnp.nonzero(card_tensor, size=1)
        card_color_index = card_color_index[0]
        card_rank_index = card_rank_index[0]

        # Fireworks height for that color.
        fireworks_for_color = hanabi_state.fireworks.at[card_color_index].get()

        # --- Playability check ---
        # Playable iff rank == number of fireworks already played for that color.
        is_playable_card = card_rank_index == jnp.sum(fireworks_for_color)

        # --- Discardability check (same logic as verifier) ---

        # Already played iff rank < current fireworks height.
        is_rank_already_played = card_rank_index < jnp.sum(fireworks_for_color)

        def _discard_count_for_rank(color_idx, rank_idx):
            # discard_pile: (num_players, num_colors, num_ranks)
            return jnp.sum(hanabi_state.discard_pile.at[:, color_idx, rank_idx].get())

        # For this color, sum discards for all ranks.
        all_rank_indices = jnp.arange(5)
        discard_counts = jax.vmap(
            _discard_count_for_rank, in_axes=[None, 0]
        )(card_color_index, all_rank_indices)

        # Ranks for which all copies have been discarded.
        num_cards_of_rank = jnp.array(self._config["ENV_KWARGS"]["num_cards_of_rank"])
        ranks_fully_discarded = jnp.equal(discard_counts, num_cards_of_rank)

        # If any lower-rank card is fully discarded, current rank is unplayable.
        rank_unplayable = jnp.cumsum(ranks_fully_discarded).at[
            card_rank_index
        ].get() > 0

        is_card_discardable = jnp.logical_or(rank_unplayable, is_rank_already_played)

        # If action type is "P", require playable; if "D", require discardable.
        is_correct_type = jnp.where(
            action_type_id == 0,  # Play
            is_playable_card,
            is_card_discardable,
        )

        return is_correct_type.astype(jnp.float32)

    def update_state(
        self,
        state: Dict[str, jnp.ndarray],
        data: MetricsData,
    ) -> Dict[str, jnp.ndarray]:
        """Update running sums given a single environment step."""
        environment_state = data.env_state
        convention_index = jnp.asarray(
            environment_state.convention_index, dtype=jnp.int32
        )

        num_conventions = state["correct_when_played_sum"].shape[0]
        has_valid_index = jnp.logical_and(
            convention_index >= 0, convention_index < num_conventions
        )

        # convention_action_taken is per-agent; reduce to a single [0,1] scalar.
        convention_action_taken_per_agent = jnp.asarray(
            data.info["convention_action_taken"], dtype=jnp.float32
        )
        if convention_action_taken_per_agent.ndim > 0:
            convention_action_taken_scalar = convention_action_taken_per_agent.mean()
        else:
            convention_action_taken_scalar = convention_action_taken_per_agent

        # Belief-sampled fictitious environment state for this step.
        # Adjust this line if your MetricData.fict_env_state is structured differently.
        belief_hanabi_state = data.fict_env_state

        # Did the belief put a card of the correct type in the convention slot?
        belief_correct_scalar = self._belief_card_has_correct_type(
            belief_hanabi_state,
            convention_index,
        )

        # Only evaluate correctness when the convention action was taken.
        evaluation_mask = convention_action_taken_scalar          # 0 or 1
        correct_contribution = evaluation_mask * belief_correct_scalar

        def _apply_update(metric_state: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
            correct_sum = metric_state["correct_when_played_sum"].at[
                convention_index
            ].add(correct_contribution)
            played_sum = metric_state["played_count_sum"].at[
                convention_index
            ].add(evaluation_mask)
            step_sum = metric_state["step_count_sum"].at[
                convention_index
            ].add(1.0)

            return {
                "correct_when_played_sum": correct_sum,
                "played_count_sum": played_sum,
                "step_count_sum": step_sum,
            }

        # If convention_index is invalid for some reason, leave state unchanged.
        return jax.lax.cond(
            has_valid_index,
            _apply_update,
            lambda metric_state: metric_state,
            state,
        )

    def compute_dict(
        self,
        aggregated_state: Dict[str, jnp.ndarray],
    ) -> Dict[str, float]:
        """Convert aggregated running sums into per-convention scalars."""
        correct_when_played_sum = jnp.asarray(
            aggregated_state["correct_when_played_sum"],
            dtype=jnp.float32,
        )
        played_count_sum = jnp.asarray(
            aggregated_state["played_count_sum"],
            dtype=jnp.float32,
        )
        step_count_sum = jnp.asarray(
            aggregated_state["step_count_sum"],
            dtype=jnp.float32,
        )

        eps = 1e-8

        # Success rate: P(belief correct | convention action taken).
        success_rate = jnp.where(
            played_count_sum > 0.0,
            correct_when_played_sum / (played_count_sum + eps),
            0.0,
        )

        # Seen rate: fraction of steps where convention action was taken.
        seen_rate = jnp.where(
            step_count_sum > 0.0,
            played_count_sum / (step_count_sum + eps),
            0.0,
        )

        conventions = getattr(self, "_conventions", None)
        num_conventions = int(success_rate.shape[0])

        if conventions is None or len(conventions) != num_conventions:
            convention_names = [f"conv_{i}" for i in range(num_conventions)]
        else:
            convention_names = [convention_to_str(conv) for conv in conventions]

        output: Dict[str, float] = {}
        for index in range(num_conventions):
            convention_name = convention_names[index]

            # belief_<conv>_success: how often belief is correct when convention fires.
            output[f"belief_{convention_name}_success"] = float(success_rate[index])

            # belief_<conv>_seen_rate: fraction of all steps where convention fired.
            output[f"belief_{convention_name}_seen"] = float(seen_rate[index])

        return output

