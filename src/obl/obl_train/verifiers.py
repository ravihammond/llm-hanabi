import jax
import jaxmarl
import jax.numpy as jnp
from typing import Tuple, List, Union
import chex
from functools import partial
from jaxmarl.wrappers.baselines import JaxMARLWrapper
from flax import struct
from constants import COLOUR_TO_INDEX, HINT_TYPE_MAP, ACTION_TYPE_MAP


@struct.dataclass
class ConventionEnvState:
    env_state: jaxmarl.environments.hanabi.hanabi_game.State
    conv_hint_knowledge: jnp.ndarray  # (num_agents, hand_size)
    convention_index: jnp.ndarray = jnp.int32(0)  # Index into the convention list

class UnitConventionVerifier:
    def __init__(self, config, conventions: List[Tuple[str, int, str, int]]):
        # Convert list of conventions into JAX arrays for lookup
        # conventions: (hint_type, hint_slot, action_type, action_slot)
        #   hint_type: "C" (colour) or "R" (rank)
        #   hint_slot:
        #       if hint_type == "C": colour code string ("R","Y","G","W","B")
        #       if hint_type == "R": rank index int 0..4

        self._config = config
        self.num_conventions = len(conventions)

        h_types, h_slots, a_types, a_slots, h_action_idxs = [], [], [], [], []

        for conv in conventions:
            hint_type_str, hint_slot_raw, action_type_str, action_slot = conv

            # Map hint type / action type to IDs
            hint_type_id = HINT_TYPE_MAP[hint_type_str]
            action_type_id = ACTION_TYPE_MAP[action_type_str]

            # --- Decode hint slot depending on hint type ---
            if hint_type_str == "C":
                # Colour hint: convert "R","Y","G","W","B" -> 0..4
                if isinstance(hint_slot_raw, str):
                    hint_slot_idx = COLOUR_TO_INDEX[hint_slot_raw]
                else:
                    # If someone still passes an int, accept it as-is
                    hint_slot_idx = int(hint_slot_raw)
            else:
                # Rank hint: expect integer 0..4
                hint_slot_idx = int(hint_slot_raw)

            h_types.append(hint_type_id)
            h_slots.append(hint_slot_idx)
            a_types.append(action_type_id)
            a_slots.append(action_slot)

            # --- Precompute hint action index in Hanabi action space ---
            # Colour hints: action indices 10..14 (one per colour)
            # Rank hints:   action indices 15..19 (one per rank)
            if hint_type_str == "C":
                hint_action_index = 10 + hint_slot_idx
            else:
                hint_action_index = 15 + hint_slot_idx

            h_action_idxs.append(hint_action_index)

        self.hint_types = jnp.array(h_types, dtype=jnp.int32)
        self.hint_slots = jnp.array(h_slots, dtype=jnp.int32)
        self.action_types = jnp.array(a_types, dtype=jnp.int32)
        self.action_slots = jnp.array(a_slots, dtype=jnp.int32)
        self.hint_action_indices = jnp.array(h_action_idxs, dtype=jnp.int32)

    def verify(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        convention_idx: int,
    ) -> Tuple[bool, bool, bool, bool]:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]

        # Check if convention applies using the dynamic index
        convention_applies = self.check_convention_applies(state, convention_idx)

        # Check if convention action is taken
        target_hint_action = self.hint_action_indices[convention_idx]
        convention_action_taken_ = jnp.equal(
            actions[cur_player_idx], target_hint_action
        )

        convention_broken = jnp.logical_and(
            jnp.logical_not(convention_applies), convention_action_taken_
        )
        convention_played = jnp.logical_and(
            convention_applies, convention_action_taken_
        )

        return (
            convention_applies,
            convention_played,
            convention_broken,
            convention_action_taken_,
        )

    def check_convention_applies(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, convention_idx: int
    ) -> bool:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer].get()

        # Retrieve convention params for this specific episode
        c_hint_type = self.hint_types[convention_idx]
        c_hint_slot = self.hint_slots[convention_idx]
        c_action_type = self.action_types[convention_idx]
        c_action_slot = self.action_slots[convention_idx]

        # --- 1. Check Hint Logic ---
        # If Color (0): check if hand has that color
        has_color = jnp.sum(player_hand.at[:, c_hint_slot, :].get()) > 0
        # If Rank (1): check if hand has that rank
        has_rank = jnp.sum(player_hand.at[:, :, c_hint_slot].get()) > 0

        hint_applies = jnp.where(c_hint_type == 0, has_color, has_rank)

        # --- 2. Check Play/Discard Logic ---
        # Common logic for play/discard checks regarding the specific card slot
        card = state.player_hands.at[cur_player_idx, c_action_slot].get()
        color, rank = jnp.nonzero(card, size=1)
        color_fireworks = state.fireworks.at[color].get()

        # Play Check
        is_playable = rank == jnp.sum(color_fireworks)

        # Discard Check
        is_already_played = rank < jnp.sum(color_fireworks)

        def get_discard_sums(c, r):
            return jnp.sum(state.discard_pile.at[:, c, r].get())

        # Sum discards for all ranks of this color
        all_ranks = jnp.arange(5)
        discard_sums = jax.vmap(get_discard_sums, in_axes=[None, 0])(color, all_ranks)
        num_cards_of_rank = jnp.array(self._config["ENV_KWARGS"]["num_cards_of_rank"])
        ranks_discarded = jnp.equal(discard_sums, num_cards_of_rank)
        rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0
        is_card_discardable = jnp.logical_or(rank_unplayable, is_already_played)

        # Combine based on action type (Play=0, Discard=1)
        action_condition_met = jnp.where(
            c_action_type == 0, is_playable, is_card_discardable
        )

        return jnp.logical_and(hint_applies, action_condition_met)


class UnitConventionBeliefMarginalizer:
    def __init__(self, config, conventions: List[Tuple[str, int, str, int]]):
        self._config = config
        # Similar init logic as Verifier
        h_types, h_slots, a_types, a_slots = [], [], [], []
        for conv in conventions:
            ht, hs, at, as_ = conv
            h_types.append(HINT_TYPE_MAP[ht])
            h_slots.append(hs)
            a_types.append(ACTION_TYPE_MAP[at])
            a_slots.append(as_)

        self.action_types = jnp.array(a_types, dtype=jnp.int32)
        self.action_slots = jnp.array(a_slots, dtype=jnp.int32)

    def marginalize(
        self, state: ConventionEnvState, belief_player_idx: int, convention_idx: int
    ) -> jnp.ndarray:
        c_action_type = self.action_types[convention_idx]

        # Logic Helpers
        def is_card_playable(color, rank):
            color_fireworks = state.env_state.fireworks.at[color].get()
            return rank == jnp.sum(color_fireworks)

        def is_card_discardable(color, rank):
            color_fireworks = state.env_state.fireworks.at[color].get()
            is_already_played = rank < jnp.sum(color_fireworks)

            def get_discard_sums(c, r):
                return jnp.sum(state.env_state.discard_pile.at[:, c, r].get())

            discard_sums = jax.vmap(get_discard_sums, in_axes=[None, 0])(
                color, jnp.arange(5)
            )
            num_cards_of_rank = jnp.array(self._config["ENV_KWARGS"]["num_cards_of_rank"])
            ranks_discarded = jnp.equal(discard_sums, num_cards_of_rank)
            rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0
            return jnp.logical_or(rank_unplayable, is_already_played)

        card_knowledge = state.env_state.card_knowledge

        def _marginalize(single_card_knowledge: jnp.ndarray) -> jnp.ndarray:
            rr, cc = jnp.meshgrid(jnp.arange(5), jnp.arange(5))
            cc_flat, rr_flat = cc.flatten(), rr.flatten()

            # Vectorized conditional: Evaluate both, select based on action type
            valid_play = jax.vmap(is_card_playable)(cc_flat, rr_flat)
            valid_discard = jax.vmap(is_card_discardable)(cc_flat, rr_flat)

            all_valid_cards = jnp.where(c_action_type == 0, valid_play, valid_discard)

            return jnp.logical_and(single_card_knowledge, all_valid_cards)

        belief_player_marginalized_card_knowledge = jax.vmap(_marginalize)(
            card_knowledge.at[belief_player_idx].get()
        )

        # Only apply marginalization if hint knowledge says so
        should_marginalize = state.conv_hint_knowledge.at[belief_player_idx].get()[
            ..., jnp.newaxis
        ]
        belief_player_card_knowledge = jnp.where(
            should_marginalize,
            belief_player_marginalized_card_knowledge,
            card_knowledge.at[belief_player_idx].get(),
        )
        return card_knowledge.at[belief_player_idx].set(belief_player_card_knowledge)


class UnitConventionRewardWrapper(JaxMARLWrapper):
    def __init__(
        self,
        config,
        env,
        conventions: List[Tuple[str, int, str, int]],
        r_mix: Tuple[float, float, float] = [0.0, 0.0, -1.0],
    ):
        super().__init__(env)
        self._config = config
        self.r_mix = r_mix
        # Initialize verifier with the LIST of conventions
        self.verifier = UnitConventionVerifier(config, conventions)

    @partial(jax.jit, static_argnums=0)
    def reset(self, key: chex.PRNGKey) -> Tuple[chex.Array, ConventionEnvState]:
        obs, env_state = self._env.reset(key)
        # Initialize convention_index to 0 (will be overwritten in train.py immediately)
        state = ConventionEnvState(
            env_state,
            jnp.zeros((self._env.num_agents, self._env.hand_size), dtype=jnp.bool_),
            convention_index=jnp.int32(0),
        )
        return obs, state

    @partial(jax.jit, static_argnums=0)
    def step(
        self,
        key: chex.PRNGKey,
        state: ConventionEnvState,
        action: Union[int, float],
    ) -> Tuple[chex.Array, ConventionEnvState, float, bool, dict]:
        actions_array = jnp.array([action[agent] for agent in self._env.agents])

        # EXTRACT CONVENTION INDEX FROM STATE
        current_conv_idx = state.convention_index

        (
            convention_applies,
            convention_played,
            convention_broken,
            convention_action_taken,
        ) = self.verifier.verify(state.env_state, actions_array, current_conv_idx)

        conv_hint_knowledge = self.update_conv_hint_knowledge(
            state, actions_array, convention_action_taken, current_conv_idx
        )

        convention_reward = (
            self.r_mix[0] * convention_applies
            + self.r_mix[1] * convention_played
            + self.r_mix[2] * convention_broken
        ).squeeze()

        obs, env_state, reward, done, info = self._env.step(
            key, state.env_state, action
        )

        info["env_reward"] = self._batchify_floats(reward)
        info["convention_reward"] = convention_reward.repeat(self._env.num_agents)
        info["convention_applies"] = convention_applies.repeat(self._env.num_agents)
        info["convention_played"] = convention_played.repeat(self._env.num_agents)
        info["convention_broken"] = convention_broken.repeat(self._env.num_agents)
        info["convention_action_taken"] = convention_action_taken.repeat(
            self._env.num_agents
        )
        shaped_reward = {
            agent: reward[agent] + convention_reward for agent in self._env.agents
        }
        shaped_reward["__all__"] = convention_reward + reward["__all__"]

        # Preserve the convention index
        state = state.replace(
            conv_hint_knowledge=conv_hint_knowledge, env_state=env_state
        )

        return obs, state, shaped_reward, done, info

    @partial(jax.jit, static_argnums=0)
    def update_conv_hint_knowledge(
        self,
        state: ConventionEnvState,
        actions: jnp.ndarray,
        convention_action_taken: bool,
        convention_idx: int,
    ) -> jnp.ndarray:
        cur_player_idx = jnp.nonzero(state.env_state.cur_player_idx, size=1)[0][0]
        belief_player_idx = (cur_player_idx + 1) % 2
        action = actions[cur_player_idx]

        conv_hint_knowledge = state.conv_hint_knowledge

        # Dynamic action slot based on convention index
        target_action_slot = self.verifier.action_slots[convention_idx]

        def _update_conv_hint_convention_action_taken(chk):
            return chk.at[belief_player_idx, target_action_slot].set(True)

        def _update_conv_hint_play_or_discard_action(chk, action_slot):
            cur_player_chk = chk.at[cur_player_idx].get()
            left_rolled = jnp.roll(cur_player_chk, axis=0, shift=-1)
            hand_size = cur_player_chk.shape[0]
            mask = jnp.arange(hand_size) < action_slot
            updated = jnp.where(mask, cur_player_chk, left_rolled)
            updated = updated.at[4].set(False)
            return chk.at[cur_player_idx].set(updated)

        conv_hint_knowledge = jax.lax.cond(
            convention_action_taken,
            _update_conv_hint_convention_action_taken,
            lambda x: x,
            conv_hint_knowledge,
        )

        is_discard = jnp.logical_and(action >= 0, action <= 4)
        is_play = jnp.logical_and(action >= 5, action <= 9)

        # Discard is 0..4, so slot is action
        discard_slot = action
        # Play is 5..9, so slot is action - 5
        play_slot = action - 5

        conv_hint_knowledge = jax.lax.cond(
            is_discard,
            _update_conv_hint_play_or_discard_action,
            lambda x, y: x,
            conv_hint_knowledge,
            discard_slot,
        )
        conv_hint_knowledge = jax.lax.cond(
            is_play,
            _update_conv_hint_play_or_discard_action,
            lambda x, y: x,
            conv_hint_knowledge,
            play_slot,
        )

        return conv_hint_knowledge
