import jax.numpy as jnp
from jaxmarl.environments.hanabi.hanabi_game import State

from conventions.base import BaseConventionVerifier

class RedPromisesPlayableSlot4Verifier(BaseConventionVerifier):
    """
    Gemini 3.0 Pro
    Convention: Hinting colour "Red" (index 0) promises that the teammate
    has a playable card in card slot 4 (index 4).
    """

    def check_convention_applies(
        self,
        state: State,
        **kwargs,
    ) -> jnp.bool_:
        """
        Convention applies if:
        1. The teammate has a playable card at index 4.
        2. The "Hint Red" action is legally available (tokens > 0 and teammate has Red cards).
        """
        # 1. Identify teammate
        cur_player = self._current_player_index(state)
        # In 2P, teammate is simply the other agent
        teammate_idx = (cur_player + 1) % 2

        # 2. Check if card at slot 4 is playable
        # Hand shape: (num_agents, hand_size, num_colors, num_ranks)
        teammate_hand = state.player_hands[teammate_idx]
        slot_idx = 4
        target_card = teammate_hand[slot_idx]  # shape (num_colors, num_ranks)

        # Check if card exists (it might be empty/zeros if deck is exhausted)
        # A valid one-hot card sums to 1.
        card_exists = jnp.sum(target_card) > 0.5

        # Extract actual color and rank of the target card
        # Sum over ranks (axis 1) -> (num_colors,); argmax gives color index
        card_color = jnp.argmax(jnp.sum(target_card, axis=1))
        # Sum over colors (axis 0) -> (num_ranks,); argmax gives rank index
        card_rank = jnp.argmax(jnp.sum(target_card, axis=0))

        # Check playability against fireworks
        # Fireworks shape: (num_colors, num_ranks), thermometer encoding.
        # The sum of a color's fireworks array equals the rank of the next playable card (0..4).
        next_playable_rank = jnp.sum(state.fireworks[card_color])
        
        is_playable = jnp.logical_and(
            card_exists,
            card_rank == next_playable_rank
        )

        # 3. Check if "Hint Red" is a legal move
        # (a) Must have info tokens
        tokens_available = jnp.sum(state.info_tokens) > 0

        # (b) Teammate must have at least one Red card for the hint to be legal
        # Red is color index 0.
        # Check teammate hand for any card with color 0.
        # Slice [:, 0, :] -> shape (hand_size, num_ranks). Sum all > 0.
        teammate_has_red = jnp.sum(teammate_hand[:, 0, :]) > 0

        hint_red_legal = jnp.logical_and(tokens_available, teammate_has_red)

        # The convention applies if the card is playable AND we can legally signal it via Red hint.
        return jnp.logical_and(is_playable, hint_red_legal)

    def get_conv_action_idxs(
        self,
        state: State,
        **kwargs,
    ) -> jnp.ndarray:
        """
        Returns mask for "Hint Red" action (Action Index 10).
        
        Mapping logic (2P, hand_size=5):
        0-4: Discard
        5-9: Play
        10-14: Hint Color (R, Y, G, W, B)
        15-19: Hint Rank
        20: No-op
        """
        # Action 10 is Hint Red
        mask = jnp.zeros((21,), dtype=jnp.bool_)
        mask = mask.at[10].set(True)
        return mask
