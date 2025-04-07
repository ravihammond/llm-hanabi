from jax import numpy as jnp
import json
import numpy as np
from textwrap import dedent
from pprint import pprint

from agents.base_llm_agent import BaseLLMAgent
from agents.prompt_text.simple_prompt_text import (
    HANABI_RULES,
    PLAYER_SYSTEM_MESSAGE
)
from agents.mappings import (
    ACTION_TO_ID, 
    ID_TO_ACTION,
    ID_TO_COLOUR,
)

class SimpleLLMAgent(BaseLLMAgent):
    def __init__(
        self,
        env,
        player_idx,
        model_name,
        verbose,
    ):
        super().__init__(env, player_idx, model_name, verbose)

    def _system_message(self):
        return dedent(
            f"{PLAYER_SYSTEM_MESSAGE}\n\n"
            f"{HANABI_RULES}"
        )

    def _act(self, obs_vector, curr_player, turn, score, legal_moves):
        valid_actions = np.where(legal_moves == 1)[0]
        if curr_player != self._player_idx:
            return valid_actions[0]

        obs = self._obs_vector_to_obs(
            obs_vector, legal_moves, turn, score)
        observation_prompt = self._observation_prompt(obs)
        prompt= observation_prompt
        prompt += dedent(
            f"\n\nPlease consider this entire observation and decide on the best next action to take. You cannot play or discard cards from your teammates' hands. Only play a card from your hand if you know that there is a logical reason why it is definitely 100% playable right now.\n"
            f"Before playing a card, check the inferred color possibilities and the inferred rank possibilities for that card.\n"
            f"When there is only one life remaining be extra careful when playing, because playing a card that is not playable will lose the game.\n\n"
        )

        result = self._step(self._chat_agent, prompt)
        # candidate_action_text = self._parse_response(
        #     result_json, "action").lower()
        action_id = ACTION_TO_ID[result.lower()]

        return action_id

    def _observation_prompt(self, obs):
        lines = []
        
        # Header
        lines.append("# Hanabi Game State\n")
        
        # General Information
        lines.append("## General Information")
        lines.append(f"- Score: {obs.score}  ")
        lines.append(f"- Information Tokens: {obs.information_tokens}  ")
        lines.append(f"- Lives Remaining: {obs.lives}  ")
        lines.append(f"- Cards in Deck: {obs.cards_in_deck}  ")
        lines.append(f"- Game Turn: {obs.game_turn}  ")
        lines.append("")
        
        # Discards
        lines.append("## Discards")
        if obs.discards:
            for card in obs.discards:
                lines.append(f"- {card}  ")
        else:
            lines.append("- None  ")
        lines.append("")
        
        # Fireworks
        lines.append("## Fireworks")
        for color_id in range(5):
            current = obs.fireworks[color_id]
            if current < 5:
                next_card = f"{ID_TO_COLOUR[color_id]} {current + 1}"
            else:
                next_card = "Stack is finished"
            lines.append(f"- {ID_TO_COLOUR[color_id]}: Next card needed → {next_card}  ")
        lines.append("")
        
        # Last Action (only if a move has been made)
        if obs.game_turn > 0:
            lines.append("## Last Action")
            move = obs.last_action["move_type"]
            lines.append(f"- Type: {move}  ")
            if move in ["Play", "Discard"]:
                lines.append("- Details:")
                slot = obs.last_action['pos_played_discarded']
                card_identity = obs.last_action['played_discarded_card']
                if move == "Play":
                    outcome_str = "Successful (Added 1 to the score)" if obs.last_action.get("card_played_score") else "Failed"
                    lines.append(f"  - Played card from slot {slot}: *{card_identity}*  ")
                    lines.append(f"  - Play Outcome: {outcome_str}  ")
                else:  # Discard
                    lines.append(f"  - Discarded card from slot {slot}: *{card_identity}*  ")
                    if obs.last_action.get("added_info_tokens", 0) > 0:
                        lines.append("  - Regained 1 information token  ")
            elif move in ["Hint Colour", "Hint Rank"]:
                lines.append("- Details:")
                hint_given = obs.last_action.get("color_revealed") if move == "Hint Colour" else obs.last_action.get("rank_revealed")
                lines.append(f"  - Hint Given: {hint_given}  ")
                if "reveal_outcome" in obs.last_action:
                    affected_str = f"[{', '.join(obs.last_action['reveal_outcome'])}]"
                    lines.append(f"  - Affected Cards in Your Hand: {affected_str}  ")
            lines.append("")
        
        # Your Hand
        lines.append("## Your Hand")
        lines.append("*(You cannot see your own cards; only hints and inferred possibilities are shown)*")
        lines.append("")
        for i, card in enumerate(obs.hand_info[self._player_idx]):
            lines.append(f"- Slot {i}")
            hints = f"Colour Hint: {card['color_hint'] if card['color_hint'] is not None else 'None'}; Number Hint: {card['rank_hint'] if card['rank_hint'] is not None else 'None'}"
            lines.append(f"  - Hints: {hints}  ")
            colors = card["possible_colors"]
            ranks = card["possible_ranks"]
            lines.append("  - Possibilities:")
            if len(colors) == 1:
                lines.append(f"    - Colours: The card is definitely {colors[0]}  ")
            else:
                lines.append(f"    - Colours: {colors}  ")
            if len(ranks) == 1:
                lines.append(f"    - Ranks: The card is definitely {ranks[0]}  ")
            else:
                lines.append(f"    - Ranks: {ranks}  ")
            lines.append("")
        
        # Teammate's Hand
        teammate_idx = (self._player_idx + 1) % self._env.num_agents
        lines.append("## Teammate's Hand")
        lines.append("*(You know their actual cards, but the hints reflect what they see)*")
        lines.append("")
        for i, card in enumerate(obs.hand_info[teammate_idx]):
            lines.append(f"- Slot {i}")
            lines.append(f"  - Card: {card['card_identity']}  ")
            hints = f"Colour → {card['color_hint'] if card['color_hint'] is not None else 'None'}; Number → {card['rank_hint'] if card['rank_hint'] is not None else 'None'}"
            lines.append(f"  - Hints: {hints}  ")
            colors = card["possible_colors"]
            ranks = card["possible_ranks"]
            lines.append("  - Inferred Possibilities:")
            lines.append(f"    - Colours: {colors}  ")
            lines.append(f"    - Ranks: {ranks}  ")
            lines.append("")
        
        # Valid Actions
        lines.append("## Valid Actions")
        lines.append("*(When you select an action from this list, say the action exactly as it is written here)*")
        lines.append("")
        valid_actions = np.where(obs.legal_moves == 1)[0]
        for action in valid_actions:
            lines.append(f"- {ID_TO_ACTION[action]}  ")
        
        return "\n".join(lines)
