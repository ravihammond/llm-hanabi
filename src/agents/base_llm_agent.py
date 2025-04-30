# from jax import numpy as jnp
# import numpy as np
# import chex
# from easydict import EasyDict as edict
# from rapidfuzz import process, fuzz
# from typing import Any, Tuple
# from pprint import pprint
#
# from agents.agent import Agent
# from utils.llm_model_wrapper import LLMModelWrapper
# from agents.mappings import (
#     ACTION_TO_ID,
#     ID_TO_COLOUR,
#     ID_TO_RANK,
#     FULL_COLOUR_NAMES
# )
#
#
# class BaseLLMAgent(Agent):
#     def __init__(self, env, player_idx, model_name, verbose):
#         Agent.__init__(self, env, player_idx)
#         self._model_name = model_name
#         self._verbose = verbose
#         self._chat_agent = self._initialise_chat_agent()
#
#     def _initialise_chat_agent(self):
#         def answer_validator_callback(response: Any) -> Tuple[bool, Any, str]:
#             value_threshold = 80
#             ambiguous_margin = 1
#
#             action_value = response
#             if not isinstance(action_value, str):
#                 return False, None, "The action value is not a string."
#
#             action_value_lower = action_value.lower()
#             value_options = list(ACTION_TO_ID.keys())
#
#             # Fuzzy match the action value against the provided options.
#             results = process.extract(
#                 action_value_lower, value_options, scorer=fuzz.ratio
#             )
#             results.sort(key=lambda x: x[1], reverse=True)
#
#             if not results:
#                 return False, None, f"No value closely matches '{action_value}'."
#             elif results[0][1] < value_threshold:
#                 best_value, best_score, _ = results[0]
#                 return (
#                     False,
#                     None,
#                     f"No value closely matches '{action_value}'. Closest match: "
#                     f"'{best_value}' with score {best_score:.2f}.",
#                 )
#
#             best_value, best_score, _ = results[0]
#             # Check for ambiguity between the top two matching values.
#             if len(results) > 1:
#                 second_value, second_score, _ = results[1]
#                 if best_score - second_score <= ambiguous_margin:
#                     diff = best_score - second_score
#                     return (
#                         False,
#                         None,
#                         f"Ambiguous match: top option '{best_value}' (score "
#                         f"{best_score:.2f}), second '{second_value}' (score "
#                         f"{second_score:.2f}), diff {diff:.2f}.",
#                     )
#             return True, best_value, ""
#
#         response_schema = {
#             "game_state": {
#                 "type": str,
#                 "content_instruction": (
#                     "Provide a summary of the current game state. Include teammate "
#                     "actions, your previous actions, and incorporate any outstanding key "
#                     "reminders from earlier actions, if available."
#                 ),
#             },
#             "action_options": {
#                 "type": str,
#                 "content_instruction": (
#                     "Give the most promising action options from the Valid Actions list "
#                     "along with the benefit for each, the risks for each of them, "
#                     "and what the teammate might do in response. Say the actions "
#                     "exactly as they are written in the Valid Actions list."
#                 ),
#                 "validate": False,
#             },
#             "best_action": {
#                 "type": str,
#                 "content_instruction": (
#                     "Select the optimal action. The chosen action should be one of the options "
#                     "listed above. Say the action exactly as they're written in the "
#                     "Valid Actions list."
#                 ),
#                 "validator_callback": answer_validator_callback,
#             },
#             "rationale": {
#                 "type": str,
#                 "content_instruction": (
#                     "Provide a step-by-step explanation of why the selected action is the best "
#                     "choice compared to the other options."
#                 ),
#             },
#             "key_reminders": {
#                 "type": str,
#                 "content_instruction": (
#                     "Take into account the history of the game, all past actions, all "
#                     "critical state observations, the best_action that you will play "
#                     "on this turn, and provide a dot point list description of the "
#                     "most important things that you need to remember for future turns, "
#                 ),
#             },
#         }
#
#         return LLMModelWrapper(
#             response_schema=response_schema,
#             system_message=self._system_message(),
#             model=self._model_name,
#             verbose=self._verbose,
#             agent_name=f"Player {self._player_idx}"
#         )
#
#     def _system_message(self):
#         return NotImplementedError
#
#     def _step(self, agent, prompt) -> str:
#         result = agent.step(prompt)
#         return result
#
#     def _obs_vector_to_obs(self, obs_vector, legal_moves, game_turn, score):
#         env = self._env
#
#         # Get sizes from the environment.
#         hands_n    = env.hands_n_feats
#         board_n    = env.board_n_feats
#         discards_n = env.discards_n_feats
#         last_act_n = env.last_action_n_feats
#         belief_n   = env.v0_belief_n_feats
#
#         # Split the vector into its segments.
#         segments = self._split_obs_vector(
#             obs_vector, hands_n, board_n, discards_n, last_act_n, belief_n)
#
#         # Decode board features.
#         board_info = self._decode_board_feats(segments["board"], env)
#         # Decode discards.
#         discards = self._decode_discards(segments["discards"], env)
#         # Decode last action.
#         last_action = self._decode_last_action(segments["last_action"], env)
#         # Decode belief features.
#         belief_array = self._decode_belief(segments["belief"], env)
#         # Decode hand information (using both raw hands and belief info).
#         hand_info = self._decode_hand_info(
#             segments["hands"], belief_array, env, self._player_idx)
#
#         # Build final observation dictionary.
#         obs = edict()
#         obs.game_turn = game_turn
#         obs.score = score
#         obs.information_tokens = board_info["info_tokens"]
#         obs.lives = board_info["life_tokens"]
#         obs.cards_in_deck = board_info["cards_in_deck"]
#         obs.fireworks = board_info["fireworks"]
#         obs.discards = discards
#         obs.hand_info = hand_info
#         if game_turn > 0:
#             obs.last_action = last_action
#         obs.legal_moves = legal_moves
#         return obs
#
#     def _split_obs_vector(self, obs_vector, hands_n, board_n, discards_n, last_act_n, belief_n):
#         idx = 0
#         segments = {}
#         segments["hands"] = obs_vector[idx: idx + hands_n]
#         idx += hands_n
#         segments["board"] = obs_vector[idx: idx + board_n]
#         idx += board_n
#         segments["discards"] = obs_vector[idx: idx + discards_n]
#         idx += discards_n
#         segments["last_action"] = obs_vector[idx: idx + last_act_n]
#         idx += last_act_n
#         segments["belief"] = obs_vector[idx: idx + belief_n]
#         idx += belief_n
#         return segments
#
#     def _decode_board_feats(self, board_feats, env):
#         board_n = env.board_n_feats
#         deck_seg_len = board_n - (env.num_colors * env.num_ranks + env.max_info_tokens + env.max_life_tokens)
#         deck_feats = board_feats[:deck_seg_len]
#         cards_in_deck = int(np.sum(deck_feats))
#
#         fireworks_seg_len = env.num_colors * env.num_ranks
#         fireworks_flat = board_feats[deck_seg_len: deck_seg_len + fireworks_seg_len]
#         if fireworks_flat.size != fireworks_seg_len:
#             fireworks_arr = np.zeros((env.num_colors, env.num_ranks))
#         else:
#             fireworks_arr = np.array(fireworks_flat).reshape(env.num_colors, env.num_ranks)
#
#         # Helper: convert one-hot row into rank (0 if no card played)
#         def onehot_to_rank(row):
#             if np.sum(row) == 0:
#                 return 0
#             return int(np.argmax(row) + 1)
#         fireworks = [onehot_to_rank(row) for row in fireworks_arr]
#
#         info_tokens_start = deck_seg_len + fireworks_seg_len
#         info_tokens_vec = board_feats[info_tokens_start: info_tokens_start + env.max_info_tokens]
#         life_tokens_vec = board_feats[info_tokens_start + env.max_info_tokens: info_tokens_start + env.max_info_tokens + env.max_life_tokens]
#         info_tokens = int(np.sum(info_tokens_vec))
#         life_tokens = int(np.sum(life_tokens_vec))
#
#         return {
#             "cards_in_deck": cards_in_deck,
#             "fireworks": fireworks,
#             "info_tokens": info_tokens,
#             "life_tokens": life_tokens,
#         }
#
#     def _decode_discards(self, discard_feats, env):
#         total_cards_per_color = int(np.sum(env.num_cards_of_rank))
#         discards_matrix = np.array(discard_feats).reshape(env.num_colors, total_cards_per_color)
#         discards = []
#         for color in range(env.num_colors):
#             start_idx = 0
#             for rank in range(env.num_ranks):
#                 seg_length = env.num_cards_of_rank[rank]
#                 segment = discards_matrix[color, start_idx: start_idx + seg_length]
#                 count = int(np.sum(segment))
#                 for _ in range(count):
#                     discards.append(f"{ID_TO_COLOUR[color]} {ID_TO_RANK[rank]}")
#                 start_idx += seg_length
#         return discards
#
#     def _decode_last_action(self, last_action_feats, env):
#         la_idx = 0
#         la = last_action_feats
#         la_idx += env.num_agents  # skip acting_player_relative_index.
#         move_type_onehot = la[la_idx: la_idx + 4]
#         la_idx += 4
#         la_idx += env.num_agents  # skip target_player_relative_index.
#         color_revealed_onehot = la[la_idx: la_idx + env.num_colors]
#         la_idx += env.num_colors
#         rank_revealed_onehot = la[la_idx: la_idx + env.num_ranks]
#         la_idx += env.num_ranks
#         reveal_outcome_seg = la[la_idx: la_idx + env.hand_size]
#         la_idx += env.hand_size
#         pos_played_discarded_seg = la[la_idx: la_idx + env.hand_size]
#         la_idx += env.hand_size
#         played_discarded_card_flat = la[la_idx: la_idx + env.num_colors * env.num_ranks]
#         la_idx += env.num_colors * env.num_ranks
#         card_played_score_val = int(la[la_idx])
#         la_idx += 1
#         added_info_tokens_val = int(la[la_idx])
#         la_idx += 1
#
#         move_types = ["Play", "Discard", "Hint Colour", "Hint Rank"]
#         move_type = move_types[int(np.argmax(move_type_onehot))] if np.sum(move_type_onehot) > 0 else None
#
#         colour_names = ["Red", "Yellow", "Green", "White", "Blue"]
#         color_revealed = colour_names[int(np.argmax(color_revealed_onehot))] if np.sum(color_revealed_onehot) > 0 else None
#         rank_revealed = int(np.argmax(rank_revealed_onehot)) + 1 if np.sum(rank_revealed_onehot) > 0 else None
#
#         reveal_outcome = [f"Card slot {i}" for i, val in enumerate(reveal_outcome_seg) if val > 0]
#         pos_played_discarded = int(np.argmax(pos_played_discarded_seg)) if np.sum(pos_played_discarded_seg) > 0 else None
#         card_array = np.array(played_discarded_card_flat).reshape(env.num_colors, env.num_ranks)
#         played_discarded_card = self._card_to_string(card_array) if pos_played_discarded is not None else None
#
#         return {
#             "added_info_tokens": added_info_tokens_val,
#             "card_played_score": bool(card_played_score_val),
#             "color_revealed": color_revealed,
#             "move_type": move_type,
#             "played_discarded_card": played_discarded_card,
#             "pos_played_discarded": pos_played_discarded,
#             "rank_revealed": rank_revealed,
#             "reveal_outcome": reveal_outcome,
#         }
#
#     def _decode_belief(self, belief_feats, env):
#         return np.array(belief_feats).reshape(
#             env.num_agents,
#             env.hand_size,
#             env.num_colors * env.num_ranks + env.num_colors + env.num_ranks
#         )
#
#     def _decode_hand_info(self, hands_feats, belief_array, env, player_idx):
#         hand_info = [None] * env.num_agents
#
#         # For a 2-agent game, extract the raw hand for the opponent.
#         if env.num_agents > 1:
#             other_hands_len = (env.num_agents - 1) * env.hand_size * (env.num_colors * env.num_ranks)
#             other_hands_flat = hands_feats[:other_hands_len]
#             other_hands = np.array(other_hands_flat).reshape(env.num_agents - 1, env.hand_size, env.num_colors, env.num_ranks)
#         else:
#             other_hands = None
#
#         # Loop over absolute agent indices.
#         for agent in range(env.num_agents):
#             agent_hand = []
#             for card_idx in range(env.hand_size):
#                 # Extract belief for this card.
#                 belief_card = belief_array[agent, card_idx, :]
#                 knowledge_part = belief_card[: env.num_colors * env.num_ranks].reshape(env.num_colors, env.num_ranks)
#                 color_hint_part = belief_card[env.num_colors * env.num_ranks: env.num_colors * env.num_ranks + env.num_colors]
#                 rank_hint_part = belief_card[env.num_colors * env.num_ranks + env.num_colors:]
#                 if np.any(color_hint_part > 0):
#                     ch_index = int(np.argmax(color_hint_part))
#                     color_hint = FULL_COLOUR_NAMES.get(env.color_map[ch_index], env.color_map[ch_index])
#                 else:
#                     color_hint = "None"
#                 if np.any(rank_hint_part > 0):
#                     rank_hint = str(int(np.argmax(rank_hint_part)) + 1)
#                 else:
#                     rank_hint = "None"
#                 possible_colors = [FULL_COLOUR_NAMES.get(env.color_map[i], env.color_map[i])
#                                    for i in range(env.num_colors) if np.any(knowledge_part[i] > 0)]
#                 possible_ranks = [i+1 for i in range(env.num_ranks) if np.any(knowledge_part[:, i] > 0)]
#                 card_info = {
#                     "color_hint": color_hint,
#                     "rank_hint": rank_hint,
#                     "possible_colors": possible_colors,
#                     "possible_ranks": possible_ranks,
#                 }
#                 # For agents that are not the current agent, include the card identity.
#                 if (agent == player_idx) == player_idx:
#                     # For a 2-agent game, the opponent's hand is always at index 0.
#                     card_info["card_identity"] = self._card_to_string(other_hands[0, card_idx])
#                 agent_hand.append(card_info)
#             hand_info[agent] = agent_hand
#
#         if player_idx != 0:
#             hand_info = [hand_info[1], hand_info[0]]
#
#         return hand_info
#
#     def _card_to_string(self, card: chex.Array) -> str:
#         if ~card.any():
#             return ""
#         color = int(jnp.argmax(card.sum(axis=1), axis=0))
#         rank = int(jnp.argmax(card.sum(axis=0), axis=0))
#         return f"{ID_TO_COLOUR[color]} {ID_TO_RANK[rank]}"

# -*- coding: utf-8 -*-
from jax import numpy as jnp
import numpy as np
import chex
from easydict import EasyDict as edict
from rapidfuzz import process, fuzz
from typing import Any, Tuple, Optional, List, Dict # Added Optional, List, Dict
# from pprint import pprint # Not used

from agents.agent import Agent
from utils.llm_model_wrapper import LLMModelWrapper
# --- Import Recorder ---
from persistence import GameRecorder # Allow Optional recorder

from agents.mappings import (
    ACTION_TO_ID,
    ID_TO_COLOUR,
    ID_TO_RANK,
    FULL_COLOUR_NAMES
)

import logging # Use standard logging
logger = logging.getLogger(__name__)

class BaseLLMAgent(Agent):
    def __init__(
        self,
        env,
        player_idx: int,
        model_name: str,
        verbose: int,
        # --- Add recorder and agent_name ---
        recorder: Optional[GameRecorder] = None,
        agent_name: str = "BaseLLMAgent", # Default name
        # Pass LLM params if needed, or handle in subclasses/wrapper
        temperature: float = 0.7,
        max_tokens: Optional[int] = 512,
    ):
        """Initializes the BaseLLMAgent."""
        super().__init__(env, player_idx) # Use super() for cleaner inheritance
        self._model_name = model_name
        self._verbose = verbose
        # --- Store recorder and agent_name ---
        self._recorder = recorder
        self._agent_name = f"{agent_name}_{player_idx}" # Make name unique per player

        # Store LLM params to pass to wrapper
        self._temperature = temperature
        self._max_tokens = max_tokens

        # Initialize chat agent (which now takes recorder and agent_name)
        self._chat_agent = self._initialise_chat_agent()
        logger.info(f"Initialized {self._agent_name} (Player {self._player_idx})")


    def _initialise_chat_agent(self) -> LLMModelWrapper:
        """Initializes the LLMModelWrapper with schema, system message, and recorder."""
        # --- answer_validator_callback remains the same ---
        def answer_validator_callback(response: Any) -> Tuple[bool, Any, str]:
            # ... (keep existing validation logic) ...
            value_threshold = 80
            ambiguous_margin = 1
            action_value = response
            if not isinstance(action_value, str):
                return False, None, "The action value is not a string."
            action_value_lower = action_value.lower()
            value_options = list(ACTION_TO_ID.keys())
            results = process.extract(action_value_lower, value_options, scorer=fuzz.ratio)
            results.sort(key=lambda x: x[1], reverse=True)
            if not results: return False, None, f"No value closely matches '{action_value}'."
            best_value, best_score, _ = results[0]
            if best_score < value_threshold:
                return False, None, f"No value closely matches '{action_value}'. Closest: '{best_value}' ({best_score:.2f})."
            if len(results) > 1:
                second_value, second_score, _ = results[1]
                if best_score - second_score <= ambiguous_margin:
                    diff = best_score - second_score
                    return False, None, f"Ambiguous: '{best_value}' ({best_score:.2f}) vs '{second_value}' ({second_score:.2f}), diff {diff:.2f}."
            return True, best_value, ""
        # --- response_schema remains the same ---
        response_schema = {
            "game_state": {"type": str, "content_instruction": "..."},
            "action_options": {"type": str, "content_instruction": "...", "validate": False},
            "best_action": {"type": str, "content_instruction": "...", "validator_callback": answer_validator_callback},
            "rationale": {"type": str, "content_instruction": "..."},
            "key_reminders": {"type": str, "content_instruction": "..."},
        } # Use "..." for brevity, keep your full instructions

        # --- Pass recorder, agent_name, and LLM params to wrapper ---
        return LLMModelWrapper(
            response_schema=response_schema,
            system_message=self._system_message(),
            model=self._model_name,
            recorder=self._recorder, # Pass the recorder instance
            agent_name=self._agent_name, # Pass the specific agent name
            verbose=self._verbose,
            # Pass other params
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )

    def _system_message(self) -> str:
        # Keep as abstract method or provide a default
        raise NotImplementedError("Subclasses must implement _system_message()")

    def _step(
        self,
        agent: LLMModelWrapper,
        prompt: str,
        # --- Add context for logging ---
        game_id: str,
        turn: int,
        # player_idx is self._player_idx
    ) -> Optional[Dict[str, Any]]: # Return validated dictionary or None
        """Calls the LLM wrapper's step method with logging context."""
        try:
            result = agent.step(
                prompt,
                game_id=game_id,
                turn_number=turn,
                player_index=self._player_idx # Agent knows its own index
                # agent_name is handled internally by the wrapper now
            )
            return result
        except ValueError as e: # Catch the ValueError raised by wrapper on max retries
             logger.error(f"[{self._agent_name}] LLM step failed after retries: {e}")
             return None # Indicate failure to the calling method (_act)
        except Exception as e:
             logger.error(f"[{self._agent_name}] Unexpected error during LLM step: {e}", exc_info=True)
             return None


    # --- Observation parsing methods remain the same ---
    # _obs_vector_to_obs, _split_obs_vector, _decode_board_feats, etc.
    # ... (keep all existing _decode_* methods) ...
    def _obs_vector_to_obs(self, obs_vector, legal_moves_arr, game_turn, score):
        # Make legal_moves more descriptive
        legal_moves_desc = [ID_TO_ACTION[i] for i, is_legal in enumerate(legal_moves_arr) if is_legal]

        env = self._env
        hands_n = env.hands_n_feats
        board_n = env.board_n_feats
        discards_n = env.discards_n_feats
        last_act_n = env.last_action_n_feats
        belief_n = env.v0_belief_n_feats

        segments = self._split_obs_vector(obs_vector, hands_n, board_n, discards_n, last_act_n, belief_n)
        board_info = self._decode_board_feats(segments["board"], env)
        discards = self._decode_discards(segments["discards"], env)
        last_action = self._decode_last_action(segments["last_action"], env) if game_turn > 0 else None
        belief_array = self._decode_belief(segments["belief"], env)
        hand_info = self._decode_hand_info(segments["hands"], belief_array, env, self._player_idx)

        obs = edict()
        obs.game_turn = int(game_turn)
        obs.score = int(score)
        obs.information_tokens = int(board_info["info_tokens"])
        obs.lives = int(board_info["life_tokens"])
        obs.cards_in_deck = int(board_info["cards_in_deck"])
        obs.fireworks = board_info["fireworks"] # Already list of ints
        obs.discards = discards # Already list of strings
        obs.hand_info = hand_info # List of lists of dicts
        obs.last_action = last_action # Dict or None
        obs.legal_moves = legal_moves_desc # Use descriptive list
        obs.legal_moves_binary = legal_moves_arr # Keep original binary if needed elsewhere

        return obs

    # --- Keep other _decode methods as they were ---
    def _split_obs_vector(self, obs_vector, hands_n, board_n, discards_n, last_act_n, belief_n):
        # ... (no changes needed) ...
        idx = 0
        segments = {}
        segments["hands"] = obs_vector[idx : idx + hands_n]
        idx += hands_n
        segments["board"] = obs_vector[idx : idx + board_n]
        idx += board_n
        segments["discards"] = obs_vector[idx : idx + discards_n]
        idx += discards_n
        segments["last_action"] = obs_vector[idx : idx + last_act_n]
        idx += last_act_n
        segments["belief"] = obs_vector[idx : idx + belief_n]
        return segments

    def _decode_board_feats(self, board_feats, env):
        # ... (no changes needed, maybe add int() casts for clarity) ...
        board_n = env.board_n_feats
        deck_seg_len = board_n - (env.num_colors * env.num_ranks + env.max_info_tokens + env.max_life_tokens)
        deck_feats = board_feats[:deck_seg_len]
        cards_in_deck = int(np.sum(deck_feats))

        fireworks_seg_len = env.num_colors * env.num_ranks
        fireworks_flat = board_feats[deck_seg_len: deck_seg_len + fireworks_seg_len]
        fireworks_arr = np.array(fireworks_flat).reshape(env.num_colors, env.num_ranks)

        def onehot_to_rank(row): return int(np.argmax(row) + 1) if np.sum(row) > 0 else 0
        fireworks = [onehot_to_rank(row) for row in fireworks_arr]

        info_tokens_start = deck_seg_len + fireworks_seg_len
        info_tokens_vec = board_feats[info_tokens_start : info_tokens_start + env.max_info_tokens]
        life_tokens_vec = board_feats[info_tokens_start + env.max_info_tokens : info_tokens_start + env.max_info_tokens + env.max_life_tokens]
        info_tokens = int(np.sum(info_tokens_vec))
        life_tokens = int(np.sum(life_tokens_vec))

        return {"cards_in_deck": cards_in_deck, "fireworks": fireworks, "info_tokens": info_tokens, "life_tokens": life_tokens}

    def _decode_discards(self, discard_feats, env):
        # ... (no changes needed) ...
        total_cards_per_color = int(np.sum(env.num_cards_of_rank))
        discards_matrix = np.array(discard_feats).reshape(env.num_colors, total_cards_per_color)
        discards = []
        for color in range(env.num_colors):
            start_idx = 0
            for rank in range(env.num_ranks):
                seg_length = env.num_cards_of_rank[rank]
                segment = discards_matrix[color, start_idx : start_idx + seg_length]
                count = int(np.sum(segment))
                for _ in range(count): discards.append(f"{ID_TO_COLOUR[color]} {ID_TO_RANK[rank]}")
                start_idx += seg_length
        return discards

    def _decode_last_action(self, last_action_feats, env):
        # ... (no changes needed, maybe add int() casts) ...
        la_idx = 0; la = last_action_feats
        la_idx += env.num_agents
        move_type_onehot = la[la_idx: la_idx + 4]; la_idx += 4
        target_player_idx = int(np.argmax(la[la_idx : la_idx + env.num_agents])); la_idx += env.num_agents # Get target player index
        color_revealed_onehot = la[la_idx : la_idx + env.num_colors]; la_idx += env.num_colors
        rank_revealed_onehot = la[la_idx : la_idx + env.num_ranks]; la_idx += env.num_ranks
        reveal_outcome_seg = la[la_idx : la_idx + env.hand_size]; la_idx += env.hand_size
        pos_played_discarded_seg = la[la_idx : la_idx + env.hand_size]; la_idx += env.hand_size
        played_discarded_card_flat = la[la_idx : la_idx + env.num_colors * env.num_ranks]; la_idx += env.num_colors * env.num_ranks
        card_played_score_val = int(la[la_idx]); la_idx += 1
        added_info_tokens_val = int(la[la_idx]); la_idx += 1

        move_types = ["Play", "Discard", "Hint Colour", "Hint Rank"]
        move_type = move_types[int(np.argmax(move_type_onehot))] if np.sum(move_type_onehot) > 0 else None
        color_revealed = ID_TO_COLOUR[int(np.argmax(color_revealed_onehot))] if np.sum(color_revealed_onehot) > 0 else None
        rank_revealed = int(np.argmax(rank_revealed_onehot)) + 1 if np.sum(rank_revealed_onehot) > 0 else None
        reveal_outcome = [i for i, val in enumerate(reveal_outcome_seg) if val > 0] # Indices of cards affected
        pos_played_discarded = int(np.argmax(pos_played_discarded_seg)) if np.sum(pos_played_discarded_seg) > 0 else None
        card_array = np.array(played_discarded_card_flat).reshape(env.num_colors, env.num_ranks)
        played_discarded_card = self._card_to_string(card_array) if pos_played_discarded is not None else None

        return {
            "move_type": move_type,
            "target_player_idx": target_player_idx, # Add who the hint was given to
            "color_revealed": color_revealed,
            "rank_revealed": rank_revealed,
            "reveal_outcome_indices": reveal_outcome, # Indices in target player's hand
            "pos_played_discarded": pos_played_discarded, # Index in acting player's hand
            "played_discarded_card": played_discarded_card,
            "card_played_score": bool(card_played_score_val), # True if score increased
            "added_info_tokens": added_info_tokens_val, # Tokens gained (usually 1 on discard if not max)
        }

    def _decode_belief(self, belief_feats, env):
        # ... (no changes needed) ...
        return np.array(belief_feats).reshape(
            env.num_agents,
            env.hand_size,
            env.num_colors * env.num_ranks + env.num_colors + env.num_ranks
        )

    def _decode_hand_info(self, hands_feats, belief_array, env, player_idx):
        # ... (no major changes needed, maybe simplify card identity access) ...
        hand_info = [[{} for _ in range(env.hand_size)] for _ in range(env.num_agents)]
        other_hands = None
        if env.num_agents > 1:
            other_hands_len = (env.num_agents - 1) * env.hand_size * (env.num_colors * env.num_ranks)
            other_hands_flat = hands_feats[:other_hands_len]
            other_hands = np.array(other_hands_flat).reshape(env.num_agents - 1, env.hand_size, env.num_colors, env.num_ranks)

        for agent_abs_idx in range(env.num_agents):
            for card_slot_idx in range(env.hand_size):
                belief_card = belief_array[agent_abs_idx, card_slot_idx, :]
                knowledge_part = belief_card[: env.num_colors * env.num_ranks].reshape(env.num_colors, env.num_ranks)
                color_hint_part = belief_card[env.num_colors * env.num_ranks : env.num_colors * env.num_ranks + env.num_colors]
                rank_hint_part = belief_card[env.num_colors * env.num_ranks + env.num_colors :]

                color_hint = ID_TO_COLOUR[int(np.argmax(color_hint_part))] if np.any(color_hint_part > 0) else "None"
                rank_hint = str(int(np.argmax(rank_hint_part)) + 1) if np.any(rank_hint_part > 0) else "None"
                possible_colors_idx = [i for i in range(env.num_colors) if np.any(knowledge_part[i, :] > 0)]
                possible_ranks_idx = [i for i in range(env.num_ranks) if np.any(knowledge_part[:, i] > 0)]

                card_info = {
                    "color_hint": color_hint,
                    "rank_hint": rank_hint,
                    # Store readable names/values
                    "possible_colors": [ID_TO_COLOUR[i] for i in possible_colors_idx],
                    "possible_ranks": [ID_TO_RANK[i] for i in possible_ranks_idx],
                }

                # Add actual card identity for players other than self
                is_own_hand = (agent_abs_idx == player_idx)
                if not is_own_hand and other_hands is not None:
                     # Find the correct index in other_hands array
                     other_player_rel_idx = (agent_abs_idx - player_idx + env.num_agents -1) % (env.num_agents -1) if env.num_agents > 1 else 0 # More robust calculation needed maybe? Check jaxmarl obs structure carefully. Assuming simple case for 2 players here.
                     # For 2 players, other player is always index 0 in other_hands
                     other_player_rel_idx = 0 # Assume 2 players
                     card_identity_array = other_hands[other_player_rel_idx, card_slot_idx]
                     card_info["card_identity"] = self._card_to_string(card_identity_array)
                elif not is_own_hand:
                    card_info["card_identity"] = "Unknown (Error decoding)"


                hand_info[agent_abs_idx][card_slot_idx] = card_info

        # Return in player-relative order (player 0 is self, player 1 is teammate)
        player_relative_hand_info = [None] * env.num_agents
        for i in range(env.num_agents):
            abs_idx = (player_idx + i) % env.num_agents
            player_relative_hand_info[i] = hand_info[abs_idx]

        return player_relative_hand_info # Return player-relative view


    def _card_to_string(self, card: chex.Array) -> str:
        # ... (no changes needed) ...
        card = np.asarray(card) # Ensure numpy array for .any()
        if not card.any(): return "Invalid/Empty Card"
        color_idx = int(np.argmax(card.sum(axis=1)))
        rank_idx = int(np.argmax(card.sum(axis=0)))
        return f"{ID_TO_COLOUR.get(color_idx, '?')} {ID_TO_RANK.get(rank_idx, '?')}"


    def act(
        self,
        obs: Observation, # Use the structured Observation type from jaxmarl
        current_player_idx: int, # Who's turn is it actually
        turn_count: int,
        score: int,
        legal_moves: jnp.ndarray, # The binary legal moves mask
        # --- Add game_id for logging ---
        game_id: str
    ) -> Action:
        """The main act method called by the runner."""
        # Default action if it's not our turn (shouldn't happen if called correctly)
        if current_player_idx != self._player_idx:
            logger.warning(f"[{self._agent_name}] Act called when not my turn ({current_player_idx} != {self._player_idx}). Returning dummy action.")
            # Find first legal move as dummy action
            valid_actions_indices = jnp.where(legal_moves == 1)[0]
            return valid_actions_indices[0] if valid_actions_indices.size > 0 else jnp.array(0) # Default to action 0 if somehow no legal moves

        # Use the _act method defined in subclasses
        # Pass the necessary context
        action_id = self._act(
            obs_vector=obs.observation, # Pass the raw vector
            legal_moves_arr=legal_moves, # Pass the binary array
            turn=turn_count,
            score=score,
            game_id=game_id # Pass game_id for logging context
        )

        # Ensure the chosen action is actually legal
        if legal_moves[action_id] == 0:
             logger.error(f"[{self._agent_name}] Chose illegal action {action_id} ({ID_TO_ACTION.get(int(action_id),'?')}). Legal: {jnp.where(legal_moves==1)[0]}")
             # Fallback: choose the first legal action
             valid_actions_indices = jnp.where(legal_moves == 1)[0]
             action_id = valid_actions_indices[0] if valid_actions_indices.size > 0 else 0 # Default to 0 if desperate
             logger.warning(f"[{self._agent_name}] Falling back to first legal action: {action_id}")


        return jnp.array(action_id, dtype=jnp.int32) # Return as JAX array


    def _act(
        self,
        obs_vector: chex.Array,
        legal_moves_arr: chex.Array, # Renamed for clarity
        turn: int,
        score: int,
        # --- Add game_id ---
        game_id: str
    ) -> int: # Return integer action ID
        """Subclasses must implement this method to generate the prompt and call _step."""
        raise NotImplementedError("Subclasses must implement the internal _act method.")
