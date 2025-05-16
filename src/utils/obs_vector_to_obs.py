import numpy as np
from easydict import EasyDict as edict
import chex
from jax import numpy as jnp
from pprint import pprint

from agents.mappings import (
    ID_TO_COLOR,
    ID_TO_RANK,
    FULL_COLOR_NAMES
)

def obs_vector_to_obs(
    env,
    player_idx,
    obs_vector,
    last_obs_vector,
    legal_moves,
    game_turn,
    score,
):
    # Get sizes from the environment.
    hands_n    = env.hands_n_feats
    board_n    = env.board_n_feats
    discards_n = env.discards_n_feats
    last_act_n = env.last_action_n_feats
    belief_n   = env.v0_belief_n_feats

    # Split the vector into its segments.
    segments = split_obs_vector(
        obs_vector, hands_n, board_n, discards_n, last_act_n, belief_n)

    # Decode board features.
    board_info = decode_board_feats(segments["board"], env)
    # Decode discards.
    discards = decode_discards(segments["discards"], env)
    # Decode last action.
    last_action = decode_last_action(segments["last_action"], env, player_idx)
    # Decode belief features.
    belief_array = decode_belief(segments["belief"], env)
    # Decode hand information (using both raw hands and belief info).
    hand_info = decode_hand_info(
        segments["hands"], belief_array, env, player_idx)

    # Build second last action
    second_last_action = None
    if env.num_agents >= 3 and game_turn >= 2:
        last_obs_segments = split_obs_vector(
            last_obs_vector, hands_n, board_n, discards_n, last_act_n, belief_n)
        second_last_action = decode_last_action(
            last_obs_segments["last_action"], env, player_idx
        )

    # Build final observation dictionary.
    obs = edict()
    obs.game_turn = game_turn
    obs.score = score
    obs.information_tokens = board_info["info_tokens"]
    obs.lives = board_info["life_tokens"]
    obs.cards_in_deck = board_info["cards_in_deck"]
    obs.fireworks = board_info["fireworks"]
    obs.discards = discards
    obs.hand_info = hand_info
    if game_turn >= 1:
        obs.last_action = last_action
    if env.num_agents >= 3 and game_turn >= 2 and second_last_action:
        obs.second_last_action = second_last_action
    obs.legal_moves = legal_moves

    return obs

def split_obs_vector(obs_vector, hands_n, board_n, discards_n, last_act_n, belief_n):
    idx = 0
    segments = {}
    segments["hands"] = obs_vector[idx: idx + hands_n]
    idx += hands_n
    segments["board"] = obs_vector[idx: idx + board_n]
    idx += board_n
    segments["discards"] = obs_vector[idx: idx + discards_n]
    idx += discards_n
    segments["last_action"] = obs_vector[idx: idx + last_act_n]
    idx += last_act_n
    segments["belief"] = obs_vector[idx: idx + belief_n]
    idx += belief_n
    return segments

def decode_board_feats(board_feats, env):
    board_n = env.board_n_feats
    deck_seg_len = board_n - (env.num_colors * env.num_ranks + env.max_info_tokens + env.max_life_tokens)
    deck_feats = board_feats[:deck_seg_len]
    cards_in_deck = int(np.sum(deck_feats))

    fireworks_seg_len = env.num_colors * env.num_ranks
    fireworks_flat = board_feats[deck_seg_len: deck_seg_len + fireworks_seg_len]
    if fireworks_flat.size != fireworks_seg_len:
        fireworks_arr = np.zeros((env.num_colors, env.num_ranks))
    else:
        fireworks_arr = np.array(fireworks_flat).reshape(env.num_colors, env.num_ranks)

    # Helper: convert one-hot row into rank (0 if no card played)
    def onehot_to_rank(row):
        if np.sum(row) == 0:
            return 0
        return int(np.argmax(row) + 1)
    fireworks = [onehot_to_rank(row) for row in fireworks_arr]

    info_tokens_start = deck_seg_len + fireworks_seg_len
    info_tokens_vec = board_feats[info_tokens_start: info_tokens_start + env.max_info_tokens]
    life_tokens_vec = board_feats[info_tokens_start + env.max_info_tokens: info_tokens_start + env.max_info_tokens + env.max_life_tokens]
    info_tokens = int(np.sum(info_tokens_vec))
    life_tokens = int(np.sum(life_tokens_vec))

    return {
        "cards_in_deck": cards_in_deck,
        "fireworks": fireworks,
        "info_tokens": info_tokens,
        "life_tokens": life_tokens,
    }

def decode_discards(discard_feats, env):
    total_cards_per_color = int(np.sum(env.num_cards_of_rank))
    discards_matrix = np.array(discard_feats).reshape(env.num_colors, total_cards_per_color)
    discards = []
    for color in range(env.num_colors):
        start_idx = 0
        for rank in range(env.num_ranks):
            seg_length = env.num_cards_of_rank[rank]
            segment = discards_matrix[color, start_idx: start_idx + seg_length]
            count = int(np.sum(segment))
            for _ in range(count):
                discards.append(f"{ID_TO_COLOR[color]} {ID_TO_RANK[rank]}")
            start_idx += seg_length
    return discards

def decode_last_action(last_action_feats, env, player_idx):
    la = np.asarray(last_action_feats)
    idx = 0

    # 1) acting / target players – one‑hot, length = num_agents
    acting_rel_onehot  = la[idx : idx + env.num_agents];         idx += env.num_agents
    move_type_onehot   = la[idx : idx + 4];                      idx += 4
    target_rel_onehot  = la[idx : idx + env.num_agents];         idx += env.num_agents

    # 2) clue contents
    color_onehot       = la[idx : idx + env.num_colors];         idx += env.num_colors
    rank_onehot        = la[idx : idx + env.num_ranks];          idx += env.num_ranks

    # 3) outcome masks & card identity
    reveal_mask        = la[idx : idx + env.hand_size];          idx += env.hand_size
    slot_mask          = la[idx : idx + env.hand_size];          idx += env.hand_size
    card_flat          = la[idx : idx + env.num_colors * env.num_ranks]
    idx += env.num_colors * env.num_ranks
    card_played_score  = int(la[idx]);                           idx += 1
    added_info_tokens  = int(la[idx])

    # ---------- helpers ----------
    rel_to_abs = lambda rel: (player_idx + rel) % env.num_agents
    move_types = ["Play", "Discard", "Clue Color", "Clue Rank"]
    colour_names = [ID_TO_COLOR[i] for i in range(env.num_colors)]

    acting_player_idx = int(np.argmax(acting_rel_onehot))
    target_player_idx = int(np.argmax(target_rel_onehot)) \
                        if target_rel_onehot.sum() else None

    color_revealed = (
        colour_names[int(np.argmax(color_onehot))]
        if color_onehot.sum() else None
    )
    rank_revealed = int(np.argmax(rank_onehot) + 1) if rank_onehot.sum() else None
    reveal_outcome_indices = np.where(reveal_mask > 0)[0].tolist()

    card_array = np.array(card_flat).reshape(env.num_colors, env.num_ranks)
    played_discarded_card = card_to_string(card_array) if slot_mask.sum() else None
    pos_played_discarded  = int(np.argmax(slot_mask)) if slot_mask.sum() else None

    return edict({
        "acting_player_idx": acting_player_idx,
        "target_player_idx": target_player_idx,
        "move_type": move_types[int(np.argmax(move_type_onehot))] \
                     if move_type_onehot.sum() else None,
        "color_revealed": color_revealed,
        "rank_revealed": rank_revealed,
        "reveal_outcome_indices": reveal_outcome_indices,
        "pos_played_discarded": pos_played_discarded,
        "played_discarded_card": played_discarded_card,
        "card_played_score": bool(card_played_score),
        "added_info_tokens": added_info_tokens,
    })


def decode_belief(belief_feats, env):
    return np.array(belief_feats).reshape(
        env.num_agents,
        env.hand_size,
        env.num_colors * env.num_ranks + env.num_colors + env.num_ranks
    )

def decode_hand_info(hands_feats, belief_array, env, player_idx):
    card_vec_len = env.num_colors * env.num_ranks
    num_others   = env.num_agents - 1
    hand_info: list[list[dict]] = [[],[],[]]

    if num_others > 0:
        other_hands = np.array(hands_feats[: num_others * env.hand_size * card_vec_len]) \
                          .reshape(num_others, env.hand_size, env.num_colors, env.num_ranks)
    else:
        other_hands = np.empty((0, env.hand_size, env.num_colors, env.num_ranks))

    for agent in range(env.num_agents):
        cards_for_player: list[dict] = []
        relative_agent_idx = (agent - player_idx) % env.num_agents
        for slot in range(env.hand_size):
            belief_card = belief_array[relative_agent_idx, slot, :]

            k_part = belief_card[:card_vec_len].reshape(env.num_colors, env.num_ranks)
            color_clue_part = belief_card[card_vec_len : card_vec_len + env.num_colors]
            rank_clue_part  = belief_card[card_vec_len + env.num_colors :]

            color_clue = (
                FULL_COLOR_NAMES.get(env.color_map[int(np.argmax(color_clue_part))])
                if color_clue_part.any() else "None"
            )
            rank_clue = str(int(np.argmax(rank_clue_part)) + 1) if rank_clue_part.any() else "None"

            possible_colors = [
                FULL_COLOR_NAMES.get(env.color_map[c])
                for c in range(env.num_colors) if k_part[c].any()
            ]
            possible_ranks = [r + 1 for r in range(env.num_ranks) if k_part[:, r].any()]

            card_dict = edict({
                "color_clue": color_clue,
                "rank_clue": rank_clue,
                "possible_colors": possible_colors,
                "possible_ranks": possible_ranks,
            })

            
            if relative_agent_idx != 0:
                offset_relative_agent_idx = (agent - player_idx - 1) % env.num_agents
                true_card_tensor = other_hands[offset_relative_agent_idx, slot]
                card_dict.card_identity = card_to_string(true_card_tensor)

            cards_for_player.append(card_dict)

        hand_info[relative_agent_idx] = cards_for_player

    return hand_info

def card_to_string(card: chex.Array) -> str:
    if ~card.any():
        return ""
    color = int(jnp.argmax(card.sum(axis=1), axis=0))
    rank = int(jnp.argmax(card.sum(axis=0), axis=0))
    return f"{ID_TO_COLOR[color]} {ID_TO_RANK[rank]}"

