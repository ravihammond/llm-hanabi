"""Accumulate selected behaviour counts on the actual acting seat."""

import jax
import jax.numpy as jnp

from rl.metrics.selection import KNOWLEDGE


def initial_counts(names, env):
    """Allocate only the counters requested for one game.

    Args:
        names: Static selections for this roster.
        env: Hanabi authority supplying the action space.

    Returns:
        Fixed-shape counter mapping for the game loop.
    """
    # Knowledge categories share one denominator. Only a plot needs action pairs.
    counts = {
        name: 0 for name in KNOWLEDGE if name in names or f"{name}_by_policy" in names
    }
    if counts:
        counts["plays"] = 0
    if "action_matrix" in names:
        size = env.action_space(env.agents[0]).n
        counts["action_matrix"] = jnp.zeros((size, size), jnp.int32)
        counts["previous"] = -1
    return counts


def _knowledge(game, seat, slot):
    """Identify which components the player knew before playing.

    Args:
        game: Pre-action Hanabi state.
        seat: Physical seat, independent of the shuffled policy index.
        slot: Zero-based position of the played card.

    Returns:
        Two bits indicating known colour and known rank.
    """
    # Start with literal clues and remove identities absent from the unseen cards.
    unseen = game.player_hands[seat].sum(axis=0) + game.deck.sum(axis=0)
    literal = game.card_knowledge[seat, slot].reshape(unseen.shape)
    possible = (literal > 0) & (unseen > 0)
    colour = possible.any(axis=1).sum() == 1
    rank = possible.any(axis=0).sum() == 1
    return colour.astype(jnp.int32) + 2 * rank.astype(jnp.int32)


def observe_action(counts, game, actions):
    """Count one transition regardless of how many players share the policy.

    Args:
        counts: Current per-game counts.
        game: Authority before the selected action.
        actions: Roster-ordered action array, including idle players.

    Returns:
        Updated counts with unchanged structure.
    """
    # Seating is shuffled. Only the acting roster entry represents a real move.
    seat = jnp.argmax(game.cur_player_idx)
    action = actions[game.seat_order[seat]]
    updated = dict(counts)
    if "previous" in counts:
        previous = counts["previous"]
        updated["action_matrix"] = (
            counts["action_matrix"]
            .at[previous, action]
            .add((previous >= 0).astype(jnp.int32))
        )
        updated["previous"] = action
    if "plays" in counts:
        hand_size = game.player_hands.shape[1]
        slot = action - hand_size
        played = (slot >= 0) & (slot < hand_size)
        category = jax.lax.cond(
            played, lambda: _knowledge(game, seat, slot), lambda: -1
        )
        updated["plays"] += played
        for index, name in enumerate(KNOWLEDGE):
            if name in counts:
                updated[name] += category == index
    return updated


def behaviour_scores(names, rosters):
    """Report the selected fractions and transition counts for each policy.

    Args:
        names: Selected behavioural measurements.
        rosters: Self-play game summaries in policy order.

    Returns:
        Requested plots and rates with at least one eligible card play.
    """
    # Counts belong to one actor until we deliberately pool them across actors.
    results = {}
    if "action_matrix" in names:
        for index, game in enumerate(rosters):
            results[f"action_matrix/{index}"] = game["action_matrix"]
    plays = 0
    if names.intersection(KNOWLEDGE):
        plays = sum(int(game["plays"]) for game in rosters)
    for name in KNOWLEDGE:
        if name in names and plays:
            results[name] = sum(int(game[name]) for game in rosters) / plays
        individual = f"{name}_by_policy"
        if individual in names:
            for index, game in enumerate(rosters):
                if game["plays"]:
                    results[f"{individual}/{index}"] = int(game[name]) / int(
                        game["plays"]
                    )
    return results
