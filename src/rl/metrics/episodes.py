"""Reduce completed deployment games on device, then combine roster summaries."""

import jax.numpy as jnp
import numpy as np

from rl.metrics.selection import (
    BEHAVIOUR,
    KNOWLEDGE,
    PARTNER_METRICS,
    POLICY_SCORES,
    SCORES,
)

MEAN_SCORE = (
    PARTNER_METRICS
    | POLICY_SCORES
    | {
        "self_play_by_policy",
        "self_play_score",
        "score_std",
    }
)
TERMINAL_SCORE = MEAN_SCORE | (SCORES - {"bomb_out_rate", "games_completed"})


def completed_game(names, game):
    """Read only requested terminal facts before JAXMARL resets the game.

    Args:
        names: Static measurement names.
        game: Terminal authority state from one complete game.

    Returns:
        Selected per-game observations.
    """
    # A zero-point game can end normally, so use the actual loss of the last life.
    facts = {}
    if names & TERMINAL_SCORE:
        facts["score"] = game.score
    if "bomb_out_rate" in names:
        facts["bomb_out_rate"] = game.bombed
    if "games_completed" in names:
        facts["games_completed"] = game.terminal
    return facts


def reduce_games(names, games, perfect_score):
    """Summarise a roster without retaining per-game observations on the host.

    Args:
        names: Selected measurements.
        games: Vectorised terminal facts.
        perfect_score: Maximum score for this game topology.

    Returns:
        One compact set of values per roster.
    """
    # The second moment allows the host to pool variation between policies too.
    result = {}
    if names & MEAN_SCORE:
        result["score"] = games["score"].mean()
    if "score_std" in names:
        result["second_moment"] = jnp.square(games["score"]).mean()
    if "score_min" in names:
        result["score_min"] = games["score"].min()
    if "score_max" in names:
        result["score_max"] = games["score"].max()
    if "score_median" in names:
        # Integer scores have a fixed range. Retain one count per possible score.
        result["histogram"] = jnp.bincount(
            games["score"].astype(jnp.int32), length=perfect_score + 1
        )
    if names & {"perfect_games", "perfect_game_rate"}:
        perfect = (games["score"] == perfect_score).sum()
        if "perfect_games" in names:
            result["perfect_games"] = perfect
        if "perfect_game_rate" in names:
            result["perfect_game_rate"] = perfect / games["score"].size
    if "zero_score_games" in names:
        result["zero_score_games"] = (games["score"] == 0).sum()
    if "bomb_out_rate" in names:
        result["bomb_out_rate"] = games["bomb_out_rate"].mean()
    for key in ("games_completed", "plays", *KNOWLEDGE, "action_matrix"):
        if key in games:
            result[key] = games[key].sum(axis=0)
    return result


def _game_statistics(names, own):
    """Pool terminal outcomes across the self-play rosters.

    Args:
        names: Selected evaluation metrics.
        own: Reduced game observations for each independently trained policy.

    Returns:
        Measurements over individual games, including any requested quantile.
    """
    # Every roster plays the same number of complete games on the same deals.
    results = {}
    for key in ("games_completed", "perfect_games", "zero_score_games"):
        if key in names:
            results[key] = sum(int(game[key]) for game in own)
    for key in ("perfect_game_rate", "bomb_out_rate"):
        if key in names:
            results[key] = np.mean([game[key] for game in own])
    if "score_min" in names:
        results["score_min"] = min(game["score_min"] for game in own)
    if "score_max" in names:
        results["score_max"] = max(game["score_max"] for game in own)
    if "score_median" in names:
        # The number of bins below each middle rank gives the score at that rank.
        totals = np.sum([game["histogram"] for game in own], axis=0, dtype=np.int64)
        cumulative = totals.cumsum()
        count = cumulative[-1]
        left = np.count_nonzero(cumulative <= (count - 1) // 2)
        right = np.count_nonzero(cumulative <= count // 2)
        results["score_median"] = (left + right) / 2
    return results


def policy_scores(names, games, self_count, pairs):
    """Combine equally sized roster summaries, preserving optional identities.

    Args:
        names: Selected measurements.
        games: One reduced mapping per roster, in evaluation order.
        self_count: Number of leading self-play rosters.
        pairs: Mixed rosters with one focal player and a shared partner.

    Returns:
        Available aggregate and individual scores.
    """
    # Combine the same number of completed games for every selected policy.
    own = games[:self_count]
    self_play = [game["score"] for game in own if "score" in game]
    results = _game_statistics(names, own)
    if "self_play_score" in names:
        results["self_play_score"] = np.mean(self_play)
    if "policy_score_std" in names:
        results["policy_score_std"] = np.std(self_play, dtype=float)
    if "policy_score_min" in names:
        results["policy_score_min"] = min(self_play)
    if "policy_score_max" in names:
        results["policy_score_max"] = max(self_play)
    if "self_play_by_policy" in names:
        for i, score in enumerate(self_play):
            results[f"self_play_by_policy/{i}"] = score
    if "score_std" in names:
        second = np.mean([game["second_moment"] for game in own], dtype=float)
        results["score_std"] = np.sqrt(
            max(0, second - np.mean(self_play, dtype=float) ** 2)
        )
    # A lone policy has no distinct partner and produces no cross-play point.
    end = self_count + len(pairs)
    mixed = [game["score"] for game in games[self_count:end]]
    if "held_out_score" in names:
        results["held_out_score"] = np.mean([game["score"] for game in games[end:]])
    if pairs and "cross_play_score" in names:
        results["cross_play_score"] = np.mean(mixed)
    if "cross_play_by_pair" in names:
        for roster, score in zip(pairs, mixed, strict=True):
            results[f"cross_play_by_pair/{roster[0]}_with_{roster[1]}"] = score
    if pairs and "cross_play_matrix" in names:
        results["cross_play_matrix"] = score_matrix(self_play, mixed, self_count)
    if names & BEHAVIOUR:
        from rl.metrics.behaviour import behaviour_scores

        results.update(behaviour_scores(names, own))
    return results


def score_matrix(self_play, mixed, size):
    """Place the ordered partner results around the self-play diagonal.

    Args:
        self_play: One score for each independent policy.
        mixed: Off-diagonal means in row-major order.
        size: Number of policies.

    Returns:
        Scores indexed by focal policy and partner.
    """
    # Fill the two disjoint parts directly from their existing observations.
    matrix = np.empty((size, size))
    np.fill_diagonal(matrix, self_play)
    matrix[~np.eye(size, dtype=bool)] = mixed
    return matrix
