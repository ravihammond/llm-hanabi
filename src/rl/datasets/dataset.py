"""Load recorded Hanabi games with ordered filtering and color augmentation."""

from os import PathLike
from typing import NamedTuple, Optional, Union

import chex
import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file


class _Games(NamedTuple):
    """A collection of recorded Hanabi games in file or selected order.

    Attributes:
        game_ids: Source identifiers, shaped ``(num_games,)``.
        scores: Final scores, shaped ``(num_games,)``.
        decks: Undealt color/rank pairs, shaped ``(num_games, 50, 2)``;
            the top of each deck is at the beginning of its array.
        actions: Actions padded with NOOP, shaped
            ``(num_games, max_game_len, num_players)`` in chronological order.
        num_actions: Action counts, shaped ``(num_games,)``; subtract one
            to obtain each game's final action index.
        game_len_masks: Valid-turn flags, shaped ``(num_games, max_game_len)``.
    """

    game_ids: jnp.ndarray
    scores: jnp.ndarray
    decks: jnp.ndarray
    actions: jnp.ndarray
    num_actions: jnp.ndarray
    game_len_masks: jnp.ndarray


class HanabiLiveGamesDataset:
    """Load recorded games with optional filtering and color augmentation."""

    def __init__(
        self,
        file: Union[PathLike, str],
        color_shuffle_key: Optional[chex.PRNGKey] = None,
        limited_data_regime_ratio: Optional[float] = None,
        limited_data_regime_key: Optional[chex.PRNGKey] = None,
        limited_data_regime_games: Optional[int] = None,
        min_score: Optional[int] = None,
        game_indices: Optional[np.ndarray] = None,
    ):
        """Load games and apply filtering before limited-data subsampling.

        Args:
            file: Path to the safetensors dataset.
            color_shuffle_key: Optional key for color augmentation on access.
            limited_data_regime_ratio: Optional fraction of filtered candidates
                to retain; excludes limited_data_regime_games.
            limited_data_regime_key: Random key required exactly when a limited
                data count or fraction is configured.
            limited_data_regime_games: Optional number of filtered candidates
                to retain; excludes limited_data_regime_ratio.
            min_score: Optional inclusive minimum final score, applied before
                limited-data subsampling.
            game_indices: Optional raw-file indices defining the initial pool,
                such as a caller's existing train or validation split.

        Returns:
            None.

        Raises:
            ValueError: If the limited-data count, fraction, or key is invalid.
        """
        # Load the dataset from file to dictionary.
        dataset_dict = load_file(file)

        using_limited_data_regime = _validate_limited_data_regime(
            limited_data_regime_games,
            limited_data_regime_ratio,
            limited_data_regime_key,
        )

        # Derive the fixed topology before constructing the selected game arrays.
        self.num_players: int = int(dataset_dict["num_players"])
        self.max_game_len = int(dataset_dict["actions"].shape[1])
        self.hand_size = 5 if self.num_players <= 3 else 4
        self.num_colors = 5  # NOTE: We always assume 5 colors.
        self.hint_color_range = jnp.arange(
            2 * self.hand_size,
            2 * self.hand_size + (self.num_players - 1) * self.num_colors,
        )

        # Apply candidate selection, score filtering, and subsampling in order.
        idx_to_use = _select_game_indices(
            dataset_dict,
            game_indices,
            min_score,
            using_limited_data_regime,
            limited_data_regime_games,
            limited_data_regime_ratio,
            limited_data_regime_key,
        )

        # Build the dataset structure.
        game_len_masks = jax.vmap(
            lambda game_len: jnp.where(
                jnp.arange(self.max_game_len) < game_len, True, False
            ),
            in_axes=0,
        )(dataset_dict["num_actions"])
        self.games = _Games(
            game_ids=jnp.array(dataset_dict["game_ids"][idx_to_use]),
            scores=jnp.array(dataset_dict["scores"][idx_to_use]),
            decks=jnp.array(dataset_dict["decks"][idx_to_use]),
            actions=jnp.array(dataset_dict["actions"][idx_to_use]),
            num_actions=jnp.array(dataset_dict["num_actions"][idx_to_use]),
            game_len_masks=game_len_masks[idx_to_use],
        )

        self.color_shuffle_key = color_shuffle_key

    def __len__(self):
        """Return the number of selected games.

        Returns:
            Number of games in the dataset.
        """

        # Report the number of games retained by this dataset.
        return len(self.games.game_ids)

    def __getitem__(self, idx):
        """Select games and optionally shuffle their colors with the next key.

        Args:
            idx: Index, index array, or slice selecting games.

        Returns:
            Selected game fields with matching deck and hint-color augmentation.
        """
        # Gather the same batch from every field before applying augmentation.
        games = jax.tree.map(lambda values: values[idx], self.games)

        decks, actions = games.decks, games.actions
        if self.color_shuffle_key is not None:
            self.color_shuffle_key, _rng = jax.random.split(self.color_shuffle_key)
            color_map = jax.random.permutation(_rng, self.num_colors)

            # Shuffle colors for decks and actions.
            decks = decks.at[..., 0].set(color_map[decks[..., 0]])
            actions = self._shuffle_hint_color_actions(color_map, actions)

        return _Games(
            game_ids=games.game_ids,
            scores=games.scores,
            decks=decks,
            actions=actions,
            num_actions=games.num_actions,
            game_len_masks=games.game_len_masks,
        )

    def _shuffle_hint_color_actions(self, color_map, actions):
        """Apply the deck's color permutation to color-hint actions.

        Args:
            color_map: Permutation of color indices.
            actions: Original actions array.

        Returns:
            Actions with color hints remapped and all other actions unchanged.
        """

        # Translate hint-colour action indices using the same sampled colour permutation.
        should_augment_mask = jnp.logical_and(
            actions >= self.hint_color_range[0],
            actions <= self.hint_color_range[-1],
        )

        hint_idx = (actions - self.hint_color_range[0]) % self.num_colors
        new_hint_idx = color_map[hint_idx]
        new_colors = actions - hint_idx + new_hint_idx
        shuffled_actions = jnp.where(should_augment_mask, new_colors, actions)
        return shuffled_actions


def _validate_limited_data_regime(
    limited_data_regime_games, limited_data_regime_ratio, limited_data_regime_key
):
    """Validate the existing mutually exclusive subsampling options.

    Args:
        limited_data_regime_games: Optional number of games to retain.
        limited_data_regime_ratio: Optional fraction of games to retain.
        limited_data_regime_key: Random key required when subsampling.

    Returns:
        Whether either subsampling option is configured.

    Raises:
        ValueError: If the count, fraction, or key combination is invalid.
    """
    # Validate before deriving dataset metadata or selecting any games.
    if limited_data_regime_games is not None and limited_data_regime_ratio is not None:
        raise ValueError(
            "Only limited_data_regime_games or limited_data_regime_ratio can be set."
        )
    using_limited_data_regime = (
        limited_data_regime_games is not None or limited_data_regime_ratio is not None
    )
    if using_limited_data_regime and limited_data_regime_key is None:
        raise ValueError(
            "If using limited data regime, you have to specify limited_data_regime_key."
        )
    if not using_limited_data_regime and limited_data_regime_key is not None:
        raise ValueError(
            "If not using limited data regime, don't specify limited_data_regime_key."
        )

    return using_limited_data_regime


def _score_indices(scores, game_indices, min_score):
    """Keep qualifying games in the order of the original split.

    Args:
        scores: All scores in the source recording.
        game_indices: Optional ordered subset of the source games.
        min_score: Lowest retained score.

    Returns:
        Source indices that meet the threshold.
    """
    # The recovery schedule and the actual loader must agree on short batches.
    if game_indices is None:
        return np.flatnonzero(scores >= min_score)
    indices = np.asarray(game_indices)
    return indices[scores[indices] >= min_score]


def game_count(file, game_indices=None, min_score=None):
    """Count retained games without loading decks, actions or timestep masks.

    Args:
        file: Source recording in safetensors format.
        game_indices: Optional split chosen by the training permutation.
        min_score: Optional lowest retained score.

    Returns:
        The number of games available for batching.
    """
    # Reading only the shape is enough to construct the original permutation.
    with safe_open(file, framework="numpy") as games:
        if min_score is not None:
            scores = games.get_tensor("scores")
            return len(_score_indices(scores, game_indices, min_score))
        if game_indices is not None:
            return len(game_indices)
        return games.get_slice("game_ids").get_shape()[0]


def _select_game_indices(
    dataset_dict,
    game_indices,
    min_score,
    using_limited_data_regime,
    limited_data_regime_games,
    limited_data_regime_ratio,
    limited_data_regime_key,
):
    """Select the same candidate pool and ordered random subset as the loader.

    Args:
        dataset_dict: Arrays loaded from the dataset file.
        game_indices: Optional explicit indices into the unfiltered file.
        min_score: Optional inclusive minimum final score.
        using_limited_data_regime: Whether validated subsampling is enabled.
        limited_data_regime_games: Optional number of games to retain.
        limited_data_regime_ratio: Optional fraction of candidates to retain.
        limited_data_regime_key: Random key used for the existing permutation.

    Returns:
        Selected raw-file indices in their retained or permuted order.
    """
    # Filter before subsampling so the permutation covers retained games.
    if min_score is not None:
        candidate_idx = _score_indices(dataset_dict["scores"], game_indices, min_score)
    elif game_indices is not None:
        candidate_idx = np.asarray(game_indices)
    else:
        candidate_idx = np.arange(len(dataset_dict["game_ids"]))
    num_games = len(candidate_idx)

    # Preserve the key split and candidate permutation used for subsampling.
    if using_limited_data_regime and limited_data_regime_key is not None:
        if limited_data_regime_games is not None:
            num_games_to_use = limited_data_regime_games
        elif limited_data_regime_ratio is not None:
            num_games_to_use = int(num_games * limited_data_regime_ratio)
        else:
            raise ValueError("Invalid limited data regime configuration.")

        limited_data_regime_key, limited_data_rng = jax.random.split(
            limited_data_regime_key
        )
        perm = jax.random.permutation(limited_data_rng, num_games)[:num_games_to_use]
        idx_to_use = candidate_idx[np.array(perm)]
    else:
        idx_to_use = candidate_idx

    return idx_to_use
