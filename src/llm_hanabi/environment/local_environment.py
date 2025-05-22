import jax.numpy as jnp

from llm_hanabi.environment.environment import Environment

JaxDict = dict[str, jnp.ndarray]

class LocalEnvironment(Environment):
    def __init__(self, game_idx, **kwargs):
        super().__init__(**kwargs)
        self._game_id = game_idx

