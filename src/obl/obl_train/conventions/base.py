import jax
import jaxmarl
import jax.numpy as jnp
from typing import Tuple
import chex
from functools import partial
from typing import Union
from jaxmarl.wrappers.baselines import JaxMARLWrapper
from flax import struct
from jaxmarl.environments.spaces import Box


class BaseConventionVerifier:
 
    @staticmethod
    def check_convention_applies(state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        pass

    @staticmethod
    def get_conv_action_idxs(state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        pass

    @staticmethod
    def check_own_hand_sampled_correctly(state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        pass

    @staticmethod
    def convention_action_taken(state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        conv_action_idxs = BaseConventionVerifier.get_hint_action_idxs(state, **kwargs)  # k-hot array of all actions that play the conventionc correctly
        return conv_action_idxs[cur_player_idx]

    @staticmethod
    def verify(state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> Tuple[bool, bool, bool]:
        # check if convention applies
        convention_applies = BaseConventionVerifier.check_convention_applies(state, **kwargs) # NOTE: using class method to avoid passing self

        # check if convention action is taken
        convention_action_taken = BaseConventionVerifier.convention_action_taken(state, actions, **kwargs)

        # calculate convention stats
        convention_broken = jnp.logical_and(jnp.logical_not(convention_applies), convention_action_taken)
        convention_played = jnp.logical_and(convention_applies, convention_action_taken)
            
        return convention_applies, convention_played, convention_broken, convention_action_taken

