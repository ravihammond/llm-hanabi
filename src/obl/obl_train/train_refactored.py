import sys
import argparse
import time
import os
import re
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf, DictConfig

import jax
import jax.numpy as jnp
import numpy as np
import optax
import distrax
from flax.training.train_state import TrainState
from flax.traverse_util import unflatten_dict
from safetensors.flax import load_file

import jaxmarl
from jaxmarl.wrappers.baselines import LogWrapper

from networks import (
    LSTMEncoder,
    LSTMDecoder,
    BeliefModel,
    ActorCritic,
    sample_hand_from_belief_learned,
)
from utils import (
    batchify,
    unbatchify,
    load_json_list,
    get_cross_play_scores,
    plot_xp_matrix,
    generate_action_plots,
)
from verifiers import (
    UnitConventionRewardWrapper,
    UnitConventionVerifier,
    UnitConventionBeliefMarginalizer,
)
from eval import evaluate_selfplay
from utils import save_checkpoint  # or wherever your save_checkpoint lives
import wandb

