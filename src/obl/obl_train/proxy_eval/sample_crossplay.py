# crossplay_eval_rlbc_rlvae_only.py
import argparse
import os
import sys
from typing import List, Optional

import jax
import jax.numpy as jnp
import numpy as np
import distrax

import flax.linen as nn
from flax.core import freeze, unfreeze
from flax.traverse_util import unflatten_dict

from jaxmarl import make
from jaxmarl.wrappers.baselines import LogWrapper

from llm_hanabi.game_seed import (
    keys_from_game_seed_range,
    runtime_key_from_game_seed_key,
)
from obl.obl_train import hsm as production_hsm
from multi_layer_lstm import LstmCellWithHiddenStateReset

"""
e.g.

python sample_crossplay.py \
  --num_players 2 --num_rollouts 4096 --seed 0 --use_jit 1 --eval_mode greedy \
  --pol1_cfg eval_configs/bc.yaml \
  --pol2_cfg eval_configs/conv.yaml
"""

# -------------------------
# Utilities
# -------------------------
def unwrap_state(s):
    # Peel wrapper states until we reach the raw env state.
    while hasattr(s, "env_state"):
        s = getattr(s, "env_state")
    return s


def _observe_hsm_decision(
    state,
    raw_state,
    legal_moves,
    actions,
    agents,
    semantic_profile,
):
    """Observe an already-selected proxy action through the production HSM.

    Args:
        state: Current compiled HSM evaluation state.
        raw_state: Authoritative pre-action JAXMARL state.
        legal_moves: Unmodified authority legal moves by agent.
        actions: Actions already selected by the proxy policies.
        agents: Stable JAXMARL agent identifiers.
        semantic_profile: Production semantic profile.

    Returns:
        Compiled evaluation state advanced by the valid acting decision.
    """

    actor_seat = state.archive.current_player[state.archive.transition_count]
    authority_agent = raw_state.seat_order[actor_seat]
    legal_by_agent = jnp.stack([legal_moves[agent] for agent in agents])
    action_by_agent = jnp.stack([actions[agent] for agent in agents])
    return production_hsm.observe_jaxmarl_diagnostic_decision(
        production_hsm.ArchiveReplaySpine(),
        state,
        authority_legal_mask=legal_by_agent[authority_agent].astype(jnp.bool_),
        selected_action_id=action_by_agent[authority_agent].astype(jnp.int8),
        semantic_profile=semantic_profile,
        workflow="proxy",
    )


def ensure_train_code_on_path():
    """
    Allow importing `agent.py` / `conventions/*` when this script is run directly.
    (`sample_crossplay.py` lives in `.../obl_train/proxy_eval/`.)
    """
    this_dir = os.path.dirname(__file__)
    train_root = os.path.dirname(this_dir)  # .../obl_train
    if train_root not in sys.path:
        sys.path.insert(0, train_root)


def load_yaml_dict(path: str) -> dict:
    import yaml

    if path is None or not os.path.exists(path):
        raise ValueError(f"Config yaml not found: {path}")
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config yaml must parse to a dict, got {type(data)} from {path}")
    return data


def deep_update(dst: dict, src: dict) -> dict:
    """Recursively merge src into dst (in place) and return dst."""
    for k, v in (src or {}).items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


def load_yaml_dict_resolved(path: str) -> dict:
    """
    Load a YAML dict, resolving Hydra-style `defaults:` if present.

    Supports configs like:
      defaults:
        - base
        - _self_
    which will load and merge `base.yaml` from the same directory as `path`.
    """
    cfg = load_yaml_dict(path)
    defaults = cfg.get("defaults", None)
    if not defaults:
        return cfg

    base_dir = os.path.dirname(path)
    merged: dict = {}

    resolved_defaults: List[str] = []
    for i, item in enumerate(defaults):
        if item == "_self_":
            continue
        if isinstance(item, str):
            resolved_defaults.append(item)
            continue
        # Allow minimal `{group: name}` syntax, if it ever appears.
        if isinstance(item, dict) and len(item) == 1:
            (group, name), = item.items()
            resolved_defaults.append(os.path.join(group, str(name)))
            continue
        raise ValueError(f"Unsupported defaults entry in {path}: {item!r}")

    # Merge defaults in order, then apply self either at marker or at end.
    # NOTE: Hydra has more complex semantics; this is intentionally minimal.
    for name in resolved_defaults:
        dep_path = os.path.join(base_dir, f"{name}.yaml")
        dep_cfg = load_yaml_dict_resolved(dep_path)
        dep_cfg.pop("defaults", None)
        deep_update(merged, dep_cfg)

    self_cfg = dict(cfg)
    self_cfg.pop("defaults", None)
    deep_update(merged, self_cfg)
    return merged


def normalize_policy_type(ptype: str) -> str:
    if ptype is None:
        return None
    ptype = str(ptype).strip()
    aliases = {
        "bc": "rl_bc",
        "vae": "rl_vae",
        "conv": "rl_conv",
    }
    return aliases.get(ptype, ptype)


def parse_policy_cfg(path: str) -> dict:
    """
    Policy config schema (one file per policy):

    - type: rl_bc | rl_vae | rl_conv   (or aliases bc/vae/conv)
    - params_path: (optional for rl_conv if ACTOR_CRITIC_FOLDER is set in train config)
    - network: {preprocessing_features, lstm_features, postprocessing_features, dropout, act_fn}
    - For rl_vae: one of {z_npy, yaml_with_z, sampled_z}
    - For rl_conv: one of {config_yaml_path, train_config_yaml_path}
    """
    cfg = load_yaml_dict(path)
    if not isinstance(cfg, dict):
        raise ValueError(f"Policy cfg must be a dict: {path}")

    # Resolve relative paths relative to the policy cfg file location.
    base_dir = os.path.dirname(path)

    def resolve_maybe(p):
        if p is None or not isinstance(p, str) or p == "":
            return p
        # Leave absolute paths untouched.
        if os.path.isabs(p):
            return p
        return os.path.normpath(os.path.join(base_dir, p))

    for key in ("params_path", "params", "checkpoint", "z_npy", "yaml_with_z", "config_yaml_path", "train_config_yaml_path", "config_yaml"):
        if key in cfg:
            cfg[key] = resolve_maybe(cfg.get(key))

    # Convenience: allow passing a full ActorCritic train/eval config directly as --pol*_cfg.
    # If it looks like an ActorCritic config (has architecture/env keys), treat it as rl_conv.
    if "type" not in cfg and "policy_type" not in cfg:
        looks_like_actor_critic_cfg = (
            "ENV_KWARGS" in cfg
            and "RNN" in cfg
            and "NUM_RNN_LAYERS" in cfg
            and "LAYER_WIDTH" in cfg
            and "TRAIN_BELIEF_MODEL" in cfg
        )
        if looks_like_actor_critic_cfg:
            cfg = {
                "type": "rl_conv",
                "train_config": cfg,
            }
    return cfg


def infer_convention_cfg_from_policy_cfg(cfg_path: Optional[str]) -> Optional[dict]:
    """
    Infer convention settings (verifier + conventions + r_mix) from a policy cfg.

    This supports:
    - a policy cfg with `type: rl_conv` + `train_config[_yaml_path]`
    - a full train/eval config passed directly as `--pol*_cfg` (wrapped into `train_config`)
    """
    if not cfg_path:
        return None

    pol_cfg = parse_policy_cfg(cfg_path)
    ptype = normalize_policy_type(pol_cfg.get("type") or pol_cfg.get("policy_type"))
    if ptype != "rl_conv":
        return None

    train_cfg = pol_cfg.get("train_config", None)
    if train_cfg is None:
        train_yaml = (
            pol_cfg.get("train_config_yaml_path")
            or pol_cfg.get("config_yaml_path")
            or pol_cfg.get("config_yaml")
        )
        if train_yaml:
            train_cfg = load_yaml_dict_resolved(train_yaml)

    if not isinstance(train_cfg, dict):
        return None

    if "VERIFIER_TYPE" not in train_cfg:
        return None

    if train_cfg["VERIFIER_TYPE"] == "h-group":
        ensure_train_code_on_path()
        from conventions.utils import production_hsm_config

        return production_hsm_config(train_cfg)
    if "CONVENTIONS" not in train_cfg:
        return None

    # R_MIX can be False (no shaping), None/missing (same), or list of (applies, played, broken) per verifier.
    r_mix = train_cfg.get("R_MIX")
    if r_mix is False:
        r_mix = None

    return {
        "VERIFIER_TYPE": train_cfg.get("VERIFIER_TYPE"),
        "CONVENTIONS": train_cfg.get("CONVENTIONS"),
        "R_MIX": r_mix,
    }


def maybe_wrap_env_with_conventions(base_env, convention_cfg: Optional[dict]):
    """
    Wrap env with `BaseConventionRewardWrapper` (like `obl_train/eval.py`) so that
    `info` contains convention metrics: applies/played/broken/action_taken.
    Returns (env, has_wrapper, convention_strs) with convention_strs used to label per-convention metrics.
    """
    if not convention_cfg:
        return base_env, False, None

    ensure_train_code_on_path()
    from conventions.base import BaseConventionRewardWrapper  # noqa: WPS433 (import inside for path hack)
    from conventions.utils import (  # noqa: WPS433
        FlatVerifierRuntime,
        ProductionHSMRuntime,
        get_convention_runtime,
    )

    convention_runtime = get_convention_runtime(convention_cfg)
    if isinstance(convention_runtime, ProductionHSMRuntime):
        env = production_hsm.ProductionHSMIPPOWrapper(
            base_env,
            implementation=convention_runtime.implementation,
            semantic_profile=convention_runtime.semantic_profile,
        )
        return env, True, list(convention_runtime.labels)
    assert isinstance(convention_runtime, FlatVerifierRuntime)
    r_mix = convention_cfg.get("R_MIX")
    if r_mix is False:
        r_mix = None
    # None → wrapper uses [(0,0,0)]*n_verifiers; list of tuples → use as-is.
    env = BaseConventionRewardWrapper(
        env=base_env,
        verifier=convention_runtime.verifier,
        r_mix=r_mix,
    )
    return env, True, list(convention_runtime.labels)


def _selected_hsm_metric_rows(infos):
    """Reduce one detached production classification for evaluation metrics."""

    action_time = infos["hsm_action_time"]
    follow = action_time.final_follow[0].astype(jnp.float32)
    violation = action_time.final_violation[0].astype(jnp.float32)
    classified = jnp.logical_or(
        action_time.final_follow[0], action_time.final_violation[0]
    ).astype(jnp.float32)
    return jnp.stack(
        [jnp.ones_like(follow), follow, violation, classified], axis=0
    )[None, :]


def load_flax_safetensors(path: str):
    """
    Load a Flax params tree from a .safetensors file.
    Supports '/' or ',' separators. Wraps under 'params' if missing.
    """
    from safetensors.numpy import load_file as st_load
    flat = st_load(path)  # Dict[str, np.ndarray]
    flat = {k: jnp.array(v) for k, v in flat.items()}

    def split_key(k: str):
        if "/" in k:
            return tuple(k.split("/"))
        if "," in k:
            return tuple(k.split(","))
        return (k,)

    pairs = {split_key(k): v for k, v in flat.items()}
    tree = unflatten_dict(pairs)
    if "params" not in tree:
        tree = {"params": tree}
    return freeze(tree)


def load_actor_vars_for_rl(params_path: str):
    """Load the RL checkpoint and return the actor subtree as Flax variables."""
    full_vars = load_flax_safetensors(params_path)  # {'params': ...}
    p = unfreeze(full_vars)
    if "params" not in p or "actor" not in p["params"]:
        raise ValueError(f"'actor' not found in params of {params_path}")
    actor_params = freeze(p["params"]["actor"])
    return freeze({"params": actor_params})


def actor_uses_policy_out(actor_params_tree) -> bool:
    """
    Detect whether the actor head is named 'policy_out' (newer rl_bc / rl_vae style)
    vs unnamed Dense_* (older style).
    """
    p = unfreeze(actor_params_tree)

    def has_policy_out(d):
        if not isinstance(d, dict):
            return False
        if "policy_out" in d:
            return True
        return any(has_policy_out(v) for v in d.values() if isinstance(v, dict))

    return has_policy_out(p)


def infer_z_required_for_rl_vae(z_npy: str = None, yaml_with_z: str = None) -> jnp.ndarray:
    """
    Order: npy -> yaml 'sampled_z'.
    """
    if z_npy and os.path.exists(z_npy):
        z = np.load(z_npy)
        return jnp.array(z, dtype=jnp.float32)

    if yaml_with_z and os.path.exists(yaml_with_z):
        import yaml
        with open(yaml_with_z, "r") as f:
            cfg = yaml.safe_load(f)
        if "sampled_z" in cfg:
            return jnp.array(cfg["sampled_z"], dtype=jnp.float32)

    raise ValueError(
        "rl_vae requires an explicit latent z. Provide one of: "
        "--pol*_z_npy OR --pol*_yaml_with_z (containing key 'sampled_z')."
    )


def zeros_lstm_carry(lstm_features: List[int], batch_size: int):
    cs = [jnp.zeros((batch_size, h), dtype=jnp.float32) for h in lstm_features]
    hs = [jnp.zeros((batch_size, h), dtype=jnp.float32) for h in lstm_features]
    return jnp.stack(cs), jnp.stack(hs)


# -------------------------
# Actor networks (actor-only)
# -------------------------
class ActorLstm(nn.Module):
    preprocessing_features: List[int]
    lstm_features: List[int]
    postprocessing_features: List[int]
    action_dim: int
    dropout_rate: float
    activation_fn_name: str

    def setup(self):
        self.lstm = nn.scan(
            LstmCellWithHiddenStateReset,
            variable_broadcast="params",
            in_axes=0,
            out_axes=0,
            split_rngs={"params": False},
        )
        self.act_fn = {"relu": nn.relu, "gelu": nn.gelu}.get(self.activation_fn_name, nn.relu)

    @nn.compact
    def __call__(self, carry, x, z: jnp.ndarray = None, training: bool = False):
        # x: (obs, resets) with shapes obs:(T,B,D), resets:(T,B)
        obs, resets = x

        # concat z if present
        if z is not None and z.size != 0:
            T = obs.shape[0]
            if z.ndim == 2:  # (B,L) -> (T,B,L)
                z = jnp.broadcast_to(z[None, ...], (T,) + z.shape)
            elif z.ndim == 3 and z.shape[0] == 1 and T != 1:
                z = jnp.broadcast_to(z, (T,) + z.shape[1:])
            obs = jnp.concatenate([obs, z], axis=-1)

        x = obs

        for feature_size in self.preprocessing_features:
            x = nn.Dense(feature_size)(x)
            x = nn.LayerNorm()(x)
            x = self.act_fn(x)

        new_cs, new_hs = [], []
        for i, feature_size in enumerate(self.lstm_features):
            layer = self.lstm(feature_size)
            layer_carry = jax.tree.map(lambda c: c[i], carry)
            layer_carry, x = layer(layer_carry, (x, resets))
            new_c, new_h = layer_carry
            new_cs.append(new_c)
            new_hs.append(new_h)

        for feature_size in self.postprocessing_features:
            x = nn.Dense(feature_size)(x)
            x = self.act_fn(x)
            x = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(x)

        logits = nn.Dense(self.action_dim)(x)  # (T,B,A)
        new_carry = (jnp.stack(new_cs), jnp.stack(new_hs))
        return new_carry, logits, x

    @nn.nowrap
    def initialize_carry(self, batch_size):
        return zeros_lstm_carry(self.lstm_features, batch_size)


class ActorLstmPolicyOut(nn.Module):
    preprocessing_features: List[int]
    lstm_features: List[int]
    postprocessing_features: List[int]
    action_dim: int
    dropout_rate: float
    activation_fn_name: str

    def setup(self):
        self.lstm = nn.scan(
            LstmCellWithHiddenStateReset,
            variable_broadcast="params",
            in_axes=0,
            out_axes=0,
            split_rngs={"params": False},
        )
        self.act_fn = {"relu": nn.relu, "gelu": nn.gelu}.get(self.activation_fn_name, nn.relu)

    @nn.compact
    def __call__(self, carry, x, z: jnp.ndarray = None, training: bool = False):
        obs, resets = x

        if z is not None and z.size != 0:
            T = obs.shape[0]
            if z.ndim == 2:
                z = jnp.broadcast_to(z[None, ...], (T,) + z.shape)
            elif z.ndim == 3 and z.shape[0] == 1 and T != 1:
                z = jnp.broadcast_to(z, (T,) + z.shape[1:])
            obs = jnp.concatenate([obs, z], axis=-1)

        x = obs

        for feature_size in self.preprocessing_features:
            x = nn.Dense(feature_size)(x)
            x = nn.LayerNorm()(x)
            x = self.act_fn(x)

        new_cs, new_hs = [], []
        for i, feature_size in enumerate(self.lstm_features):
            layer = self.lstm(feature_size)
            layer_carry = jax.tree.map(lambda c: c[i], carry)
            layer_carry, x = layer(layer_carry, (x, resets))
            new_c, new_h = layer_carry
            new_cs.append(new_c)
            new_hs.append(new_h)

        for feature_size in self.postprocessing_features:
            x = nn.Dense(feature_size)(x)
            x = self.act_fn(x)
            x = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(x)

        logits = nn.Dense(self.action_dim, name="policy_out")(x)  # (T,B,A)
        new_carry = (jnp.stack(new_cs), jnp.stack(new_hs))
        return new_carry, logits, x

    @nn.nowrap
    def initialize_carry(self, batch_size):
        return zeros_lstm_carry(self.lstm_features, batch_size)


# -------------------------
# Agent wrapper
# -------------------------
class Agent:
    def __init__(
        self,
        actor_module: nn.Module,
        actor_vars,            # freeze({"params": <actor>})
        z: jnp.ndarray,        # (L,) or (0,)
        num_agents: int,
        action_dim: int,
    ):
        self.actor = actor_module
        # normalize vars to {"params": ...}
        self.vars = freeze({"params": unfreeze(actor_vars)["params"]})
        self.z = z
        self.num_agents = num_agents
        self.action_dim = action_dim

    def initialize_hidden_state(self):
        return self.actor.initialize_carry(self.num_agents)

    def _act_impl(self, vars, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, eval_mode: str = "greedy"):
        agents = list(obs_dict.keys())
        B = len(agents)

        obs_batch = jnp.stack([obs_dict[a] for a in agents])[None, ...]          # (1,B,D)
        resets = jnp.repeat(jnp.array(done_scalar)[None, None], B, axis=1)       # (1,B)
        avail = jnp.stack([legal_moves_dict[a] for a in agents])[None, ...]      # (1,B,A)

        # z batch
        if self.z is None or self.z.size == 0:
            z_arg = None
        else:
            z_arg = jnp.repeat(self.z[None, :], B, axis=0)                       # (B,L)

        hidden_state, logits, _ = self.actor.apply(
            vars, hidden_state, (obs_batch, resets), z=z_arg, training=False
        )

        # Mask illegal actions and pick action
        action_logits = logits - (1.0 - avail) * 1e10  # (1,B,A)

        if eval_mode == "greedy":
            action = jnp.argmax(action_logits, axis=-1)  # (1,B)
        else:
            action = distrax.Categorical(logits=action_logits).sample(seed=rng)  # (1,B)

        action = action.squeeze(0)  # (B,)
        return action.astype(jnp.int32), hidden_state

    def act(self, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, eval_mode: str = "greedy"):
        return self._act_impl(self.vars, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, eval_mode)

    def act_with_params(self, vars, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, eval_mode: str = "greedy"):
        """Same as act() but with explicit params (for vmap over params)."""
        return self._act_impl(vars, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, eval_mode)


# -------------------------
# RL-convention policy wrapper (uses ActorCritic from obl_train/)
# -------------------------
class RLConvPolicy:
    """
    Wrapper around `obl_train/agent.py::Agent` + convention verifier masking.

    Requires:
    - a full ActorCritic params tree from a `.safetensors` file (not actor-only)
    - a config yaml that includes at least the keys needed by ActorCritic + convention verifier
    """

    def __init__(
        self,
        config_yaml_path: Optional[str],
        env,
        eval_mode: str,
        params_path: Optional[str] = None,
        config_dict: Optional[dict] = None,
    ):
        ensure_train_code_on_path()

        from agent import Agent as TrainAgent  # noqa: WPS433 (import inside for path hack)
        from conventions.utils import (  # noqa: WPS433
            ProductionHSMRuntime,
            get_convention_runtime,
        )
        from safetensors.flax import load_file as st_load_flax  # noqa: WPS433

        if config_dict is None and config_yaml_path is None:
            raise ValueError(
                "rl_conv requires either a config dict (from --pol*_cfg) "
                "or --pol*_config_yaml pointing to the training config yaml."
            )

        config = dict(config_dict) if isinstance(config_dict, dict) else load_yaml_dict_resolved(config_yaml_path)
        # Use the CLI eval_mode to drive greedy vs sampling.
        config["GREEDY_EVAL"] = bool(eval_mode == "greedy")

        # Match the derived-config behavior used in `obl_train/eval.py` and `obl_train/train.py`.
        # These flags affect how observations are sliced/combined inside ActorCritic.
        self._apply_derived_flags(config, env)

        # Validate config has the keys ActorCritic expects (give a friendly error early).
        required_keys = [
            "ENV_KWARGS",
            "RNN",
            "NUM_RNN_LAYERS",
            "NUM_FF_LAYERS",
            "LAYER_WIDTH",
            "TRAIN_BELIEF_MODEL",
            "ACTOR_CRITIC_FOLDER",
            "PUBLIC_RNN",
            "CRITIC_CENTRALIZED",
            "ACTOR_FF_STREAM",
            "CRITIC_FF_STREAM",
            "MULTIPLY_PUBLIC_PRIVATE",
        ]
        missing = [k for k in required_keys if k not in config]
        if missing:
            raise ValueError(
                "rl_conv config yaml is missing required keys for ActorCritic: "
                + ", ".join(missing)
                + f"\nPath: {config_yaml_path}"
            )

        # Determine which checkpoint to load.
        # - If an explicit params path is given, use it.
        # - Else, load from ACTOR_CRITIC_FOLDER the same way `eval.py` does (sorted, first file).
        if params_path is None:
            actor_critic_folder = config.get("ACTOR_CRITIC_FOLDER", None)
            if not actor_critic_folder:
                raise ValueError(
                    "rl_conv requires either --pol*_params OR a config yaml with ACTOR_CRITIC_FOLDER set.\n"
                    f"Config path: {config_yaml_path}"
                )
            if not os.path.isdir(actor_critic_folder):
                raise ValueError(f"ACTOR_CRITIC_FOLDER is not a directory: {actor_critic_folder}")
            ckpts = sorted([f for f in os.listdir(actor_critic_folder) if f.endswith(".safetensors")])
            if not ckpts:
                raise ValueError(f"No .safetensors checkpoints found in ACTOR_CRITIC_FOLDER={actor_critic_folder}")
            params_path = os.path.join(actor_critic_folder, ckpts[0])

        # Validate env settings match (avoids silent shape mismatches).
        env_kwargs = config.get("ENV_KWARGS", {})
        cfg_num_agents = int(env_kwargs.get("num_agents", env.num_agents))
        cfg_num_colors = int(env_kwargs.get("num_colors", env.num_colors))
        cfg_num_ranks = int(env_kwargs.get("num_ranks", env.num_ranks))
        cfg_hand_size = 5 if cfg_num_agents <= 3 else 4
        if (cfg_num_agents != env.num_agents) or (cfg_num_colors != env.num_colors) or (cfg_num_ranks != env.num_ranks) or (cfg_hand_size != env.hand_size):
            raise ValueError(
                "rl_conv config/env mismatch.\n"
                f"Config expects num_agents={cfg_num_agents}, num_colors={cfg_num_colors}, num_ranks={cfg_num_ranks}, hand_size={cfg_hand_size}\n"
                f"Env has      num_agents={env.num_agents}, num_colors={env.num_colors}, num_ranks={env.num_ranks}, hand_size={env.hand_size}\n"
                "Fix by passing matching --num_players or using a config from the same environment."
            )

        # Production HSM never changes policy availability. Legacy checkpoints
        # retain only their explicitly configured reproduction masking.
        convention_runtime = get_convention_runtime(config)
        if isinstance(convention_runtime, ProductionHSMRuntime):
            self.verifier = None
            self.mask_type = None
        else:
            self.verifier = convention_runtime.verifier
            self.mask_type = config.get("CONV_PI_INJECTION", None)

        # Load full ActorCritic params (eval.py style).
        flat = st_load_flax(params_path)
        params = unflatten_dict(flat, sep=",")
        # Some checkpoints may already be nested under "params"; we keep as-is.
        self.params = freeze(params) if isinstance(params, dict) else params

        # ---------
        # Observation + PUBLIC_RNN compatibility
        # ---------
        # The ActorCritic creates Dense modules in a fixed order; shape errors often mention
        # e.g. "/Dense_6". We use those kernels to infer what the checkpoint expects.
        #
        # - Dense_0 is applied to obs_actor_TBO (the *full* observation vector).
        # - Dense_6 is applied to obs_rnn_TB_ (either full obs or public slice depending on PUBLIC_RNN).
        self._layer_width = int(config["LAYER_WIDTH"])
        obs_shape = env.observation_space(env.agents[0]).shape
        self._env_obs_dim = int(obs_shape[0] if isinstance(obs_shape, tuple) else obs_shape)
        self._private_size = int((env.num_agents - 1) * env.hand_size * env.num_colors * env.num_ranks)

        dense0_in = self._find_dense_kernel_in_dim(self.params, dense_name="Dense_0")

        # Decide expected full obs dim from checkpoint (fall back to heuristic if missing).
        expected_full_obs_dim = dense0_in or self._infer_obs_input_dim_from_params(self.params, self._layer_width)

        # PUBLIC_RNN is read directly from the config (already correctly set by the caller,
        # e.g. make_model_cfg applies the same OBL→PUBLIC_RNN transform as train.py).

        # Determine whether we need to adapt other-hands features to match expected_full_obs_dim.
        self._expected_full_obs_dim = expected_full_obs_dim
        self._prepend_other_hands = bool(expected_full_obs_dim is not None and expected_full_obs_dim > self._env_obs_dim)
        self._strip_other_hands = bool(
            expected_full_obs_dim is not None
            and expected_full_obs_dim < self._env_obs_dim
            and (self._env_obs_dim - expected_full_obs_dim) == self._private_size
        )

        # Now build the training Agent with the possibly-updated config.
        self.agent = TrainAgent(config, env)

    @staticmethod
    def _apply_derived_flags(config: dict, env) -> None:
        """
        Apply the same config post-processing as `obl_train/eval.py` / `obl_train/train.py`.

        This ensures we evaluate the policy with the same forward-path toggles it was trained with.
        """
        if config.get("OBL", False):
            config["PUBLIC_RNN"] = True
            # For OBL_APO, discounting/GAE are set to 1.0 in training/eval; not needed for action selection.
        else:
            # Without OBL, training forces this to False.
            config["ACTING_PLAYER_ONLY"] = False

        if config.get("PUBLIC_RNN", False):
            config["ACTOR_FF_STREAM"] = True
            config["CRITIC_FF_STREAM"] = True

    @staticmethod
    def _infer_obs_input_dim_from_params(params_tree, layer_width: int) -> Optional[int]:
        """
        Try to infer the observation input dimension from a checkpoint's Dense kernels.

        We look for 2D arrays shaped (in_dim, layer_width) where in_dim != layer_width.
        The largest such in_dim is typically the raw observation dim (or critic input dim).
        """
        leaves = []

        def rec(x):
            if isinstance(x, dict):
                for v in x.values():
                    rec(v)
            elif isinstance(x, (list, tuple)):
                for v in x:
                    rec(v)
            else:
                leaves.append(x)

        # `freeze` may wrap a dict-like; unfreeze handles both.
        try:
            rec(unfreeze(params_tree))
        except Exception:
            rec(params_tree)

        candidates = []
        for arr in leaves:
            shape = getattr(arr, "shape", None)
            if not shape or len(shape) != 2:
                continue
            if int(shape[1]) != int(layer_width):
                continue
            in_dim = int(shape[0])
            if in_dim != int(layer_width):
                candidates.append(in_dim)
        return max(candidates) if candidates else None

    @staticmethod
    def _find_dense_kernel_in_dim(params_tree, dense_name: str) -> Optional[int]:
        """
        Find the input dim of a specific Dense module kernel in a Flax params tree.

        Returns kernel.shape[0] if found, else None.
        """
        try:
            tree = unfreeze(params_tree)
        except Exception:
            tree = params_tree

        # Common case: {'params': {'Dense_0': {'kernel': ...}}}
        try:
            kernel = tree["params"][dense_name]["kernel"]
            shape = getattr(kernel, "shape", None)
            if shape and len(shape) == 2:
                return int(shape[0])
        except Exception:
            pass

        found = None

        def rec(x):
            nonlocal found
            if found is not None:
                return
            if isinstance(x, dict):
                for k, v in x.items():
                    if k == dense_name and isinstance(v, dict) and "kernel" in v:
                        ker = v.get("kernel", None)
                        shp = getattr(ker, "shape", None)
                        if shp and len(shp) == 2:
                            found = int(shp[0])
                            return
                    rec(v)
            elif isinstance(x, (list, tuple)):
                for v in x:
                    rec(v)

        rec(tree)
        return found

    def initialize_hidden_state(self, num_agents: int):
        # Agent.initialize_hidden_state expects (rnn, num_rnn_layers, batch_size, hidden_size)
        cfg = self.agent.model.config
        return self.agent.initialize_hidden_state(
            cfg["RNN"],
            cfg["NUM_RNN_LAYERS"],
            num_agents,
            cfg["LAYER_WIDTH"],
        )

    def mask_legal_moves(self, env, env_state, legal_moves_dict):
        if self.mask_type in (None, False, "", "none", "None"):
            return legal_moves_dict
        raw_state = unwrap_state(env_state)
        masks = self.mask_type
        # Normalize mask list length to match this policy's verifier (eval may use different convention_cfg).
        # If trained with fewer conventions than the eval verifier has, pad with False (no masking).
        num_v = getattr(self.verifier, "num_verifiers", None)
        if num_v is not None and isinstance(masks, (list, tuple)):
            if len(masks) > num_v:
                masks = list(masks)[:num_v]
            elif len(masks) < num_v:
                masks = list(masks) + [False] * (num_v - len(masks))
        return self.verifier.get_available_actions(env.agents, raw_state, legal_moves_dict, masks)

    def _act_impl(self, params, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, env_state=None, eval_mode: str = "greedy"):
        agents = list(obs_dict.keys())
        B = len(agents)

        obs_batch = jnp.stack([obs_dict[a] for a in agents])  # (B,O)
        avail_batch = jnp.stack([legal_moves_dict[a] for a in agents])  # (B,A)
        done_batch = jnp.repeat(jnp.array(done_scalar)[None], B, axis=0)  # (B,)

        if self._strip_other_hands:
            obs_batch = obs_batch[:, self._private_size:]

        if self._prepend_other_hands:
            # Reconstruct (P-1)*H*C*R other-hands vector per player and prepend.
            if env_state is None:
                raise ValueError(
                    "This checkpoint expects observations with other-hands features prepended, "
                    "but RLConvPolicy.act was called without env_state."
                )
            raw_state = unwrap_state(env_state)
            if raw_state is None or not hasattr(raw_state, "player_hands"):
                raise ValueError(
                    "Need env_state with `player_hands` to reconstruct other-hands obs. "
                    "Make sure env_state passed to RLConvPolicy.act is the wrapped env state."
                )
            hands_PHCR = raw_state.player_hands  # (P,H,C,R)
            P = hands_PHCR.shape[0]
            other_list = []
            for i in range(P):
                vecs = []
                for j in range(P):
                    if j == i:
                        continue
                    vecs.append(hands_PHCR[j].reshape(-1))
                other_i = jnp.concatenate(vecs, axis=0) if len(vecs) > 1 else vecs[0]
                other_list.append(other_i)
            other_PZ = jnp.stack(other_list, axis=0)  # (P,Z)
            obs_batch = jnp.concatenate([other_PZ, obs_batch], axis=-1)

        hidden_state, action_B = self.agent.act(
            params, obs_batch, done_batch, avail_batch, hidden_state, rng
        )
        return action_B.astype(jnp.int32), hidden_state

    def act(self, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, env_state=None, eval_mode: str = "greedy"):
        return self._act_impl(self.params, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, env_state, eval_mode)

    def act_with_params(self, params, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, env_state=None, eval_mode: str = "greedy"):
        """Same as act() but with explicit params (for vmap over params)."""
        return self._act_impl(params, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, env_state, eval_mode)


# -------------------------
# Building agents
# -------------------------
def get_agents(args, env, action_dim: int):
    agents = []

    for idx in (1, 2):
        pol_cfg_path = getattr(args, f"pol{idx}_cfg")
        if pol_cfg_path:
            pol_cfg = parse_policy_cfg(pol_cfg_path)
            ptype = normalize_policy_type(pol_cfg.get("type") or pol_cfg.get("policy_type"))
            params_path = pol_cfg.get("params_path") or pol_cfg.get("params") or pol_cfg.get("checkpoint")

            net = pol_cfg.get("network", pol_cfg)
            pre = net.get("preprocessing_features", args.preprocessing_features)
            lstm = net.get("lstm_features", args.lstm_features)
            post = net.get("postprocessing_features", args.postprocessing_features)
            act_fn_name = net.get("act_fn", args.act_fn)
            dropout = float(net.get("dropout", args.dropout))
        else:
            pol_cfg = None
            pre = getattr(args, f"pol{idx}_preprocessing_features") or args.preprocessing_features
            lstm = getattr(args, f"pol{idx}_lstm_features") or args.lstm_features
            post = getattr(args, f"pol{idx}_postprocessing_features") or args.postprocessing_features

            act_fn_name = getattr(args, f"pol{idx}_act_fn") or args.act_fn
            ptype = getattr(args, f"pol{idx}_type")
            params_path = getattr(args, f"pol{idx}_params")
            dropout = float(args.dropout)

        if ptype == "rl_conv":
            if pol_cfg is not None:
                cfg_yaml = (
                    pol_cfg.get("config_yaml_path")
                    or pol_cfg.get("train_config_yaml_path")
                    or pol_cfg.get("config_yaml")
                )
                cfg_dict = pol_cfg.get("train_config", None)
                # If no explicit config yaml/dict sub-key, the pol_cfg itself is the training config.
                if cfg_dict is None and cfg_yaml is None:
                    cfg_dict = pol_cfg
                agents.append(
                    RLConvPolicy(
                        cfg_yaml,
                        env,
                        eval_mode=args.eval_mode,
                        params_path=params_path,
                        config_dict=cfg_dict,
                    )
                )
            else:
                cfg_yaml = getattr(args, f"pol{idx}_config_yaml")
                agents.append(RLConvPolicy(cfg_yaml, env, eval_mode=args.eval_mode, params_path=params_path))
        else:
            if params_path is None:
                raise ValueError(f"--pol{idx}_params is required for {ptype}")
            actor_vars = load_actor_vars_for_rl(params_path)
            actor_params = actor_vars["params"]

            # Choose module head naming based on checkpoint
            if actor_uses_policy_out(actor_params):
                actor_mod = ActorLstmPolicyOut(
                    preprocessing_features=pre,
                    lstm_features=lstm,
                    postprocessing_features=post,
                    action_dim=action_dim,
                    dropout_rate=dropout,
                    activation_fn_name=act_fn_name,
                )
            else:
                actor_mod = ActorLstm(
                    preprocessing_features=pre,
                    lstm_features=lstm,
                    postprocessing_features=post,
                    action_dim=action_dim,
                    dropout_rate=dropout,
                    activation_fn_name=act_fn_name,
                )

            if ptype == "rl_bc":
                z = jnp.zeros((0,), dtype=jnp.float32)
            elif ptype == "rl_vae":
                if pol_cfg is not None and "sampled_z" in pol_cfg:
                    z = jnp.array(pol_cfg["sampled_z"], dtype=jnp.float32)
                else:
                    z = infer_z_required_for_rl_vae(
                        z_npy=(pol_cfg.get("z_npy") if pol_cfg is not None else getattr(args, f"pol{idx}_z_npy")),
                        yaml_with_z=(
                            pol_cfg.get("yaml_with_z") if pol_cfg is not None else getattr(args, f"pol{idx}_yaml_with_z")
                        ),
                    )
            else:
                raise ValueError(f"Unknown policy type: {ptype}")

            agents.append(Agent(actor_mod, actor_vars, z, num_agents=len(env.agents), action_dim=action_dim))

    return agents


# -------------------------
# Cross-play harness
# -------------------------
def play_game(rng, args, env):
    agents = get_agents(args, env, action_dim=args.action_dim)
    hidden_states = []
    for agent in agents:
        if hasattr(agent, "initialize_hidden_state"):
            try:
                hidden_states.append(agent.initialize_hidden_state())
                continue
            except TypeError:
                # RLConvPolicy requires num_agents.
                pass
        hidden_states.append(agent.initialize_hidden_state(len(env.agents)))

    use_jit = bool(args.use_jit)
    hsm_diagnostics = bool(getattr(args, "hsm_diagnostics", False))
    production_hsm_route = isinstance(
        env, production_hsm.ProductionHSMIPPOWrapper
    )
    hsm_profile = production_hsm.semantic_profile_from_config(
        {"HSM_ENABLE_MCVP": bool(getattr(args, "hsm_enable_mcvp", False))}
    )
    with jax.disable_jit(not use_jit):
        game_seed_key = rng
        rng = runtime_key_from_game_seed_key(game_seed_key)
        obs, env_state = env.reset(game_seed_key)
        legal_moves = env.get_legal_moves(unwrap_state(env_state))
        if hsm_diagnostics:
            hsm_archive = production_hsm.initialize_jaxmarl_evaluation_archive(
                production_hsm.ArchiveReplaySpine(),
                generation_id=production_hsm.evaluation_generation_id(game_seed_key),
                state=unwrap_state(env_state),
            )
            hsm_state = production_hsm.initialize_jaxmarl_evaluation_state(
                hsm_archive
            )

        @jax.jit
        def _step_env(rng, env_state, actions):
            rng, _rng = jax.random.split(rng)
            new_obs, new_env_state, reward, dones, infos = env.step(_rng, env_state, actions)
            new_legal_moves = env.get_legal_moves(unwrap_state(new_env_state))
            return rng, new_env_state, new_obs, reward, dones, new_legal_moves, infos

        def cond_fn(val):
            # val = (cum_rew, conv_sums[4], steps, done, rng, env_state, obs, legal_moves, hidden_states)
            done = val[3]
            return jnp.logical_not(done)

        def body_fn(val):
            base_val = val[:-1] if hsm_diagnostics else val
            cum_rew, conv_sums, steps, done, rng, env_state, obs, legal_moves, hidden_states = base_val
            if hsm_diagnostics:
                hsm_state = val[-1]

            rng, _rng = jax.random.split(rng)
            curr_player = jnp.argmax(unwrap_state(env_state).cur_player_idx)  # 0..B-1
            agent_rngs = jax.random.split(_rng, len(env.agents))

            actions_all = []
            updated_hidden_states = list(hidden_states)

            for i in range(len(env.agents)):
                agent = agents[i]
                old_carry = hidden_states[i]
                # Apply convention masking if this policy supports it.
                if hasattr(agent, "mask_legal_moves"):
                    legal_moves_for_agent = agent.mask_legal_moves(env, env_state, legal_moves)
                else:
                    legal_moves_for_agent = legal_moves
                if isinstance(agent, RLConvPolicy):
                    action_vec, new_carry = agent.act(
                        obs,
                        done,
                        legal_moves_for_agent,
                        agent_rngs[i],
                        old_carry,
                        env_state=env_state,
                        eval_mode=args.eval_mode,
                    )
                else:
                    action_vec, new_carry = agent.act(
                        obs, done, legal_moves_for_agent, agent_rngs[i], old_carry, eval_mode=args.eval_mode
                    )
                actions_all.append(action_vec)
                updated_hidden_states[i] = new_carry

            def take_from_pol(pidx):
                return {agent_name: jnp.array(actions_all[pidx][k]) for k, agent_name in enumerate(env.agents)}

            # Choose which policy controls the acting player.
            # For 2P this matches the old behavior; for >2P we alternate by parity.
            pidx = (curr_player % 2).astype(jnp.int32)
            actions = jax.lax.cond(
                pidx == 1,
                lambda _: take_from_pol(1),
                lambda _: take_from_pol(0),
                operand=None,
            )

            if hsm_diagnostics:
                hsm_state = _observe_hsm_decision(
                    hsm_state,
                    unwrap_state(env_state),
                    legal_moves,
                    actions,
                    env.agents,
                    hsm_profile,
                )

            rng, env_state, obs, reward, dones, legal_moves, infos = _step_env(rng, env_state, actions)
            done = dones["__all__"]

            if getattr(args, "collect_convention_metrics", False):
                # If the convention wrapper is enabled, use the true env reward for the score.
                # (The wrapper may shape rewards via R_MIX; metrics do not require shaping.)
                cum_rew = cum_rew + infos["env_reward"][0].astype(jnp.float32)
                if production_hsm_route:
                    conv_sums = conv_sums + _selected_hsm_metric_rows(infos)
                else:
                    all_info = infos["all_info"]
                    conv_sums = conv_sums + jnp.stack(
                        [
                            all_info["convention_applies"][0],
                            all_info["convention_played"][0],
                            all_info["convention_broken"][0],
                            all_info["convention_action_taken"][0],
                        ],
                        axis=-1,
                    ).astype(jnp.float32)
                steps = steps + 1.0
            else:
                cum_rew = cum_rew + reward["__all__"]

            next_val = (cum_rew, conv_sums, steps, done, rng, env_state, obs, legal_moves, tuple(updated_hidden_states))
            if hsm_diagnostics:
                return (*next_val, hsm_state)
            return next_val

        num_verifiers = getattr(args, "num_verifiers", 0)
        init_val = (
            jnp.array(0.0, dtype=jnp.float32),          # cum_rew
            jnp.zeros((num_verifiers, 4), dtype=jnp.float32),  # conv_sums: per verifier (applies, played, broken, taken)
            jnp.array(0.0, dtype=jnp.float32),          # steps
            jnp.array(False),                           # done
            rng,
            env_state,
            obs,
            legal_moves,
            tuple(hidden_states),
        )
        if hsm_diagnostics:
            init_val = (*init_val, hsm_state)
        loop_result = jax.lax.while_loop(cond_fn, body_fn, init_val)
        cum_rew, conv_sums, steps = loop_result[:3]
        if hsm_diagnostics:
            hsm_state = loop_result[-1]
            production_hsm.log_evaluation_metrics(
                hsm_state.metric_totals,
                workflow="proxy",
                valid=hsm_state.valid,
            )

        if getattr(args, "collect_convention_metrics", False) and num_verifiers > 0:
            # Match `utils.py` convention metric semantics per verifier:
            # - applies_rate: fraction of steps where convention applies
            # - action_taken_rate: fraction of steps where a convention action was taken
            # - play_rate / broken_rate: conditional on a convention action being taken
            denom_steps = jnp.maximum(steps, 1.0)
            denom_taken = jnp.maximum(conv_sums[:, 3], 1e-10)
            applies_rate = conv_sums[:, 0] / denom_steps
            action_taken_rate = conv_sums[:, 3] / denom_steps
            play_rate = conv_sums[:, 1] / denom_taken
            broken_rate = conv_sums[:, 2] / denom_taken
            conv_rates = jnp.stack(
                [applies_rate, play_rate, broken_rate, action_taken_rate], axis=-1
            )
            result = (cum_rew, conv_rates)
        else:
            result = (cum_rew, jnp.zeros((4,), dtype=jnp.float32))
        if hsm_diagnostics:
            return (*result, hsm_state.valid)
        return result


def play_games(rng_keys, args, env):
    play_game_vec = jax.vmap(lambda r: play_game(r, args, env), in_axes=(0,))
    results = play_game_vec(rng_keys)
    if getattr(args, "hsm_diagnostics", False):
        production_hsm.require_valid_evaluation(results[2])
    returns = results[0]
    conv_fracs = results[1]

    mean = jnp.mean(returns)
    sem = jnp.std(returns) / jnp.sqrt(returns.shape[0])
    bomb_out_rate = jnp.mean((returns == 0).astype(jnp.float32))

    if getattr(args, "collect_convention_metrics", False):
        # conv_fracs: (num_rollouts, num_verifiers, 4) — applies_rate, play_rate, broken_rate, action_taken_rate
        conv_mean = jnp.mean(conv_fracs, axis=0)
        conv_sem = jnp.std(conv_fracs, axis=0) / jnp.sqrt(conv_fracs.shape[0])
        metrics = {
            "conv_mean": conv_mean,
            "conv_sem": conv_sem,
            "convention_strs": getattr(args, "convention_strs", []),
        }
        return mean, sem, bomb_out_rate, metrics
    return mean, sem, bomb_out_rate, None


# -------------------------
# Vmapped evaluation (for run_pipeline_eval.py)
# -------------------------

def play_game_parameterized(rng, pol1_params, pol2_params, pol1_skeleton, pol2_skeleton, env, eval_mode, num_verifiers):
    """
    Pure-functional game loop where params are explicit arguments (vmap-friendly).

    pol1_skeleton / pol2_skeleton: pre-built agent objects (RLConvPolicy or Agent).
        Architecture, verifier, masking config come from these; params are overridden.
    pol1_params / pol2_params: JAX pytrees of params to use instead of skeleton.params.
    """
    agents = [pol1_skeleton, pol2_skeleton]
    agent_params = [pol1_params, pol2_params]

    production_hsm_route = isinstance(
        env, production_hsm.ProductionHSMIPPOWrapper
    )
    hidden_states = []
    for agent in agents:
        if hasattr(agent, "initialize_hidden_state"):
            try:
                hidden_states.append(agent.initialize_hidden_state())
            except TypeError:
                hidden_states.append(agent.initialize_hidden_state(len(env.agents)))
        else:
            hidden_states.append(agent.initialize_hidden_state(len(env.agents)))

    game_seed_key = rng
    rng = runtime_key_from_game_seed_key(game_seed_key)
    obs, env_state = env.reset(game_seed_key)
    legal_moves = env.get_legal_moves(unwrap_state(env_state))

    @jax.jit
    def _step_env(rng, env_state, actions):
        rng, _rng = jax.random.split(rng)
        new_obs, new_env_state, reward, dones, infos = env.step(_rng, env_state, actions)
        new_legal_moves = env.get_legal_moves(unwrap_state(new_env_state))
        return rng, new_env_state, new_obs, reward, dones, new_legal_moves, infos

    def cond_fn(val):
        done = val[3]
        return jnp.logical_not(done)

    def body_fn(val):
        cum_rew, conv_sums, steps, done, rng, env_state, obs, legal_moves, hidden_states = val

        rng, _rng = jax.random.split(rng)
        curr_player = jnp.argmax(unwrap_state(env_state).cur_player_idx)
        agent_rngs = jax.random.split(_rng, len(env.agents))

        actions_all = []
        updated_hidden_states = list(hidden_states)

        for i in range(len(env.agents)):
            agent = agents[i]
            params = agent_params[i]
            old_carry = hidden_states[i]

            if hasattr(agent, "mask_legal_moves"):
                legal_moves_for_agent = agent.mask_legal_moves(env, env_state, legal_moves)
            else:
                legal_moves_for_agent = legal_moves

            if isinstance(agent, RLConvPolicy):
                action_vec, new_carry = agent.act_with_params(
                    params, obs, done, legal_moves_for_agent,
                    agent_rngs[i], old_carry, env_state=env_state, eval_mode=eval_mode,
                )
            else:
                action_vec, new_carry = agent.act_with_params(
                    params, obs, done, legal_moves_for_agent,
                    agent_rngs[i], old_carry, eval_mode=eval_mode,
                )
            actions_all.append(action_vec)
            updated_hidden_states[i] = new_carry

        def take_from_pol(pidx):
            return {agent_name: jnp.array(actions_all[pidx][k]) for k, agent_name in enumerate(env.agents)}

        pidx = (curr_player % 2).astype(jnp.int32)
        actions = jax.lax.cond(
            pidx == 1,
            lambda _: take_from_pol(1),
            lambda _: take_from_pol(0),
            operand=None,
        )

        rng, env_state, obs, reward, dones, legal_moves, infos = _step_env(rng, env_state, actions)
        done = dones["__all__"]

        if num_verifiers > 0:
            cum_rew = cum_rew + infos["env_reward"][0].astype(jnp.float32)
            if production_hsm_route:
                conv_sums = conv_sums + _selected_hsm_metric_rows(infos)
            else:
                all_info = infos["all_info"]
                conv_sums = conv_sums + jnp.stack(
                    [
                        all_info["convention_applies"][0],
                        all_info["convention_played"][0],
                        all_info["convention_broken"][0],
                        all_info["convention_action_taken"][0],
                    ],
                    axis=-1,
                ).astype(jnp.float32)
            steps = steps + 1.0
        else:
            cum_rew = cum_rew + reward["__all__"]

        return (cum_rew, conv_sums, steps, done, rng, env_state, obs, legal_moves, tuple(updated_hidden_states))

    init_val = (
        jnp.array(0.0, dtype=jnp.float32),
        jnp.zeros((num_verifiers, 4), dtype=jnp.float32),
        jnp.array(0.0, dtype=jnp.float32),
        jnp.array(False),
        rng,
        env_state,
        obs,
        legal_moves,
        tuple(hidden_states),
    )
    cum_rew, conv_sums, steps, *_ = jax.lax.while_loop(cond_fn, body_fn, init_val)
    return cum_rew


def evaluate_joint_policies_batched(
    rng,
    joint_params_list,
    pol1_skeleton,
    pol2_skeleton,
    env,
    eval_mode,
    num_verifiers,
    num_rollouts,
):
    """
    Evaluate a list of (pol1_params, pol2_params) joint policies.
    Each joint policy is evaluated over num_rollouts games.

    Args:
        rng: base PRNG key
        joint_params_list: list of (pol1_params, pol2_params) tuples
        pol1_skeleton, pol2_skeleton: pre-built agent skeletons
        env: Hanabi env (with convention wrapper if needed)
        eval_mode: "greedy" or "sample"
        num_verifiers: number of convention verifiers (0 if no convention wrapper)
        num_rollouts: number of rollouts per joint policy

    Returns:
        scores: array of shape (num_joint_policies,) — mean score per policy
        bomb_out_rates: array of shape (num_joint_policies,) — fraction of 0-reward games
    """
    n_jp = len(joint_params_list)
    rng_keys = jax.random.split(rng, n_jp * num_rollouts).reshape(n_jp, num_rollouts, 2)

    def _play_one(rng_key, p1_params, p2_params):
        return play_game_parameterized(
            rng_key, p1_params, p2_params,
            pol1_skeleton, pol2_skeleton, env, eval_mode, num_verifiers,
        )

    def _eval_one_jp(rngs_rollouts, p1_params, p2_params):
        returns = jax.vmap(lambda r: _play_one(r, p1_params, p2_params))(rngs_rollouts)
        mean_score = jnp.mean(returns)
        bor = jnp.mean((returns == 0).astype(jnp.float32))
        return mean_score, bor

    # Stack params for all joint policies so we can vmap over them
    p1_stack = jax.tree.map(lambda *xs: jnp.stack(xs), *[jp[0] for jp in joint_params_list])
    p2_stack = jax.tree.map(lambda *xs: jnp.stack(xs), *[jp[1] for jp in joint_params_list])

    @jax.jit
    def _eval_all(rngs, p1s, p2s):
        return jax.vmap(_eval_one_jp)(rngs, p1s, p2s)

    scores, bors = _eval_all(rng_keys, p1_stack, p2_stack)
    return scores, bors


def evaluate_seeds_vs_bot(
    rng,
    seed_params_list,
    bot_agent,
    pol1_skeleton,
    env,
    eval_mode,
    num_verifiers,
    num_rollouts,
):
    """
    Evaluate multiple model seeds against a single bot, vmapped over seeds.

    Args:
        seed_params_list: list of param pytrees, one per seed
        bot_agent: pre-built bot Agent (its .vars are the bot's fixed params)
        pol1_skeleton: RLConvPolicy skeleton (architecture only, params swapped via vmap)

    Returns:
        scores: (num_seeds,) mean score per seed
        bomb_out_rates: (num_seeds,) bomb-out rate per seed
    """
    # Build joint params: each seed paired with the fixed bot
    joint_params_list = [(sp, bot_agent.vars) for sp in seed_params_list]
    return evaluate_joint_policies_batched(
        rng, joint_params_list, pol1_skeleton, bot_agent, env, eval_mode, num_verifiers, num_rollouts,
    )


def evaluate_inter_seed_xp(
    rng,
    seed_params_list,
    pol_skeleton,
    env,
    eval_mode,
    num_verifiers,
    num_rollouts,
):
    """
    Evaluate all off-diagonal (seed_i, seed_j) pairs, vmapped.

    Returns:
        scores: (n_pairs,) mean score per pair
        bomb_out_rates: (n_pairs,) bomb-out rate per pair
        pairs: list of (i, j) index tuples
    """
    n = len(seed_params_list)
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    joint_params_list = [(seed_params_list[i], seed_params_list[j]) for i, j in pairs]
    scores, bors = evaluate_joint_policies_batched(
        rng, joint_params_list, pol_skeleton, pol_skeleton, env, eval_mode, num_verifiers, num_rollouts,
    )
    return scores, bors, pairs


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="Cross-play evaluation (rl_bc / rl_vae / rl_conv).")

    # Env
    parser.add_argument("--num_players", type=int, default=2)
    parser.add_argument("--num_rollouts", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use_jit", type=int, default=1)
    parser.add_argument(
        "--hsm-diagnostics",
        action="store_true",
        help="Run production HSM as a diagnostic-only observer.",
    )
    parser.add_argument(
        "--hsm-enable-mcvp",
        action="store_true",
        help="Enable MCVP in the diagnostic HSM semantic profile.",
    )

    # Network architecture (must match checkpoints)
    parser.add_argument("--preprocessing_features", type=int, nargs="+", default=[1024])
    parser.add_argument("--lstm_features", type=int, nargs="+", default=[512])
    parser.add_argument("--postprocessing_features", type=int, nargs="+", default=[256])
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument(
        "--act_fn", type=str, choices=["relu", "gelu"], default="gelu",
        help="Global fallback activation; overridden by --pol{1,2}_act_fn."
    )
    parser.add_argument("--pol1_act_fn", type=str, choices=["relu", "gelu"], default=None)
    parser.add_argument("--pol2_act_fn", type=str, choices=["relu", "gelu"], default=None)

    # Optional per-policy architecture overrides
    parser.add_argument("--pol1_preprocessing_features", type=int, nargs="+", default=None)
    parser.add_argument("--pol1_lstm_features", type=int, nargs="+", default=None)
    parser.add_argument("--pol1_postprocessing_features", type=int, nargs="+", default=None)

    parser.add_argument("--pol2_preprocessing_features", type=int, nargs="+", default=None)
    parser.add_argument("--pol2_lstm_features", type=int, nargs="+", default=None)
    parser.add_argument("--pol2_postprocessing_features", type=int, nargs="+", default=None)

    # Policy types
    parser.add_argument(
        "--pol1_cfg",
        type=str,
        default=None,
        help="Preferred: policy config yaml (bc/vae/conv). If set, overrides most --pol1_* flags.",
    )
    parser.add_argument(
        "--pol2_cfg",
        type=str,
        default=None,
        help="Preferred: policy config yaml (bc/vae/conv). If set, overrides most --pol2_* flags.",
    )

    parser.add_argument("--pol1_type", type=str, choices=["rl_bc", "rl_vae", "rl_conv"], required=False)
    parser.add_argument("--pol2_type", type=str, choices=["rl_bc", "rl_vae", "rl_conv"], required=False)

    # RL checkpoints (required for rl_bc/rl_vae; optional for rl_conv)
    parser.add_argument("--pol1_params", type=str, default=None)
    parser.add_argument("--pol2_params", type=str, default=None)

    # rl_vae requires z explicitly
    parser.add_argument("--pol1_z_npy", type=str, default=None)
    parser.add_argument("--pol1_yaml_with_z", type=str, default=None)
    parser.add_argument("--pol2_z_npy", type=str, default=None)
    parser.add_argument("--pol2_yaml_with_z", type=str, default=None)

    # rl_conv requires the training config yaml (for ActorCritic architecture + verifier settings)
    parser.add_argument("--pol1_config_yaml", type=str, default=None)
    parser.add_argument("--pol2_config_yaml", type=str, default=None)

    # Eval mode
    parser.add_argument(
        "--eval_mode", type=str, choices=["greedy", "sample"], default="greedy",
        help="greedy: argmax over masked logits; sample: draw from Categorical(logits)."
    )

    # Convention metrics (optional, works for any policy types)
    parser.add_argument(
        "--convention_metrics",
        action="store_true",
        help=(
            "If set, wrap the env with the convention wrapper and print convention rates "
            "(play_rate, action_taken_rate, applies_rate, broken_rate)."
        ),
    )
    parser.add_argument(
        "--convention_cfg",
        type=str,
        default=None,
        help=(
            "Optional YAML providing VERIFIER_TYPE / CONVENTIONS / R_MIX for convention metrics. "
            "If omitted but --convention_metrics is set, defaults to VERIFIER_TYPE='legacy-h-group-flat', CONVENTIONS=['play']."
        ),
    )

    args = parser.parse_args()

    # Back-compat: if no cfg files, require explicit policy types.
    if args.pol1_cfg is None and args.pol1_type is None:
        raise ValueError("Must provide --pol1_cfg or --pol1_type.")
    if args.pol2_cfg is None and args.pol2_type is None:
        raise ValueError("Must provide --pol2_cfg or --pol2_type.")

    # Build environment & infer action_dim.
    #
    # If a conv policy config is provided, honor its ENV_KWARGS (num_colors, tokens, etc.)
    # to avoid silent observation/action-space mismatches.
    def infer_env_kwargs_from_policy_cfg(cfg_path: Optional[str]) -> Optional[dict]:
        if not cfg_path:
            return None
        pol_cfg = parse_policy_cfg(cfg_path)
        ptype = normalize_policy_type(pol_cfg.get("type") or pol_cfg.get("policy_type"))
        if ptype != "rl_conv":
            return None
        train_cfg = pol_cfg.get("train_config", None)
        if train_cfg is None:
            train_yaml = (
                pol_cfg.get("train_config_yaml_path")
                or pol_cfg.get("config_yaml_path")
                or pol_cfg.get("config_yaml")
            )
            if train_yaml:
                train_cfg = load_yaml_dict_resolved(train_yaml)
        if not isinstance(train_cfg, dict):
            return None
        return dict(train_cfg.get("ENV_KWARGS", {}))

    env_kwargs_1 = infer_env_kwargs_from_policy_cfg(args.pol1_cfg)
    env_kwargs_2 = infer_env_kwargs_from_policy_cfg(args.pol2_cfg)

    env_kwargs = {}
    for d in (env_kwargs_1, env_kwargs_2):
        if not d:
            continue
        # Ensure consistency between pol1/pol2 if both specify ENV_KWARGS.
        for k, v in d.items():
            if k in env_kwargs and env_kwargs[k] != v:
                raise ValueError(f"pol1/pol2 ENV_KWARGS conflict for key '{k}': {env_kwargs[k]} vs {v}")
            env_kwargs[k] = v

    # Always force num_agents from CLI.
    env_kwargs["num_agents"] = int(args.num_players)
    # Ensure hand_size is set (some JaxMARL versions accept it explicitly).
    env_kwargs.setdefault("hand_size", 5 if args.num_players <= 3 else 4)

    base_env = make("hanabi", **env_kwargs)

    # Convention wrapper for metrics (mirrors `obl_train/eval.py`).
    # IMPORTANT: Only wrap the env when the user explicitly requests metrics; otherwise
    # we avoid changing reward semantics / info keys for standard score evaluation.
    args.collect_convention_metrics = False
    if args.convention_metrics:
        # Priority:
        # - explicit --convention_cfg
        # - inferred from conv policy cfg (if present)
        # - default legacy-h-group-flat/play
        conv_cfg = None
        if args.convention_cfg:
            conv_raw = load_yaml_dict_resolved(args.convention_cfg)
            if conv_raw.get("VERIFIER_TYPE") == "h-group":
                ensure_train_code_on_path()
                from conventions.utils import production_hsm_config

                conv_cfg = production_hsm_config(conv_raw)
            else:
                r_mix = conv_raw.get("R_MIX")
                if r_mix is False:
                    r_mix = None
                conv_cfg = {
                    "VERIFIER_TYPE": conv_raw.get("VERIFIER_TYPE"),
                    "CONVENTIONS": conv_raw.get("CONVENTIONS"),
                    "R_MIX": r_mix,
                }
                if conv_cfg["VERIFIER_TYPE"] is None or conv_cfg["CONVENTIONS"] is None:
                    raise ValueError(
                        "legacy --convention_cfg must contain "
                        "VERIFIER_TYPE and CONVENTIONS"
                    )
        else:
            conv_cfg = infer_convention_cfg_from_policy_cfg(args.pol1_cfg) or infer_convention_cfg_from_policy_cfg(args.pol2_cfg)
            if conv_cfg is None:
                conv_cfg = {"VERIFIER_TYPE": "legacy-h-group-flat", "CONVENTIONS": ["play"], "R_MIX": None}

        # Metrics do not require reward shaping; pass None so wrapper uses [(0,0,0)]*n_verifiers.
        conv_cfg = dict(conv_cfg)
        if conv_cfg["VERIFIER_TYPE"] != "h-group":
            conv_cfg["R_MIX"] = None

        base_env, has_conv_wrapper, convention_strs = maybe_wrap_env_with_conventions(base_env, conv_cfg)
        args.collect_convention_metrics = bool(has_conv_wrapper)
        args.convention_strs = convention_strs if convention_strs else []
        args.num_verifiers = len(args.convention_strs)
    else:
        args.convention_strs = []
        args.num_verifiers = 0

    env = LogWrapper(base_env)

    rng0 = jax.random.PRNGKey(args.seed)
    obs0, env_state0 = env.reset(rng0)
    legal0 = env.get_legal_moves(unwrap_state(env_state0))
    first_agent = list(env.agents)[0]
    args.action_dim = int(legal0[first_agent].shape[-1])

    # Rollouts
    rng_keys = keys_from_game_seed_range(args.seed, args.num_rollouts)
    mean, sem, bomb_out_rate, metrics = play_games(rng_keys, args, env)
    print(f"Cross-play result over {args.num_rollouts} rollouts: {float(mean):.3f} ± {float(sem):.3f}")
    print(f"Bomb-out rate: {float(bomb_out_rate):.4f}")
    if metrics is not None:
        conv_mean = metrics["conv_mean"]   # (num_verifiers, 4)
        conv_sem = metrics["conv_sem"]
        convention_strs = metrics.get("convention_strs") or []
        print("Convention rates (mean ± sem over rollouts):")
        # Indices: [applies_rate, play_rate, broken_rate, action_taken_rate]
        for i, name in enumerate(convention_strs):
            if i < conv_mean.shape[0]:
                m, s = conv_mean[i], conv_sem[i]
                print(
                    f"  {name}: applies_rate={float(m[0]):.3f}±{float(s[0]):.3f}, "
                    f"action_taken_rate={float(m[3]):.3f}±{float(s[3]):.3f}, "
                    f"play_rate={float(m[1]):.3f}±{float(s[1]):.3f}, "
                    f"broken_rate={float(m[2]):.3f}±{float(s[2]):.3f}"
                )
        if conv_mean.shape[0] > 0:
            # Aggregate "All" (mean across verifiers)
            m_all = jnp.mean(conv_mean, axis=0)
            s_all = jnp.sqrt(jnp.sum(conv_sem ** 2, axis=0)) / max(1, conv_mean.shape[0] ** 0.5)
            print(
                "  All: applies_rate={:.3f}±{:.3f}, action_taken_rate={:.3f}±{:.3f}, "
                "play_rate={:.3f}±{:.3f}, broken_rate={:.3f}±{:.3f}".format(
                    float(m_all[0]), float(s_all[0]), float(m_all[3]), float(s_all[3]),
                    float(m_all[1]), float(s_all[1]), float(m_all[2]), float(s_all[2]),
                )
            )


if __name__ == "__main__":
    main()
