"""Read proxy policy configurations and checkpoint variables."""
import os
import sys
from typing import List, Optional
import jax.numpy as jnp
import numpy as np
from flax.core import freeze, unfreeze
from flax.traverse_util import unflatten_dict


def unwrap_state(s):
    """Peel environment wrappers to expose the authority state.

    Args:
        s: Possibly wrapped environment state.

    Returns:
        Unwrapped authority state.
    """

    # Peel wrapper states until we reach the raw env state.
    while hasattr(s, "env_state"):
        s = getattr(s, "env_state")
    return s


def ensure_train_code_on_path():
    """Allow importing `agent.py` / `conventions/*` when this script is run directly.
    (`sample_crossplay.py` lives in `.../obl_train/proxy_eval/`.)

    Returns:
        None.
    """
    this_dir = os.path.dirname(__file__)
    train_root = os.path.dirname(this_dir)  # .../obl_train
    if train_root not in sys.path:
        sys.path.insert(0, train_root)


def load_yaml_dict(path: str) -> dict:
    """Load a YAML mapping and reject absent files or non-mapping data.

    Args:
        path: Configuration or checkpoint file path.

    Returns:
        Parsed YAML mapping.
    """

    import yaml

    if path is None or not os.path.exists(path):
        raise ValueError(f"Config yaml not found: {path}")
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config yaml must parse to a dict, got {type(data)} from {path}")
    return data


def deep_update(dst: dict, src: dict) -> dict:
    """Recursively merge src into dst (in place) and return dst.

    Args:
        dst: Destination mapping, updated in place.
        src: Source mapping merged into the destination.

    Returns:
        The updated destination mapping.
    """
    for k, v in (src or {}).items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


def load_yaml_dict_resolved(path: str) -> dict:
    """Load a YAML dict, resolving Hydra-style `defaults:` if present.

    Supports configs like:
      defaults:
        - base
        - _self_
    which will load and merge `base.yaml` from the same directory as `path`.

    Args:
        path: Configuration or checkpoint file path.

    Returns:
        Configuration with ordered defaults merged before local values.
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

    # Merge defaults in order, then always apply local values last.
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
    """Normalize the supported short policy-type aliases.

    Args:
        ptype: Policy type or supported alias.

    Returns:
        Canonical policy type, or None for absent input.
    """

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
    """Policy config schema (one file per policy):

    - type: rl_bc | rl_vae | rl_conv   (or aliases bc/vae/conv)
    - params_path: (optional for rl_conv if ACTOR_CRITIC_FOLDER is set in train config)
    - network: {preprocessing_features, lstm_features, postprocessing_features, dropout, act_fn}
    - For rl_vae: one of {z_npy, yaml_with_z, sampled_z}
    - For rl_conv: one of {config_yaml_path, train_config_yaml_path}

    Args:
        path: Configuration or checkpoint file path.

    Returns:
        Policy configuration with resolved paths and training-config shorthand.
    """
    cfg = load_yaml_dict(path)
    if not isinstance(cfg, dict):
        raise ValueError(f"Policy cfg must be a dict: {path}")

    # Resolve relative paths relative to the policy cfg file location.
    base_dir = os.path.dirname(path)

    def resolve_maybe(p):
        """Resolve relative configuration paths against their owning file.

        Args:
            p: Optional path value from the policy configuration.

        Returns:
            Resolved path or the unchanged non-path value.
        """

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
    """Infer convention settings from a policy configuration.

    This supports:
    - a policy cfg with `type: rl_conv` + `train_config[_yaml_path]`
    - a full train/eval config passed directly as `--pol*_cfg` (wrapped into `train_config`)

    Args:
        cfg_path: Policy configuration file path.

    Returns:
        Inferred convention settings, or None when unavailable.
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
        return {"VERIFIER_TYPE": "h-group"}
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
    """Wrap raw authority when legacy convention metrics are requested.

    Canonical HSM configuration returns the original authority unchanged.
    Legacy configuration returns a reward wrapper and labels used to report
    applies, played, broken, and action-taken metrics.

    Args:
        base_env: Hanabi environment before logging is added.
        convention_cfg: Optional convention verifier and reward configuration.

    Returns:
        Environment, wrapper-present flag, and optional verifier labels.
    """
    if not convention_cfg:
        return base_env, False, None
    if convention_cfg.get("VERIFIER_TYPE") == "h-group":
        return base_env, False, None

    ensure_train_code_on_path()
    from conventions.base import BaseConventionRewardWrapper  # noqa: WPS433 (import inside for path hack)
    from conventions.utils import get_verifier  # noqa: WPS433

    verifier, labels = get_verifier(convention_cfg)
    r_mix = convention_cfg.get("R_MIX")
    if r_mix is False:
        r_mix = None
    # None → wrapper uses [(0,0,0)]*n_verifiers; list of tuples → use as-is.
    env = BaseConventionRewardWrapper(
        env=base_env,
        verifier=verifier,
        r_mix=r_mix,
    )
    return env, True, labels


def load_flax_safetensors(path: str):
    """Load a Flax params tree from a .safetensors file.
    Supports '/' or ',' separators. Wraps under 'params' if missing.

    Args:
        path: Configuration or checkpoint file path.

    Returns:
        Frozen nested Flax variables under the params collection.
    """
    from safetensors.numpy import load_file as st_load
    flat = st_load(path)  # Dict[str, np.ndarray]
    flat = {k: jnp.array(v) for k, v in flat.items()}

    def split_key(k: str):
        """Split a checkpoint key using its existing slash or comma convention.

        Args:
            k: Flattened checkpoint parameter key.

        Returns:
            Tuple of nested checkpoint key components.
        """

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
    """Load the RL checkpoint and return the actor subtree as Flax variables.

    Args:
        params_path: Optional checkpoint file path.

    Returns:
        Frozen actor variables under the params collection.
    """
    full_vars = load_flax_safetensors(params_path)  # {'params': ...}
    p = unfreeze(full_vars)
    if "params" not in p or "actor" not in p["params"]:
        raise ValueError(f"'actor' not found in params of {params_path}")
    actor_params = freeze(p["params"]["actor"])
    return freeze({"params": actor_params})


def actor_uses_policy_out(actor_params_tree) -> bool:
    """Detect whether the actor head is named 'policy_out' (newer rl_bc / rl_vae style)
    vs unnamed Dense_* (older style).

    Args:
        actor_params_tree: Actor parameter tree to inspect.

    Returns:
        Whether the named policy_out head exists.
    """
    # Search nested scopes so both supported checkpoint layouts are recognized.
    p = unfreeze(actor_params_tree)

    def has_policy_out(d):
        """Search nested parameter dictionaries for the named policy head.

        Args:
            d: Nested parameter dictionary to inspect.

        Returns:
            Whether any nested dictionary contains policy_out.
        """

        if not isinstance(d, dict):
            return False
        if "policy_out" in d:
            return True
        return any(has_policy_out(v) for v in d.values() if isinstance(v, dict))

    return has_policy_out(p)


def infer_z_required_for_rl_vae(z_npy: str = None, yaml_with_z: str = None) -> jnp.ndarray:
    """Load an explicit VAE latent, preferring NumPy over YAML.

    Args:
        z_npy: Optional NumPy file containing the VAE latent vector.
        yaml_with_z: Optional YAML file containing sampled_z.

    Returns:
        The supplied latent vector as a float32 JAX array.
    """
    # An available NumPy latent takes precedence over YAML sampled_z.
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


