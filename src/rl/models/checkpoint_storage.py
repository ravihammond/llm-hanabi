"""Save policy checkpoints, their configuration, and the writer source snapshot."""

import inspect
import os
import shutil

from flax.traverse_util import flatten_dict, unflatten_dict
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from safetensors.flax import load_file, save_file


def load_model_parameters(checkpoint_path):
    """Load the existing comma-flattened safetensors parameter tree.

    Args:
        checkpoint_path: Concrete path to the saved policy or belief parameters.

    Returns:
        Parameter pytree reconstructed from the comma-separated checkpoint keys.
    """

    # Restore the established parameter keys without renaming any Flax scope.
    return unflatten_dict(load_file(str(checkpoint_path)), sep=",")


def load_policy_parameters(checkpoint_path):
    """Load actor weights from either supported checkpoint layout.

    Args:
        checkpoint_path: Safetensors file containing the frozen actor.

    Returns:
        The parameter tree with Flax's outer collection.
    """
    # Earlier cloning exports omitted the outer collection.
    weights = load_model_parameters(checkpoint_path)
    return weights if "params" in weights else {"params": weights}


def _hydra_output_directory():
    """Read the existing output directory from either supported Hydra setup.

    Returns:
        Configured Hydra output directory, or None if neither setup supplies one.
    """

    # Prefer the active runtime, then try the composed Hydra instance on failure.
    try:
        return HydraConfig.get().runtime.output_dir
    except (ValueError, AttributeError):
        try:
            gh = GlobalHydra.instance()
            if gh.is_initialized():
                hydra_cfg = gh.hydra
                if hasattr(hydra_cfg, "runtime") and hasattr(
                    hydra_cfg.runtime, "output_dir"
                ):
                    return hydra_cfg.runtime.output_dir
        except (AttributeError, RuntimeError, TypeError):
            pass
    return None


def checkpoint_directory(config):
    """Resolve the explicit, Hydra, or timestamped checkpoint directory.

    Args:
        config: Training configuration containing an optional SAVE_PATH.

    Returns:
        Resolved checkpoint output directory.
    """

    # An explicit destination wins; otherwise retain Hydra's existing fallback.
    save_dir = config.get("SAVE_PATH") or None
    if save_dir is None:
        save_dir = _hydra_output_directory()
    if save_dir is None:
        import datetime

        cwd = os.getcwd()
        now = datetime.datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H-%M-%S")
        save_dir = os.path.join(cwd, "outputs", date_str, time_str)
    return save_dir


def _save_parameters_and_source(params, save_dir, run_name, process_id):
    """Write the established parameter format and checkpoint-writer snapshot.

    Args:
        params: Policy parameter pytree to serialize.
        save_dir: Resolved checkpoint output directory.
        run_name: Existing run-name prefix for the checkpoint filename.
        process_id: Existing model-seed/process suffix for the checkpoint filename.
    """

    # Preserve comma-separated parameter paths before saving the writer itself.
    file_path = f"{save_dir}/{run_name}_seed_{process_id}.safetensors"
    flattened_dict = flatten_dict(params, sep=",")
    save_file(flattened_dict, file_path)

    # Keep the historical artifact name while snapshotting its canonical writer.
    script_path = os.path.abspath(inspect.stack()[0].filename)
    shutil.copy(script_path, os.path.join(save_dir, "utils.py"))


def save_model_checkpoint(params, run_name, process_id, config):
    """Save the policy, configuration, and source using the established layout.

    Args:
        params: Parameters of one trained policy or belief network.
        run_name: Existing run-name prefix for the checkpoint filename.
        process_id: Existing model-seed/process suffix for the checkpoint filename.
        config: Training configuration serialized beside the checkpoint.
    """

    # Resolve and announce the destination before writing parameters and config.
    save_dir = checkpoint_directory(config)
    os.makedirs(save_dir, exist_ok=True)
    print("Save directory:", save_dir)
    _save_parameters_and_source(params, save_dir, run_name, process_id)
    config_path = os.path.join(save_dir, "config.yaml")
    OmegaConf.save(config, config_path)
    print("Config saved to: ", config_path)
