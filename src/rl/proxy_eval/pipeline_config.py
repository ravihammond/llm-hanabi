"""Checkpoint configuration loading shared by pipeline evaluation modes."""

import yaml


def load_model_config(checkpoint_dir, proxy_eval_dir):
    """Load the policy architecture and evaluation mode saved by training.

    Args:
        checkpoint_dir: Directory containing checkpoint files and saved configuration.
        proxy_eval_dir: Proxy resource directory retained for existing callers.

    Returns:
        The runtime configuration, falling back to the frozen pipeline settings.
    """

    # Keep the checkpoint's own mode when preparing both batched and subprocess policies.
    path = checkpoint_dir / "config.yaml"
    if not path.exists():
        path = checkpoint_dir / "pipeline_config.yaml"
    with path.open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)
