"""Checkpoint configuration loading shared by pipeline evaluation modes."""

import yaml


def load_model_config(checkpoint_dir, proxy_eval_dir):
    """Load checkpoint architecture and package-owned convention settings.

    Args:
        checkpoint_dir: Directory containing checkpoint files and saved configuration.
        proxy_eval_dir: Directory containing package-owned proxy resources.

    Returns:
        Checkpoint config updated with convention evaluation settings.
    """
    # Prefer config.yaml (post-runtime-transform) over pipeline_config.yaml (pre-transform).
    runtime_cfg_path = checkpoint_dir / "config.yaml"
    pipeline_cfg_path = checkpoint_dir / "pipeline_config.yaml"
    cfg_path = runtime_cfg_path if runtime_cfg_path.exists() else pipeline_cfg_path
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    # Apply package-owned convention settings after the saved architecture config.
    with open(proxy_eval_dir / "eval_configs/conv.yaml") as f:
        conv_cfg = yaml.safe_load(f)
    cfg.update(conv_cfg)

    return cfg
