#!/usr/bin/env python3
"""
Automated OBL training pipeline.

Sequence: BM_L0 -> OBL_L1 -> BM_L1 -> OBL_L2 -> BM_L2 -> ... -> OBL_LN

All step configs are frozen into a run directory at launch time, so that
in-flight jobs are immune to subsequent changes in config/ or code.

Usage:
    uv run python -m rl.pipelines.pipeline_train pipeline_configs/obl.yaml
    uv run python -m rl.pipelines.pipeline_train pipeline_configs/conv_obl.yaml --dry-run
    uv run python -m rl.pipelines.pipeline_train pipeline_configs/obl.yaml --gpu 0
"""

import os
import sys
import glob
import argparse
import subprocess
from pathlib import Path

import yaml
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def obl_save_dir(cfg, level):
    """Return the policy checkpoint directory for one pipeline level.

    Args:
        cfg: Mutable pipeline configuration.
        level: Zero-based pipeline level.

    Returns:
        Policy checkpoint path.
    """

    # Build the policy checkpoint directory from its configured label and pipeline level.
    return os.path.join(cfg["models_root"], f"{cfg['obl']['label']}_L{level}")

def bm_save_dir(cfg, level):
    """Return the belief-model checkpoint directory for one level.

    Args:
        cfg: Mutable pipeline configuration.
        level: Zero-based pipeline level.

    Returns:
        Belief-model checkpoint path.
    """

    # Build the belief checkpoint directory from its configured label and pipeline level.
    return os.path.join(cfg["models_root"], f"{cfg['bm']['label']}_L{level}")

def has_checkpoint(path):
    """Check whether a directory contains a safetensors checkpoint.

    Args:
        path: Checkpoint directory to inspect.

    Returns:
        Whether any checkpoint file matches.
    """

    # Inspect the checkpoint directory for the existing saved-parameter suffix.
    return bool(glob.glob(os.path.join(path, "*.safetensors")))

def r_mix_label(r_mix):
    """Format reward mixtures as a compact checkpoint label.

    Args:
        r_mix: Reward-mixture triplets or a disabled value.

    Returns:
        Mixture label, or ``no_r_mix`` for disabled mixtures.
    """
    if not r_mix:
        return "no_r_mix"
    # Handle [false] in YAML which parses as [False]
    if len(r_mix) == 1 and r_mix[0] is False:
        return "no_r_mix"
    played = [f"{triplet[1]:g}" for triplet in r_mix]
    return "R_MIX_" + "_".join(played)


# ---------------------------------------------------------------------------
# Config composition
# ---------------------------------------------------------------------------

def _coerce_numerics(obj):
    """Recursively convert numeric configuration strings to numbers.

    Args:
        obj: Configuration value to convert.

    Returns:
        Configuration value with numeric strings converted.
    """
    # YAML may retain scientific notation as text; normalize it before freezing.
    if isinstance(obj, dict):
        return {k: _coerce_numerics(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_coerce_numerics(v) for v in obj]
    if isinstance(obj, str):
        try:
            f = float(obj)
            return int(f) if f == int(f) else f
        except (ValueError, OverflowError):
            return obj
    return obj


def compose_config(experiment, overrides, config_dir):
    """Compose an experiment and apply Hydra overrides.

    Args:
        experiment: Hydra experiment name.
        overrides: Experiment overrides keyed by configuration field.
        config_dir: Absolute directory containing Hydra configurations.

    Returns:
        Resolved configuration with numeric strings converted.
    """
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        # Build hydra override strings
        hydra_overrides = []
        for k, v in overrides.items():
            if v is False:
                hydra_overrides.append(f"++{k}=false")
            elif isinstance(v, list):
                def _ser(item):
                    """Serialize one item in a Hydra list override.

                    Args:
                        item: Scalar or nested list item.

                    Returns:
                        Hydra override representation.
                    """

                    # Recursively convert configuration containers into values the YAML writer accepts.
                    if isinstance(item, str):
                        return f"'{item}'"
                    elif isinstance(item, list):
                        return "[" + ",".join(_ser(i) for i in item) + "]"
                    return str(item)
                inner = ",".join(_ser(item) for item in v)
                hydra_overrides.append(f"++{k}=[{inner}]")
            elif isinstance(v, str):
                hydra_overrides.append(f"++{k}='{v}'")
            elif isinstance(v, float) and v == int(v):
                # Convert whole-number floats (e.g. 2e8 → 200000000) so hydra
                # doesn't store them as the string '2e8'
                hydra_overrides.append(f"++{k}={int(v)}")
            else:
                hydra_overrides.append(f"++{k}={v}")
        cfg = compose(config_name=experiment, overrides=hydra_overrides)
        return _coerce_numerics(OmegaConf.to_container(cfg, resolve=True))


# ---------------------------------------------------------------------------
# Step generation
# ---------------------------------------------------------------------------

def _make_step(name, experiment, save_path, overrides, config_dir):
    """Compose one step and force its scalar overrides into the frozen config.

    Args:
        name: Pipeline step name.
        experiment: Hydra experiment name.
        save_path: Destination directory for the step.
        overrides: Experiment overrides keyed by configuration field.
        config_dir: Absolute directory containing Hydra configurations.

    Returns:
        Named step containing its save path and frozen configuration.
    """
    full_overrides = dict(overrides)
    full_overrides["SAVE_PATH"] = save_path
    frozen_cfg = compose_config(experiment, full_overrides, config_dir)
    # Force-apply scalar overrides as a safety net: Hydra occasionally fails to
    # override keys that have defaults in the experiment YAML (e.g. ACTOR_CRITIC_FOLDER
    # in beliefCA.yaml). Patching the dict directly guarantees correctness.
    for k, v in full_overrides.items():
        if not isinstance(v, (dict, list)):
            frozen_cfg[k] = v
    return {"name": name, "save_path": save_path, "frozen_cfg": frozen_cfg}


def _grid_steps(cfg, config_dir, r_mix_grid):
    """Build independent belief-model steps for each reward mixture.

    Args:
        cfg: Mutable pipeline configuration.
        config_dir: Absolute directory containing Hydra configurations.
        r_mix_grid: Ordered reward-mixture candidates.

    Returns:
        Ordered grid steps.
    """
    steps = []
    # R_MIX grid search: one independent step per R_MIX, no OBL loop
    for r_mix in r_mix_grid:
        # Normalize [False] (from YAML `- [false]`) to False
        if r_mix is False or (isinstance(r_mix, list) and (not r_mix or r_mix == [False])):
            r_mix = False
        label = r_mix_label(r_mix)
        step_overrides = dict(cfg["bm"].get("overrides", {}))
        step_overrides.update(cfg["bm"].get("level_overrides", {}).get(0, {}))
        step_overrides["R_MIX"] = r_mix
        step_overrides["ACTOR_CRITIC_FOLDER"] = False
        save_path = os.path.join(cfg["models_root"], f"{cfg['bm']['label']}_L0_{label}")
        steps.append(_make_step(
            name=f"{cfg['bm']['label']}_L0_{label}",
            experiment=cfg["bm"]["experiment"],
            save_path=save_path,
            overrides=step_overrides, config_dir=config_dir,
        ))
    return steps


def _obl_step(cfg, config_dir, level):
    """Build one policy step with the preceding model dependencies.

    Args:
        cfg: Mutable pipeline configuration.
        config_dir: Absolute directory containing Hydra configurations.
        level: Zero-based pipeline level.

    Returns:
        Frozen policy step.
    """
    # Level-specific values take precedence before linking prior checkpoints.
    obl_overrides = dict(cfg["obl"].get("overrides", {}))
    # Apply all level-specific overrides (e.g. TOTAL_TIMESTEPS, R_MIX, ...)
    obl_overrides.update(cfg["obl"].get("level_overrides", {}).get(level, {}))
    # total_timesteps top-level key is a convenience alias for TOTAL_TIMESTEPS
    default_ts = cfg["obl"].get("total_timesteps")
    if default_ts is not None:
        obl_overrides.setdefault("TOTAL_TIMESTEPS", default_ts)
    obl_overrides["BELIEF_MODEL_FOLDER"] = bm_save_dir(cfg, level - 1)
    obl_overrides["ACTOR_CRITIC_FOLDER"] = obl_save_dir(cfg, level - 1) if level > 1 else False
    return _make_step(
        name=f"{cfg['obl']['label']}_L{level}",
        experiment=cfg["obl"]["experiment"],
        save_path=obl_save_dir(cfg, level),
        overrides=obl_overrides, config_dir=config_dir,
    )


def build_steps(cfg, config_dir):
    """Build the ordered pipeline with frozen configurations attached.

    Args:
        cfg: Mutable pipeline configuration.
        config_dir: Absolute directory containing Hydra configurations.

    Returns:
        Ordered belief-model and policy steps, or independent grid steps.
    """
    num_levels = cfg["num_levels"]
    steps = []

    r_mix_grid = cfg["bm"].get("r_mix_grid_search")
    if r_mix_grid:
        return _grid_steps(cfg, config_dir, r_mix_grid)

    # BM_L0: no ACTOR_CRITIC_FOLDER unless level_overrides[0] specifies one (e.g. a BC model)
    bm0_overrides = dict(cfg["bm"].get("overrides", {}))
    bm0_overrides.update(cfg["bm"].get("level_overrides", {}).get(0, {}))
    bm0_overrides.setdefault("ACTOR_CRITIC_FOLDER", False)
    steps.append(_make_step(
        name=f"{cfg['bm']['label']}_L0",
        experiment=cfg["bm"]["experiment"],
        save_path=bm_save_dir(cfg, 0),
        overrides=bm0_overrides, config_dir=config_dir,
    ))

    for level in range(1, num_levels + 1):
        steps.append(_obl_step(cfg, config_dir, level))

        # BM_L{level} (not after the last OBL level)
        if level < num_levels:
            bm_overrides = dict(cfg["bm"].get("overrides", {}))
            bm_overrides.update(cfg["bm"].get("level_overrides", {}).get(level, {}))
            bm_overrides["ACTOR_CRITIC_FOLDER"] = obl_save_dir(cfg, level)
            steps.append(_make_step(
                name=f"{cfg['bm']['label']}_L{level}",
                experiment=cfg["bm"]["experiment"],
                save_path=bm_save_dir(cfg, level),
                overrides=bm_overrides, config_dir=config_dir,
            ))

    return steps


# ---------------------------------------------------------------------------
# Freeze configs to disk
# ---------------------------------------------------------------------------

def freeze_configs(steps):
    """Write each frozen config beside its eventual checkpoints.

    Args:
        steps: Ordered pipeline steps with frozen configurations.

    Returns:
        None. Each step receives its written config path.
    """

    # Write each resolved step configuration before any dependent stage is launched.
    for step in steps:
        os.makedirs(step["save_path"], exist_ok=True)
        config_path = os.path.join(step["save_path"], "pipeline_config.yaml")
        with open(config_path, "w") as f:
            yaml.dump(step["frozen_cfg"], f, default_flow_style=False)
        step["config_file"] = config_path
        print(f"  {step['name']:30s} -> {config_path}")


# ---------------------------------------------------------------------------
# Start index
# ---------------------------------------------------------------------------

def find_start_idx(steps, start_level, start_type, bm_label, obl_label):
    """Locate the named level and model type in the prepared pipeline.

    Args:
        steps: Ordered pipeline steps with frozen configurations.
        start_level: Requested starting level.
        start_type: Starting model type, ``bm`` or policy.
        bm_label: Belief-model label prefix.
        obl_label: Policy label prefix.

    Returns:
        Index of the requested step.
    """

    # Resolve the requested resume point against the existing ordered pipeline steps.
    target = f"{bm_label}_L{start_level}" if start_type == "bm" else f"{obl_label}_L{start_level}"
    for i, step in enumerate(steps):
        if step["name"] == target:
            return i
    raise ValueError(
        f"Step '{target}' not found. Valid steps: {[s['name'] for s in steps]}"
    )


def validate_prerequisites(steps, start_idx):
    """Require checkpoints for dependencies of a resumed pipeline.

    Args:
        steps: Ordered pipeline steps with frozen configurations.
        start_idx: Index of the first step to run.

    Returns:
        None. Exits with status one when prerequisites are missing.
    """
    # Only a resumed step needs checkpoints from earlier pipeline stages.
    if start_idx == 0:
        return
    missing = []
    for key in ("ACTOR_CRITIC_FOLDER", "BELIEF_MODEL_FOLDER"):
        path = steps[start_idx]["frozen_cfg"].get(key)
        if path and path is not False:
            if not has_checkpoint(path):
                missing.append(f"  {key}: {path}")
    if missing:
        print("ERROR: prerequisite directories missing or empty:")
        for m in missing:
            print(m)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def _is_policy_step(name):
    """Identify policy steps that receive proxy evaluation.

    Args:
        name: Pipeline step name.

    Returns:
        Whether the step name contains OBL or IPPO.
    """

    # Recognize policy-training stages from the established step-name prefixes.
    return "OBL" in name or "IPPO" in name


def _training_command(step):
    """Build the current training command from a frozen step.

    Args:
        step: Pipeline step with frozen config and destination paths.

    Returns:
        Argument vector for the training subprocess.
    """
    # Keep the launch target separate so namespace activation changes one prefix.
    entrypoint = ["-m", "rl.training.train"]
    return [sys.executable, *entrypoint, "--config-file", step["config_file"]]


def run_step(step, gpu, dry_run):
    """Run one training step with its frozen configuration.

    Args:
        step: Pipeline step with frozen config and destination paths.
        gpu: CUDA device selection, or None to inherit the environment.
        dry_run: Whether to print commands without launching them.

    Returns:
        None. Exits with the training process status on failure.
    """
    # Keep device selection local to the training subprocess environment.
    cmd = _training_command(step)
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu

    print(f"\n{'='*60}")
    print(f"  Step:   {step['name']}")
    print(f"  Save:   {step['save_path']}")
    print(f"  Config: {step['config_file']}")
    if gpu is not None:
        print(f"  GPU:    {gpu}")
    print(f"{'='*60}")

    if dry_run:
        print("  [dry-run] skipping.")
        return

    # A failed training stage stops dependent stages from consuming its output.
    os.makedirs(step["save_path"], exist_ok=True)
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print(f"\nERROR: '{step['name']}' failed (exit {result.returncode}). Aborting.")
        sys.exit(result.returncode)


def _proxy_eval_command(step, gpu, num_rollouts):
    """Build the current single-model proxy evaluation command.

    Args:
        step: Pipeline step with frozen config and destination paths.
        gpu: CUDA device selection, or None to inherit the environment.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.

    Returns:
        Argument vector with optional rollout and GPU overrides.
    """
    # Launch the package module while preserving caller-provided checkpoint paths.
    entrypoint = ["-m", "rl.proxy_eval.run_pipeline_eval"]
    cmd = [sys.executable, *entrypoint, "--single-model-dir", step["save_path"]]
    if num_rollouts is not None:
        cmd += ["--num-rollouts", str(num_rollouts)]
    if gpu is not None:
        cmd += ["--gpu", gpu]

    return cmd


def run_proxy_eval(step, gpu, dry_run, num_rollouts):
    """Evaluate a completed policy while allowing evaluation failures.

    Args:
        step: Pipeline step with frozen config and destination paths.
        gpu: CUDA device selection, or None to inherit the environment.
        dry_run: Whether to print commands without launching them.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.

    Returns:
        None. Nonzero subprocess status is reported as a warning.
    """

    # Print the evaluation request first, then preserve dry-run and failure handling.
    cmd = _proxy_eval_command(step, gpu, num_rollouts)

    print(f"\n--- Proxy eval: {step['name']} ---")

    if dry_run:
        print(f"  [dry-run] {' '.join(cmd)}")
        return

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"WARNING: proxy eval failed for '{step['name']}' (exit {result.returncode}), continuing.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    """Parse training-pipeline command arguments.

    Returns:
        Parsed command-line namespace.
    """

    # Read command options before resolving configuration or starting any work.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="Path to pipeline YAML config")
    parser.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES to pass to each step")
    parser.add_argument("--dry-run", action="store_true", help="Print steps without running")
    parser.add_argument("--proxy-eval", action="store_true", help="Run proxy eval after each OBL/IPPO step")
    parser.add_argument("--proxy-eval-rollouts", type=int, default=None, help="Number of rollouts for proxy eval (default: 4096)")
    return parser.parse_args()


def _prepare_run_config(cfg):
    """Resolve the run directory and inject shared configuration defaults.

    Args:
        cfg: Mutable pipeline configuration.

    Returns:
        Absolute directory containing the experiment configurations.
    """
    # Find package-owned configurations before resolving the separate artifact store.
    script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_dir = os.path.join(script_dir, "config")

    # Relative model roots use the archive; explicit absolute caller paths stay unchanged.
    storage_dir = os.path.join(
        os.path.dirname(os.path.dirname(script_dir)),
        "artifacts", "legacy-obl", "obl_train",
    )
    if not os.path.isabs(cfg["models_root"]):
        cfg["models_root"] = os.path.join(storage_dir, cfg["models_root"])

    # Group all steps under a named run directory
    run_name = cfg.get("run_name", "pipeline")
    cfg["models_root"] = os.path.join(cfg["models_root"], run_name)
    print(f"Run directory: {cfg['models_root']}")

    # Inject PIPELINE_RUN into every step's overrides so it's logged to wandb
    for section in ("bm", "obl"):
        cfg[section].setdefault("overrides", {})["PIPELINE_RUN"] = run_name

    # Inject top-level keys as defaults for both sections (section-level overrides take precedence)
    for top_key, override_key in [
        ("conventions",    "CONVENTIONS"),
        ("verifier_type",  "VERIFIER_TYPE"),
        ("wandb_project",  "WANDB_PROJECT"),
        ("rnn",            "RNN"),
        ("num_rnn_layers", "NUM_RNN_LAYERS"),
        ("debug",          "DEBUG"),
    ]:
        if top_key in cfg:
            for section in ("bm", "obl"):
                cfg[section]["overrides"].setdefault(override_key, cfg[top_key])

    return config_dir


def _execute_steps(args, steps_to_run, resume, proxy_eval, proxy_eval_rollouts):
    """Report and execute the remaining steps with resume behavior.

    Args:
        args: Parsed command-line arguments.
        steps_to_run: Ordered remaining pipeline steps.
        resume: Whether existing results or checkpoints can be reused.
        proxy_eval: Whether completed policy steps receive proxy evaluation.
        proxy_eval_rollouts: Optional rollout override for proxy evaluation.

    Returns:
        None.
    """
    print(f"\nPipeline: {args.config}")
    print(f"Steps ({len(steps_to_run)} remaining):")
    for step in steps_to_run:
        skip = resume and has_checkpoint(step["save_path"])
        suffix = "  [+proxy_eval]" if proxy_eval and _is_policy_step(step["name"]) else ""
        print(f"  {'SKIP' if skip else 'RUN ':4s}  {step['name']:30s}  {step['save_path']}{suffix}")

    # Recheck checkpoints before launch and evaluate only newly run policy steps.
    for step in steps_to_run:
        if resume and has_checkpoint(step["save_path"]):
            print(f"\nSkipping {step['name']} (checkpoint exists).")
            continue
        run_step(step, args.gpu, args.dry_run)
        if proxy_eval and _is_policy_step(step["name"]):
            run_proxy_eval(step, args.gpu, args.dry_run, proxy_eval_rollouts)

    print("\nPipeline complete.")


def main():
    """Run the command using its selected configuration and CLI overrides.

    Returns:
        None.
    """
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    config_dir = _prepare_run_config(cfg)

    print(f"Composing and freezing all step configs...")
    steps = build_steps(cfg, config_dir)
    freeze_configs(steps)

    # Determine start point
    start_level = cfg.get("start_level", 0)
    start_type = cfg.get("start_type", "bm")
    bm_label = cfg["bm"]["label"]
    obl_label = cfg["obl"]["label"]

    if cfg["bm"].get("r_mix_grid_search"):
        start_idx = 0  # grid search steps are independent; always run all
    else:
        start_idx = find_start_idx(steps, start_level, start_type, bm_label, obl_label)
    validate_prerequisites(steps, start_idx)

    steps_to_run = steps[start_idx:]
    resume = cfg.get("resume", False)
    proxy_eval = args.proxy_eval or cfg.get("proxy_eval", False)
    proxy_eval_rollouts = args.proxy_eval_rollouts or cfg.get("proxy_eval_num_rollouts")

    _execute_steps(args, steps_to_run, resume, proxy_eval, proxy_eval_rollouts)

if __name__ == "__main__":
    main()
