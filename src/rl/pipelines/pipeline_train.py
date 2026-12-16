#!/usr/bin/env python3
"""
Automated OBL training pipeline.

Sequence: BM_L0 -> OBL_L1 -> BM_L1 -> OBL_L2 -> BM_L2 -> ... -> OBL_LN

All step configs are frozen into a run directory at launch time, so that
in-flight jobs are immune to subsequent changes in config/ or code.

Usage:
    uv run python -m rl.pipelines.pipeline_train src/rl/pipeline_configs/obl.yaml
    uv run python -m rl.pipelines.pipeline_train src/rl/pipeline_configs/ippo_maxent.yaml --dry-run
    uv run python -m rl.pipelines.pipeline_train src/rl/pipeline_configs/obl.yaml --gpu 0
"""

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

import yaml
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from rl.training.configuration import (
    training_entrypoint,
    validate_training_config,
    validate_training_overrides,
)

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
    # Resolve experiment defaults first, then apply typed YAML values directly.
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name=experiment)
        # Recurrent HDR reads lowercase trainer fields. Translate shared keys
        # before applying the stage overrides so both update the same field.
        aliases = {}
        if "num_test_envs" in cfg:
            aliases = {name.upper(): name for name in cfg if name.islower()}
            aliases.update(SEED="seed", EVAL_NUM_GAMES="num_test_envs")
        for key, value in overrides.items():
            key = aliases.get(key, key)
            # A full selection replaces every preset phase. A dotted override
            # such as METRICS.eval changes only that phase.
            OmegaConf.update(cfg, key, value, merge=key != "METRICS", force_add=True)
        resolved = _coerce_numerics(OmegaConf.to_container(cfg, resolve=True))

    # Validate the precise settings that the training subprocess will receive.
    validate_training_config(resolved)
    return resolved


# ---------------------------------------------------------------------------
# Step generation
# ---------------------------------------------------------------------------


def _make_step(name, experiment, save_path, overrides, config_dir, *, role=None):
    """Compose one step with its final checkpoint path.

    Args:
        name: Pipeline step name.
        experiment: Hydra experiment name.
        save_path: Destination directory for the step.
        overrides: Experiment overrides keyed by configuration field.
        config_dir: Absolute directory containing Hydra configurations.
        role: Required model for a linked stage, or None for a standalone run.

    Returns:
        Named step containing its save path and frozen configuration.

    Raises:
        ValueError: The stage cannot supply the required model.
    """
    # Keep dependency choices local to this stage's frozen settings.
    full_overrides = dict(overrides)
    full_overrides["SAVE_PATH"] = save_path
    frozen_cfg = compose_config(experiment, full_overrides, config_dir)

    # Linked levels alternate a belief model with the OBL policy that uses it.
    trainer = training_entrypoint(frozen_cfg)
    shared = trainer == "rl.training.train"
    if role == "bm" and not (shared and frozen_cfg.get("TRAIN_BELIEF_MODEL")):
        raise ValueError(f"{name} requires a belief model in a multi-level pipeline.")
    if role == "obl" and not (
        shared and frozen_cfg.get("TRAIN_POLICY") and frozen_cfg.get("OBL")
    ):
        raise ValueError(f"{name} requires an OBL policy in a multi-level pipeline.")

    # Each trainer must keep its recovery marker beside the stage's exports.
    if trainer == "rl.training.bc":
        if frozen_cfg.get("HP_TUNE"):
            raise ValueError("Run HP_TUNE with rl.training.bc outside the pipeline.")
        frozen_cfg["RECOVERY_PATH"] = save_path
    elif trainer == "rl.training.hdr.ippo_hdr_ah2ac2":
        if not frozen_cfg.get("save_last_policy"):
            raise ValueError("Enable save_last_policy to guarantee a stage export.")
        frozen_cfg["save_path"] = save_path
    return {"name": name, "save_path": save_path, "frozen_cfg": frozen_cfg}


def _overlay(defaults, overrides):
    """Preserve precedence between full mappings and dotted overrides.

    Args:
        defaults: Less specific settings inherited by this stage or level.
        overrides: Fields set by the more specific scope.

    Returns:
        Settings in the order OmegaConf should apply them.
    """
    # A normal dictionary update leaves replaced keys in their original slot.
    # Apply a new METRICS mapping after any inherited METRICS.eval setting.
    inherited = {key: value for key, value in defaults.items() if key not in overrides}
    inherited.update(overrides)
    return inherited


def _apply_stage_defaults(cfg):
    """Validate the pipeline settings and pass shared defaults to both stages.

    Args:
        cfg: Mutable pipeline document with top-level and stage overrides.
    """
    # Translate the pipeline's short top-level names before checking the settings.
    shared = dict(cfg)
    for name in (
        "verifier_type",
        "reward_shaping_mode",
        "wandb_mode",
        "wandb_project",
        "rnn",
        "num_rnn_layers",
        "debug",
    ):
        if name in shared:
            if name.upper() in shared:
                raise ValueError(f"Specify {name} only once in the pipeline.")
            shared[name.upper()] = shared.pop(name)
    validate_training_overrides(shared)
    # METRICS.eval is a training setting just like the full METRICS mapping.
    defaults = {
        key: value for key, value in shared.items() if key.partition(".")[0].isupper()
    }

    # Reject obsolete sweeps even if a stage would be skipped during resume.
    for section in (cfg["bm"], cfg["obl"]):
        validate_training_overrides(section)
        overrides = section.setdefault("overrides", {})
        validate_training_overrides(overrides)
        for level in section.get("level_overrides", {}).values():
            validate_training_overrides(level)
        # Apply shared mappings before a stage adjusts a nested field.
        section["overrides"] = _overlay(defaults, overrides)


def _level_settings(section, level):
    """Resolve one level of a belief or policy stage.

    Args:
        section: Stage carrying shared and stage-specific settings.
        level: Index of the requested level.

    Returns:
        Independent settings ready for the checkpoint paths.
    """
    # Only the named level may replace fields inherited from its stage.
    overrides = section.get("level_overrides", {}).get(level, {})
    return _overlay(section["overrides"], overrides)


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
    obl_overrides = _level_settings(cfg["obl"], level)
    # total_timesteps top-level key is a convenience alias for TOTAL_TIMESTEPS
    default_ts = cfg["obl"].get("total_timesteps")
    if default_ts is not None:
        obl_overrides.setdefault("TOTAL_TIMESTEPS", default_ts)
    obl_overrides["BELIEF_MODEL_FOLDER"] = bm_save_dir(cfg, level - 1)
    obl_overrides["ACTOR_CRITIC_FOLDER"] = (
        obl_save_dir(cfg, level - 1) if level > 1 else False
    )
    return _make_step(
        name=f"{cfg['obl']['label']}_L{level}",
        experiment=cfg["obl"]["experiment"],
        save_path=obl_save_dir(cfg, level),
        overrides=obl_overrides,
        config_dir=config_dir,
        role="obl",
    )


def build_steps(cfg, config_dir):
    """Build the ordered pipeline with frozen configurations attached.

    Args:
        cfg: Mutable pipeline configuration.
        config_dir: Absolute directory containing Hydra configurations.

    Returns:
        Ordered belief-model and policy steps.
    """
    # Check every requested stage before resolving dependencies or writing files.
    _apply_stage_defaults(cfg)
    num_levels = cfg["num_levels"]
    steps = []

    # BM_L0: no ACTOR_CRITIC_FOLDER unless level_overrides[0] specifies one (e.g. a BC model)
    bm0_overrides = _level_settings(cfg["bm"], 0)
    bm0_overrides.setdefault("ACTOR_CRITIC_FOLDER", False)
    steps.append(
        _make_step(
            name=f"{cfg['bm']['label']}_L0",
            experiment=cfg["bm"]["experiment"],
            save_path=bm_save_dir(cfg, 0),
            overrides=bm0_overrides,
            config_dir=config_dir,
            role="bm" if num_levels else None,
        )
    )

    for level in range(1, num_levels + 1):
        steps.append(_obl_step(cfg, config_dir, level))

        # BM_L{level} (not after the last OBL level)
        if level < num_levels:
            bm_overrides = _level_settings(cfg["bm"], level)
            bm_overrides["ACTOR_CRITIC_FOLDER"] = obl_save_dir(cfg, level)
            steps.append(
                _make_step(
                    name=f"{cfg['bm']['label']}_L{level}",
                    experiment=cfg["bm"]["experiment"],
                    save_path=bm_save_dir(cfg, level),
                    overrides=bm_overrides,
                    config_dir=config_dir,
                    role="bm",
                )
            )

    return steps


# ---------------------------------------------------------------------------
# Freeze configs to disk
# ---------------------------------------------------------------------------


def freeze_configs(steps, *, resume=False):
    """Write each frozen config beside its eventual checkpoints.

    Args:
        steps: Ordered pipeline steps with frozen configurations.
        resume: Preserve settings beside previously exported legacy models.

    Returns:
        None. Each step receives its written config path.

    Raises:
        ValueError: Changes conflict with an existing experiment.
    """

    # Check every final override before creating the first checkpoint directory.
    pending = []
    for step in steps:
        validate_training_config(step["frozen_cfg"])
        directory = Path(step["save_path"])
        path = directory / "pipeline_config.yaml"
        step["config_file"] = str(path)
        if (directory / "recovery/run.json").is_file():
            if (
                not path.is_file()
                or yaml.safe_load(path.read_text()) != step["frozen_cfg"]
            ):
                raise ValueError(
                    f"Frozen settings for {step['name']} differ from this pipeline."
                )
        elif _stage_action(directory, resume) == "RUN":
            pending.append(step)

    # Started stages keep the exact input file used by their first allocation.
    for step in pending:
        os.makedirs(step["save_path"], exist_ok=True)
        config_path = step["config_file"]
        with open(config_path, "w") as f:
            yaml.safe_dump(step["frozen_cfg"], f)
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
    target = (
        f"{bm_label}_L{start_level}"
        if start_type == "bm"
        else f"{obl_label}_L{start_level}"
    )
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
    # External weights remain usable. A managed prerequisite must also be complete.
    if start_idx == 0:
        return
    missing = []
    for key in ("ACTOR_CRITIC_FOLDER", "BELIEF_MODEL_FOLDER"):
        path = steps[start_idx]["frozen_cfg"].get(key)
        if path and (not has_checkpoint(path) or _stage_action(path, True) == "RESUME"):
            missing.append(f"  {key}: {path}")
    if missing:
        print("ERROR: prerequisite training missing or incomplete:")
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


def _stage_action(path, resume):
    """Decide which training command belongs to a pipeline stage.

    Args:
        path: Stable run directory of the stage.
        resume: Whether the pipeline should continue prior work.

    Returns:
        RUN for a new stage, RESUME after interruption, or SKIP after completion.

    Raises:
        ValueError: A managed stage lost its metadata or a completed model export.
    """
    # Inference weights may appear before the final training update.
    recovery = Path(path) / "recovery"
    if not resume:
        return "RUN"
    if not (recovery / "run.json").is_file():
        # Older stages recorded completion only by exporting their weights.
        if not has_checkpoint(path):
            return "RUN"
        if recovery.exists():
            raise ValueError(f"Missing recovery metadata for existing model at {path}")
        return "SKIP"
    if not (recovery / "complete").is_file():
        return "RESUME"
    if not has_checkpoint(path):
        raise ValueError(f"Completed pipeline stage has no model export at {path}")
    return "SKIP"


def _training_command(step, resume):
    """Build the current training command from a frozen step.

    Args:
        step: Pipeline step with frozen config and destination paths.
        resume: Whether to restore this stage from its run directory.

    Returns:
        Argument vector for the training subprocess.
    """
    # Resume with the original trainer. Legacy policy steps passed only a path.
    entrypoint = ["-m", training_entrypoint(step.get("frozen_cfg", {}))]
    if resume:
        return [sys.executable, *entrypoint, "--resume", step["save_path"]]
    return [sys.executable, *entrypoint, "--config-file", step["config_file"]]


def run_step(step, gpu, dry_run, *, resume=False):
    """Run one training step with its frozen configuration.

    Args:
        step: Pipeline step with frozen config and destination paths.
        gpu: CUDA device selection, or None to inherit the environment.
        dry_run: Whether to print commands without launching them.
        resume: Whether the stage has a previous interrupted allocation.

    Returns:
        None. Exits with the training process status on failure.
    """
    # Keep device selection local to the training subprocess environment.
    cmd = _training_command(step, resume)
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
        print(f"  [dry-run] {' '.join(cmd)}")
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
        print(
            f"WARNING: proxy eval failed for '{step['name']}' (exit {result.returncode}), continuing."
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args():
    """Parse training-pipeline command arguments.

    Returns:
        Parsed command-line namespace.
    """

    # Read command options before resolving configuration or starting any work.
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", help="Path to pipeline YAML config")
    parser.add_argument(
        "--gpu", default=None, help="CUDA_VISIBLE_DEVICES to pass to each step"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print steps without running"
    )
    parser.add_argument(
        "--proxy-eval",
        action="store_true",
        help="Run proxy eval after each OBL/IPPO step",
    )
    parser.add_argument(
        "--proxy-eval-rollouts",
        type=int,
        default=None,
        help="Number of rollouts for proxy eval (default: 4096)",
    )
    return parser.parse_args()


def _prepare_run_config(cfg):
    """Resolve the run directory and inject shared configuration defaults.

    Args:
        cfg: Mutable pipeline configuration.

    Returns:
        Absolute directory containing the experiment configurations.
    """
    # Find package-owned configurations before resolving generated run storage.
    script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_dir = os.path.join(script_dir, "config")

    # Relative model roots use runs; explicit absolute caller paths stay unchanged.
    storage_dir = os.path.join(
        os.path.dirname(os.path.dirname(script_dir)),
        "runs",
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
        action = _stage_action(step["save_path"], resume)
        suffix = (
            "  [+proxy_eval]" if proxy_eval and _is_policy_step(step["name"]) else ""
        )
        print(f"  {action:6s}  {step['name']:30s}  {step['save_path']}{suffix}")

    # Recheck checkpoints before launch and evaluate only newly run policy steps.
    for step in steps_to_run:
        action = _stage_action(step["save_path"], resume)
        if action == "SKIP":
            print(f"\nSkipping {step['name']} (training complete).")
            continue
        run_step(step, args.gpu, args.dry_run, resume=action == "RESUME")

        # A planned timeout also exits cleanly. Its exports are still provisional.
        if not args.dry_run and _stage_action(step["save_path"], True) == "RESUME":
            print(f"Pipeline paused during {step['name']}.")
            return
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

    print("Composing and freezing all step configs...")
    steps = build_steps(cfg, config_dir)
    resume = cfg.get("resume", False)
    freeze_configs(steps, resume=resume)

    # Determine start point
    start_level = cfg.get("start_level", 0)
    start_type = cfg.get("start_type", "bm")
    bm_label = cfg["bm"]["label"]
    obl_label = cfg["obl"]["label"]

    start_idx = find_start_idx(steps, start_level, start_type, bm_label, obl_label)
    validate_prerequisites(steps, start_idx)

    steps_to_run = steps[start_idx:]
    proxy_eval = args.proxy_eval or cfg.get("proxy_eval", False)
    proxy_eval_rollouts = args.proxy_eval_rollouts or cfg.get("proxy_eval_num_rollouts")

    _execute_steps(args, steps_to_run, resume, proxy_eval, proxy_eval_rollouts)


if __name__ == "__main__":
    main()
