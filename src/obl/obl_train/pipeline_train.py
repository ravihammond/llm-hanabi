#!/usr/bin/env python3
"""
Automated OBL training pipeline.

Sequence: BM_L0 -> OBL_L1 -> BM_L1 -> OBL_L2 -> BM_L2 -> ... -> OBL_LN

All step configs are frozen into a run directory at launch time, so that
in-flight jobs are immune to subsequent changes in config/ or code.

Usage:
    python pipeline_train.py pipeline_configs/obl.yaml
    python pipeline_train.py pipeline_configs/conv_obl.yaml --dry-run
    python pipeline_train.py pipeline_configs/obl.yaml --gpu 0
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
    subdir = cfg["obl"].get("subdir", cfg.get("subdir"))
    return os.path.join(cfg["models_root"], f"{cfg['obl']['label']}_L{level}", subdir)

def bm_save_dir(cfg, level):
    subdir = cfg["bm"].get("subdir", cfg.get("subdir"))
    return os.path.join(cfg["models_root"], f"{cfg['bm']['label']}_L{level}", subdir)

def has_checkpoint(path):
    return bool(glob.glob(os.path.join(path, "*.safetensors")))

def r_mix_label(r_mix):
    """Compact label from an R_MIX (list of triplets), e.g. [[0,0.01,0]] → 'R_MIX_0.01'."""
    played = [f"{triplet[1]:g}" for triplet in r_mix]
    return "R_MIX_" + "_".join(played)


# ---------------------------------------------------------------------------
# Config composition
# ---------------------------------------------------------------------------

def _coerce_numerics(obj):
    """Recursively convert string values that are valid numbers to int/float.

    OmegaConf sometimes stores numeric config values (e.g. TOTAL_TIMESTEPS: 2e8)
    as Python strings. yaml.dump then writes them with quotes, and yaml.safe_load
    reads them back as strings, breaking int() calls in train.py.
    """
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
    """Compose a full hydra config for an experiment, apply overrides, return as dict."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        # Build hydra override strings
        hydra_overrides = []
        for k, v in overrides.items():
            if v is False:
                hydra_overrides.append(f"++{k}=false")
            elif isinstance(v, list):
                def _ser(item):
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

def build_steps(cfg, config_dir):
    """Build all steps and return list of dicts with frozen config dict attached."""
    num_levels = cfg["num_levels"]
    steps = []

    def _make_step(name, experiment, save_path, overrides):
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

    # R_MIX grid search: one independent step per R_MIX, no OBL loop
    r_mix_grid = cfg["bm"].get("r_mix_grid_search")
    if r_mix_grid:
        for r_mix in r_mix_grid:
            label = r_mix_label(r_mix)
            step_overrides = dict(cfg["bm"].get("overrides", {}))
            step_overrides.update(cfg["bm"].get("level_overrides", {}).get(0, {}))
            step_overrides["R_MIX"] = r_mix
            step_overrides["ACTOR_CRITIC_FOLDER"] = False
            save_path = os.path.join(cfg["models_root"], f"{cfg['bm']['label']}_L0_{label}", cfg["bm"].get("subdir", cfg.get("subdir")))
            steps.append(_make_step(
                name=f"{cfg['bm']['label']}_L0_{label}",
                experiment=cfg["bm"]["experiment"],
                save_path=save_path,
                overrides=step_overrides,
            ))
        return steps

    # BM_L0: no ACTOR_CRITIC_FOLDER unless level_overrides[0] specifies one (e.g. a BC model)
    bm0_overrides = dict(cfg["bm"].get("overrides", {}))
    bm0_overrides.update(cfg["bm"].get("level_overrides", {}).get(0, {}))
    bm0_overrides.setdefault("ACTOR_CRITIC_FOLDER", False)
    steps.append(_make_step(
        name=f"{cfg['bm']['label']}_L0",
        experiment=cfg["bm"]["experiment"],
        save_path=bm_save_dir(cfg, 0),
        overrides=bm0_overrides,
    ))

    for level in range(1, num_levels + 1):
        # OBL_L{level}
        obl_overrides = dict(cfg["obl"].get("overrides", {}))
        default_ts = cfg["obl"].get("total_timesteps")
        level_ts = cfg["obl"].get("level_overrides", {}).get(level, {}).get("TOTAL_TIMESTEPS")
        ts = level_ts or default_ts
        if ts is not None:
            obl_overrides["TOTAL_TIMESTEPS"] = ts
        obl_overrides["BELIEF_MODEL_FOLDER"] = bm_save_dir(cfg, level - 1)
        obl_overrides["ACTOR_CRITIC_FOLDER"] = obl_save_dir(cfg, level - 1) if level > 1 else False
        steps.append(_make_step(
            name=f"{cfg['obl']['label']}_L{level}",
            experiment=cfg["obl"]["experiment"],
            save_path=obl_save_dir(cfg, level),
            overrides=obl_overrides,
        ))

        # BM_L{level} (not after the last OBL level)
        if level < num_levels:
            bm_overrides = dict(cfg["bm"].get("overrides", {}))
            bm_overrides.update(cfg["bm"].get("level_overrides", {}).get(level, {}))
            bm_overrides["ACTOR_CRITIC_FOLDER"] = obl_save_dir(cfg, level)
            steps.append(_make_step(
                name=f"{cfg['bm']['label']}_L{level}",
                experiment=cfg["bm"]["experiment"],
                save_path=bm_save_dir(cfg, level),
                overrides=bm_overrides,
            ))

    return steps


# ---------------------------------------------------------------------------
# Freeze configs to disk
# ---------------------------------------------------------------------------

def freeze_configs(steps):
    """Write each step's frozen config into its save directory."""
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
    target = f"{bm_label}_L{start_level}" if start_type == "bm" else f"{obl_label}_L{start_level}"
    for i, step in enumerate(steps):
        if step["name"] == target:
            return i
    raise ValueError(
        f"Step '{target}' not found. Valid steps: {[s['name'] for s in steps]}"
    )


def validate_prerequisites(steps, start_idx):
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

def run_step(step, gpu, dry_run):
    cmd = [sys.executable, "train.py", "--config-file", step["config_file"]]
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

    os.makedirs(step["save_path"], exist_ok=True)
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print(f"\nERROR: '{step['name']}' failed (exit {result.returncode}). Aborting.")
        sys.exit(result.returncode)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="Path to pipeline YAML config")
    parser.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES to pass to each step")
    parser.add_argument("--dry-run", action="store_true", help="Print steps without running")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Absolute path to script dir — used to resolve relative models_root and config/
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_dir = os.path.join(script_dir, "config")

    # Resolve models_root relative to script dir if not absolute
    if not os.path.isabs(cfg["models_root"]):
        cfg["models_root"] = os.path.join(script_dir, cfg["models_root"])

    # Group all steps under a named run directory
    run_name = cfg.get("run_name", "pipeline")
    cfg["models_root"] = os.path.join(cfg["models_root"], run_name)
    print(f"Run directory: {cfg['models_root']}")

    # Inject PIPELINE_RUN into every step's overrides so it's logged to wandb
    for section in ("bm", "obl"):
        cfg[section].setdefault("overrides", {})["PIPELINE_RUN"] = run_name

    # Inject top-level conventions/verifier_type as defaults for both sections (section-level overrides take precedence)
    for top_key, override_key in [("conventions", "CONVENTIONS"), ("verifier_type", "VERIFIER_TYPE")]:
        if top_key in cfg:
            for section in ("bm", "obl"):
                cfg[section]["overrides"].setdefault(override_key, cfg[top_key])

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

    print(f"\nPipeline: {args.config}")
    print(f"Steps ({len(steps_to_run)} remaining):")
    for step in steps_to_run:
        skip = resume and has_checkpoint(step["save_path"])
        print(f"  {'SKIP' if skip else 'RUN ':4s}  {step['name']:30s}  {step['save_path']}")

    for step in steps_to_run:
        if resume and has_checkpoint(step["save_path"]):
            print(f"\nSkipping {step['name']} (checkpoint exists).")
            continue
        run_step(step, args.gpu, args.dry_run)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
