"""Evaluate checkpoint folders locally or on configured remote GPU hosts.

The module discovers checkpoints, executes raw self-play and cross-play scoring,
and formats aggregate score summaries without changing policy behavior.
"""

from __future__ import annotations

import argparse
import itertools
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

import jax
import numpy as np
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from rl.models.checkpoint_storage import load_model_parameters

from rl.game.game_seed import (
    game_seed_from_run_coordinates,
    validate_game_seed_range,
)

from rl.conventions.utils import get_verifier
from rl.evaluation.eval_inference import _apply_eval_derived_flags, load_saved_config
from rl.evaluation.cross_play import get_cross_play_scores
from rl.evaluation.game_render import format_render_action, render_self_play_game
from rl.evaluation.evaluation_report import (
    _EvalTheme,
    EvalSummary,
    print_summary,
    print_eval_setup,
    print_jax_backend_summary,
    _jax_backend_summary,
    _eval_color_enabled,
    _eval_theme,
    _format_eval_status,
    _to_float_list,
    _extract_score_raws,
    _score_sems_from_raws,
    _summary_sems,
    _sem,
    _eval_num_agents,
    _model_selection_label,
    _checkpoint_display_label,
    _checkpoint_labels,
    _xp_policy_labels,
    _format_score,
    _format_score_with_sem,
    _format_score_list_with_sems,
    _is_all_model_seed,
    _checkpoint_model_seed,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
REMOTE_ROOTS = {
    "arrakis": "~/Documents/research/hanabi/llm-hanabi",
}
REMOTE_JAX_COMPILATION_CACHE_DIR = "$HOME/.cache/jax/llm-hanabi"
REMOTE_JAX_COMPILATION_CACHE_MKDIR = "mkdir -p $HOME/.cache/jax/llm-hanabi"


def _add_checkpoint_arguments(parser):
    """Register the existing checkpoint-selection options.

    Args:
        parser: Existing argument parser receiving the options in their original order.
    """

    # Add folder, config, Model Seed, and all-model selection in their established order.
    parser.add_argument(
        "checkpoint_folder",
        help="Folder containing config.yaml and one or more .safetensors files.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "Optional config YAML. Defaults to config.yaml or pipeline_config.yaml "
            "inside the checkpoint folder. Hydra defaults are supported for files "
            "under a config directory."
        ),
    )
    parser.add_argument(
        "--model-seed",
        default=0,
        help=(
            "Checkpoint seed to evaluate in self-play only. Defaults to seed 0. "
            "Use --all for full self-play and cross-play folder eval."
        ),
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate all checkpoints in self-play and ordered cross-play.",
    )


def _add_game_arguments(parser):
    """Register the existing game and rendering options.

    Args:
        parser: Existing argument parser receiving the options in their original order.
    """

    # Add game coordinates and workload sizes before the single-game render flag.
    parser.add_argument(
        "--game-seed",
        type=int,
        default=0,
        help="Public Hanabi game seed to evaluate.",
    )
    parser.add_argument(
        "--game-index",
        type=int,
        default=0,
        help=(
            "Zero-based game index from --game-seed. The concrete game seed is "
            "--game-seed + --game-index."
        ),
    )
    parser.add_argument(
        "--num-games",
        type=int,
        default=5000,
        help="Number of games to run per self-play or cross-play joint policy.",
    )
    parser.add_argument(
        "--joint-policy-batch-size",
        type=int,
        default=1,
        help=(
            "Number of self-play/cross-play joint policies to evaluate per JIT "
            "batch."
        ),
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help=(
            "Render exactly one selected checkpoint playing one resolved game "
            "seed before printing the normal SP summary."
        ),
    )


def _add_remote_arguments(parser):
    """Register the existing remote-execution options.

    Args:
        parser: Existing argument parser receiving the options in their original order.
    """

    # Keep the host, device, repository-root, and code-sync options in their established order.
    parser.add_argument(
        "--remote",
        choices=sorted(REMOTE_ROOTS),
        default=None,
        help="Run the eval on a configured remote GPU host instead of locally.",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        help=(
            "Optional CUDA_VISIBLE_DEVICES value for remote eval, for example "
            "'0' or '0,1'. Omit to let the active uv/JAX environment choose "
            "CPU or available GPUs."
        ),
    )
    parser.add_argument(
        "--remote-root",
        default=None,
        help=(
            "Remote repository root. Defaults to the configured root for the "
            "selected --remote host."
        ),
    )
    parser.add_argument(
        "--no-code-sync",
        action="store_true",
        help="Skip the default scripts/mutagen_sync.sh code sync before remote eval.",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for checkpoint-folder evaluation.

    Args:
        argv: Explicit command arguments, or None to use the process arguments.

    Returns:
        Parsed checkpoint selection, game, reporting, and remote options.
    """

    # Build the same parser before registering checkpoint, game, and remote options.
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate all ActorCritic checkpoints in a folder in self-play and "
            "cross-play using the same get_cross_play_scores path as eval.py."
        )
    )
    _add_checkpoint_arguments(parser)
    _add_game_arguments(parser)
    _add_remote_arguments(parser)
    return parser.parse_args(argv)


def load_eval_config(
    checkpoint_folder: Path,
    config_path: str | Path | None,
) -> dict[str, Any]:
    """Load and normalize the eval config for a checkpoint folder.

    Args:
        checkpoint_folder: Folder containing checkpoint files.
        config_path: Optional YAML config path. When omitted, the saved config
            next to the checkpoints is used.

    Returns:
        A mutable config dictionary ready for the legacy eval helpers.
    """

    # Read the selected config before setting evaluation flags and normalizing legacy masks.
    if config_path is None:
        config = load_saved_config(checkpoint_folder)
    else:
        config = _load_config_file(Path(config_path).expanduser().resolve())

    config["ACTOR_CRITIC_FOLDER"] = str(checkpoint_folder)
    config["GREEDY_EVAL"] = True
    config.setdefault("SEED", 0)
    _apply_eval_derived_flags(config)
    _normalize_eval_config(config)
    return config


def discover_checkpoint_paths(checkpoint_folder: Path) -> list[Path]:
    """Return sorted safetensors checkpoints from a folder.

    Args:
        checkpoint_folder: Folder containing the saved checkpoint files and configuration.

    Returns:
        Checkpoint paths in the established sorted filename order.
    """

    # Resolve folder validity before collecting its safetensors paths.
    checkpoints = sorted(checkpoint_folder.glob("*.safetensors"))
    if not checkpoints:
        raise FileNotFoundError(
            f"No .safetensors checkpoints found in {checkpoint_folder}"
        )
    return checkpoints


def select_checkpoint_paths(
    checkpoint_paths: Sequence[Path],
    model_seed: str | int | None,
) -> list[Path]:
    """Filter checkpoint paths by model seed.

    Args:
        checkpoint_paths: Candidate checkpoint files.
        model_seed: Seed selector. Use ``"all"`` or ``None`` to keep all
            checkpoints, otherwise the value must identify exactly one file.

    Returns:
        The selected checkpoint path list.

    Raises:
        FileNotFoundError: If no checkpoint matches a numeric model seed.
        ValueError: If the model seed is invalid or ambiguous.
    """

    # Keep the all-model selector and existing missing or ambiguous seed diagnostics.
    if _is_all_model_seed(model_seed):
        return list(checkpoint_paths)

    try:
        seed = int(model_seed)
    except ValueError as exc:
        raise ValueError("--model-seed must be an integer seed or 'all'") from exc

    matches = [
        path for path in checkpoint_paths if _checkpoint_matches_model_seed(path, seed)
    ]
    if not matches:
        raise FileNotFoundError(f"No .safetensors checkpoint matched model seed {seed}")
    if len(matches) > 1:
        matched_paths = "\n".join(f"  {path}" for path in matches)
        raise ValueError(
            f"Model seed {seed} matched multiple checkpoints; SP-only eval "
            f"requires exactly one:\n{matched_paths}"
        )
    return matches


def load_actor_critic_params(checkpoint_paths: Sequence[Path]) -> list[Any]:
    """Load ActorCritic params from safetensors checkpoint files.

    Args:
        checkpoint_paths: Selected checkpoints in their existing sorted order.

    Returns:
        Restored parameter pytrees in the same order as the checkpoint paths.
    """

    # Visit selected paths in order and restore their comma-separated parameter keys.
    return [load_model_parameters(path) for path in checkpoint_paths]


def _selected_folder_checkpoints(folder, model_seed, all_models, render):
    """Select checkpoints and enforce the existing single-render requirement.

    Args:
        folder: Resolved local checkpoint folder.
        model_seed: Model Seed selector, or the existing all-models spelling.
        all_models: Whether every checkpoint should participate in self-play and cross-play.
        render: Whether to render one selected checkpoint and one resolved game.

    Returns:
        Ordered selected checkpoint paths.
    """

    # Apply model selection before checking that rendering has exactly one checkpoint.
    checkpoint_paths = select_checkpoint_paths(
        discover_checkpoint_paths(folder),
        "all" if all_models else model_seed,
    )
    if render and len(checkpoint_paths) != 1:
        raise ValueError(
            "--render requires exactly one selected checkpoint; "
            f"{len(checkpoint_paths)} checkpoints were selected. "
            "Pass a single --model-seed instead of --all."
        )
    return checkpoint_paths


def _evaluate_selected_checkpoints(
    config,
    checkpoint_paths,
    actor_critic_params,
    model_seed,
    joint_policy_batch_size,
    render,
    theme,
):
    """Execute the selected rendered game or batched evaluation.

    Args:
        config: Normalized evaluation configuration for the selected checkpoint folder.
        checkpoint_paths: Selected checkpoints in their existing sorted order.
        actor_critic_params: Loaded checkpoint parameter trees in selected-file order.
        model_seed: Model Seed selector, or the existing all-models spelling.
        joint_policy_batch_size: Number of joint policies evaluated in each compiled batch.
        render: Whether to render one selected checkpoint and one resolved game.
        theme: Existing terminal styles for evaluation output.

    Returns:
        Self-play and cross-play scores with their optional raw score arrays.
    """

    # Keep the existing render branch and raw-score extraction for compiled evaluation.
    if render:
        print(f"\n{_format_eval_status('Render', theme=theme)}", flush=True)
        score = render_self_play_game(
            actor_critic_params[0],
            config,
            checkpoint_path=checkpoint_paths[0],
            model_seed=model_seed,
        )
        sp_scores = [score]
        xp_scores = []
        sp_scores_raw = np.array([[score]], dtype=float)
        xp_scores_raw = None
    else:
        print(f"\n{_format_eval_status('Evaluation', theme=theme)}", flush=True)
        eval_result = get_cross_play_scores(
            None,
            actor_critic_params,
            -1,
            config,
            joint_policy_batch_size=int(joint_policy_batch_size),
        )
        sp_scores, xp_scores = eval_result[:2]
        sp_scores_raw, xp_scores_raw = _extract_score_raws(eval_result)
    return sp_scores, xp_scores, sp_scores_raw, xp_scores_raw


def _make_folder_summary(label, score_result):
    """Build the existing score summary from the evaluation result.

    Args:
        label: Existing human-readable checkpoint-selection label.
        score_result: Self-play scores, cross-play scores, and their optional per-game raw arrays.

    Returns:
        Evaluation summary containing means and standard errors.
    """

    # Convert score arrays before deriving the corresponding standard errors.
    sp_scores, xp_scores, sp_scores_raw, xp_scores_raw = score_result
    sp_score_list = _to_float_list(sp_scores)
    xp_score_list = _to_float_list(xp_scores)
    summary = EvalSummary(
        label=label,
        sp_scores=sp_score_list,
        xp_scores=xp_score_list,
        sp_score_sems=_score_sems_from_raws(sp_scores_raw, len(sp_score_list)),
        xp_score_sems=_score_sems_from_raws(xp_scores_raw, len(xp_score_list)),
    )
    return summary


def _print_completed_evaluation(summary, checkpoint_paths, config, theme, before):
    """Print elapsed time and the existing completed score report.

    Args:
        summary: Existing aggregate and per-policy evaluation summary.
        checkpoint_paths: Selected checkpoints in their existing sorted order.
        config: Normalized evaluation configuration for the selected checkpoint folder.
        theme: Existing terminal styles for evaluation output.
        before: Wall-clock timestamp recorded before evaluation began.
    """

    # Report completion before printing the summary with checkpoint and player labels.
    done_line = _format_eval_status(
        f"Done in {time.time() - before:.2f}s",
        theme=theme,
        success=True,
    )
    print(f"\n{done_line}", flush=True)
    print_summary(
        summary,
        checkpoint_paths=checkpoint_paths,
        num_agents=_eval_num_agents(config),
    )


def _run_loaded_folder_eval(
    folder,
    checkpoint_paths,
    config,
    actor_critic_params,
    model_seed,
    all_models,
    joint_policy_batch_size,
    render,
):
    """Evaluate loaded checkpoints and publish their existing report.

    Args:
        folder: Resolved local checkpoint folder.
        checkpoint_paths: Selected checkpoints in their existing sorted order.
        config: Normalized evaluation configuration for the selected checkpoint folder.
        actor_critic_params: Loaded checkpoint parameter trees in selected-file order.
        model_seed: Model Seed selector, or the existing all-models spelling.
        all_models: Whether every checkpoint should participate in self-play and cross-play.
        joint_policy_batch_size: Number of joint policies evaluated in each compiled batch.
        render: Whether to render one selected checkpoint and one resolved game.

    Returns:
        Single-item list containing the completed evaluation summary.
    """

    # Print setup before starting the timer, then evaluate and summarize the selected policies.
    print_eval_setup(
        folder,
        checkpoint_paths,
        config,
        model_seed=model_seed,
        all_models=all_models,
        render=render,
    )

    theme = _eval_theme()
    before = time.time()
    score_result = _evaluate_selected_checkpoints(
        config,
        checkpoint_paths,
        actor_critic_params,
        model_seed,
        joint_policy_batch_size,
        render,
        theme,
    )
    label = _summary_label(
        "all" if all_models else model_seed,
        checkpoint_paths,
        render=render,
    )
    summary = _make_folder_summary(label, score_result)
    _print_completed_evaluation(summary, checkpoint_paths, config, theme, before)

    return [summary]


def run_folder_eval(
    checkpoint_folder: str | Path,
    *,
    config_path: str | Path | None = None,
    model_seed: str | int | None = 0,
    all_models: bool = False,
    game_seed: int = 0,
    game_index: int = 0,
    num_games: int = 5000,
    joint_policy_batch_size: int = 1,
    render: bool = False,
) -> list[EvalSummary]:
    """Run folder-level self-play and cross-play evaluation.

    Args:
        checkpoint_folder: Folder containing checkpoint files and, by default,
            the saved training config.
        config_path: Optional config YAML to use instead of the folder config.
        model_seed: Checkpoint seed to evaluate in self-play only, or ``"all"``
            for full folder self-play and cross-play.
        all_models: Whether to evaluate every checkpoint in self-play and
            ordered cross-play.
        game_seed: Public Hanabi game seed to evaluate.
        game_index: Zero-based index into the seed sequence.
        num_games: Number of games to run per joint policy.
        joint_policy_batch_size: Number of joint policies to evaluate per JIT batch.
        render: Whether to render one selected checkpoint on one resolved seed.

    Returns:
        A one-item list containing the aggregate SP/XP summary.
    """

    # Validate game coordinates before loading configuration, selecting checkpoints, and evaluating them.
    first_game_seed = game_seed_from_run_coordinates(game_seed, game_index)
    validate_game_seed_range(first_game_seed, num_games)

    folder = Path(checkpoint_folder).expanduser().resolve()
    config = load_eval_config(folder, config_path)
    config["EVAL_GAME_SEED"] = int(game_seed)
    config["EVAL_GAME_INDEX"] = int(game_index)
    config["EVAL_NUM_GAMES"] = int(num_games)
    config["EVAL_JOINT_POLICY_BATCH_SIZE"] = int(joint_policy_batch_size)
    config["EVAL_RETURN_SCORE_RAWS"] = True

    checkpoint_paths = _selected_folder_checkpoints(
        folder, model_seed, all_models, render
    )
    actor_critic_params = load_actor_critic_params(checkpoint_paths)
    if config.get("VERIFIER_TYPE") == "h-group":
        config["CONVENTIONS_STR"] = ["HSM"]
    else:
        _, convention_labels = get_verifier(config)
        config["CONVENTIONS_STR"] = convention_labels

    return _run_loaded_folder_eval(
        folder,
        checkpoint_paths,
        config,
        actor_critic_params,
        model_seed,
        all_models,
        joint_policy_batch_size,
        render,
    )


def _remote_evaluation_inputs(args, repo_root):
    """Resolve the existing local and remote evaluation inputs.

    Args:
        args: Parsed evaluation command arguments.
        repo_root: Local repository root used to resolve command working directories.

    Returns:
        Remote host and root, selected checkpoints, configuration, and remote
        destination paths.
    """

    # Select local checkpoints and configuration before deriving their repository-relative destinations.
    remote = str(args.remote)
    remote_root = _remote_root(remote, args.remote_root)
    checkpoint_folder = Path(args.checkpoint_folder).expanduser().resolve()
    selected_checkpoints = select_checkpoint_paths(
        discover_checkpoint_paths(checkpoint_folder),
        _model_seed_selector(args),
    )
    config_path = resolve_required_config_path(checkpoint_folder, args.config)
    remote_checkpoint_folder = _remote_repo_path(
        remote_root,
        _relative_to_repo(checkpoint_folder, repo_root),
    )
    remote_config_path = _remote_repo_path(
        remote_root,
        _relative_to_repo(config_path, repo_root),
    )

    return (
        remote,
        remote_root,
        selected_checkpoints,
        config_path,
        remote_checkpoint_folder,
        remote_config_path,
    )


def _copy_remote_evaluation_inputs(
    remote,
    selected_checkpoints,
    config_path,
    remote_checkpoint_folder,
    remote_config_path,
    repo_root,
):
    """Run the existing directory and file-copy commands.

    Args:
        remote: Configured remote host name.
        selected_checkpoints: Checkpoint files selected for the existing copy commands.
        config_path: Optional explicit configuration path.
        remote_checkpoint_folder: Resolved checkpoint directory on the configured host.
        remote_config_path: Resolved configuration-file path on the configured host.
        repo_root: Local repository root used to resolve command working directories.

    Returns:
        First failed subprocess exit status, or zero when all copies succeed.
    """

    # Create destination directories before copying checkpoints and config, returning the first failure.
    print(
        _format_eval_status(f"preparing remote checkpoint folder on {remote}"),
        flush=True,
    )
    return_code = _run_streaming(
        build_remote_mkdir_command(
            remote,
            [remote_checkpoint_folder, str(PurePosixPath(remote_config_path).parent)],
        ),
        repo_root=repo_root,
    )
    if return_code != 0:
        return return_code

    print(
        _format_eval_status(
            f"copying {len(selected_checkpoints)} checkpoint file(s) to {remote}"
        ),
        flush=True,
    )
    return_code = _run_streaming(
        build_rsync_command(
            selected_checkpoints,
            remote=remote,
            remote_directory=remote_checkpoint_folder,
        ),
        repo_root=repo_root,
    )
    if return_code != 0:
        return return_code

    print(_format_eval_status(f"copying eval config to {remote}"), flush=True)
    return_code = _run_streaming(
        build_rsync_command(
            [config_path],
            remote=remote,
            remote_directory=str(PurePosixPath(remote_config_path).parent),
        ),
        repo_root=repo_root,
    )
    if return_code != 0:
        return return_code

    return 0


def run_remote_folder_eval(
    args: argparse.Namespace,
    *,
    repo_root: Path = REPO_ROOT,
) -> int:
    """Sync code/checkpoints, then run this eval CLI on a remote GPU host.

    Args:
        args: Parsed CLI arguments from :func:`parse_args`.
        repo_root: Local repository root. Tests pass a temporary root.

    Returns:
        The subprocess exit code from sync, copy, or remote execution.
    """

    # Resolve inputs before optional code sync, then copy selected files and launch the existing command.
    (
        remote,
        remote_root,
        selected_checkpoints,
        config_path,
        remote_checkpoint_folder,
        remote_config_path,
    ) = _remote_evaluation_inputs(args, repo_root)

    if not args.no_code_sync:
        print(_format_eval_status(f"syncing code to {remote}"), flush=True)
        return_code = _run_streaming(
            ["bash", "scripts/mutagen_sync.sh", remote],
            repo_root=repo_root,
        )
        if return_code != 0:
            return return_code

    return_code = _copy_remote_evaluation_inputs(
        remote,
        selected_checkpoints,
        config_path,
        remote_checkpoint_folder,
        remote_config_path,
        repo_root,
    )
    if return_code != 0:
        return return_code

    print(_format_eval_status(f"launching remote eval on {remote}"), flush=True)
    return _run_streaming(
        build_remote_eval_command(
            args,
            remote=remote,
            remote_root=remote_root,
            remote_checkpoint_folder=remote_checkpoint_folder,
            remote_config_path=remote_config_path,
            explicit_config=args.config is not None,
        ),
        repo_root=repo_root,
    )


def resolve_required_config_path(
    checkpoint_folder: Path,
    config_path: str | Path | None,
) -> Path:
    """Resolve the small YAML config that must be present for remote eval.

    Args:
        checkpoint_folder: Folder containing the saved checkpoint files and configuration.
        config_path: Optional explicit configuration path.

    Returns:
        Existing explicit or sidecar YAML path for the checkpoint folder.
    """

    # Prefer an explicit file before trying the standard saved sidecar names.
    if config_path is not None:
        path = Path(config_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Config file does not exist: {path}")
        return path

    for filename in ("config.yaml", "pipeline_config.yaml"):
        path = checkpoint_folder / filename
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Checkpoint folder must contain config.yaml or pipeline_config.yaml: "
        f"{checkpoint_folder}"
    )


def build_remote_mkdir_command(
    remote: str,
    remote_directories: Sequence[str],
) -> list[str]:
    """Build the SSH command that creates remote eval directories.

    Args:
        remote: Configured remote host name.
        remote_directories: Remote directories passed to the existing mkdir command builder.

    Returns:
        SSH argument list that creates the requested remote directories.
    """

    # Sort and deduplicate destinations before preserving the established shell quoting.
    quoted_directories = " ".join(
        _quote_remote_path(path) for path in sorted(set(remote_directories))
    )
    shell_script = f"mkdir -p {quoted_directories}"
    return ["ssh", remote, "bash", "-lc", shlex.quote(shell_script)]


def build_rsync_command(
    source_paths: Sequence[Path],
    *,
    remote: str,
    remote_directory: str,
) -> list[str]:
    """Build an rsync command for copying selected eval files to a remote dir.

    Args:
        source_paths: Local files passed to the existing rsync command builder.
        remote: Configured remote host name.
        remote_directory: Destination directory used by the existing rsync command.

    Returns:
        Rsync argument list that copies the supplied files to the destination.
    """

    # Keep the argument terminator and supplied file order before appending the remote destination.
    return [
        "rsync",
        "-av",
        "--",
        *(str(path) for path in source_paths),
        f"{remote}:{remote_directory.rstrip('/')}/",
    ]


def _remote_eval_arguments(
    args, remote_checkpoint_folder, remote_config_path, explicit_config
):
    """Construct the existing remote evaluator arguments.

    Args:
        args: Parsed evaluation command arguments.
        remote_checkpoint_folder: Resolved checkpoint directory on the configured host.
        remote_config_path: Resolved configuration-file path on the configured host.
        explicit_config: Whether the caller supplied an explicit configuration path.

    Returns:
        Ordered evaluator argument list.
    """

    # Add game controls before model selection, optional config, and rendering flags.
    eval_args = [
        remote_checkpoint_folder,
        "--game-seed",
        str(args.game_seed),
        "--game-index",
        str(args.game_index),
        "--num-games",
        str(args.num_games),
        "--joint-policy-batch-size",
        str(args.joint_policy_batch_size),
    ]
    if args.all:
        eval_args.append("--all")
    else:
        eval_args.extend(["--model-seed", str(args.model_seed)])
    if explicit_config:
        eval_args.extend(["--config", remote_config_path])
    if args.render:
        eval_args.append("--render")
    return eval_args


def build_remote_eval_command(
    args: argparse.Namespace,
    *,
    remote: str,
    remote_root: str,
    remote_checkpoint_folder: str,
    remote_config_path: str,
    explicit_config: bool,
) -> list[str]:
    """Build the SSH command that runs eval_folder.py on the remote host.

    Args:
        args: Parsed evaluation command arguments.
        remote: Configured remote host name.
        remote_root: Configured repository path on the remote host.
        remote_checkpoint_folder: Resolved checkpoint directory on the configured host.
        remote_config_path: Resolved configuration-file path on the configured host.
        explicit_config: Whether the caller supplied an explicit configuration path.

    Returns:
        SSH argument list that runs evaluation with the selected options.
    """

    # Keep evaluator arguments, cache settings, color policy, and device selection in their existing order.
    eval_args = _remote_eval_arguments(
        args, remote_checkpoint_folder, remote_config_path, explicit_config
    )
    remote_command = [
        "uv",
        "run",
        "--frozen",
        "python",
        "-u",
        "-m",
        "rl.evaluation.eval_folder",
        *eval_args,
    ]
    command_line = shlex.join(remote_command)
    remote_env = [
        f"JAX_COMPILATION_CACHE_DIR={REMOTE_JAX_COMPILATION_CACHE_DIR}",
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=-1",
    ]
    if _eval_color_enabled():
        remote_env.append("FORCE_COLOR=1")
    if args.gpu is not None:
        remote_env.append(f"CUDA_VISIBLE_DEVICES={shlex.quote(str(args.gpu))}")
    command_line = " ".join([*remote_env, command_line])
    shell_script = (
        f"cd {_quote_remote_path(remote_root)} && "
        f"{REMOTE_JAX_COMPILATION_CACHE_MKDIR} && "
        f"{command_line}"
    )
    return ["ssh", remote, "bash", "-lc", shlex.quote(shell_script)]


def main(argv: Sequence[str] | None = None) -> None:
    """Run the folder evaluator from the command line.

    Args:
        argv: Explicit command arguments, or None to use the process arguments.
    """

    # Use the remote branch only when selected; otherwise forward the same local options.
    args = parse_args(argv)
    if args.remote is not None:
        raise SystemExit(run_remote_folder_eval(args))

    run_folder_eval(
        args.checkpoint_folder,
        config_path=args.config,
        model_seed=args.model_seed,
        all_models=args.all,
        game_seed=args.game_seed,
        game_index=args.game_index,
        num_games=args.num_games,
        joint_policy_batch_size=args.joint_policy_batch_size,
        render=args.render,
    )


def _load_config_file(path: Path) -> dict[str, Any]:
    """Load the existing YAML or Hydra-composed evaluation mapping.

    Args:
        path: Path inspected or rendered by this helper.

    Returns:
        Loaded evaluation configuration mapping.
    """

    # Read YAML first and compose defaults only when the selected file declares them.
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Config YAML must parse to a mapping: {path}")
    if data.get("defaults"):
        with initialize_config_dir(version_base=None, config_dir=str(path.parent)):
            cfg = compose(config_name=path.stem)
        data = OmegaConf.to_container(cfg, resolve=True)
        if not isinstance(data, dict):
            raise ValueError(f"Composed config must be a mapping: {path}")
    return dict(data)


def _normalize_eval_config(config: dict[str, Any]) -> None:
    """Normalize the existing legacy convention-mask spellings.

    Args:
        config: Normalized evaluation configuration for the selected checkpoint folder.
    """

    # Retain empty conventions and expand only the established disabled or singleton mask forms.
    num_conventions = len(config.get("CONVENTIONS", []))
    if num_conventions == 0:
        return

    for key in ("CONV_PI_INJECTION", "CONV_ACTION_LOSS_MASKS"):
        value = config.get(key, False)
        if value is False:
            config[key] = ["None"] * num_conventions
        elif isinstance(value, list) and len(value) == 1 and num_conventions > 1:
            config[key] = value * num_conventions


def _model_seed_selector(args: argparse.Namespace) -> str | int | None:
    """Return the existing all-model or Model Seed selector.

    Args:
        args: Parsed evaluation command arguments.

    Returns:
        The existing all-model or Model Seed selector.
    """

    # Give the explicit all-model flag precedence over the requested seed.
    return "all" if args.all else args.model_seed


def _checkpoint_matches_model_seed(path: Path, seed: int) -> bool:
    """Apply the folder evaluator’s existing bounded seed-token matcher.

    Args:
        path: Path inspected or rendered by this helper.
        seed: Model Seed matched by the folder evaluator’s existing filename rule.

    Returns:
        Whether the checkpoint stem contains the requested bounded seed token.
    """

    # Keep this broader token rule distinct from inference’s suffix-only filename rule.
    return (
        re.search(
            rf"(?i)(?:^|[^a-z0-9])seed_?{seed}(?=$|[^a-z0-9])",
            path.stem,
        )
        is not None
    )


def _summary_label(
    model_seed: str | int | None,
    checkpoint_paths: Sequence[Path],
    *,
    render: bool,
) -> str:
    """Select the existing rendered or aggregate checkpoint label.

    Args:
        model_seed: Model Seed selector, or the existing all-models spelling.
        checkpoint_paths: Selected checkpoints in their existing sorted order.
        render: Whether to render one selected checkpoint and one resolved game.

    Returns:
        Label for the selected model or aggregate summary.
    """

    # Preserve all-model labels and derive a filename seed only for an unspecified rendered selection.
    if not render:
        return "All" if _is_all_model_seed(model_seed) else f"Seed {int(model_seed)}"
    if not _is_all_model_seed(model_seed):
        return f"Seed {int(model_seed)}"
    seed = _checkpoint_model_seed(checkpoint_paths[0])
    return f"Seed {seed}" if seed is not None else checkpoint_paths[0].stem


def _remote_root(remote: str, remote_root: str | None) -> str:
    """Resolve the existing explicit or configured remote repository root.

    Args:
        remote: Configured remote host name.
        remote_root: Configured repository path on the remote host.

    Returns:
        Remote repository root without a trailing slash.
    """

    # Prefer the caller’s root before reading the selected host’s configured default.
    if remote_root is not None:
        return remote_root.rstrip("/")
    return REMOTE_ROOTS[remote].rstrip("/")


def _relative_to_repo(path: Path, repo_root: Path) -> PurePosixPath:
    """Resolve a path within the existing local repository boundary.

    Args:
        path: Path inspected or rendered by this helper.
        repo_root: Local repository root used to resolve command working directories.

    Returns:
        POSIX path relative to the local repository.
    """

    # Normalize both paths before requiring the input to remain repository-relative.
    resolved_repo_root = repo_root.expanduser().resolve()
    try:
        relative_path = path.resolve().relative_to(resolved_repo_root)
    except ValueError as exc:
        raise ValueError(
            "Remote eval only supports checkpoint/config paths inside the "
            f"repository root: {resolved_repo_root}"
        ) from exc
    return PurePosixPath(relative_path.as_posix())


def _remote_repo_path(remote_root: str, relative_path: PurePosixPath) -> str:
    """Append a repository-relative path to the existing remote root.

    Args:
        remote_root: Configured repository path on the remote host.
        relative_path: Repository-relative path to append to the remote root.

    Returns:
        Remote repository path for the supplied relative path.
    """

    # Join the established POSIX components without expanding the remote home marker.
    return f"{remote_root.rstrip('/')}/{relative_path.as_posix()}"


def _quote_remote_path(path: str) -> str:
    """Preserve the existing remote-home-aware shell quoting.

    Args:
        path: Path inspected or rendered by this helper.

    Returns:
        Shell-quoted remote path preserving home-directory expansion.
    """

    # Keep home expansion usable while quoting the remaining path text.
    if path == "~":
        return "$HOME"
    if path.startswith("~/"):
        return "$HOME/" + shlex.quote(path[2:])
    return shlex.quote(path)


def _run_streaming(command: Sequence[str], *, repo_root: Path) -> int:
    """Run an existing command with its repository working directory.

    Args:
        command: Already constructed subprocess argument sequence.
        repo_root: Local repository root used to resolve command working directories.

    Returns:
        Subprocess exit status.
    """

    # Preserve streamed output and return the subprocess status unchanged.
    completed = subprocess.run(list(command), cwd=repo_root)
    return int(completed.returncode)


if __name__ == "__main__":
    main()
