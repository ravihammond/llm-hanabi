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
from flax.traverse_util import unflatten_dict
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from safetensors.flax import load_file

from llm_hanabi.game_seed import (
    game_seed_from_run_coordinates,
    validate_game_seed_range,
)

OBL_TRAIN_DIR = Path(__file__).resolve().parent
if str(OBL_TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(OBL_TRAIN_DIR))

from conventions.utils import get_convention_runtime, get_verifier  # noqa: E402
from eval_inference import _apply_eval_derived_flags, load_saved_config  # noqa: E402
from utils import (  # noqa: E402
    format_render_action,
    get_cross_play_scores,
    render_self_play_game,
)

REPO_ROOT = OBL_TRAIN_DIR.parents[2]
REMOTE_ROOTS = {
    "arrakis": "~/Documents/research/hanabi/llm-hanabi",
}
REMOTE_JAX_COMPILATION_CACHE_DIR = "$HOME/.cache/jax/llm-hanabi"
REMOTE_JAX_COMPILATION_CACHE_MKDIR = "mkdir -p $HOME/.cache/jax/llm-hanabi"


class _EvalTheme:
    codes = {
        "reset": "\033[0m",
        "bold": "\033[1m",
        "dim": "\033[2m",
        "blue": "\033[34m",
        "green": "\033[32m",
    }

    def __init__(self, *, enabled: bool) -> None:
        self.enabled = enabled

    def style(self, text: Any, *styles: str) -> str:
        text = str(text)
        if not self.enabled or not styles:
            return text
        prefix = "".join(self.codes[style] for style in styles if style in self.codes)
        return f"{prefix}{text}{self.codes['reset']}" if prefix else text

    def section(self, text: Any) -> str:
        return self.style(text, "bold", "blue")

    def label(self, text: Any) -> str:
        return self.style(text, "dim")

    def score(self, text: Any) -> str:
        return self.style(text, "bold", "green")

    def success(self, text: Any) -> str:
        return self.style(text, "bold", "green")


@dataclass(frozen=True)
class EvalSummary:
    """Scores for one folder-level SP/XP eval pass."""

    label: str
    sp_scores: list[float]
    xp_scores: list[float]
    sp_score_sems: list[float] | None = None
    xp_score_sems: list[float] | None = None
    hsm_performance: dict[str, Any] | None = None

    @property
    def average_sp(self) -> float:
        """Return the mean self-play score across loaded checkpoints."""

        return float(np.mean(self.sp_scores))

    @property
    def average_xp(self) -> float:
        """Return the mean cross-play score across ordered checkpoint pairs."""

        return float(np.mean(self.xp_scores)) if self.xp_scores else float("nan")

    @property
    def average_sp_sem(self) -> float:
        """Return the standard error across self-play joint-policy means."""

        return _sem(self.sp_scores)

    @property
    def average_xp_sem(self) -> float:
        """Return the standard error across cross-play joint-policy means."""

        return _sem(self.xp_scores)

    @property
    def min_sp(self) -> float:
        """Return the lowest self-play score across loaded checkpoints."""

        return float(np.min(self.sp_scores))

    @property
    def max_sp(self) -> float:
        """Return the highest self-play score across loaded checkpoints."""

        return float(np.max(self.sp_scores))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for checkpoint-folder evaluation."""

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate all ActorCritic checkpoints in a folder in self-play and "
            "cross-play using the same get_cross_play_scores path as eval.py."
        )
    )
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
    parser.add_argument(
        "--hsm-performance",
        action="store_true",
        help=(
            "Accumulate same-run selected-action HSM performance without "
            "changing policy actions or running full diagnostics."
        ),
    )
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
    """Return sorted safetensors checkpoints from a folder."""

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
    """Load ActorCritic params from safetensors checkpoint files."""

    return [unflatten_dict(load_file(str(path)), sep=",") for path in checkpoint_paths]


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
    hsm_performance: bool = False,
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
        hsm_performance: Whether to retain same-run selected-action HSM work.

    Returns:
        A one-item list containing the aggregate SP/XP summary.
    """

    first_game_seed = game_seed_from_run_coordinates(game_seed, game_index)
    validate_game_seed_range(first_game_seed, num_games)

    folder = Path(checkpoint_folder).expanduser().resolve()
    config = load_eval_config(folder, config_path)
    config["EVAL_GAME_SEED"] = int(game_seed)
    config["EVAL_GAME_INDEX"] = int(game_index)
    config["EVAL_NUM_GAMES"] = int(num_games)
    config["EVAL_JOINT_POLICY_BATCH_SIZE"] = int(joint_policy_batch_size)
    config["EVAL_RETURN_SCORE_RAWS"] = True
    config["HSM_EVAL_PERFORMANCE"] = bool(hsm_performance)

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
    actor_critic_params = load_actor_critic_params(checkpoint_paths)
    if config.get("VERIFIER_TYPE") == "h-group":
        convention_runtime = get_convention_runtime(config)
        config["CONVENTIONS_STR"] = list(convention_runtime.labels)
    else:
        _, convention_labels = get_verifier(config)
        config["CONVENTIONS_STR"] = convention_labels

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
    hsm_performance_result = None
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
        hsm_performance_result = _extract_hsm_performance(eval_result)
    label = _summary_label(
        "all" if all_models else model_seed,
        checkpoint_paths,
        render=render,
    )
    sp_score_list = _to_float_list(sp_scores)
    xp_score_list = _to_float_list(xp_scores)
    summary = EvalSummary(
        label=label,
        sp_scores=sp_score_list,
        xp_scores=xp_score_list,
        sp_score_sems=_score_sems_from_raws(sp_scores_raw, len(sp_score_list)),
        xp_score_sems=_score_sems_from_raws(xp_scores_raw, len(xp_score_list)),
        hsm_performance=hsm_performance_result,
    )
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

    return [summary]


def print_summary(
    summary: EvalSummary,
    *,
    checkpoint_paths: Sequence[Path] | None = None,
    num_agents: int = 2,
    theme: _EvalTheme | None = None,
) -> None:
    """Print aggregate and per-policy eval scores."""

    theme = _eval_theme() if theme is None else theme
    checkpoint_labels = _checkpoint_labels(checkpoint_paths)
    print(f"\n{theme.section(f'Results ({summary.label})')}")
    print(
        f"  {theme.label('SP:')} avg "
        f"{theme.score(_format_score_with_sem(summary.average_sp, summary.average_sp_sem))} | "
        f"min {theme.score(_format_score(summary.min_sp))} | "
        f"max {theme.score(_format_score(summary.max_sp))}"
    )
    sp_sems = _summary_sems(summary.sp_scores, summary.sp_score_sems)
    if len(checkpoint_labels) == len(summary.sp_scores):
        for label, score, sem in zip(checkpoint_labels, summary.sp_scores, sp_sems):
            print(
                f"    {theme.label(f'{label:<7}')} "
                f"{theme.score(_format_score_with_sem(score, sem))}"
            )
    else:
        print(
            f"    {theme.label('scores:')} "
            f"{theme.score(_format_score_list_with_sems(summary.sp_scores, sp_sems))}"
        )

    if summary.xp_scores:
        print(
            f"  {theme.label('XP:')} avg "
            f"{theme.score(_format_score_with_sem(summary.average_xp, summary.average_xp_sem))}"
        )
        xp_labels = _xp_policy_labels(checkpoint_labels, num_agents)
        xp_sems = _summary_sems(summary.xp_scores, summary.xp_score_sems)
        if len(xp_labels) == len(summary.xp_scores):
            for label, score, sem in zip(xp_labels, summary.xp_scores, xp_sems):
                print(
                    f"    {theme.label(f'{label:<17}')} "
                    f"{theme.score(_format_score_with_sem(score, sem))}"
                )
        else:
            print(
                f"    {theme.label('scores:')} "
                f"{theme.score(_format_score_list_with_sems(summary.xp_scores, xp_sems))}"
            )


def print_eval_setup(
    folder: Path,
    checkpoint_paths: Sequence[Path],
    config: dict[str, Any],
    *,
    model_seed: str | int | None,
    all_models: bool,
    render: bool,
) -> None:
    """Print the eval setup as a compact report."""

    theme = _eval_theme()
    backend, devices, visible_devices = _jax_backend_summary()
    num_checkpoints = len(checkpoint_paths)
    num_agents = _eval_num_agents(config)
    sp_count = num_checkpoints
    xp_count = len(list(itertools.permutations(range(num_checkpoints), num_agents)))
    first_seed = int(config["EVAL_GAME_SEED"]) + int(config["EVAL_GAME_INDEX"])
    num_games = int(config["EVAL_NUM_GAMES"])
    last_seed = first_seed + max(num_games - 1, 0)
    conventions = ", ".join(config.get("CONVENTIONS_STR", [])) or "<none>"

    print(theme.section("[eval-folder] Setup"), flush=True)
    print(f"  {theme.label('Folder:')} {folder}", flush=True)
    print(
        f"  {theme.label('Backend:')} {backend} | "
        f"{theme.label('devices:')} {devices} | "
        f"{theme.label('CUDA_VISIBLE_DEVICES=')}{visible_devices}",
        flush=True,
    )
    print(
        f"  {theme.label('Mode:')} {_model_selection_label(model_seed, all_models)}",
        flush=True,
    )
    print(f"  {theme.label(f'Checkpoints ({num_checkpoints}):')}", flush=True)
    for path in checkpoint_paths:
        print(
            f"    {theme.label(f'{_checkpoint_display_label(path):<7}')} "
            f"{path.name}",
            flush=True,
        )
    if render:
        print(
            f"  {theme.label('Game seed:')} {first_seed} "
            f"(base {config['EVAL_GAME_SEED']}, index {config['EVAL_GAME_INDEX']})",
            flush=True,
        )
    else:
        print(
            f"  {theme.label('Game seeds:')} {first_seed}..{last_seed} "
            f"(base {config['EVAL_GAME_SEED']}, index {config['EVAL_GAME_INDEX']}, "
            f"games {num_games})",
            flush=True,
        )
    print(
        f"  {theme.label('Policies:')} {sp_count + xp_count} total "
        f"(SP {sp_count}, XP {xp_count})",
        flush=True,
    )
    print(
        f"  {theme.label('Policy batch size:')} "
        f"{int(config.get('EVAL_JOINT_POLICY_BATCH_SIZE', 1))}",
        flush=True,
    )
    print(
        f"  {theme.label('Verifier:')} {config.get('VERIFIER_TYPE', '<unset>')} | "
        f"{theme.label('Conventions:')} {conventions}",
        flush=True,
    )


def print_jax_backend_summary() -> None:
    """Print the active JAX backend and visible devices for eval output."""

    theme = _eval_theme()
    backend, devices, visible_devices = _jax_backend_summary()
    print(f"{theme.label('JAX backend:')} {backend}", flush=True)
    print(f"{theme.label('JAX devices:')} {devices}", flush=True)
    print(f"{theme.label('CUDA_VISIBLE_DEVICES:')} {visible_devices}", flush=True)


def _jax_backend_summary() -> tuple[str, str, str]:
    """Return the active JAX backend, devices, and CUDA visibility."""

    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    try:
        backend = jax.default_backend()
        devices = ", ".join(str(device) for device in jax.devices())
    except Exception as exc:  # pragma: no cover - defensive runtime diagnostic
        return f"unavailable ({exc})", "<unavailable>", visible_devices

    return backend, devices, visible_devices


def _eval_color_enabled() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return sys.stdout.isatty()


def _eval_theme() -> _EvalTheme:
    return _EvalTheme(enabled=_eval_color_enabled())


def _format_eval_status(
    message: str,
    *,
    theme: _EvalTheme | None = None,
    success: bool = False,
) -> str:
    theme = _eval_theme() if theme is None else theme
    message_text = theme.success(message) if success else message
    return f"{theme.section('[eval-folder]')} {message_text}"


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

    if not args.no_code_sync:
        print(_format_eval_status(f"syncing code to {remote}"), flush=True)
        return_code = _run_streaming(
            ["bash", "scripts/mutagen_sync.sh", remote],
            repo_root=repo_root,
        )
        if return_code != 0:
            return return_code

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
    """Resolve the small YAML config that must be present for remote eval."""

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
    """Build the SSH command that creates remote eval directories."""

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
    """Build an rsync command for copying selected eval files to a remote dir."""

    return [
        "rsync",
        "-av",
        "--",
        *(str(path) for path in source_paths),
        f"{remote}:{remote_directory.rstrip('/')}/",
    ]


def build_remote_eval_command(
    args: argparse.Namespace,
    *,
    remote: str,
    remote_root: str,
    remote_checkpoint_folder: str,
    remote_config_path: str,
    explicit_config: bool,
) -> list[str]:
    """Build the SSH command that runs eval_folder.py on the remote host."""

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
    if args.hsm_performance:
        eval_args.append("--hsm-performance")

    remote_command = [
        "uv",
        "run",
        "--frozen",
        "python",
        "-u",
        "src/obl/obl_train/eval_folder.py",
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
    """Run the folder evaluator from the command line."""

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
        hsm_performance=args.hsm_performance,
    )


def _load_config_file(path: Path) -> dict[str, Any]:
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
    num_conventions = len(config.get("CONVENTIONS", []))
    if num_conventions == 0:
        return

    for key in ("CONV_PI_INJECTION", "CONV_ACTION_LOSS_MASKS"):
        value = config.get(key, False)
        if value is False:
            config[key] = ["None"] * num_conventions
        elif isinstance(value, list) and len(value) == 1 and num_conventions > 1:
            config[key] = value * num_conventions


def _to_float_list(values: Any) -> list[float]:
    return [float(value) for value in np.asarray(jax.device_get(values)).reshape(-1)]


def _extract_score_raws(result: Sequence[Any]) -> tuple[Any | None, Any | None]:
    score_result = (
        result[:-1]
        if result and isinstance(result[-1], dict) and "hsm_performance" in result[-1]
        else result
    )
    if len(score_result) >= 10:
        return score_result[-2], score_result[-1]
    if len(score_result) >= 9:
        return score_result[-1], None
    return None, None


def _extract_hsm_performance(result: Sequence[Any]) -> dict[str, Any] | None:
    """Return the tagged structured HSM artifact when evaluation opted in."""

    if (
        result
        and isinstance(result[-1], dict)
        and isinstance(result[-1].get("hsm_performance"), dict)
    ):
        return result[-1]["hsm_performance"]
    return None


def _score_sems_from_raws(
    raw_scores: Any | None, expected_count: int
) -> list[float] | None:
    if raw_scores is None:
        return None
    scores = np.asarray(jax.device_get(raw_scores), dtype=float)
    if expected_count == 0:
        return []
    if scores.ndim == 1:
        scores = scores.reshape(expected_count, -1)
    if scores.shape[0] != expected_count:
        return None
    return [_sem(row) for row in scores]


def _summary_sems(scores: Sequence[float], sems: Sequence[float] | None) -> list[float]:
    if sems is None or len(sems) != len(scores):
        return [0.0 for _score in scores]
    return [float(sem) for sem in sems]


def _sem(values: Sequence[float]) -> float:
    values_array = np.asarray(values, dtype=float).reshape(-1)
    if values_array.size <= 1:
        return 0.0
    return float(np.std(values_array, ddof=1) / np.sqrt(values_array.size))


def _eval_num_agents(config: dict[str, Any]) -> int:
    env_kwargs = config.get("ENV_KWARGS", {})
    if isinstance(env_kwargs, dict):
        return int(env_kwargs.get("num_agents", 2))
    return 2


def _model_selection_label(model_seed: str | int | None, all_models: bool) -> str:
    if all_models or _is_all_model_seed(model_seed):
        return "all checkpoints"
    return f"seed {model_seed}"


def _checkpoint_display_label(path: Path) -> str:
    seed = _checkpoint_model_seed(path)
    return f"seed {seed}" if seed is not None else path.stem


def _checkpoint_labels(checkpoint_paths: Sequence[Path] | None) -> list[str]:
    if checkpoint_paths is None:
        return []
    return [_checkpoint_display_label(path) for path in checkpoint_paths]


def _xp_policy_labels(checkpoint_labels: Sequence[str], num_agents: int) -> list[str]:
    return [
        " -> ".join(policy_labels)
        for policy_labels in itertools.permutations(checkpoint_labels, num_agents)
    ]


def _format_score(value: float) -> str:
    return f"{float(value):.4f}"


def _format_score_with_sem(mean: float, sem: float) -> str:
    return f"{_format_score(mean)} ± {_format_score(sem)}"


def _format_score_list_with_sems(
    values: Sequence[float],
    sems: Sequence[float],
) -> str:
    return (
        "["
        + ", ".join(
            _format_score_with_sem(value, sem) for value, sem in zip(values, sems)
        )
        + "]"
    )


def _is_all_model_seed(model_seed: str | int | None) -> bool:
    return model_seed is None or str(model_seed).strip().lower() == "all"


def _model_seed_selector(args: argparse.Namespace) -> str | int | None:
    return "all" if args.all else args.model_seed


def _checkpoint_matches_model_seed(path: Path, seed: int) -> bool:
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
    if not render:
        return "All" if _is_all_model_seed(model_seed) else f"Seed {int(model_seed)}"
    if not _is_all_model_seed(model_seed):
        return f"Seed {int(model_seed)}"
    seed = _checkpoint_model_seed(checkpoint_paths[0])
    return f"Seed {seed}" if seed is not None else checkpoint_paths[0].stem


def _checkpoint_model_seed(path: Path) -> int | None:
    match = re.search(r"(?i)(?:^|[^a-z0-9])seed_?(\d+)(?=$|[^a-z0-9])", path.stem)
    return int(match.group(1)) if match else None


def _remote_root(remote: str, remote_root: str | None) -> str:
    if remote_root is not None:
        return remote_root.rstrip("/")
    return REMOTE_ROOTS[remote].rstrip("/")


def _relative_to_repo(path: Path, repo_root: Path) -> PurePosixPath:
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
    return f"{remote_root.rstrip('/')}/{relative_path.as_posix()}"


def _quote_remote_path(path: str) -> str:
    if path == "~":
        return "$HOME"
    if path.startswith("~/"):
        return "$HOME/" + shlex.quote(path[2:])
    return shlex.quote(path)


def _run_streaming(command: Sequence[str], *, repo_root: Path) -> int:
    completed = subprocess.run(list(command), cwd=repo_root)
    return int(completed.returncode)


if __name__ == "__main__":
    main()
