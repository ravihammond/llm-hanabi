"""Format the existing checkpoint-folder setup, progress, and score reports."""

import itertools
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import jax
import numpy as np

from rl.metrics.selection import evaluation_game_count


class _EvalTheme:
    codes = {
        "reset": "\033[0m",
        "bold": "\033[1m",
        "dim": "\033[2m",
        "blue": "\033[34m",
        "green": "\033[32m",
    }

    def __init__(self, *, enabled: bool) -> None:
        """Set whether the evaluation theme emits terminal styles.

        Args:
            enabled: Whether terminal emphasis and color codes are enabled.
        """

        # Store the explicit color preference for subsequent formatting.
        self.enabled = enabled

    def style(self, text: Any, *styles: str) -> str:
        """Apply the existing recognized terminal style codes.

        Args:
            text: Text to format with the selected evaluation style.
            *styles: Recognized style names applied in caller order.

        Returns:
            Text with recognized styles applied when terminal styling is enabled.
        """

        # Convert text first and wrap enabled styles with the existing reset code.
        text = str(text)
        if not self.enabled or not styles:
            return text
        prefix = "".join(self.codes[style] for style in styles if style in self.codes)
        return f"{prefix}{text}{self.codes['reset']}" if prefix else text

    def section(self, text: Any) -> str:
        """Style an evaluation section heading.

        Args:
            text: Text to format with the selected evaluation style.

        Returns:
            Section heading with the configured terminal emphasis.
        """

        # Use the established bold blue section style.
        return self.style(text, "bold", "blue")

    def label(self, text: Any) -> str:
        """Style a secondary evaluation label.

        Args:
            text: Text to format with the selected evaluation style.

        Returns:
            Secondary label with the configured terminal emphasis.
        """

        # Use the established dim label style.
        return self.style(text, "dim")

    def score(self, text: Any) -> str:
        """Style an evaluation score.

        Args:
            text: Text to format with the selected evaluation style.

        Returns:
            Score text with the configured terminal emphasis.
        """

        # Use the established bold green score style.
        return self.style(text, "bold", "green")

    def success(self, text: Any) -> str:
        """Style a successful evaluation status.

        Args:
            text: Text to format with the selected evaluation style.

        Returns:
            Completion text with the configured terminal emphasis.
        """

        # Use the established bold green completion style.
        return self.style(text, "bold", "green")


@dataclass(frozen=True)
class EvalSummary:
    """Scores for one folder-level self-play and cross-play evaluation pass.

    Attributes:
        label: Human-readable checkpoint selection label.
        sp_scores: Mean self-play score for each evaluated policy.
        xp_scores: Mean score for each ordered cross-play policy tuple.
        sp_score_sems: Optional per-policy self-play standard errors.
        xp_score_sems: Optional per-tuple cross-play standard errors.
    """

    label: str
    sp_scores: list[float]
    xp_scores: list[float]
    sp_score_sems: list[float] | None = None
    xp_score_sems: list[float] | None = None

    @property
    def average_sp(self) -> float:
        """Return the mean self-play score across loaded checkpoints.

        Returns:
            Mean of the stored self-play policy scores.
        """

        # Average the stored self-play values without changing their weighting.
        return float(np.mean(self.sp_scores))

    @property
    def average_xp(self) -> float:
        """Return the mean cross-play score across ordered checkpoint pairs.

        Returns:
            Mean of the stored cross-play policy scores, or NaN when none exist.
        """

        # Keep the NaN result for an empty cross-play selection.
        return float(np.mean(self.xp_scores)) if self.xp_scores else float("nan")

    @property
    def average_sp_sem(self) -> float:
        """Return the standard error across self-play joint-policy means.

        Returns:
            Standard error computed from the stored self-play policy means.
        """

        # Pass the stored self-play means to the original standard-error calculation.
        return _sem(self.sp_scores)

    @property
    def average_xp_sem(self) -> float:
        """Return the standard error across cross-play joint-policy means.

        Returns:
            Standard error computed from the stored cross-play policy means.
        """

        # Pass the stored cross-play means to the original standard-error calculation.
        return _sem(self.xp_scores)

    @property
    def min_sp(self) -> float:
        """Return the lowest self-play score across loaded checkpoints.

        Returns:
            Lowest stored self-play policy mean.
        """

        # Select the minimum from the stored self-play means.
        return float(np.min(self.sp_scores))

    @property
    def max_sp(self) -> float:
        """Return the highest self-play score across loaded checkpoints.

        Returns:
            Highest stored self-play policy mean.
        """

        # Select the maximum from the stored self-play means.
        return float(np.max(self.sp_scores))


def print_summary(
    summary: EvalSummary,
    *,
    checkpoint_paths: Sequence[Path] | None = None,
    num_agents: int = 2,
    theme: _EvalTheme | None = None,
) -> None:
    """Print aggregate and per-policy eval scores.

    Args:
        summary: Existing aggregate and per-policy evaluation summary.
        checkpoint_paths: Selected checkpoints in their existing sorted order.
        num_agents: Number of players in each evaluated joint policy.
        theme: Existing terminal styles for evaluation output.
    """

    # Report self-play first, then available cross-play scores with their existing labels and errors.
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


def _print_game_setup(
    theme,
    config,
    render,
    first_seed,
    last_seed,
    num_games,
    sp_count,
    xp_count,
    conventions,
):
    """Print the existing game range, policy counts, and convention setup.

    Args:
        theme: Existing terminal styles for evaluation output.
        config: Normalized evaluation configuration for the selected checkpoint folder.
        render: Whether to render one selected checkpoint and one resolved game.
        first_seed: First concrete Game Seed selected for evaluation.
        last_seed: Last concrete Game Seed selected for evaluation.
        num_games: Number of games evaluated for each joint policy.
        sp_count: Number of self-play joint policies.
        xp_count: Number of ordered cross-play joint policies.
        conventions: Existing display string for the configured convention names.
    """

    # Distinguish single-game rendering from the seed range before reporting policy and verifier settings.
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


def print_eval_setup(
    folder: Path,
    checkpoint_paths: Sequence[Path],
    config: dict[str, Any],
    *,
    model_seed: str | int | None,
    all_models: bool,
    render: bool,
) -> None:
    """Print the eval setup as a compact report.

    Args:
        folder: Resolved local checkpoint folder.
        checkpoint_paths: Selected checkpoints in their existing sorted order.
        config: Normalized evaluation configuration for the selected checkpoint folder.
        model_seed: Model Seed selector, or the existing all-models spelling.
        all_models: Whether every checkpoint should participate in self-play and cross-play.
        render: Whether to render one selected checkpoint and one resolved game.
    """

    # Calculate the original counts before reporting the folder, backend, checkpoint selection, and game setup.
    theme = _eval_theme()
    backend, devices, visible_devices = _jax_backend_summary()
    num_checkpoints = len(checkpoint_paths)
    num_agents = _eval_num_agents(config)
    sp_count = num_checkpoints
    xp_count = math.perm(num_checkpoints, num_agents)
    first_seed = int(config["EVAL_GAME_SEED"]) + int(config["EVAL_GAME_INDEX"])
    num_games = int(evaluation_game_count(config))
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
    _print_game_setup(
        theme,
        config,
        render,
        first_seed,
        last_seed,
        num_games,
        sp_count,
        xp_count,
        conventions,
    )


def print_jax_backend_summary() -> None:
    """Print the active JAX backend and visible devices for eval output."""

    # Read the backend summary once before printing its established diagnostic labels.
    theme = _eval_theme()
    backend, devices, visible_devices = _jax_backend_summary()
    print(f"{theme.label('JAX backend:')} {backend}", flush=True)
    print(f"{theme.label('JAX devices:')} {devices}", flush=True)
    print(f"{theme.label('CUDA_VISIBLE_DEVICES:')} {visible_devices}", flush=True)


def _jax_backend_summary() -> tuple[str, str, str]:
    """Return the active JAX backend, devices, and CUDA visibility.

    Returns:
        Backend label, device description, and CUDA visibility string.
    """

    # Keep the configured visibility value even when backend discovery raises an error.
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    try:
        backend = jax.default_backend()
        devices = ", ".join(str(device) for device in jax.devices())
    except Exception as exc:  # pragma: no cover - defensive runtime diagnostic
        return f"unavailable ({exc})", "<unavailable>", visible_devices

    return backend, devices, visible_devices


def _eval_color_enabled() -> bool:
    """Resolve the existing terminal-color preference.

    Returns:
        Whether evaluation output should use terminal colours.
    """

    # Honor explicit no-color before forced color and terminal detection.
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return sys.stdout.isatty()


def _eval_theme() -> _EvalTheme:
    """Create the existing evaluation terminal theme.

    Returns:
        Evaluation theme with the resolved colour preference.
    """

    # Pass the current color preference into the shared report theme.
    return _EvalTheme(enabled=_eval_color_enabled())


def _format_eval_status(
    message: str,
    *,
    theme: _EvalTheme | None = None,
    success: bool = False,
) -> str:
    """Format the existing evaluation status prefix and message.

    Args:
        message: Status text shown after the evaluation prefix.
        theme: Existing terminal styles for evaluation output.
        success: Whether to apply the established success emphasis.

    Returns:
        Formatted evaluation prefix and status message.
    """

    # Choose the supplied or current theme before optionally emphasizing success.
    theme = _eval_theme() if theme is None else theme
    message_text = theme.success(message) if success else message
    return f"{theme.section('[eval-folder]')} {message_text}"


def _to_float_list(values: Any) -> list[float]:
    """Convert score arrays into the existing flat host-float list.

    Args:
        values: Score values to convert, summarize, or format.

    Returns:
        Flattened list of host floating-point scores.
    """

    # Fetch device values before flattening and converting each score.
    return [float(value) for value in np.asarray(jax.device_get(values)).reshape(-1)]


def _extract_score_raws(result: Sequence[Any]) -> tuple[Any | None, Any | None]:
    """Extract optional raw self-play and cross-play scores from eval output.

    Legacy evaluation tuples contain eight aggregate fields followed by raw
    self-play scores and, when cross-play is present, raw cross-play scores.

    Args:
        result: Existing evaluation result tuple with optional raw-score fields.

    Returns:
        Optional raw self-play and cross-play scores.
    """

    # Current folder evaluations name their samples explicitly.
    if hasattr(result, "self_play_raw"):
        return result.self_play_raw, result.cross_play_raw
    # Preserve the ten-field and nine-field layouts before accepting summaries without raw scores.
    if len(result) >= 10:
        return result[-2], result[-1]
    if len(result) >= 9:
        return result[-1], None
    return None, None


def _score_sems_from_raws(
    raw_scores: Any | None, expected_count: int
) -> list[float] | None:
    """Compute per-policy standard errors from the existing raw-score layout.

    Args:
        raw_scores: Optional per-policy, per-game score arrays.
        expected_count: Number of score entries expected in the returned summary.

    Returns:
        Per-policy standard errors, an empty list for empty scores, or None for
        unavailable data.
    """

    # Preserve missing or empty outputs before checking shape and summarizing each policy row.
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
    """Normalize optional standard errors for the existing report.

    Args:
        scores: Per-policy mean scores in their existing output order.
        sems: Optional or corresponding standard errors in score order.

    Returns:
        Floating-point standard errors, using zeros when none were supplied.
    """

    # Use zero errors when missing or mismatched, otherwise retain each supplied value.
    if sems is None or len(sems) != len(scores):
        return [0.0 for _score in scores]
    return [float(sem) for sem in sems]


def _sem(values: Sequence[float]) -> float:
    """Compute the existing sample standard error.

    Args:
        values: Score values to convert, summarize, or format.

    Returns:
        Sample standard error, or zero when fewer than two values exist.
    """

    # Return zero for fewer than two values before applying the original sample-deviation formula.
    values_array = np.asarray(values, dtype=float).reshape(-1)
    if values_array.size <= 1:
        return 0.0
    return float(np.std(values_array, ddof=1) / np.sqrt(values_array.size))


def _eval_num_agents(config: dict[str, Any]) -> int:
    """Read the existing evaluation player-count default.

    Args:
        config: Normalized evaluation configuration for the selected checkpoint folder.

    Returns:
        Configured player count, defaulting to two.
    """

    # Use configured environment kwargs when they form a mapping, otherwise keep two players.
    env_kwargs = config.get("ENV_KWARGS", {})
    if isinstance(env_kwargs, dict):
        return int(env_kwargs.get("num_agents", 2))
    return 2


def _model_selection_label(model_seed: str | int | None, all_models: bool) -> str:
    """Format the existing all-model or seed-selection label.

    Args:
        model_seed: Model Seed selector, or the existing all-models spelling.
        all_models: Whether every checkpoint should participate in self-play and cross-play.

    Returns:
        Label describing all checkpoints or the selected model seed.
    """

    # Check all-model selection before displaying an individual Model Seed.
    if all_models or _is_all_model_seed(model_seed):
        return "all checkpoints"
    return f"seed {model_seed}"


def _checkpoint_display_label(path: Path) -> str:
    """Format a checkpoint using its existing seed-token label.

    Args:
        path: Path inspected or rendered by this helper.

    Returns:
        Seed label when recognized, otherwise the checkpoint stem.
    """

    # Use a recognized Model Seed and otherwise preserve the checkpoint stem.
    seed = _checkpoint_model_seed(path)
    return f"seed {seed}" if seed is not None else path.stem


def _checkpoint_labels(checkpoint_paths: Sequence[Path] | None) -> list[str]:
    """Format selected checkpoints in their existing order.

    Args:
        checkpoint_paths: Selected checkpoints in their existing sorted order.

    Returns:
        Checkpoint display labels in selection order.
    """

    # Keep absent selection empty and otherwise map each checkpoint label.
    if checkpoint_paths is None:
        return []
    return [_checkpoint_display_label(path) for path in checkpoint_paths]


def _xp_policy_labels(checkpoint_labels: Sequence[str], num_agents: int) -> list[str]:
    """Format ordered distinct-model cross-play labels.

    Args:
        checkpoint_labels: Existing labels for the selected model checkpoints.
        num_agents: Number of players in each evaluated joint policy.

    Returns:
        Labels for ordered distinct-model joint policies.
    """

    # Enumerate the original model permutations for the configured player count.
    return [
        " -> ".join(policy_labels)
        for policy_labels in itertools.permutations(checkpoint_labels, num_agents)
    ]


def _format_score(value: float) -> str:
    """Format a score with the existing four-decimal precision.

    Args:
        value: Score value to display.

    Returns:
        Score formatted to four decimal places.
    """

    # Convert to a host float before applying the established numeric format.
    return f"{float(value):.4f}"


def _format_score_with_sem(mean: float, sem: float) -> str:
    """Format the existing mean-plus-standard-error pair.

    Args:
        mean: Mean score to display with its standard error.
        sem: Standard error displayed beside its mean score.

    Returns:
        Formatted score and its standard error.
    """

    # Use the same score formatter for both displayed numbers.
    return f"{_format_score(mean)} ± {_format_score(sem)}"


def _format_score_list_with_sems(
    values: Sequence[float],
    sems: Sequence[float],
) -> str:
    """Format the existing bracketed list of means and errors.

    Args:
        values: Score values to convert, summarize, or format.
        sems: Optional or corresponding standard errors in score order.

    Returns:
        Bracketed, comma-separated scores with their standard errors.
    """

    # Pair scores with their corresponding errors before joining the displayed entries.
    return (
        "["
        + ", ".join(
            _format_score_with_sem(value, sem) for value, sem in zip(values, sems)
        )
        + "]"
    )


def _is_all_model_seed(model_seed: str | int | None) -> bool:
    """Recognize the existing all-model selection spellings.

    Args:
        model_seed: Model Seed selector, or the existing all-models spelling.

    Returns:
        Whether the selector requests every model seed.
    """

    # Accept the absent selector or a case-insensitive all token.
    return model_seed is None or str(model_seed).strip().lower() == "all"


def _checkpoint_model_seed(path: Path) -> int | None:
    """Read the existing bounded numeric seed token from a filename.

    Args:
        path: Path inspected or rendered by this helper.

    Returns:
        Numeric model seed extracted from the checkpoint stem, or None.
    """

    # Return a parsed seed only when the established token expression matches.
    match = re.search(r"(?i)(?:^|[^a-z0-9])seed_?(\d+)(?=$|[^a-z0-9])", path.stem)
    return int(match.group(1)) if match else None
