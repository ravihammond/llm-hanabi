"""Compose worker supervision and terminal presentation for hsm-profiler."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import textwrap
from dataclasses import dataclass, field, fields
from pathlib import Path
from time import monotonic, perf_counter_ns
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np

from llm_hanabi.game_seed import (
    game_seed_from_run_coordinates,
    keys_from_game_seed_range,
    runtime_key_from_game_seed,
)
from llm_hanabi.game_seed_contract import GAME_SEED_CONTRACT_VERSION
from obl.obl_train.hanabi_render import (
    format_card_identity,
    format_profiler_game_state,
)
from ..replay.archive import ArchiveReplay
from ..replay.state import generation_id_from_game_seed_key
from ..rules.meaning import (
    EvidenceFlag,
    FocusedMeaning,
    Classifier,
)
from ..projections.profile_result import (
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
    HSMProfileCounter,
    HSMProfileTelemetry,
    empty_hsm_profile_telemetry,
)
from ..solver.capacities import standard_topology_shape
from .supervision_models import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    DEFAULT_SAMPLE_INTERVAL_SECONDS,
    DEFAULT_TERMINATION_GRACE_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
)
from .protocol import ProfileWorkerFailureKind, ProfileWorkerPhase
from ..solver.program import DecisionKind
from ..runtime import (
    HGroupLaneState,
    evaluate_h_group_profiled_catalogue,
    initialize_h_group_lane,
)
from ..replay.normalization import (
    JAXMARLHSMAdapter,
    boundary_zero_from_jaxmarl_state,
)


from .configuration import parse_profile_args
from .model import ProfileConfig, ProfileRun
from .rendering import (
    ANSI_RESET,
    MAJOR_REPORT_SECTIONS,
    STRUCTURED_RESULT_SCHEMA_VERSION,
)
from .reporting import failure_structured_result


def profile_worker_command(config: ProfileConfig) -> tuple[str, ...]:
    """Build the isolated worker command for one parsed profiler run."""

    from .worker import encode_profile_config

    return (
        sys.executable,
        "-m",
        "obl.obl_train.conventions.h_group.profiling.worker",
        encode_profile_config(config),
    )


def _format_supervision_summary(
    config: ProfileConfig,
    envelope: dict[str, Any],
) -> str:
    """Render parent-owned resource measurements from the report envelope."""

    outcome = envelope["outcome"]
    resources = outcome["resources"]
    observations = {
        ProfileWorkerPhase(observation["phase"]): observation
        for observation in resources["phase_observations"]
    }
    labels = (
        (ProfileWorkerPhase.STARTUP, "Starting the game"),
        (ProfileWorkerPhase.PREPARATION, "Preparing the game state"),
        (ProfileWorkerPhase.LOWERING, "Preparing executable game logic"),
        (ProfileWorkerPhase.COMPILATION, "Compiling the game logic"),
        (ProfileWorkerPhase.BOUNDARY_ADVANCEMENT, "Replaying earlier actions"),
        (ProfileWorkerPhase.TARGET_DISPATCH, "Starting boundary inspection"),
        (
            ProfileWorkerPhase.TARGET_SYNCHRONIZATION,
            "Waiting for boundary inspection",
        ),
        (
            ProfileWorkerPhase.REPORT_MATERIALIZATION,
            "Building the explanation",
        ),
    )
    phase_rows = []
    for phase, label in labels:
        observation = observations.get(phase)
        duration = (
            "n/a" if observation is None else f"{observation['elapsed_seconds']:.3f} s"
        )
        peak_memory = (
            "n/a"
            if observation is None or observation["sample_count"] == 0
            else f"{observation['sampled_rss_bytes'] / 1024**2:.3f} MiB"
        )
        peak_processes = (
            "n/a"
            if observation is None or observation["sample_count"] == 0
            else str(observation["sampled_process_count"])
        )
        phase_rows.append(
            f"{label:<32}{duration:>10}{peak_memory:>16}{peak_processes:>16}"
        )
    available = [
        (label, observations[phase]["elapsed_seconds"])
        for phase, label in labels
        if phase in observations
    ]
    slowest = (
        "n/a"
        if not available
        else (
            f"{max(available, key=lambda item: item[1])[0]} "
            f"({max(available, key=lambda item: item[1])[1]:.3f} s)"
        )
    )
    return "\n".join(
        (
            "",
            "RESOURCE SAFETY",
            "───────────────",
            f"Time limit: {config.timeout_seconds:.3f} s",
            f"Progress update interval: {config.heartbeat_interval_seconds:.3f} s",
            f"Resource check interval: {config.sample_interval_seconds:.3f} s",
            f"Time allowed for a clean shutdown: {config.termination_grace_seconds:.3f} s",
            f"Whole command time: {outcome['timings']['whole_command']:.3f} s",
            (
                "Highest sampled summed process-tree RSS: "
                f"{resources['sampled_rss_bytes']} bytes "
                f"({resources['sampled_rss_bytes'] / 1024**3:.3f} GiB)"
            ),
            (
                "Most calculation processes running at once: "
                f"{resources['sampled_process_count']}"
            ),
            "",
            "RESOURCES BY STEP",
            "─────────────────",
            (f"{'Step':<32}{'Time':>10}" f"{'Sampled RSS':>16}{'Most processes':>16}"),
            *phase_rows,
            f"Slowest step: {slowest}",
            "",
        )
    )


def _with_supervision_observations(
    config: ProfileConfig,
    result: Any,
) -> dict[str, Any]:
    """Add parent-observed timing and sampled resources to one report envelope."""

    envelope = dict(result.structured_result)
    if not envelope:
        failure_kind = result.failure_kind
        envelope = {
            "schema_version": STRUCTURED_RESULT_SCHEMA_VERSION,
            "outcome": {
                "kind": "success" if result.success else "failure",
                **(
                    {}
                    if result.success
                    else {
                        "code": (
                            "unknown_failure"
                            if failure_kind is None
                            else failure_kind.value
                        ),
                        "message": "The profiler command did not complete.",
                    }
                ),
                "timings": dict(getattr(result, "timings", {})),
            },
        }
    outcome = dict(envelope.get("outcome", {}))
    if not outcome:
        return envelope
    timings = dict(getattr(result, "timings", {}))
    timings.update(outcome.get("timings", {}))
    timings["whole_command"] = float(result.elapsed_seconds)
    outcome["timings"] = timings
    outcome["resources"] = {
        "sampled_rss_bytes": int(result.peak_memory_bytes),
        "rss_measurement": "sampled_summed_process_tree",
        "is_hard_peak_ceiling": False,
        "sampled_process_count": int(result.peak_process_count),
        "sample_interval_seconds": config.sample_interval_seconds,
        "maximum_sample_lateness_seconds": (
            result.evidence.maximum_sample_lateness_seconds
        ),
        "supervisor_cpu_seconds": result.evidence.supervisor_cpu_seconds,
        "cleanup_elapsed_seconds": result.evidence.cleanup_elapsed_seconds,
        "stream_capture_limit_bytes": result.evidence.stream_capture_limit_bytes,
        "captured_stdout_bytes": result.evidence.captured_stdout_bytes,
        "captured_stderr_bytes": result.evidence.captured_stderr_bytes,
        "supervision_elapsed_seconds": float(result.elapsed_seconds),
        "phase_observations": [
            {
                "phase": observation.phase.value,
                "elapsed_seconds": observation.elapsed_seconds,
                "sampled_rss_bytes": observation.peak_memory_bytes,
                "sampled_process_count": observation.peak_process_count,
                "sample_count": observation.sample_count,
            }
            for observation in result.phase_observations
        ],
    }
    presentations = dict(outcome.get("presentations", {}))
    presentations.setdefault("text", result.report)
    outcome["presentations"] = presentations
    envelope["outcome"] = outcome
    return envelope


def _terminal_presentation_enabled(stream: Any) -> bool:
    """Return whether completed output should use terminal presentation."""

    return bool(
        hasattr(stream, "isatty")
        and stream.isatty()
        and os.environ.get("TERM") not in {None, "dumb"}
        and "CI" not in os.environ
        and "NO_COLOR" not in os.environ
    )


def _completed_report_width(stream: Any) -> int:
    """Return the safe visible width for completed terminal output."""

    try:
        columns = os.get_terminal_size(stream.fileno()).columns
    except (AttributeError, OSError, ValueError):
        columns = 80
    return max(20, columns - 1)


def _ansi(text: str, code: str) -> str:
    return f"\033[{code}m{text}{ANSI_RESET}"


def _style_card_shorthand(content: str) -> str:
    """Color compact card tokens after layout has already been measured."""

    codes = {
        "R": "1;31",
        "Y": "1;33",
        "G": "1;32",
        "W": "1;97",
        "B": "1;34",
    }
    styled = re.sub(
        r"(?<![A-Za-z0-9])([RYGWB])([0-5])(?![0-9])",
        lambda match: _ansi(match.group(0), codes[match.group(1)]),
        content,
    )
    knowledge = "RYGWB12345"
    if knowledge in styled:
        colored_symbols = "".join(_ansi(symbol, codes[symbol]) for symbol in "RYGWB")
        styled = styled.replace(knowledge, colored_symbols + "12345")
    return styled


def _style_completed_content(content: str, *, section: str | None) -> str:
    """Apply the restrained completed-report palette to one wrapped line."""

    if not content:
        return content
    if "ILLEGAL" in content:
        return _ansi(content, "2;37")
    if section == "ACTIONS" and content.startswith(" "):
        return "".join(
            (
                _ansi(part, "32" if part == "✓" else "31")
                if part in {"✓", "✗"}
                else _ansi(part, "2;37")
            )
            for part in re.split(r"([✓✗])", content)
            if part
        )
    if (
        content.isupper()
        and any(character.isalpha() for character in content)
        and not any(character.isdigit() for character in content)
        and "|" not in content
    ):
        return _ansi(content, "1;37")
    if set(content.strip()) == {"─"}:
        return _ansi(content, "34")
    if section == "HSM CARD BELIEFS" and content.startswith("Hand: "):
        return _ansi(content, "1;37")
    if section == "HSM CARD BELIEFS" and re.match(r"Card \d+ \(", content):
        return _style_card_shorthand(_ansi(content, "1;37"))

    follow_marker = "\0HSM_FOLLOWS\0"
    violation_marker = "\0HSM_VIOLATES\0"
    styled = content.replace("✓ FOLLOWS", follow_marker)
    styled = styled.replace("✗ VIOLATES", violation_marker)
    styled = styled.replace("✓", _ansi("✓", "32"))
    styled = styled.replace("✗", _ansi("✗", "31"))
    styled = styled.replace(follow_marker, _ansi("✓ FOLLOWS", "32"))
    styled = styled.replace(violation_marker, _ansi("✗ VIOLATES", "31"))
    if section == "ACTIONS":
        clue_codes = {
            "Red": "1;31",
            "Yellow": "1;33",
            "Green": "1;32",
            "White": "1;97",
            "Blue": "1;34",
        }
        styled = re.sub(
            r"(?<=Clue )(Red|Yellow|Green|White|Blue)(?= to )",
            lambda match: _ansi(match.group(0), clue_codes[match.group(0)]),
            styled,
        )
        styled = re.sub(
            r"(?<=Clue )([1-5])(?= to )",
            lambda match: _ansi(match.group(0), "1;97"),
            styled,
        )
    if styled != content:
        return _style_card_shorthand(styled)

    if ":" in content and not content.lstrip().startswith(("├", "└", "│", "↓")):
        label, value = content.split(":", 1)
        label_code = "34" if section == "RUN CONTEXT" else "2;37"
        styled = f"{_ansi(label + ':', label_code)}{_ansi(value, '1;37')}"
    return _style_card_shorthand(styled)


def _wrapped_report_lines(line: str, width: int) -> tuple[str, ...]:
    """Wrap one plain report line while preserving calculation indentation."""

    if not line:
        return ("",)
    leading = line[: len(line) - len(line.lstrip())]
    continuation = leading + ("  " if leading else "")
    identity_list = re.fullmatch(
        r"(?P<prefix>\s*[^:]+: )(?P<identities>[RYGWB][1-5](?:,[RYGWB][1-5])*)",
        line,
    )
    if identity_list is not None:
        prefix = identity_list.group("prefix")
        identities = identity_list.group("identities").split(",")
        pieces = tuple(
            identity + ("," if index < len(identities) - 1 else "")
            for index, identity in enumerate(identities)
        )
        rows: list[str] = []
        current = prefix
        for piece in pieces:
            if len(current) + len(piece) > width and current != prefix:
                rows.append(current)
                current = continuation + piece
            else:
                current += piece
        rows.append(current)
        return tuple(rows)
    wrapped = textwrap.wrap(
        line,
        width=max(1, width),
        subsequent_indent=continuation,
        break_long_words=False,
        break_on_hyphens=False,
        replace_whitespace=False,
        drop_whitespace=True,
    )
    return tuple(wrapped or ("",))


def _render_completed_terminal_report(report: str, stream: Any) -> str:
    """Panelize and color one completed report for an interactive terminal."""

    width = _completed_report_width(stream)
    content_width = max(1, width - 2)
    rendered: list[str] = []
    current_section: str | None = None
    pending_blank_lines = 0
    skip_rule = False

    def close_panel() -> None:
        nonlocal pending_blank_lines
        pending_blank_lines = 0
        if current_section is not None:
            rendered.append(_ansi("╰" + "─" * (width - 1), "34"))

    def flush_blank_lines() -> None:
        nonlocal pending_blank_lines
        rendered.extend(_ansi("│", "34") for _ in range(pending_blank_lines))
        pending_blank_lines = 0

    for raw_line in report.splitlines():
        if raw_line in MAJOR_REPORT_SECTIONS:
            close_panel()
            if rendered and rendered[-1] != "":
                rendered.append("")
            current_section = raw_line
            suffix = max(1, width - len(raw_line) - 4)
            rendered.append(
                _ansi("╭─ ", "34")
                + _ansi(raw_line, "1;37")
                + _ansi(" " + "─" * suffix, "34")
            )
            skip_rule = True
            continue
        if skip_rule and set(raw_line) == {"─"}:
            skip_rule = False
            continue
        skip_rule = False
        if current_section is None:
            for wrapped in _wrapped_report_lines(raw_line, width):
                rendered.append(
                    _ansi(wrapped, "1;37")
                    if wrapped == "HANABI CONVENTION PROFILER"
                    else wrapped
                )
            continue
        if not raw_line:
            pending_blank_lines += 1
            continue
        flush_blank_lines()
        for wrapped in _wrapped_report_lines(raw_line, content_width):
            rendered.append(
                _ansi("│ ", "34")
                + _style_completed_content(
                    wrapped,
                    section=current_section,
                )
            )
    close_panel()
    return "\n".join(rendered) + "\n"


def _replace_report_duration(report: str, label: str, seconds: float) -> str:
    """Replace one provisional report duration with its final measurement."""

    return re.sub(
        rf"({re.escape(label)}: )(?:n/a|[0-9]+(?:\.[0-9]+)? s)",
        rf"\g<1>{seconds:.3f} s",
        report,
    )


def main(argv: tuple[str, ...] | list[str] | None = None) -> int:
    """Run the installed profiler command and return a process exit status."""

    from .supervision import supervise_profile_worker

    command_started = monotonic()
    config = parse_profile_args(argv)
    result = supervise_profile_worker(
        config,
        command=profile_worker_command(config),
        timeout_seconds=config.timeout_seconds,
        heartbeat_interval_seconds=config.heartbeat_interval_seconds,
        sample_interval_seconds=config.sample_interval_seconds,
        termination_grace_seconds=config.termination_grace_seconds,
        command_started=command_started,
    )
    structured_result = _with_supervision_observations(config, result)
    outcome = structured_result.get("outcome", {})
    presentations = dict(outcome.get("presentations", {}))
    report = str(presentations.get("text", result.report)).rstrip("\n")
    parent_rendering_started = monotonic()
    if result.success:
        completed_report = report + _format_supervision_summary(
            config,
            structured_result,
        )
        if _terminal_presentation_enabled(sys.stdout):
            rendered_report = _render_completed_terminal_report(
                completed_report,
                sys.stdout,
            )
        else:
            rendered_report = completed_report
    else:
        resource_summary = (
            ""
            if "\nRESOURCE SAFETY\n" in report
            else _format_supervision_summary(config, structured_result)
        )
        completed_report = report + resource_summary
        if _terminal_presentation_enabled(sys.stderr):
            rendered_report = _render_completed_terminal_report(
                completed_report,
                sys.stderr,
            )
        else:
            rendered_report = completed_report

    timings = dict(outcome.get("timings", {}))
    worker_rendering = timings.get("rendering")
    timings["rendering"] = max(0.0, float(worker_rendering or 0.0)) + (
        monotonic() - parent_rendering_started
    )
    timings["whole_command"] = monotonic() - command_started
    outcome["timings"] = timings
    completed_report = _replace_report_duration(
        completed_report,
        "Rendering",
        timings["rendering"],
    )
    completed_report = _replace_report_duration(
        completed_report,
        "Whole command time",
        timings["whole_command"],
    )
    rendered_report = _replace_report_duration(
        rendered_report,
        "Rendering",
        timings["rendering"],
    )
    rendered_report = _replace_report_duration(
        rendered_report,
        "Whole command time",
        timings["whole_command"],
    )
    presentations["text"] = completed_report
    outcome["presentations"] = presentations
    structured_result["outcome"] = outcome
    if config.json_output is not None and structured_result:
        Path(config.json_output).expanduser().write_text(
            json.dumps(structured_result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if result.success:
        print(result.worker_stdout, end="", file=sys.stdout)
        print(rendered_report, end="", file=sys.stdout)
    else:
        print(rendered_report, end="", file=sys.stderr)
    return 0 if result.success else 1
