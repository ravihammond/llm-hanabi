"""Present bounded live progress for the installed profiler command."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, TextIO

from .protocol import BoundaryCataloguePhase

_PHASE_DISPLAY_NAMES = {
    BoundaryCataloguePhase.STARTUP: "Starting the game",
    BoundaryCataloguePhase.PREPARATION: "Preparing the game state",
    BoundaryCataloguePhase.LOWERING: "Preparing executable game logic",
    BoundaryCataloguePhase.COMPILATION: "Compiling the game logic",
    BoundaryCataloguePhase.BOUNDARY_ADVANCEMENT: "Replaying earlier actions",
    BoundaryCataloguePhase.TARGET_DISPATCH: "Starting inspection",
    BoundaryCataloguePhase.TARGET_SYNCHRONIZATION: "Inspecting boundary",
    BoundaryCataloguePhase.REPORT_MATERIALIZATION: "Building the explanation",
}

_HSM_SEARCH_COUNTER_KEYS = (
    "exact_solver_invocations",
    "decision_choice_attempts",
    "semantic_cells_verified",
)

_LIVE_RUNNING_FRAMES = (": ", "˙˙", " :", "..")
LIVE_ANIMATION_INTERVAL_SECONDS = 0.16
_LIVE_FALLBACK_TERMINAL_COLUMNS = 80
_LIVE_ELLIPSIS = "…"
_LIVE_PHASE_LABELS = {
    (
        "materialization"
        if phase is BoundaryCataloguePhase.REPORT_MATERIALIZATION
        else phase.value
    ): label
    for phase, label in _PHASE_DISPLAY_NAMES.items()
}


def phase_display_name(phase: BoundaryCataloguePhase) -> str:
    """Return the reader-facing name for one validated worker phase."""

    return _PHASE_DISPLAY_NAMES[phase]


@dataclass
class LivePipelineTask:
    """Mutable display state for one authoritative report timing row.

    Attributes:
        key: Stable lifecycle-task key used to select its display label.
        status: Display state: waiting, running, done, or failed.
        elapsed_seconds: Completed segment time accumulated for this task.
        segment_started_seconds: Monotonic run timestamp for an active segment,
            or ``None`` while the task is paused.
        detail: Optional bounded status detail shown beside the task label.
        visible: Whether the task has entered the rendered progress grid.
    """

    key: str
    status: str = "wait"
    elapsed_seconds: float = 0.0
    segment_started_seconds: float | None = None
    detail: str | None = None
    visible: bool = False


class LivePipeline:
    """Parent-owned ANSI pipeline for one interactive HSM Profiler Run."""

    def __init__(self, stream: TextIO) -> None:
        """Initialize parent-owned task state for an optional ANSI stream.

        Interactive rendering is enabled only for a capable terminal outside
        CI; protocol observation remains valid when rendering is disabled.
        """

        self._stream = stream
        self.enabled = bool(
            hasattr(stream, "isatty")
            and stream.isatty()
            and os.environ.get("TERM") not in {None, "dumb"}
            and "CI" not in os.environ
        )
        self._tasks = {key: LivePipelineTask(key) for key in _LIVE_PHASE_LABELS}
        self._active_key: str | None = None
        self._frame = 0
        self._rendered_rows = 0
        self._rendered_columns: int | None = None

    def begin(self, elapsed_seconds: float) -> None:
        """Start and reveal the first pipeline row."""

        if not self.enabled:
            return
        print("Hanabi Convention Profiler", file=self._stream)
        print("", file=self._stream)
        print("Progress", file=self._stream)
        self._activate("startup", elapsed_seconds)

    def observe(self, message: dict[str, Any], elapsed_seconds: float) -> None:
        """Apply one validated protocol transition to the live grid."""

        if not self.enabled:
            return
        kind = message.get("kind")
        if kind == "phase":
            phase = BoundaryCataloguePhase(message["phase"])
            if phase is BoundaryCataloguePhase.STARTUP:
                if self._active_key is None:
                    self._activate("startup", elapsed_seconds)
            elif phase is BoundaryCataloguePhase.REPORT_MATERIALIZATION:
                self._transition("materialization", elapsed_seconds)
            elif phase is BoundaryCataloguePhase.TARGET_SYNCHRONIZATION:
                self._pause(elapsed_seconds, completed=True)
                self._activate(
                    phase.value,
                    elapsed_seconds,
                    detail=("Convention calculations: pending completion"),
                )
            else:
                self._transition(phase.value, elapsed_seconds)
        elif kind == "result":
            host_result = message.get("host_result", {})
            counters = (
                host_result.get("search", {}) if isinstance(host_result, dict) else {}
            )
            if not all(name in counters for name in _HSM_SEARCH_COUNTER_KEYS):
                return
            task = self._tasks["target_synchronization"]
            task.detail = (
                "Convention calculations: available; "
                "complete calculations: "
                f"{counters['exact_solver_invocations']}; "
                "possible values tried: "
                f"{counters['decision_choice_attempts']}; "
                "rule-and-card combinations proved possible: "
                f"{counters['semantic_cells_verified']}"
            )
            task.visible = True
            self._render(elapsed_seconds)

    def complete(
        self,
        host_result: dict[str, Any],
        elapsed_seconds: float,
    ) -> None:
        """Settle successful rows with worker-authoritative measurements."""

        if not self.enabled:
            return
        timings = host_result.get("timings", {})
        hsm_search_counters = host_result.get("search", {})
        self._pause(elapsed_seconds, completed=True)
        for key, task in self._tasks.items():
            if key in timings:
                task.elapsed_seconds = timings[key] or 0.0
                task.status = "done"
                if key != "target_synchronization":
                    task.detail = None
                task.visible = True
        synchronized = self._tasks["target_synchronization"]
        if all(name in hsm_search_counters for name in _HSM_SEARCH_COUNTER_KEYS):
            synchronized.detail = (
                "Convention calculations: available; "
                "complete calculations: "
                f"{hsm_search_counters['exact_solver_invocations']}; "
                "possible values tried: "
                f"{hsm_search_counters['decision_choice_attempts']}; "
                "rule-and-card combinations proved possible: "
                f"{hsm_search_counters['semantic_cells_verified']}"
            )
        self._render(elapsed_seconds)
        print("", file=self._stream, flush=True)

    def fail(
        self,
        elapsed_seconds: float,
        timings: dict[str, float | None] | None = None,
    ) -> None:
        """Freeze failure state while settling measured completed rows."""

        if not self.enabled:
            return
        failed_key = self._active_key
        if self._active_key is not None:
            self._pause(elapsed_seconds, completed=False)
        for key, authoritative_elapsed in (timings or {}).items():
            if authoritative_elapsed is None or key not in self._tasks:
                continue
            task = self._tasks[key]
            task.elapsed_seconds = authoritative_elapsed
            task.status = "done"
            task.detail = None
            task.visible = True
        if failed_key is not None:
            self._tasks[failed_key].status = "failed"
        self._render(elapsed_seconds)
        print("", file=self._stream, flush=True)

    def advance(self, elapsed_seconds: float) -> None:
        """Advance the shared two-character loading animation."""

        if not self.enabled or self._active_key is None:
            return
        self._frame = (self._frame + 1) % len(_LIVE_RUNNING_FRAMES)
        self._render(elapsed_seconds)

    def _transition(self, key: str, elapsed_seconds: float) -> None:
        """Complete the active task and activate its successor."""

        self._pause(elapsed_seconds, completed=True)
        self._activate(key, elapsed_seconds)

    def _activate(
        self,
        key: str,
        elapsed_seconds: float,
        *,
        detail: str | None = None,
    ) -> None:
        """Mark one task active and render its initial progress state."""

        task = self._tasks[key]
        task.status = "running"
        task.segment_started_seconds = elapsed_seconds
        task.detail = detail
        task.visible = True
        self._active_key = key
        self._render(elapsed_seconds)

    def _pause(self, elapsed_seconds: float, *, completed: bool) -> None:
        """Accumulate active time and leave the current task done or waiting."""

        if self._active_key is None:
            return
        task = self._tasks[self._active_key]
        if task.segment_started_seconds is not None:
            task.elapsed_seconds += max(
                0.0, elapsed_seconds - task.segment_started_seconds
            )
        task.segment_started_seconds = None
        task.status = "done" if completed else "wait"
        task.detail = None
        self._active_key = None

    def _render(self, elapsed_seconds: float) -> None:
        """Redraw every visible task within the current terminal width."""

        visible = [task for task in self._tasks.values() if task.visible]
        if not visible:
            return
        terminal_columns = self._terminal_columns()
        # Reserve the rightmost column because writing there may auto-wrap.
        maximum_row_width = max(0, terminal_columns - 1)
        duration_width = min(
            maximum_row_width,
            max(len(self._format_duration(task, elapsed_seconds)) for task in visible),
        )
        # A width change may have reflowed the old block into different rows.
        if self._rendered_rows and self._rendered_columns == terminal_columns:
            print(f"\033[{self._rendered_rows}F", end="", file=self._stream)
        for task in visible:
            print(
                "\033[2K"
                + self._format_task(
                    task,
                    elapsed_seconds,
                    maximum_row_width=maximum_row_width,
                    duration_width=duration_width,
                ),
                file=self._stream,
            )
        self._rendered_rows = len(visible)
        self._rendered_columns = terminal_columns
        self._stream.flush()

    def _format_task(
        self,
        task: LivePipelineTask,
        elapsed_seconds: float,
        *,
        maximum_row_width: int,
        duration_width: int,
    ) -> str:
        """Format one task within the current terminal row budget."""

        indicator_text, indicator_code = {
            "wait": ("--", "2"),
            "done": ("OK", "32"),
            "failed": ("!!", "31"),
        }.get(
            task.status,
            (
                _LIVE_RUNNING_FRAMES[self._frame % len(_LIVE_RUNNING_FRAMES)],
                "34",
            ),
        )
        indicator = self._style(indicator_text, indicator_code)
        duration = self._ellipsize(
            self._format_duration(task, elapsed_seconds),
            duration_width,
        )
        timer_column = maximum_row_width - duration_width
        standard_prefix_width = 5
        body_width = timer_column - standard_prefix_width
        if body_width <= 2:
            prefix = self._compact_prefix(indicator, timer_column)
            return prefix + duration

        phase = _LIVE_PHASE_LABELS[task.key]
        content_width = body_width - 1
        body = phase
        if task.detail:
            detail_width = content_width - len(phase) - 2
            # Only retain detail when its identity remains recognizable.
            if detail_width >= len("Convention calculations") + 1:
                body += f"  {self._ellipsize(task.detail, detail_width)}"
        body = self._ellipsize(body, content_width).ljust(body_width)
        return f"  {indicator} {body}{duration}"

    @staticmethod
    def _ellipsize(text: str, width: int) -> str:
        """Fit text within a visible character budget."""

        if width <= 0:
            return ""
        if len(text) <= width:
            return text
        if width == 1:
            return _LIVE_ELLIPSIS
        return text[: width - 1].rstrip() + _LIVE_ELLIPSIS

    @staticmethod
    def _compact_prefix(indicator: str, width: int) -> str:
        """Fit the status indicator before a compact row's timer column."""

        if width >= 5:
            return f"  {indicator} " + " " * (width - 5)
        if width >= 3:
            return f"{indicator} " + " " * (width - 3)
        return " " * width

    @staticmethod
    def _format_duration(
        task: LivePipelineTask,
        elapsed_seconds: float,
    ) -> str:
        """Format the task's authoritative or currently observed duration."""

        elapsed = task.elapsed_seconds
        if task.segment_started_seconds is not None:
            elapsed += max(0.0, elapsed_seconds - task.segment_started_seconds)
        return f"{elapsed:.3f} s"

    def _terminal_columns(self) -> int:
        """Return the progress stream terminal's current column count."""

        try:
            descriptor = self._stream.fileno()
            columns = os.get_terminal_size(descriptor).columns
        except (AttributeError, OSError, ValueError):
            columns = _LIVE_FALLBACK_TERMINAL_COLUMNS
        return max(1, columns)

    @staticmethod
    def _style(text: str, code: str) -> str:
        """Wrap text in one ANSI style without changing visible width."""

        return f"\033[{code}m{text}\033[0m"
