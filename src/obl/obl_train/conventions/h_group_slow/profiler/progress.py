"""Present shared retained progress for both installed profiler workloads."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal, Mapping, TextIO, TypeAlias

from .protocol import (
    BOUNDARY_CATALOGUE_PHASES,
    SELECTED_ROLLOUT_TIMING_PHASES,
    BoundaryCataloguePhase,
)

LIVE_ANIMATION_INTERVAL_SECONDS = 0.16
_FALLBACK_TERMINAL_COLUMNS = 80
_ELLIPSIS = "…"
_RUNNING_FRAMES = (": ", "˙˙", " :", "..")
_PHASE_DISPLAY_NAMES = {
    BoundaryCataloguePhase.STARTUP: "Starting the game",
    BoundaryCataloguePhase.PREPARATION: "Preparing the game state",
    BoundaryCataloguePhase.LOWERING: "Preparing executable game logic",
    BoundaryCataloguePhase.COMPILATION: "Compiling the game logic",
    BoundaryCataloguePhase.EXECUTION: "Executing requested games",
    BoundaryCataloguePhase.BOUNDARY_ADVANCEMENT: "Replaying earlier actions",
    BoundaryCataloguePhase.TARGET_DISPATCH: "Starting inspection",
    BoundaryCataloguePhase.TARGET_SYNCHRONIZATION: "Inspecting boundary",
    BoundaryCataloguePhase.REPORT_MATERIALIZATION: "Building the explanation",
}
_BOUNDARY_PHASE_KEYS = {
    phase: (
        "materialization"
        if phase is BoundaryCataloguePhase.REPORT_MATERIALIZATION
        else phase.value
    )
    for phase in BoundaryCataloguePhase
}


def phase_display_name(phase: BoundaryCataloguePhase) -> str:
    """Return the established reader-facing name for one lifecycle phase."""

    return _PHASE_DISPLAY_NAMES[phase]


@dataclass(frozen=True)
class BoundaryCatalogueProgressPlan:
    """Closed progress plan for unchanged Boundary Catalogue Inspection."""

    @property
    def phases(self) -> tuple[BoundaryCataloguePhase, ...]:
        """The established complete boundary lifecycle."""

        return BOUNDARY_CATALOGUE_PHASES

    @property
    def setup_lines(self) -> tuple[str, ...]:
        """The boundary presenter's existing header vocabulary."""

        return ()

    @property
    def accepts_timed_turns(self) -> bool:
        """Whether the plan accepts dynamic Timed Turn rows."""

        return False


@dataclass(frozen=True)
class SelectedRolloutTimingProgressPlan:
    """Closed progress plan for one finite Selected Rollout Timing workload.

    Attributes:
        game_seeds: Consecutive selected corpus Game Seeds starting at zero.
        hsm_enabled: Whether the timed selected-action HSM is enabled.
    """

    game_seeds: tuple[int, ...]
    hsm_enabled: bool

    def __post_init__(self) -> None:
        """Reject setup coordinates that cannot describe the fixed corpus."""

        if (
            type(self.game_seeds) is not tuple
            or not 1 <= len(self.game_seeds) <= 10
            or any(type(seed) is not int for seed in self.game_seeds)
            or self.game_seeds != tuple(range(len(self.game_seeds)))
        ):
            raise ValueError("timing progress requires consecutive Game Seeds from zero")
        if type(self.hsm_enabled) is not bool:
            raise ValueError("timing progress HSM state must be Boolean")

    @property
    def phases(self) -> tuple[BoundaryCataloguePhase, ...]:
        """The fixed pre-execution timing lifecycle."""

        return SELECTED_ROLLOUT_TIMING_PHASES

    @property
    def setup_lines(self) -> tuple[str, ...]:
        """The timing coordinates kept out of compact Turn rows."""

        return (
            f"Games: {len(self.game_seeds)}",
            f"Game Seeds: {', '.join(map(str, self.game_seeds))}",
            "Backend: CPU",
            (
                "HSM: enabled"
                if self.hsm_enabled
                else "HSM: disabled — instrumentation floor"
            ),
        )

    @property
    def accepts_timed_turns(self) -> bool:
        """Whether the plan accepts dynamic Timed Turn rows."""

        return True


ProgressPlan: TypeAlias = (
    BoundaryCatalogueProgressPlan | SelectedRolloutTimingProgressPlan
)


@dataclass(frozen=True)
class LifecycleProgress:
    """One validated workload lifecycle observation.

    Attributes:
        phase: The observed phase in the shared profiler lifecycle.
        observed_at_seconds: Supervisor elapsed time when the event was applied.
    """

    phase: BoundaryCataloguePhase
    observed_at_seconds: float


@dataclass(frozen=True)
class TimedTurnStarted:
    """One validated Timed Turn start with a supervisor-only receipt time.

    Attributes:
        turn: Zero-based contiguous Timed Turn coordinate.
        received_at_seconds: Supervisor receipt time used only for animation.
        observed_at_seconds: Supervisor elapsed time when the event was applied.
    """

    turn: int
    received_at_seconds: float
    observed_at_seconds: float


@dataclass(frozen=True)
class TimedTurnCompleted:
    """One validated Timed Turn completion with its worker duration.

    Attributes:
        turn: Zero-based contiguous Timed Turn coordinate.
        duration_ns: Authoritative worker-observed duration in nanoseconds.
    """

    turn: int
    duration_ns: int


ProgressEvent: TypeAlias = LifecycleProgress | TimedTurnStarted | TimedTurnCompleted


@dataclass(frozen=True)
class ProgressTermination:
    """Final presentation facts that do not alter transport or report truth.

    Attributes:
        success: Whether the supervised workload completed successfully.
        phase_durations: Authoritative Boundary phase durations when available.
        boundary_search: Boundary search counts used in phase detail output.
    """

    success: bool
    phase_durations: Mapping[str, float | None] | None = None
    boundary_search: Mapping[str, int] | None = None


@dataclass
class _ProgressRow:
    """Mutable presentation state for one retained lifecycle or Turn row."""

    key: str
    label: str
    kind: Literal["phase", "turn"]
    status: Literal["running", "done", "failed"] = "running"
    started_seconds: float | None = None
    elapsed_seconds: float = 0.0
    authoritative_seconds: float | None = None
    detail: str | None = None

    def duration_text(self, now_seconds: float) -> str:
        """Format exact, estimated, or failed display state for this row."""

        if self.status == "failed" and self.kind == "turn":
            return "failed"
        elapsed = self.elapsed_seconds
        if self.authoritative_seconds is not None:
            elapsed = self.authoritative_seconds
        elif self.started_seconds is not None:
            elapsed += max(0.0, now_seconds - self.started_seconds)
        return f"{elapsed:.3f} s"


class _InteractiveAdapter:
    """Render retained rows with cursor updates on one capable terminal."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._frame = 0
        self._rendered_rows = 0
        self._rendered_columns: int | None = None

    def start(self, plan: ProgressPlan) -> None:
        """Print the workload header before the retained row block."""

        print("Hanabi Convention Profiler", file=self._stream)
        for line in plan.setup_lines:
            print(line, file=self._stream)
        print("", file=self._stream)
        print("Progress", file=self._stream)

    def tick(self) -> None:
        """Advance the shared two-character running animation."""

        self._frame = (self._frame + 1) % len(_RUNNING_FRAMES)

    def render(self, rows: list[_ProgressRow], now_seconds: float) -> None:
        """Redraw every retained row within the current terminal width."""

        columns = self._terminal_columns()
        maximum_width = max(0, columns - 1)
        duration_width = min(
            maximum_width,
            max(len(row.duration_text(now_seconds)) for row in rows),
        )
        if self._rendered_rows and self._rendered_columns == columns:
            print(f"\033[{self._rendered_rows}F", end="", file=self._stream)
        for row in rows:
            print(
                "\033[2K"
                + self._format_row(row, now_seconds, maximum_width, duration_width),
                file=self._stream,
            )
        self._rendered_rows = len(rows)
        self._rendered_columns = columns
        self._stream.flush()

    def finish(self) -> None:
        """Separate finalized progress from terminal report presentation."""

        print("", file=self._stream, flush=True)

    def _format_row(
        self,
        row: _ProgressRow,
        now_seconds: float,
        maximum_width: int,
        duration_width: int,
    ) -> str:
        indicator_text, indicator_code = {
            "done": ("OK", "32"),
            "failed": ("!!", "31"),
        }.get(row.status, (_RUNNING_FRAMES[self._frame], "34"))
        indicator = f"\033[{indicator_code}m{indicator_text}\033[0m"
        duration = self._ellipsize(row.duration_text(now_seconds), duration_width)
        timer_column = maximum_width - duration_width
        if timer_column <= 5:
            return " " * timer_column + duration
        content_width = timer_column - 6
        body = row.label
        if row.detail and content_width >= len(row.label) + 3:
            body += f"  {row.detail}"
        body = self._ellipsize(body, content_width).ljust(content_width + 1)
        return f"  {indicator} {body}{duration}"

    @staticmethod
    def _ellipsize(text: str, width: int) -> str:
        if width <= 0:
            return ""
        if len(text) <= width:
            return text
        if width == 1:
            return _ELLIPSIS
        return text[: width - 1].rstrip() + _ELLIPSIS

    def _terminal_columns(self) -> int:
        try:
            columns = os.get_terminal_size(self._stream.fileno()).columns
        except (AttributeError, OSError, ValueError):
            columns = _FALLBACK_TERMINAL_COLUMNS
        return max(1, columns)


class _LineAdapter:
    """Render stable non-cursor progress lines for redirected and CI output."""

    def __init__(self, stream: TextIO, plan: ProgressPlan) -> None:
        self._stream = stream
        self._plan = plan
        self._pending_turn_heartbeat: str | None = None

    def start(self) -> None:
        """Print timing setup while preserving boundary redirected behavior."""

        if not self._plan.setup_lines:
            return
        print("Hanabi Convention Profiler", file=self._stream)
        for line in self._plan.setup_lines:
            print(line, file=self._stream)
        print("Progress", file=self._stream, flush=True)

    def tick(
        self,
        row: _ProgressRow,
        now_seconds: float,
        resource_detail: str | None,
    ) -> None:
        """Emit one caller-rate-limited stable running heartbeat."""

        suffix = (
            f" — {resource_detail}"
            if resource_detail and row.kind == "phase"
            else ""
        )
        duration = row.duration_text(now_seconds)
        if not self._plan.accepts_timed_turns:
            duration = f"{now_seconds:.3f} s"
        line = f"Progress — {row.label} — {duration}{suffix}"
        if row.kind == "turn":
            self._pending_turn_heartbeat = line
            return
        print(line, file=self._stream, flush=True)

    def completed(self, row: _ProgressRow) -> None:
        """Emit every exact authoritative Timed Turn completion."""

        if row.kind == "phase" and self._plan.accepts_timed_turns:
            print(
                f"Progress — {row.label} — {row.duration_text(0.0)}",
                file=self._stream,
                flush=True,
            )
            return
        if row.kind == "turn":
            if self._pending_turn_heartbeat is not None:
                print(
                    self._pending_turn_heartbeat,
                    file=self._stream,
                    flush=True,
                )
                self._pending_turn_heartbeat = None
            print(
                f"Progress — {row.label} — {row.duration_text(0.0)}",
                file=self._stream,
                flush=True,
            )

    def failed(self, row: _ProgressRow) -> None:
        """Emit an interrupted Turn without fabricating an exact duration."""

        if row.kind == "turn":
            self._pending_turn_heartbeat = None
            print(f"Progress — {row.label} — failed", file=self._stream, flush=True)

    def finish(self) -> None:
        """Separate timing progress from the later terminal report."""

        if self._plan.accepts_timed_turns:
            print("", file=self._stream, flush=True)


class ProfilerProgress:
    """Own one closed workload timeline through start, observe, tick, terminate."""

    def __init__(self, plan: ProgressPlan, stream: TextIO) -> None:
        """Bind a validated workload plan to one presentation stream."""

        if not isinstance(
            plan,
            (BoundaryCatalogueProgressPlan, SelectedRolloutTimingProgressPlan),
        ):
            raise TypeError("profiler progress plan is not recognized")
        self.plan = plan
        self.enabled = bool(
            hasattr(stream, "isatty")
            and stream.isatty()
            and os.environ.get("TERM") not in {None, "dumb"}
            and "CI" not in os.environ
        )
        self._phase_rows = {
            phase: _ProgressRow(
                key=_BOUNDARY_PHASE_KEYS[phase],
                label=phase_display_name(phase),
                kind="phase",
            )
            for phase in plan.phases
        }
        self._rows: list[_ProgressRow] = []
        self._active: _ProgressRow | None = None
        self._interactive = _InteractiveAdapter(stream) if self.enabled else None
        self._line = None if self.enabled else _LineAdapter(stream, plan)

    def start(self, elapsed_seconds: float) -> None:
        """Start the workload header and first retained lifecycle row."""

        if self._interactive is not None:
            self._interactive.start(self.plan)
        else:
            assert self._line is not None
            self._line.start()
        self._activate(self._phase_rows[BoundaryCataloguePhase.STARTUP], elapsed_seconds)

    def observe(self, event: ProgressEvent) -> None:
        """Apply one typed event already validated by the private transport."""

        if isinstance(event, LifecycleProgress):
            self._observe_lifecycle(event)
            return
        if not self.plan.accepts_timed_turns:
            raise ValueError("Boundary Catalogue Inspection cannot observe Timed Turns")
        if isinstance(event, TimedTurnStarted):
            completed_row = self._active
            self._settle_active(event.observed_at_seconds, completed=True)
            if self._line is not None and completed_row is not None:
                self._line.completed(completed_row)
            row = _ProgressRow(f"turn:{event.turn}", f"Turn {event.turn}", "turn")
            self._activate(row, event.received_at_seconds)
            return
        if self._active is None or self._active.key != f"turn:{event.turn}":
            raise ValueError("Timed Turn completion does not match progress state")
        self._active.authoritative_seconds = event.duration_ns / 1_000_000_000
        completed_row = self._active
        self._settle_active(0.0, completed=True, preserve_elapsed=True)
        if self._line is not None:
            self._line.completed(completed_row)

    def tick(
        self,
        elapsed_seconds: float,
        *,
        resource_detail: str | None = None,
    ) -> None:
        """Advance animation or emit one caller-rate-limited stable heartbeat."""

        if self._active is None:
            return
        if self._interactive is not None:
            self._interactive.tick()
            self._interactive.render(self._rows, elapsed_seconds)
        else:
            assert self._line is not None
            self._line.tick(self._active, elapsed_seconds, resource_detail)

    def terminate(
        self,
        termination: ProgressTermination,
        elapsed_seconds: float,
    ) -> None:
        """Finalize retained rows without constructing report or protocol truth."""

        if termination.success:
            self._settle_active(elapsed_seconds, completed=True)
        elif self._active is not None:
            self._settle_active(elapsed_seconds, completed=False)
        self._apply_authoritative_phases(termination)
        if self._interactive is not None:
            self._interactive.render(self._rows, elapsed_seconds)
            self._interactive.finish()
        else:
            assert self._line is not None
            failed = next((row for row in reversed(self._rows) if row.status == "failed"), None)
            if failed is not None:
                self._line.failed(failed)
            self._line.finish()

    def _observe_lifecycle(self, event: LifecycleProgress) -> None:
        if event.phase not in self._phase_rows:
            raise ValueError("lifecycle phase is not legal for this progress plan")
        row = self._phase_rows[event.phase]
        if self._active is row:
            return
        observed_seconds = event.observed_at_seconds
        completed_row = self._active
        self._settle_active(observed_seconds, completed=True)
        if self._line is not None and completed_row is not None:
            self._line.completed(completed_row)
        self._activate(row, observed_seconds)

    def _activate(self, row: _ProgressRow, elapsed_seconds: float) -> None:
        row.status = "running"
        row.started_seconds = elapsed_seconds
        if row not in self._rows:
            self._rows.append(row)
        self._active = row
        if self._interactive is not None:
            self._interactive.render(self._rows, elapsed_seconds)

    def _settle_active(
        self,
        elapsed_seconds: float,
        *,
        completed: bool,
        preserve_elapsed: bool = False,
    ) -> None:
        if self._active is None:
            return
        row = self._active
        if not preserve_elapsed and row.started_seconds is not None:
            row.elapsed_seconds += max(0.0, elapsed_seconds - row.started_seconds)
        row.started_seconds = None
        row.status = "done" if completed else "failed"
        self._active = None
        if self._interactive is not None:
            self._interactive.render(self._rows, elapsed_seconds)

    def _apply_authoritative_phases(self, termination: ProgressTermination) -> None:
        for row in self._phase_rows.values():
            duration = (termination.phase_durations or {}).get(row.key)
            if duration is not None:
                row.authoritative_seconds = duration
                row.status = "done"
        search = termination.boundary_search or {}
        synchronized = self._phase_rows.get(
            BoundaryCataloguePhase.TARGET_SYNCHRONIZATION
        )
        required = (
            "exact_solver_invocations",
            "decision_choice_attempts",
            "semantic_cells_verified",
        )
        if synchronized is not None and all(name in search for name in required):
            synchronized.detail = (
                "Convention calculations: available; complete calculations: "
                f"{search['exact_solver_invocations']}; possible values tried: "
                f"{search['decision_choice_attempts']}; rule-and-card combinations "
                f"proved possible: {search['semantic_cells_verified']}"
            )
