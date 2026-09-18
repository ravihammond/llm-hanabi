"""Lightweight shared progress rendering for interactive and redirected CLIs."""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass
from time import perf_counter

_SETUP_RUNNING_FRAMES = (": ", "\u02d9\u02d9", " :", "..")
_SETUP_ANIMATION_INTERVAL_SECONDS = 0.16


@dataclass
class ProgressTask:
    """Retain the visible status and optional timing of one lifecycle task."""

    task_id: str
    label: str
    status: str = "wait"
    detail: str | None = None
    started_at: float | None = None
    finished_at: float | None = None


class ProgressReporter:
    """Animate started tasks and retain their final status lines."""

    def __init__(
        self,
        tasks: list[ProgressTask],
        *,
        file=None,
        animation_interval_seconds: float = _SETUP_ANIMATION_INTERVAL_SECONDS,
        interactive: bool | None = None,
        show_elapsed: bool = False,
    ) -> None:
        """Configure lifecycle task rendering and its animation resources.

        Args:
            tasks: Ordered tasks whose status rows will be displayed.
            file: Output stream; defaults to standard output.
            animation_interval_seconds: Delay between animation frames.
            interactive: Explicit terminal mode, or None to detect stream capabilities.
            show_elapsed: Whether task details include elapsed seconds.
        """

        # Retain task order and allocate one lock and stop signal for the animation.
        self._show_elapsed = show_elapsed
        self._tasks = tasks
        self._task_by_id = {task.task_id: task for task in tasks}
        self._file = file if file is not None else sys.stdout
        self._interactive = (
            supports_ansi_control(self._file) if interactive is None else interactive
        )
        self._rendered = False
        self._rendered_task_count = 0
        self._visible_task_ids: list[str] = []
        self._visible_task_id_set: set[str] = set()
        self._running_frame_index = 0
        self._animation_interval_seconds = animation_interval_seconds
        self._animation_stop = threading.Event()
        self._animation_thread: threading.Thread | None = None
        self._lock = threading.RLock()

    def __enter__(self):
        """Start terminal animation for this context.

        Returns:
            This progress display after its animation starts.
        """

        # Start the shared animation when the caller opens the progress context.
        self.start()
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        """Stop terminal animation on completion or failure.

        Args:
            _exc_type: Exception type supplied by the context manager protocol.
            _exc: Exception supplied by the context manager protocol.
            _traceback: Traceback supplied by the context manager protocol.
        """

        # Join the animation even when the surrounding operation raises.
        self.finish()

    def start(self) -> None:
        """Start progress animation when interactive output is available."""

        # Animate only an interactive reporter that has not already finished.
        if self._interactive and not self._animation_stop.is_set():
            self._start_animation_loop()

    def finish(self) -> None:
        """Stop progress animation and flush its final output."""

        # Stop the background writer before flushing the final terminal frame.
        self._stop_animation_loop()
        if self._interactive and self._rendered:
            self._file.flush()

    def update(self, task_id: str, status: str, detail: str | None = None) -> None:
        """Record task progress and refresh its visible status.

        Args:
            task_id: Identifier of the task being updated.
            status: Current lifecycle status.
            detail: Optional text displayed after the task label.
        """

        # Serialize updates, then reveal and time each task when it first starts.
        with self._lock:
            if self._animation_stop.is_set():
                return
            task = self._task_by_id.get(task_id)
            if task is None:
                print_status(status, task_id, detail, file=self._file)
                return
            is_visible = task_id in self._visible_task_id_set
            if not is_visible and status != "running":
                task.status = status
                task.detail = detail
                return
            if not is_visible:
                self._visible_task_ids.append(task_id)
                self._visible_task_id_set.add(task_id)
            if task.status != "running" and status == "running":
                self._running_frame_index = 0
                task.started_at = perf_counter()
                task.finished_at = None
            task.status = status
            task.detail = detail
            if status in {"done", "failed"} and task.finished_at is None:
                task.finished_at = perf_counter()
            if self._interactive:
                self._render()
            elif status in {"done", "failed"}:
                print(self._format_task(task), file=self._file, flush=True)

    def _render(self) -> None:
        """Render progress while holding the output lock."""

        # Hold the output lock while replacing the visible rows.
        with self._lock:
            self._render_locked()

    def _render_locked(self) -> None:
        """Refresh all visible task rows under the output lock."""

        # Move back over the previous frame before drawing the current visible tasks.
        visible_tasks = [
            self._task_by_id[task_id] for task_id in self._visible_task_ids
        ]
        if not visible_tasks:
            return
        if self._rendered:
            print(f"\033[{self._rendered_task_count}F", end="", file=self._file)
        for task in visible_tasks:
            print("\033[2K" + self._format_task(task), file=self._file)
        self._rendered = True
        self._rendered_task_count = len(visible_tasks)
        self._file.flush()

    def _format_task(self, task: ProgressTask) -> str:
        """Format one task using the current animation frame.

        Args:
            task: Task whose current status is being formatted.

        Returns:
            The formatted task row for the current animation frame.
        """

        # Freeze completed durations and keep running durations tied to the clock.
        detail = task.detail
        if self._show_elapsed and task.started_at is not None:
            end = task.finished_at if task.finished_at is not None else perf_counter()
            elapsed = f"{end - task.started_at:.1f} s"
            detail = f"{detail}  {elapsed}" if detail else elapsed
        return format_status(
            task.status,
            task.label,
            detail,
            file=self._file,
            running_frame=self._running_frame_index,
        )

    def _start_animation_loop(self) -> None:
        """Start the progress animation thread once."""

        # Create at most one background writer for this reporter.
        if self._animation_thread is not None:
            return
        self._animation_thread = threading.Thread(
            target=self._animation_loop,
            name="cli-progress",
            daemon=True,
        )
        self._animation_thread.start()

    def _stop_animation_loop(self) -> None:
        """Stop and join the progress animation thread."""

        # Signal shutdown under the lock, then join outside it to avoid deadlock.
        with self._lock:
            self._animation_stop.set()
        thread = self._animation_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()

    def _animation_loop(self) -> None:
        """Advance animation while a visible task is running."""

        # Wait between frames and redraw only while a visible task is running.
        while not self._animation_stop.wait(self._animation_interval_seconds):
            with self._lock:
                if self._animation_stop.is_set():
                    return
                if not any(
                    self._task_by_id[task_id].status == "running"
                    for task_id in self._visible_task_ids
                ):
                    continue
                self._running_frame_index = (self._running_frame_index + 1) % len(
                    _SETUP_RUNNING_FRAMES
                )
                self._render_locked()


def print_status(
    status: str, label: str, detail: str | None = None, *, file=None
) -> None:
    """Print one complete setup status line.

    Args:
        status: Current lifecycle status.
        label: Human-readable task label.
        detail: Optional text displayed after the task label.
        file: Output stream; defaults to standard output.
    """

    # Render a complete status line to the selected stream and flush it.
    if file is None:
        file = sys.stdout
    print(format_status(status, label, detail, file=file), file=file, flush=True)


def format_status(
    status: str,
    label: str,
    detail: str | None = None,
    *,
    file=None,
    running_frame: int = 0,
) -> str:
    """Format a status indicator, task label, and optional detail.

    Args:
        status: Current lifecycle status.
        label: Human-readable task label.
        detail: Optional text displayed after the task label.
        file: Output stream; defaults to standard output.
        running_frame: Index of the currently displayed animation frame.

    Returns:
        Formatted status, aligned task label, and optional detail.
    """

    # Combine the indicator, aligned label, and optional detail in one row.
    if file is None:
        file = sys.stdout
    status_text = format_indicator(
        status,
        file=file,
        running_frame=running_frame,
    )
    detail_text = detail or ""
    return f"  {status_text} {label:<24} {detail_text}".rstrip()


def format_indicator(
    status: str,
    *,
    file=None,
    running_frame: int = 0,
) -> str:
    """Format the current task status or animation frame.

    Args:
        status: Current lifecycle status.
        file: Output stream; defaults to standard output.
        running_frame: Index of the currently displayed animation frame.

    Returns:
        Styled task status or the current animation frame.
    """

    # Select the current frame or final symbol before applying terminal styling.
    if file is None:
        file = sys.stdout
    indicator_texts = {
        "wait": "--",
        "done": "OK",
        "failed": "!!",
    }
    colors = {
        "wait": "2",
        "running": "34",
        "done": "32",
        "failed": "31",
    }
    if status == "running":
        raw_status = _SETUP_RUNNING_FRAMES[running_frame % len(_SETUP_RUNNING_FRAMES)]
    else:
        raw_status = indicator_texts.get(status, status.upper()[:2].ljust(2))
    return _style_indicator(raw_status, colors.get(status, "0"), file=file)


def _style_indicator(text: str, code: str, *, file=None) -> str:
    """Apply setup indicator styling when supported.

    Args:
        text: Unstyled status indicator.
        code: ANSI style code for the status indicator.
        file: Output stream; defaults to standard output.

    Returns:
        The original text or its ANSI-styled form.
    """

    # Keep redirected output plain and decorate only capable terminals.
    if file is None:
        file = sys.stdout
    if not supports_ansi_control(file):
        return text
    return f"\033[{code}m{text}\033[0m"


def supports_ansi_control(file) -> bool:
    """Check whether the output supports terminal control sequences.

    Args:
        file: Output stream; defaults to standard output.

    Returns:
        Whether the stream is a supported interactive terminal.
    """

    # Require both an interactive stream and a usable terminal declaration.
    return bool(
        hasattr(file, "isatty")
        and file.isatty()
        and os.environ.get("TERM") not in {None, "dumb"}
    )
