"""Present worker initialization without coupling computation to a terminal."""

from contextlib import ExitStack, redirect_stdout
import io
import sys
import threading

from rl.cli.cli_progress import ProgressReporter, ProgressTask

from .computation import computation
from .configuration import ProfilerConfig
from .performance import finish_imports, mark_import_start, render_performance
from .terminal import present

_IMPORT_NOTICES = {
    "Importing submoduled environments...",
    "Submoduled environments imported successfully.",
    "Submoduled environments not found. Skipping import.",
}
_STAGES = (
    ("load", "Load runtime"),
    ("initialize", "Initialize game"),
    ("compilation", "Compile HSM + analysis"),
    ("authority", "Compile game step"),
    ("report", "Prepare first report"),
)


class WorkerStartup:
    """Own startup output until calculation completes or the worker shuts down."""

    def __init__(self) -> None:
        """Retain the terminal stream before dependency stdout is captured.
        """

        # Capture the real terminal and initialize progress before redirecting dependency output.
        self._output = sys.stdout
        self._imports = io.StringIO()
        self._reporter = ProgressReporter(
            [ProgressTask(stage, label) for stage, label in _STAGES],
            file=self._output,
            show_elapsed=True,
        )
        self._lock = threading.Lock()
        self._finished = False

    def initialize(self, config: ProfilerConfig):
        """Warm the real runtime and return its first completed boundary result.

        Args:
            config: The worker's game configuration.

        Returns:
            The warmed runtime and its formatted boundary-zero result.
        """
        print("\nStartup", file=self._output, flush=True)
        self._reporter.start()
        with ExitStack() as contexts:
            try:
                self._reporter.update("load", "running")
                mark_import_start()
                with redirect_stdout(self._imports):
                    # Capture JAX's import notices before observing compilation.
                    contexts.enter_context(computation())
                    from rl.hsm_profiler.presentation import (
                        boundary_result,
                    )
                    from rl.hsm_profiler.runtime import (
                        BoundaryRuntime,
                    )
                finish_imports()
                self._reporter.update("load", "done")
                self._reporter.update("initialize", "running")
                runtime = BoundaryRuntime(config)
                self._reporter.update("initialize", "done")
                runtime.warmup(progress=self._progress)
                self._reporter.update("report", "running")
                result = boundary_result(runtime.inspect())
                self._reporter.update("report", "done")
            finally:
                # Stop animation before the cache context prints its summary.
                self.finish()
        # Completed progress and retained warnings must precede the final panel.
        present(
            "TECHNICAL APPENDIX\n" + render_performance(result.get("performance")),
            success=True,
        )
        return runtime, result

    def _progress(self, stage: str, status: str) -> None:
        """Report selected and catalogue preparation as one complete interval.

        Args:
            stage: Runtime compilation stage supplied by warmup.
            status: Running or completed state of that stage.
        """
        # The selected start and catalogue finish enclose their shared preparation.
        if stage in ("selected", "catalogue"):
            if (stage, status) not in (("selected", "running"), ("catalogue", "done")):
                return
            stage = "compilation"
        self._reporter.update(stage, status)

    def finish(self) -> None:
        """Stop animation and preserve import diagnostics once, including on exit.
        """

        # Use the lock to finish once, then replay only retained dependency diagnostics.
        with self._lock:
            if self._finished:
                return
            self._finished = True
            self._reporter.finish()
            for line in self._imports.getvalue().splitlines(keepends=True):
                if line.strip() not in _IMPORT_NOTICES:
                    print(line, end="", file=self._output, flush=True)
