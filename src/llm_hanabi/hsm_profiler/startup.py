"""Present worker initialization without coupling computation to a terminal."""

from contextlib import redirect_stdout
import io
import sys
import threading

from llm_hanabi.cli_progress import ProgressReporter, ProgressTask

from .configuration import ProfilerConfig

_IMPORT_NOTICES = {
    "Importing submoduled environments...",
    "Submoduled environments imported successfully.",
    "Submoduled environments not found. Skipping import.",
}
_STAGES = (
    ("load", "Load runtime"),
    ("initialize", "Initialize game"),
    ("selected", "Compile HSM step"),
    ("catalogue", "Compile action analysis"),
    ("authority", "Compile game step"),
    ("report", "Prepare first report"),
)


class WorkerStartup:
    """Own startup output until calculation completes or the worker shuts down."""

    def __init__(self) -> None:
        """Retain the terminal stream before dependency stdout is captured."""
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
        try:
            self._reporter.update("load", "running")
            with redirect_stdout(self._imports):
                from obl.obl_train.conventions.h_group.profiler.presentation import (
                    boundary_result,
                )
                from obl.obl_train.conventions.h_group.profiler.runtime import (
                    BoundaryRuntime,
                )
            self._reporter.update("load", "done")
            self._reporter.update("initialize", "running")
            runtime = BoundaryRuntime(config)
            self._reporter.update("initialize", "done")
            runtime.warmup(progress=self._reporter.update)
            self._reporter.update("report", "running")
            result = boundary_result(runtime.inspect())
            self._reporter.update("report", "done")
            return runtime, result
        finally:
            self.finish()

    def finish(self) -> None:
        """Stop animation and preserve import diagnostics once, including on exit."""
        with self._lock:
            if self._finished:
                return
            self._finished = True
            self._reporter.finish()
            for line in self._imports.getvalue().splitlines(keepends=True):
                if line.strip() not in _IMPORT_NOTICES:
                    print(line, end="", file=self._output, flush=True)
