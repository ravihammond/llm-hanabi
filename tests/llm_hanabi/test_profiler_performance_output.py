"""Keep performance diagnostics in the profiler's existing terminal style."""

import io
from contextlib import contextmanager
import os
import re
import sys
from types import SimpleNamespace

import pytest

from rl.hsm_profiler import terminal

_REPORT = (
    "TECHNICAL APPENDIX\n"
    "Cold compilation time: 16544.000 ms\n"
    "Mean turn time: 20.638 ms\n"
    "Cold readiness time: 25160.000 ms\n"
    "Persistent state memory: 5,046 bytes\n"
    "Temporary buffers memory: selected 650,952 bytes; catalogue 504,248 bytes\n"
)


@pytest.mark.parametrize("plain", (False, True))
def test_performance_panel_preserves_style_and_plain_output(monkeypatch, plain):
    """Display the requested metrics in a normal panel or unchanged plain text.

    Args:
        monkeypatch: Supply a narrow receiving terminal and color environment.
        plain: Whether the user explicitly disables terminal color.
    """
    # Exercise the public presenter, including the real width and color decisions.
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(os, "get_terminal_size", lambda _: os.terminal_size((48, 24)))
    monkeypatch.setattr(stream, "fileno", lambda: 1)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    if plain:
        monkeypatch.setenv("NO_COLOR", "1")
    terminal.present(_REPORT, success=True)
    output = stream.getvalue()

    if plain:
        assert output == _REPORT
        return
    clean = re.sub(r"\x1b\[[0-9;]*m", "", output)
    assert clean.startswith("╭─ TECHNICAL APPENDIX ")
    assert clean.rstrip().splitlines()[-1].startswith("╰─")
    assert all(len(line) <= 47 for line in clean.splitlines())
    assert "PASS" not in clean and "FAIL" not in clean
    assert "650,952" in clean


class _Runtime:
    """Replace expensive external calculation while retaining startup ownership."""

    def __init__(self, config):
        """Accept the same configuration as the calculating runtime.

        Args:
            config: Parsed profiler configuration received by the inert workload.
        """

        # Retain the supplied configuration so the fake runtime matches the startup
        # constructor contract.
        self.config = config

    def warmup(self, *, progress):
        """Complete each public runtime stage in its normal callback order.

        Args:
            progress: Callback receiving the ordered startup stage and status updates.
        """
        # Selected and catalogue share one compilation interval in startup output.
        for stage in ("selected", "catalogue", "authority"):
            progress(stage, "running")
            progress(stage, "done")

    def inspect(self):
        """Return a ready report without printing its full game contents.

        Returns:
            Minimal report with unavailable performance measurements.
        """

        # Return the minimal ready report with performance measurements explicitly
        # unavailable.
        return {"performance": None}


@contextmanager
def _diagnostics():
    """Emit an import diagnostic and a final cache summary around runtime work.

    Yields:
        None while startup runs between the two diagnostic messages.
    """

    # Print the retained dependency diagnostic before yielding, then emit the final cache
    # summary.
    print("Retained dependency diagnostic")
    yield
    print("Persistent cache: no calculation in this test.", file=sys.stderr)


def test_worker_prints_performance_after_finished_startup(monkeypatch, capsys):
    """Keep startup rows and warnings before the standalone performance panel.

    Args:
        monkeypatch: Replace external calculation modules without importing JAX.
        capsys: Capture normal noninteractive startup output.
    """
    from rl.hsm_profiler import startup
    from rl.hsm_profiler.configuration import parse_args

    # Report identity is irrelevant here; startup must preserve and display it.
    monkeypatch.setattr(startup, "compilation_diagnostics", _diagnostics)
    monkeypatch.setitem(
        sys.modules,
        "rl.conventions.h_group.profiler.runtime",
        SimpleNamespace(BoundaryRuntime=_Runtime),
    )
    monkeypatch.setitem(
        sys.modules,
        "rl.conventions.h_group.profiler.presentation",
        SimpleNamespace(boundary_result=lambda result: result),
    )
    runtime, result = startup.WorkerStartup().initialize(parse_args([]))
    output = capsys.readouterr()
    assert isinstance(runtime, _Runtime)
    assert result == {"performance": None}
    assert (
        output.out.index("Prepare first report")
        < output.out.index("Retained dependency diagnostic")
        < output.out.index("TECHNICAL APPENDIX")
    )
    assert output.out.count("TECHNICAL APPENDIX") == 1
    assert "N/A" in output.out
    assert "GAME STATE" not in output.out
    assert "Persistent cache:" in output.err
