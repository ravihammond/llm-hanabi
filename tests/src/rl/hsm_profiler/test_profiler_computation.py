"""Configure CPU dispatch before public profiler workloads create a backend."""

import sys
from types import SimpleNamespace

import pytest

from rl.hsm_profiler import command
from rl.hsm_profiler.configuration import parse_args


class _Configuration:
    """Expose the public JAX configuration needed by startup and diagnostics."""

    jax_enable_compilation_cache = False
    jax_cpu_enable_async_dispatch = True

    def update(self, name, value):
        """Retain a public configuration update for the workload to observe.

        Args:
            name: Public JAX setting being changed.
            value: Requested setting value.
        """
        # The workload reads configuration just as backend creation would.
        setattr(self, name, value)


@pytest.fixture
def runtime_configuration(monkeypatch):
    """Supply configuration without loading JAX or creating a backend.

    Args:
        monkeypatch: Isolated module and environment replacements.

    Returns:
        Mutable configuration observed by the first computation endpoint.
    """
    # Exercise real command dispatch and diagnostics with an inert dependency.
    settings = _Configuration()
    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(config=settings))
    monkeypatch.delenv(command.SOCKET_ENVIRONMENT, raising=False)
    return settings


@pytest.mark.parametrize("arguments", ([], ["--inspect-boundary"]))
def test_standalone_workload_receives_inline_dispatch(
    monkeypatch, runtime_configuration, arguments
):
    """Configure timing and inspection before their computation endpoint.

    Args:
        monkeypatch: Replace expensive work at the command's existing seam.
        runtime_configuration: Inert public JAX configuration.
        arguments: Timing or standalone inspection arguments.
    """
    # Returning a sentinel proves that the ordinary workload was reached.
    def run(config):
        """Observe dispatch at the first computation call.

        Args:
            config: Parsed workload settings.

        Returns:
            A sentinel exit status from the substituted workload.
        """
        # Backend work must start with inline CPU dispatch already selected.
        assert runtime_configuration.jax_cpu_enable_async_dispatch is False
        return 19

    monkeypatch.setattr(command, "run", run)
    assert command.main(arguments) == 19


@pytest.mark.parametrize("batch", (False, True))
def test_confirmed_capture_receives_inline_dispatch(
    monkeypatch, tmp_path, runtime_configuration, batch
):
    """Configure both capture entrypoints after confirmation and before work.

    Args:
        monkeypatch: Replace capture and storage without generating a game.
        tmp_path: Inert output coordinate outside protected storage.
        runtime_configuration: Inert public JAX configuration.
        batch: Whether the command requests the existing batch entrypoint.
    """
    # Stub producers and writers; this test never captures or saves a game.
    def capture(config, **kwargs):
        """Observe configuration where real capture would create its runtime.

        Args:
            config: Parsed capture settings.
            **kwargs: Optional shared runtime bank from batch capture.

        Returns:
            An inert document consumed only by the substituted writer.
        """
        # Both confirmed paths must reach their producer with the same policy.
        assert runtime_configuration.jax_cpu_enable_async_dispatch is False
        return {}

    target = command.CaptureTarget(tmp_path / "unused.json")
    monkeypatch.setattr(command, "resolve_capture_target", lambda config: target)
    monkeypatch.setattr(command, "approved_game_paths", lambda: (target.path,))
    monkeypatch.setattr(command, "confirm_replacement", lambda message: True)
    monkeypatch.setattr(command, "read_capture_config", lambda path, config: config)
    monkeypatch.setattr(command, "write_capture", lambda document, target: 0)
    monkeypatch.setitem(
        sys.modules, "rl.hsm_profiler.capture", SimpleNamespace(capture_game=capture)
    )
    arguments = ["--capture-game", *(["--all"] if batch else [])]
    assert command.main(arguments) == 0


def test_worker_configures_before_runtime_construction(
    monkeypatch, runtime_configuration, capsys
):
    """Configure the calculation owner before constructing its first runtime.

    Args:
        monkeypatch: Replace the backend-owning runtime at its public boundary.
        runtime_configuration: Inert public JAX configuration.
        capsys: Capture diagnostics emitted after the simulated startup failure.
    """
    from rl.hsm_profiler.startup import WorkerStartup

    # Stop at construction: no JAX work, warmup, socket, or game is needed.
    def runtime(config):
        """Observe configuration at construction and simulate a startup error.

        Args:
            config: Worker game settings.

        Raises:
            RuntimeError: A deliberate failure after configuration is observed.
        """
        # Cleanup must preserve this ordinary workload exception.
        assert runtime_configuration.jax_cpu_enable_async_dispatch is False
        raise RuntimeError("runtime construction failed")

    monkeypatch.setitem(
        sys.modules, "rl.hsm_profiler.runtime", SimpleNamespace(BoundaryRuntime=runtime)
    )
    monkeypatch.setitem(
        sys.modules, "rl.hsm_profiler.presentation",
        SimpleNamespace(boundary_result=lambda result: result),
    )
    with pytest.raises(RuntimeError, match="runtime construction failed"):
        WorkerStartup().initialize(parse_args([]))
    assert "Persistent cache: disabled" in capsys.readouterr().err


@pytest.mark.parametrize("batch", (False, True))
def test_declined_capture_never_imports_jax(monkeypatch, tmp_path, batch):
    """Keep cancellation ahead of runtime configuration for both capture modes.

    Args:
        monkeypatch: Refuse confirmation and prohibit importing computation.
        tmp_path: Inert existing-output coordinate outside protected storage.
        batch: Whether to decline the existing batch entrypoint.
    """
    # No producer or file access is required to establish refusal behavior.
    target = command.CaptureTarget(tmp_path / "unused.json", replace_existing=True)
    monkeypatch.setattr(command, "resolve_capture_target", lambda config: target)
    monkeypatch.setattr(command, "approved_game_paths", lambda: (target.path,))
    monkeypatch.setattr(command, "confirm_replacement", lambda message: False)
    monkeypatch.setitem(sys.modules, "jax", None)
    arguments = ["--capture-game", *(["--all"] if batch else [])]
    assert command.main(arguments) == 0
