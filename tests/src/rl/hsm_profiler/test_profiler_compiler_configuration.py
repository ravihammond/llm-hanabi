"""Keep profiler compiler defaults early, repeatable, and subordinate to users."""

from dataclasses import replace
import os
import shlex
import sys
from types import SimpleNamespace

import pytest

from rl.hsm_profiler import command
from rl.hsm_profiler import compiler_configuration
from rl.hsm_profiler.configuration import parse_args

_DEFAULT_PASS = "--xla_disable_hlo_passes=while-loop-invariant-code-motion"
_DEFAULT_SPLIT = "--xla_cpu_parallel_codegen_split_count=64"
_DEFAULT_BACKEND = "--xla_backend_extra_options=--enable-misched=false"
_DEFAULT_OPTIMIZATION = "--xla_backend_optimization_level=1"
_DEFAULT_FLAGS = (
    f"{_DEFAULT_PASS} {_DEFAULT_SPLIT} {_DEFAULT_BACKEND} {_DEFAULT_OPTIMIZATION}"
)


@pytest.mark.parametrize("existing", (None, "", "--xla_cpu_enable_fast_math=false"))
def test_default_preserves_flags_and_is_idempotent(monkeypatch, existing):
    """Append the measured compiler default once without replacing other flags.

    Args:
        monkeypatch: Isolated process-environment changes for this test.
        existing: Unrelated inherited flags, or an absent environment setting.
    """
    # Existing compilation settings keep their original spelling and order.
    if existing is None:
        monkeypatch.delenv("XLA_FLAGS", raising=False)
    else:
        monkeypatch.setenv("XLA_FLAGS", existing)
    compiler_configuration.configure_compiler()
    configured = os.environ["XLA_FLAGS"]
    assert configured == (f"{existing} {_DEFAULT_FLAGS}" if existing else _DEFAULT_FLAGS)
    compiler_configuration.configure_compiler()
    assert os.environ["XLA_FLAGS"] == configured


@pytest.mark.parametrize(
    "explicit",
    (
        "--xla_disable_hlo_passes=simplify-while-loops",
        "--xla_disable_hlo_passes simplify-while-loops",
        "--xla_disable_hlo_passes=",
        "--xla_enable_hlo_passes_only=algsimp",
        "--xla_enable_hlo_passes_only algsimp",
        _DEFAULT_PASS,
    ),
)
def test_explicit_pass_selection_is_preserved(monkeypatch, explicit):
    """Leave explicit user pass configuration entirely unchanged.

    Args:
        monkeypatch: Isolated process-environment changes for this test.
        explicit: Existing disabling or allow-list setting in accepted flag form.
    """
    # A user-selected pass policy owns the decision, including an empty disable list.
    original = f'--xla_dump_to="/tmp/profiler compile" {explicit} '
    monkeypatch.setenv("XLA_FLAGS", original)
    compiler_configuration.configure_compiler()
    compiler_configuration.configure_compiler()
    assert os.environ["XLA_FLAGS"] == original


@pytest.mark.parametrize(
    "name",
    (
        "--xla_disable_hlo_passes",
        "--xla_cpu_parallel_codegen_split_count",
        "--xla_backend_extra_options",
        "--xla_backend_optimization_level",
    ),
)
def test_flag_name_inside_an_unrelated_value_does_not_override(monkeypatch, name):
    """Recognize whole flag names while retaining quoted unrelated values.

    Args:
        monkeypatch: Isolated process-environment changes for this test.
        name: Compiler flag name appearing only inside a quoted diagnostic path.
    """
    # A diagnostic path containing a pass-flag name is still just a path.
    existing = f'--xla_dump_to="/tmp/{name}=trace output"'
    monkeypatch.setenv("XLA_FLAGS", existing)
    compiler_configuration.configure_compiler()
    assert os.environ["XLA_FLAGS"] == f"{existing} {_DEFAULT_FLAGS}"
    assert shlex.split(os.environ["XLA_FLAGS"])[0].endswith("trace output")


@pytest.mark.parametrize(
    "name, value, missing",
    (
        (
            "--xla_cpu_parallel_codegen_split_count", "7",
            f"{_DEFAULT_PASS} {_DEFAULT_BACKEND} {_DEFAULT_OPTIMIZATION}",
        ),
        (
            "--xla_cpu_parallel_codegen_split_count", "8",
            f"{_DEFAULT_PASS} {_DEFAULT_BACKEND} {_DEFAULT_OPTIMIZATION}",
        ),
        (
            "--xla_backend_extra_options", "--enable-misched=true",
            f"{_DEFAULT_PASS} {_DEFAULT_SPLIT} {_DEFAULT_OPTIMIZATION}",
        ),
        (
            "--xla_backend_optimization_level", "3",
            f"{_DEFAULT_PASS} {_DEFAULT_SPLIT} {_DEFAULT_BACKEND}",
        ),
    ),
)
@pytest.mark.parametrize("form", ("equals", "space", "empty"))
def test_explicit_compiler_setting_preserves_value_and_adds_missing_defaults(
    monkeypatch, name, value, missing, form
):
    """Retain each compiler override while applying unrelated missing defaults.

    Args:
        monkeypatch: Isolated compiler environment for this test.
        name: Explicit split-count, optimization-level, or backend-options flag.
        value: User-owned value, including an entire backend option map.
        missing: Other defaults expected to accompany this user-owned flag.
        form: Equals, space-separated, or explicitly empty value syntax.
    """
    # Preserve the complete inherited text rather than reconstructing its tokens.
    suffix = {"equals": f"={value}", "space": f" {value}", "empty": "="}[form]
    original = f'--xla_dump_to="/tmp/profiler compile" {name}{suffix} '
    monkeypatch.setenv("XLA_FLAGS", original)
    compiler_configuration.configure_compiler()
    assert os.environ["XLA_FLAGS"] == f"{original} {missing}"

    # Repeated startup sees the installed pass policy and preserves every flag.
    compiler_configuration.configure_compiler()
    assert os.environ["XLA_FLAGS"] == f"{original} {missing}"


@pytest.mark.parametrize("mode", ("timing", "inspection", "serve", "capture"))
def test_each_computation_branch_configures_before_loading_work(monkeypatch, mode):
    """Apply one compiler policy before dispatching any computation workload.

    Args:
        monkeypatch: Isolated environment and inert workload replacements.
        mode: One of the existing profiler computation dispatch branches.
    """
    # Substitute inert endpoints: no JAX import, worker startup, or capture occurs.
    config = replace(
        parse_args([]),
        inspect_boundary=mode == "inspection",
        serve=mode == "serve",
        capture_game=mode == "capture",
    )
    monkeypatch.setattr(command, "parse_args", lambda argv: config)
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    monkeypatch.delenv(command.SOCKET_ENVIRONMENT, raising=False)
    observed = []

    def workload(received):
        """Record the environment seen by the first computation endpoint.

        Args:
            received: Configuration passed to the first inert computation endpoint.

        Returns:
            The sentinel exit status 19, proving dispatch to this stub.
        """
        # The stub returns before any simulation, capture, or socket work starts.
        assert received is config
        observed.append(os.environ.get("XLA_FLAGS"))
        return 19

    monkeypatch.setattr(command, "run_capture", workload)
    monkeypatch.setitem(
        sys.modules,
        "rl.hsm_profiler.worker",
        SimpleNamespace(serve=workload),
    )
    monkeypatch.setattr("rl.hsm_profiler.command.run", workload)
    assert command.main([]) == 19
    assert observed == [_DEFAULT_FLAGS]


@pytest.fixture(autouse=True)
def _restore_configuration_environment(monkeypatch):
    """Restore inherited settings even when configuration creates defaults.

    Args:
        monkeypatch: Test-local environment restoration.
    """
    # Every test owns its mutations, including defaults created by the function itself.
    for name in ("JAX_COMPILATION_CACHE_DIR", "XLA_FLAGS", "PJRT_NPROC", "NPROC"):
        original = os.environ.get(name)
        monkeypatch.setenv(name, original if original is not None else "")
        if original is None:
            monkeypatch.delenv(name)


@pytest.mark.parametrize(
    "existing, expected",
    (
        ({}, {"PJRT_NPROC": "1"}),
        ({"PJRT_NPROC": "3"}, {"PJRT_NPROC": "3"}),
        ({"NPROC": "5"}, {"NPROC": "5"}),
        ({"PJRT_NPROC": "3", "NPROC": "5"}, {"PJRT_NPROC": "3", "NPROC": "5"}),
        ({"PJRT_NPROC": ""}, {"PJRT_NPROC": ""}),
        ({"NPROC": ""}, {"NPROC": ""}),
    ),
)
def test_cpu_worker_default_preserves_explicit_settings(monkeypatch, existing, expected):
    """Default CPU workers once while preserving either inherited override.

    Args:
        monkeypatch: Isolated process-environment changes for this test.
        existing: Explicit thread settings, including intentionally empty values.
        expected: Complete worker environment after repeated configuration.
    """
    # An explicit compiler pass returns early but must not suppress worker defaults.
    names = ("PJRT_NPROC", "NPROC")
    for name in names:
        monkeypatch.delenv(name, raising=False)
    for name, value in existing.items():
        monkeypatch.setenv(name, value)
    passes = "--xla_enable_hlo_passes_only=algsimp"
    monkeypatch.setenv("XLA_FLAGS", passes)

    # User worker settings remain byte-for-byte intact on every startup call.
    compiler_configuration.configure_compiler()
    assert {name: os.environ[name] for name in names if name in os.environ} == expected
    compiler_configuration.configure_compiler()
    assert {name: os.environ[name] for name in names if name in os.environ} == expected
    assert os.environ["XLA_FLAGS"] == passes


@pytest.mark.parametrize("location", ("xdg", "home", "empty_xdg"))
def test_default_cache_directory_uses_platform_root_without_creating_it(
    monkeypatch, tmp_path, location
):
    """Choose one persistent cache directory before any computation is imported.

    Args:
        monkeypatch: Isolated environment and platform-home lookup.
        tmp_path: Parent of nonexistent cache directories for this test.
        location: Explicit XDG root, absent XDG setting, or empty XDG setting.
    """
    # Filesystem creation belongs to JAX; lightweight launchers only set defaults.
    from pathlib import Path

    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "xdg" if location == "xdg" else tmp_path / "home" / ".cache"
    if location == "home":
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    else:
        monkeypatch.setenv("XDG_CACHE_HOME", str(root) if location == "xdg" else "")
    expected = root / "jax" / "llm-hanabi"
    compiler_configuration.configure_compiler()
    compiler_configuration.configure_compiler()
    assert os.environ["JAX_COMPILATION_CACHE_DIR"] == str(expected)
    assert not root.exists()


@pytest.mark.parametrize("explicit", ("", "/tmp/user-selected-jax-cache"))
def test_explicit_cache_settings_and_disable_are_preserved(monkeypatch, explicit):
    """Leave an explicit cache path, disabled caching, and write thresholds intact.

    Args:
        monkeypatch: Isolated inherited JAX cache configuration.
        explicit: Explicit user cache directory, including an intentionally empty one.
    """
    # Default ownership never changes user policy or forces cache entries to be written.
    existing = {
        "JAX_COMPILATION_CACHE_DIR": explicit,
        "JAX_ENABLE_COMPILATION_CACHE": "false",
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "17.5",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "8192",
    }
    for name, value in existing.items():
        monkeypatch.setenv(name, value)
    compiler_configuration.configure_compiler()
    compiler_configuration.configure_compiler()
    assert {name: os.environ[name] for name in existing} == existing


@pytest.mark.parametrize(
    "passes",
    (
        "--xla_disable_hlo_passes=simplify-while-loops",
        "--xla_enable_hlo_passes_only=algsimp",
    ),
)
def test_explicit_pass_selection_does_not_skip_cache_default(
    monkeypatch, tmp_path, passes
):
    """Configure cache defaults independently from explicit compiler pass ownership.

    Args:
        monkeypatch: Isolated cache, disable, and compiler-pass environment.
        tmp_path: Existing parent of the prospective JAX cache directory.
        passes: Explicit inherited selection that causes pass configuration to return.
    """
    # Even disabled caching retains its directory default without being re-enabled.
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("XLA_FLAGS", passes)
    monkeypatch.setenv("JAX_ENABLE_COMPILATION_CACHE", "false")
    compiler_configuration.configure_compiler()
    assert os.environ["JAX_COMPILATION_CACHE_DIR"] == str(
        tmp_path / "jax" / "llm-hanabi"
    )
    assert os.environ["XLA_FLAGS"] == passes
    assert os.environ["JAX_ENABLE_COMPILATION_CACHE"] == "false"
    assert not (tmp_path / "jax").exists()
