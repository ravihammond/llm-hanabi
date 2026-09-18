"""Check real persistent executable reuse across isolated profiler processes."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

_PROGRAM = '''
import json
import sys
from obl.obl_train.hsm_profiler.compiler_configuration import configure_compiler
configure_compiler()
from obl.obl_train.hsm_profiler.cache_diagnostics import compilation_diagnostics
import jax
import numpy as np

@jax.jit
def calculate(values):
    """Return a small deterministic result through a real compiled executable."""
    return values * values + 3

with compilation_diagnostics():
    values = np.arange(int(sys.argv[1]), dtype=np.int32)
    result = jax.block_until_ready(calculate(values))
print(json.dumps(np.asarray(result).tolist()))
'''
_CACHE_SUMMARY = re.compile(
    r"Persistent cache: (\d+) hits / (\d+) eligible compilations; "
    r"tracing and lowering still run\."
)


def _run_compilation(cache: Path, width: int, *, enabled: bool = True):
    """Compile one tiny CPU operation in a fresh interpreter.

    Args:
        cache: Explicit isolated persistent cache location.
        width: Input array width determining executable compatibility.
        enabled: Whether this subprocess explicitly enables the cache.

    Returns:
        Captured process output after checking its exact numerical result.
    """
    # Test-only thresholds make this tiny executable eligible without changing defaults.
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("JAX_") and name != "XLA_FLAGS"
    }
    environment.update(
        JAX_PLATFORMS="cpu",
        JAX_COMPILATION_CACHE_DIR=str(cache),
        JAX_ENABLE_COMPILATION_CACHE=str(enabled).lower(),
        JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
        JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="-1",
    )
    result = subprocess.run(
        [sys.executable, "-c", _PROGRAM, str(width)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [value * value + 3 for value in range(width)]
    return result


def _cache_counts(result) -> tuple[int, int]:
    """Read the diagnostics produced by actual JAX compiler events.

    Args:
        result: Completed real-compilation subprocess with stderr captured.

    Returns:
        Persistent hit count and cache-eligible compilation request count.
    """
    # Numeric correctness alone cannot distinguish a disk hit from recompilation.
    matches = _CACHE_SUMMARY.findall(result.stderr)
    assert len(matches) == 1, result.stderr
    return tuple(int(value) for value in matches[0])


@pytest.mark.jax
def test_fresh_process_reuses_only_compatible_executables(tmp_path: Path) -> None:
    """Read a real disk-cache hit and reject an incompatible input shape.

    Args:
        tmp_path: Isolated location surviving all three fresh subprocesses.
    """
    # The first process writes the entry; the second has no in-memory JIT cache.
    cache = tmp_path / "executables"
    assert _cache_counts(_run_compilation(cache, 8)) == (0, 1)
    assert _cache_counts(_run_compilation(cache, 8)) == (1, 1)
    assert _cache_counts(_run_compilation(cache, 9)) == (0, 1)


@pytest.mark.jax
def test_explicit_disable_computes_without_creating_a_cache(tmp_path: Path) -> None:
    """Respect an explicit cache disable while executing the same computation.

    Args:
        tmp_path: Isolated location that must remain unused by compilation.
    """
    # A configured directory cannot override the explicit JAX disable setting.
    cache = tmp_path / "disabled"
    result = _run_compilation(cache, 8, enabled=False)
    assert "Persistent cache: disabled." in result.stderr
    assert not cache.exists()


@pytest.mark.jax
def test_invalid_cache_location_warns_and_computes_normally(tmp_path: Path) -> None:
    """Keep JAX's ordinary warning and compilation fallback for a bad cache.

    Args:
        tmp_path: Isolated directory containing an unusable cache location.
    """
    # A regular file cannot become a cache directory on any supported host.
    cache = tmp_path / "not-a-directory"
    cache.write_text("keep this file unchanged")
    result = _run_compilation(cache, 8)
    assert "Error reading persistent compilation cache" in result.stderr
    assert "UserWarning" in result.stderr
    assert _cache_counts(result) == (0, 1)
    assert cache.read_text() == "keep this file unchanged"
