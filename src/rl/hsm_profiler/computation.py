"""Configure and observe computation only in the process doing profiler work."""

from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def computation() -> Iterator[None]:
    """Select inline CPU dispatch before loading a profiler workload.

    Keep JAX imports behind the existing calculation boundary, after command
    parsing, capture confirmation, or worker socket startup. Cache diagnostics
    retain their ordinary lifetime and observe all subsequent compilation.
    Dispatch is a process setting read when JAX creates its CPU backend.

    Yields:
        None while the caller performs its ordinary profiler workload.
    """
    from .cache_diagnostics import compilation_diagnostics

    # Observe imports and work in the same scope as every existing entrypoint.
    with compilation_diagnostics():
        import jax

        # Execute CPU calls inline before computation modules create the backend.
        jax.config.update("jax_cpu_enable_async_dispatch", False)
        yield
