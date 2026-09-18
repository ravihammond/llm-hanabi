"""Report actual persistent-cache events without importing JAX before startup."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import sys
import threading

_CACHE_HIT = "/jax/compilation_cache/cache_hits"
_CACHE_REQUEST = "/jax/compilation_cache/compile_requests_use_cache"
_LOCK = threading.Lock()
_REGISTERED = False


@dataclass(eq=False)
class CacheCounts:
    """Keep event counts for one active profiler compilation context."""

    hits: int = 0
    eligible: int = 0
    enabled: bool = True


_ACTIVE_COUNTS: list[CacheCounts] = []


def _record_event(event: str, **_metadata: str | int) -> None:
    """Count only actual cache hits and cache-eligible compilation requests.

    Args:
        event: Event name emitted by JAX's public monitoring interface.
        **_metadata: Optional event metadata that does not change the count.
    """
    # Compilation may run on a background thread while a context is closing.
    if event not in (_CACHE_HIT, _CACHE_REQUEST):
        return
    with _LOCK:
        for counts in _ACTIVE_COUNTS:
            if event == _CACHE_HIT:
                counts.hits += 1
            else:
                counts.eligible += 1


@contextmanager
def measure_cache() -> Iterator[CacheCounts]:
    """Observe actual cache events during one compilation scope without output.

    Import JAX only on entry so parsing and socket startup remain lightweight.
    Pinned JAX has no public per-listener removal: install one process listener
    and remove this context's counters on exit, preserving unrelated listeners.
    Each scope includes background compiler events while it remains active.
    Overlapping compilations therefore share one scope for honest attribution.

    Yields:
        Mutable counts that stop changing when this scope exits.
    """
    import jax

    global _REGISTERED
    counts = CacheCounts(enabled=jax.config.jax_enable_compilation_cache)
    # The single listener survives; completed contexts leave no retained counters.
    if counts.enabled:
        with _LOCK:
            if not _REGISTERED:
                jax.monitoring.register_event_listener(_record_event)
                _REGISTERED = True
            _ACTIVE_COUNTS.append(counts)
    try:
        yield counts
    finally:
        if counts.enabled:
            with _LOCK:
                _ACTIVE_COUNTS.remove(counts)


@contextmanager
def compilation_diagnostics() -> Iterator[None]:
    """Summarize real persistent-cache use during one profiler invocation.

    Yields:
        None while compilation and its background cache events are observed.
    """
    # Share the same observer with detailed panels, retaining the stderr summary.
    counts = None
    try:
        with measure_cache() as counts:
            yield
    finally:
        if counts is not None:
            message = (
                f"Persistent cache: {counts.hits} hits / {counts.eligible} eligible "
                "compilations; tracing and lowering still run."
            )
            if not counts.enabled:
                message = "Persistent cache: disabled."
            print(message, file=sys.stderr, flush=True)
