"""Persistent-cache diagnostics count actual JAX events without eager imports."""

import importlib
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest


class _Monitoring:
    """Provide only the monitoring API publicly exported by pinned JAX."""

    def __init__(self):
        """Keep fake listeners independently from each diagnostic context."""
        # Existing application listeners must survive profiler diagnostics.
        self.listeners = []

    def register_event_listener(self, callback):
        """Register a listener through the same public entry point as JAX.

        Args:
            callback: Event listener receiving a name and optional metadata.
        """
        # Keep event delivery ordered, as the pinned public implementation does.
        self.listeners.append(callback)

    def record_event(self, name, **metadata):
        """Deliver one real or irrelevant compiler event to current listeners.

        Args:
            name: Compiler's event name.
            **metadata: Extra public monitoring metadata.
        """
        # Iterate a snapshot so cleanup cannot change delivery within this event.
        for callback in tuple(self.listeners):
            callback(name, **metadata)


def _diagnostics(monkeypatch, enabled=True):
    """Load diagnostics with public-only fake JAX monitoring on context entry.

    Args:
        monkeypatch: Isolate dependency imports without importing actual JAX.
        enabled: Whether the caller enabled persistent compilation caching.

    Returns:
        Diagnostics module and its fake monitoring source.
    """
    # No XLA runtime or actual compilation is needed to check event attribution.
    module = importlib.import_module("obl.obl_train.hsm_profiler.cache_diagnostics")
    module = importlib.reload(module)
    monitoring = _Monitoring()
    fake = SimpleNamespace(
        monitoring=monitoring,
        config=SimpleNamespace(jax_enable_compilation_cache=enabled),
    )
    monkeypatch.setitem(sys.modules, "jax", fake)
    return module, monitoring


def test_cache_diagnostics_import_does_not_load_jax():
    """Keep command parsing and the worker socket available before JAX imports."""
    # Check a fresh interpreter so unrelated tests cannot hide an eager import.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from obl.obl_train.hsm_profiler.cache_diagnostics import "
            "compilation_diagnostics; context = compilation_diagnostics(); "
            'assert "jax" not in sys.modules',
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == result.stderr == ""


def test_cache_diagnostics_count_actual_events_and_preserve_other_listeners(
    monkeypatch,
    capsys,
):
    """Report genuine cache hits and detach context state without global clearing.

    Args:
        monkeypatch: Provide a public-only fake of the pinned monitoring API.
        capsys: Check that diagnostics stay on stderr, outside semantic output.
    """
    # Ineligible events and events outside the context cannot inflate this report.
    module, monitoring = _diagnostics(monkeypatch)
    seen = []
    monitoring.register_event_listener(lambda name, **metadata: seen.append(name))
    eligible = "/jax/compilation_cache/compile_requests_use_cache"
    hit = "/jax/compilation_cache/cache_hits"
    with module.compilation_diagnostics():
        for event in (eligible, hit, eligible, eligible, hit, "/jax/unrelated"):
            monitoring.record_event(event, source="test")
    first = capsys.readouterr()
    assert first.out == ""
    assert "2 hits / 3 eligible compilations" in first.err
    assert "tracing and lowering still run" in first.err
    monitoring.record_event(hit)
    assert seen[-1] == hit
    assert capsys.readouterr().err == ""
    with module.compilation_diagnostics():
        monitoring.record_event(eligible)
    assert "0 hits / 1 eligible compilations" in capsys.readouterr().err
    assert len(monitoring.listeners) <= 2


def test_cache_diagnostics_respect_disabled_cache(monkeypatch, capsys):
    """Distinguish disabled caching from a cache miss without changing configuration.

    Args:
        monkeypatch: Supply JAX's disabled cache setting.
        capsys: Capture the diagnostic summary.
    """
    # The profiler observes the caller's configuration rather than enabling it.
    module, _ = _diagnostics(monkeypatch, enabled=False)
    with module.compilation_diagnostics():
        pass
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Persistent cache: disabled" in captured.err
    assert sys.modules["jax"].config.jax_enable_compilation_cache is False


def test_cache_diagnostics_close_after_compilation_failure(monkeypatch, capsys):
    """Release attempt-local counters when compilation raises an exception.

    Args:
        monkeypatch: Supply public monitoring without compiling an executable.
        capsys: Capture the final cache summary after failure.
    """
    # Cleanup must leave the original exception and unrelated listeners intact.
    module, monitoring = _diagnostics(monkeypatch)
    with pytest.raises(ValueError, match="compilation failed"):
        with module.compilation_diagnostics():
            monitoring.record_event("/jax/compilation_cache/compile_requests_use_cache")
            raise ValueError("compilation failed")
    assert "0 hits / 1 eligible compilations" in capsys.readouterr().err
    monitoring.record_event("/jax/compilation_cache/cache_hits")
    assert capsys.readouterr().err == ""


def test_measure_cache_exposes_silent_scoped_counts(monkeypatch, capsys):
    """Expose compiler cache evidence without printing a second diagnostic.

    Args:
        monkeypatch: Supply public monitoring without compiling an executable.
        capsys: Verify measurement does not write to either output stream.
    """
    # A nested compilation contributes to its own scope and the invocation total.
    module, monitoring = _diagnostics(monkeypatch)
    eligible = "/jax/compilation_cache/compile_requests_use_cache"
    hit = "/jax/compilation_cache/cache_hits"
    with module.measure_cache() as total:
        monitoring.record_event(eligible)
        with module.measure_cache() as selected:
            monitoring.record_event(eligible)
            monitoring.record_event(hit)
        monitoring.record_event(eligible)
    assert (total.hits, total.eligible, total.enabled) == (1, 3, True)
    assert (selected.hits, selected.eligible, selected.enabled) == (1, 1, True)
    monitoring.record_event(hit)
    assert (total.hits, selected.hits) == (1, 1)
    assert len(monitoring.listeners) == 1
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_measure_cache_counts_background_work_and_cleans_up_on_failure(monkeypatch):
    """Keep compiler-thread events and detach counters even when work fails.

    Args:
        monkeypatch: Supply the public monitoring source for another thread.
    """
    # Backend compilation can emit events on the paired compiler's worker thread.
    module, monitoring = _diagnostics(monkeypatch)
    with pytest.raises(ValueError, match="compilation failed"):
        with module.measure_cache() as counts:
            thread = threading.Thread(
                target=monitoring.record_event,
                args=("/jax/compilation_cache/compile_requests_use_cache",),
            )
            thread.start()
            thread.join(timeout=5)
            assert not thread.is_alive()
            raise ValueError("compilation failed")
    assert (counts.hits, counts.eligible, counts.enabled) == (0, 1, True)
    monitoring.record_event("/jax/compilation_cache/cache_hits")
    assert counts.hits == 0


def test_measure_cache_preserves_disabled_state_without_output(monkeypatch, capsys):
    """Distinguish disabled caching without installing a monitoring listener.

    Args:
        monkeypatch: Supply disabled persistent-cache configuration.
        capsys: Capture any accidental measurement output.
    """
    # The caller can report a cold compile when persistent caching is disabled.
    module, monitoring = _diagnostics(monkeypatch, enabled=False)
    with module.measure_cache() as counts:
        monitoring.record_event("/jax/compilation_cache/compile_requests_use_cache")
    assert (counts.hits, counts.eligible, counts.enabled) == (0, 0, False)
    assert not monitoring.listeners
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
