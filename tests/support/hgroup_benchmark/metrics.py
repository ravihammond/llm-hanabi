"""Measure timing, actual array storage and explicitly scoped process memory."""

import hashlib
import json
import os
import platform
import resource
import sys
import threading
import time

import jax
import jaxlib
import numpy as np
import psutil


class RssSampler:
    """Observe native and Python resident allocations inside one timed window."""

    def __init__(self, interval=0.005):
        """Prepare a polling thread for a requested interval in seconds.

        Args:
            interval: Requested RSS sampling interval, not an exact peak promise.
        """
        # The sampling thread sees compiler allocations absent from Python heaps.
        self.interval = interval
        self.process = psutil.Process()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.baseline = self.peak = self.samples = 0

    def start(self):
        """Begin the memory window immediately before the measured operation."""
        # Earlier resident executables remain part of this absolute RSS baseline.
        self.baseline = self.peak = self.process.memory_info().rss
        self.samples = 1
        self.thread.start()

    def _sample(self):
        """Collect resident observations until the measurement window ends."""
        # Very short allocation spikes can fall between samples; report that limit.
        while not self.stopped.wait(self.interval):
            self.peak = max(self.peak, self.process.memory_info().rss)
            self.samples += 1

    def finish(self):
        """Stop polling and return scoped process measurements in bytes.

        Returns:
            Absolute RSS, baseline differences, sampling interval and limitations.
        """
        # Include the final state before releasing the measurement thread.
        self.stopped.set()
        self.thread.join()
        end = self.process.memory_info().rss
        self.peak = max(self.peak, end)
        return dict(baseline_bytes=self.baseline, sampled_peak_bytes=self.peak,
                    end_bytes=end, sampled_peak_above_baseline_bytes=self.peak - self.baseline,
                    interval_seconds=self.interval, samples=self.samples + 1,
                    method="process RSS polling; sampled peak, not exact compiler allocation")


def process_peak_rss():
    """Return the process-lifetime RSS high-water mark in bytes."""
    # Darwin uses bytes, whereas Linux reports this resource counter in KiB.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def measure(operation):
    """Time one synchronous operation and observe its resident memory window.

    Args:
        operation: Zero-argument callable; it must block asynchronous work itself.

    Returns:
        The operation result and measured seconds with scoped RSS metadata.
    """
    # Report both the sampled scope and process lifetime peak without conflating them.
    sampler = RssSampler()
    previous = process_peak_rss()
    sampler.start()
    try:
        started = time.perf_counter()
        result = operation()
        elapsed = time.perf_counter() - started
    finally:
        memory = sampler.finish()
    return result, dict(seconds=elapsed, rss=memory,
                        process_peak_before_bytes=previous,
                        process_peak_after_bytes=process_peak_rss())


def array_storage(tree):
    """Describe persistent array leaves without estimating Python object sizes.

    Args:
        tree: Actual initialized tracker arrays.

    Returns:
        Per-leaf logical sizes and unique live device-buffer storage bytes.
    """
    # Leaf totals document the representation; address deduplication avoids
    # counting a shared backing allocation twice in the physical buffer total.
    leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    descriptions, buffers = [], {}
    for path, value in leaves:
        size = int(value.size * value.dtype.itemsize)
        descriptions.append(dict(path=jax.tree_util.keystr(path), shape=list(value.shape),
                                 dtype=str(value.dtype), logical_bytes=size))
        for shard in value.addressable_shards:
            array = shard.data
            key = (str(shard.device), int(array.unsafe_buffer_pointer()))
            buffers[key] = max(buffers.get(key, 0), int(array.on_device_size_in_bytes()))
    return dict(logical_leaf_bytes=sum(row["logical_bytes"] for row in descriptions),
                unique_addressable_buffer_bytes=sum(buffers.values()), leaves=descriptions,
                note="Array buffers only; excludes Python objects, executable and allocator pools.")


def executable_memory(compiled):
    """Read backend executable buffer estimates separately from compiler RSS.

    Args:
        compiled: A lowered and compiled public operation.

    Returns:
        All available memory-analysis byte counters and the standard buffer sum.
    """
    # Estimates describe execution buffers; they are not additional RSS samples.
    analysis = compiled.memory_analysis()
    if analysis is None:
        return dict(available=False)
    sizes = {name: int(getattr(analysis, name)) for name in dir(analysis)
             if name.endswith("size_in_bytes")}
    result = dict(available=True, size_fields_bytes=sizes)
    for prefix in ("", "host_"):
        names = [prefix + name + "_size_in_bytes"
                 for name in ("argument", "output", "temp", "alias")]
        if all(name in sizes for name in names):
            result[prefix + "argument_output_temp_minus_alias_bytes"] = (
                sum(sizes[name] for name in names[:3]) - sizes[names[3]])
    return result


def machine_description():
    """Describe the initialized host and backend for reproducible comparisons.

    Returns:
        Library, device, operating-system and machine metadata.
    """
    # Backend initialization is measured separately before this metadata read.
    return dict(platform=platform.platform(), machine=platform.machine(),
                python=platform.python_version(), jax=jax.__version__, jaxlib=jaxlib.__version__,
                numpy=np.__version__, backend=jax.default_backend(),
                devices=[str(device) for device in jax.devices()], pid=os.getpid(),
                logical_cpus=os.cpu_count(), physical_cpus=psutil.cpu_count(False),
                host_memory_bytes=psutil.virtual_memory().total,
                persistent_compilation_cache_enabled=False,
                xla_flags=os.environ.get("XLA_FLAGS", ""),
                pjrt_nproc=os.environ.get("PJRT_NPROC"), nproc=os.environ.get("NPROC"))


def source_fingerprints(directory):
    """Hash implementation files as measurement provenance, never runtime input.

    Args:
        directory: Actual imported package directory.

    Returns:
        Relative Python filenames and SHA-256 hashes.
    """
    # The report identifies exactly which sources produced each measurement.
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob("*.py"))}


def write_report(destination, report):
    """Persist partial or completed measurements without losing earlier phases.

    Args:
        destination: Requested JSON artifact path.
        report: JSON-compatible measurement results collected so far.
    """
    # A sibling temporary file keeps an interrupted write from corrupting evidence.
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix(destination.suffix + ".pending")
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(destination)
