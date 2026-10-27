"""Measure genuine violating-clue histories without capturing semantic answers."""

import argparse
import json
import os
from pathlib import Path
import time


PREFIX = (12, 4, 38, 24, 37, 7, 13, 4, 29, 13, 4, 30, 4, 5, 1,
          42, 5, 5, 1, 2, 40, 2, 25, 10, 4, 0, 7, 42, 2, 2)
SUFFIXES = {"corrected": (33, 12, 6), "uncorrected": (33, 5, 7),
            "repeated": (33, 28, 7)}


def _measure(runtime):
    """Replay three physical histories through the public selected operation.

    Args:
        runtime: Compiled canonical tracker and real Hanabi authority driver.

    Returns:
        Raw synchronous turn times and selected convention verdicts.

    Raises:
        AssertionError: A physical transition leaves the tracker unresolved.
    """
    # Every branch starts from the same real seeded deal. Only public actions,
    # not approved snapshots or prepared semantic states, enter the tracker.
    rows = []
    for name, suffix in SUFFIXES.items():
        runtime.reset(8)
        for turn, action in enumerate(PREFIX + suffix):
            started = time.perf_counter()
            result = runtime.advance(action)
            elapsed = time.perf_counter() - started
            assert not bool(result.unresolved[0])
            assert not bool(result.capacity_overflow[0])
            rows.append(dict(branch=name, turn=turn, action=action,
                             focused=turn >= len(PREFIX), seconds=elapsed,
                             follows=bool(result.follows[0]),
                             violations=bool(result.violations[0])))
    return rows


def run(output):
    """Warm and measure the same violating prefixes in one fresh process.

    Args:
        output: Destination for raw timing and memory evidence.
    """
    # Match the complete-game compiler policy without enabling a persistent
    # executable cache or timing host reporting work.
    os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "false"
    from rl.hsm_profiler import compiler_configuration

    compiler_configuration.configure_compiler()
    import jax
    from . import metrics, paired, runtime as runtime_lib

    jax.config.update("jax_enable_compilation_cache", False)
    executable, preparation = paired.compile_operations()
    runtime = runtime_lib.JaxRuntime(executable)
    warmup = _measure(runtime)
    measured = _measure(runtime)
    focused = [row for row in measured if row["focused"]]

    # These are prefix measurements, not complete-game performance claims.
    # Preserve every raw sample, including any maximum or changed verdict.
    report = dict(seed=8, prefix=PREFIX, suffixes=SUFFIXES,
                  preparation=preparation, warmup=warmup, measured=measured,
                  summary=paired.summarize(measured),
                  focused_summary=paired.summarize(focused),
                  final_tracker_arrays=metrics.array_storage(runtime.state))
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(output=str(output), summary=report["focused_summary"])))


def main():
    """Read one output path before loading numerical libraries."""
    # A standalone command keeps this measurement serial with other HSM work.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
