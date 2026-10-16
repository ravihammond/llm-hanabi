"""Measure canonical public games or compare independent before/after reports."""

import argparse
import json
import os
from pathlib import Path


def arguments():
    """Read the measurement mode before importing JAX.

    Returns:
        Parsed measurement or host-comparison arguments and output destination.
    """
    # Each invocation owns its executable cache and writes one complete report.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cold", "complete", "paired", "batch"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--before", type=Path, nargs="+",
                        help="five earlier complete reports in corresponding pair order")
    parser.add_argument("--after", type=Path, nargs="+",
                        help="five later complete reports in corresponding pair order")
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=0,
                        help="additional batch samples after the required timed permutation")
    args = parser.parse_args()
    if args.mode == "paired":
        if len(args.before or ()) != 5 or len(args.after or ()) != 5:
            parser.error("paired requires exactly five --before and five --after reports")
    elif args.before is not None or args.after is not None:
        parser.error("--before and --after are only available for paired comparison")
    if args.batch_size < 9 or args.repeats < 0:
        parser.error("--batch-size must be at least nine and --repeats nonnegative")
    return args


def measurement(args):
    """Configure JAX only when performing actual numerical measurements.

    Args:
        args: Parsed cold, complete or batch measurement request.

    Returns:
        Full synchronized measurement report.
    """
    # Set both cache guards before any benchmark imports numerical libraries.
    os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "false"
    from rl.hsm_profiler import compiler_configuration

    compiler_configuration.configure_compiler()
    import jax

    jax.config.update("jax_enable_compilation_cache", False)
    if args.mode == "cold":
        from .cold import run
        return run(args.output)
    if args.mode == "complete":
        from .paired import run_complete
        return run_complete(args.output)
    from .batch import run
    return run(args.output, args.batch_size, args.repeats)


def main():
    """Dispatch one measurement or a numerical-library-free host comparison."""
    args = arguments()
    if args.mode == "paired":
        from .paired import run
        result = run(args.before, args.after, args.output)
    else:
        result = measurement(args)

    # The full artifact is the evidence; stdout stays small enough for tool logs.
    print(json.dumps(dict(output=str(args.output), summary=result["summary"])), flush=True)
    if args.mode == "paired" and not result["summary"]["performance_gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
