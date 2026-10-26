"""Run unchanged benchmarks or verification against an isolated package copy."""

import argparse
from pathlib import Path
import runpy
import sys


def main():
    """Select an isolated source package before loading numerical code.

    Command-line arguments choose the package directory and the module to run.
    Remaining arguments are passed through to that module unchanged.

    Returns:
        None. The selected module handles its own reports and exit status.
    """
    # Find the requested package before importing the convention namespace.
    # A partial copy would mix implementations, so require its package entry.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--module", default="tests.support.hgroup_benchmark")
    args, remaining = parser.parse_known_args()
    package = args.overlay.resolve() / "h_group"
    if not (package / "__init__.py").is_file():
        parser.error("overlay must contain a complete h_group package")
    import rl.conventions

    # Ordinary imports resolve the isolated package while all callers, replay
    # logic and protected comparisons remain their unchanged repository code.
    rl.conventions.__path__ = [str(package.parent), *rl.conventions.__path__]
    sys.argv = [args.module, *remaining]
    runpy.run_module(args.module, run_name="__main__")


if __name__ == "__main__":
    main()
