"""Measure every catalogue boundary in the five-player seed 0–9 corpus.

Run through uv with a writable JAX compilation cache and no other heavy work.
Each JSON output line records one complete game. This supplements the separate
selected-rollout profiler commands; it does not measure fresh cold compilation.
"""

import json

from rl.hsm_profiler.compiler_configuration import configure_compiler
from rl.hsm_profiler.computation import computation
from rl.hsm_profiler.configuration import parse_args


def inspect_boundary(runtime, boundary):
    """Measure a production catalogue and reject incomplete convention results.

    Args:
        runtime: Initialized production boundary runtime.
        boundary: Expected number of actions already advanced.

    Returns:
        The unchanged canonical report with its synchronized call duration.
    """
    # Every decision is inspected before advancement, including the terminal move.
    assert not runtime.terminal
    report = runtime.inspect()
    assert report.replay_boundary == boundary
    assert not report.existing_capacity_overflow
    assert not any(row["capacity_overflow"] for row in report.actions)
    return report


def measure_game(runtime, seed, actions):
    """Record catalogue timings while replaying one complete canonical history.

    Args:
        runtime: Production runtime retaining compiled operations across resets.
        seed: Seed for the next independent game.
        actions: Complete existing profiler corpus action sequence.

    Returns:
        JSON-compatible timings, peak allocations, and completion evidence.
    """
    # Reset changes only the game; every seed uses the same measured executable.
    runtime.reset(seed)
    samples, state_bytes = [], 0
    temporary = {"selected": 0, "catalogue": 0}
    for boundary, action in enumerate(actions):
        report = inspect_boundary(runtime, boundary)
        samples.append({"boundary": boundary,
                        "seconds": report.timings["catalogue_hsm_call"]})
        state_bytes = max(state_bytes, report.hsm_state_bytes)
        for stage in temporary:
            temporary[stage] = max(
                temporary[stage], report.performance["buffers"][stage]["temporary"]
            )
        # A real selected step must agree with the preceding canonical catalogue.
        expected = report.snapshot["actions"][action]
        actual = runtime.advance(action)
        assert actual == {name: expected[name] for name in ("follows", "violations")}
        assert not bool(runtime.state.capacity_overflow[0])

    assert runtime.terminal
    assert len(runtime.played_actions) == len(actions)
    return {
        "seed": seed, "action_count": len(actions), "terminal": runtime.terminal,
        "score": int(runtime.authority.score), "catalogue_samples": samples,
        "maximum_catalogue_seconds": max(row["seconds"] for row in samples),
        "persistent_bytes": state_bytes, "temporary_bytes": temporary,
    }


def main():
    """Measure ten complete games sequentially through the existing runtime."""
    # Reuse CLI computation settings and corpus data without reimplementing inference.
    configure_compiler()
    with computation():
        from rl.hsm_profiler.corpus import load_corpus
        from rl.hsm_profiler.runtime import BoundaryRuntime

        config = parse_args(["--inspect-boundary", "--num-players", "5", "--seed", "0"])
        runtime = BoundaryRuntime(config, measure=True)
        runtime.warmup()
        histories = load_corpus(5)
        for seed in range(10):
            print(json.dumps(measure_game(runtime, seed, histories[seed])), flush=True)


if __name__ == "__main__":
    main()
