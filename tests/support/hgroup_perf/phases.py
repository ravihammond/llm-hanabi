"""Retain historical phase diagnostics without claiming acceptance timing.

The direct join and certification probes deliberately omit prepared record
geometry and compact closure indices. They exercise the generic full-card
paths, not the migrated prepared kernels, and must not be used to estimate
those kernels' costs. The supplied scopes also contain completed context
support rather than the distinct inputs at each original deduction stage.

Higher-level probes use the selected package but compile each phase separately.
They do not force maximum work or include actual environment advancement. Their
timings cannot be added to infer a complete turn or used for the combined cold
initialization, selected-update, and inspection gate. Use the canonical complete
benchmark and a geometry-aware forced-work harness for acceptance evidence.
"""

import argparse
import functools
import inspect
import json
import os
from pathlib import Path
import time

os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "false"
from rl.hsm_profiler import compiler_configuration

compiler_configuration.configure_compiler()
import jax
import jax.numpy as jnp

from rl.conventions.h_group import jobs, knowledge, scope_records
from tests.support.hgroup_benchmark import metrics, paired, runtime


def measure(name, operation, inputs, options):
    """Compile one phase and retain five synchronous warmed measurements.

    Args:
        name: Phase label.
        operation: Pure JAX operation.
        inputs: Actual runtime arrays.
        options: Shared HSM compiler policy.

    Returns:
        Output and serializable measurements.
    """
    # Compile and warm this phase before recording its separate synchronous
    # samples. This interval intentionally excludes every neighboring phase.
    started = time.perf_counter()
    executable = jax.jit(operation).lower(*inputs).compile(options)
    compilation = time.perf_counter() - started
    output = jax.block_until_ready(executable(*inputs))
    samples = []
    for _ in range(5):
        started = time.perf_counter()
        output = jax.block_until_ready(executable(*inputs))
        samples.append(time.perf_counter() - started)
    report = dict(
        name=name,
        seconds=samples,
        compile_seconds=compilation,
        memory=metrics.executable_memory(executable),
    )
    print(json.dumps(report), flush=True)
    return output, report


def scope_phase(context, bank, *, operation):
    """Probe a generic group walk over completed observer-owner scopes.

    Prepared geometry and compact closure indices are intentionally absent.
    This historical probe therefore follows the generic full-card path and
    does not measure the migrated context's prepared join or certification.

    Args:
        context: Actual prepared late-game context.
        bank: Actual retained clue bank.
        operation: Static choice of chronological join or supplier collection.

    Returns:
        Original operation results without altering any retained state.
    """
    # Keep each real observer's seat while flattening its completed owner
    # scopes. Passing no geometry preserves the historical diagnostic path.
    shape = context.support.shape[:-1]
    games, _, _ = jnp.indices(shape)
    observers = jnp.broadcast_to(context.observer_ids[..., None], shape)
    return knowledge.map_scopes(
        operation,
        context.support,
        context.dependencies,
        context.inputs,
        bank,
        games,
        observers,
    )


def detail_phases(context, bank, options):
    """Separate record walks and final projections at the same real boundary.

    Args:
        context: Actual prepared late-game context.
        bank: Its retained original records.
        options: Shared compiler policy.

    Returns:
        Independent phase measurements; these are not additive turn timings.
    """
    # Match the role output profile when it exists, but retain the original
    # generic join and certificate probes for historical comparisons only.
    role_options = dict(include_guarantees=True)
    if "owner_only" in inspect.signature(knowledge._role_jobs).parameters:
        role_options["owner_only"] = True
    operations = [
        (
            "join_clues",
            functools.partial(scope_phase, operation=scope_records.join_clues),
        ),
        (
            "certify_clues",
            functools.partial(
                scope_phase, operation=scope_records.certify_clues
            ),
        ),
        (
            "role_projection",
            functools.partial(knowledge._role_jobs, **role_options),
        ),
        ("observed_sources", knowledge._observed_jobs),
    ]
    rows = [
        measure(name, operation, (context, bank), options)[1]
        for name, operation in operations
    ]
    rows.append(
        measure("cohort_matching", knowledge._cohort_jobs, (context,), options)[
            1
        ]
    )
    return rows


def run(seed, turn):
    """Replay real selected updates, then probe the specified original boundary.

    Args:
        seed: Public benchmark seed.
        turn: Zero-based selected turn to inspect.

    Returns:
        Separate phase measurements with provenance.
    """
    # Reach the requested boundary by carrying real selected-update results.
    # Only after that replay do the separately compiled diagnostics begin.
    from rl.conventions.h_group.game_topology import Topology

    executable, _ = paired.compile_operations()
    driver = runtime.JaxRuntime(executable)
    history = runtime.public_histories()[seed]
    driver.reset(seed)
    for action in history["actions"][:turn]:
        driver.advance(action)
    state, before = driver.state, driver.before
    topology = Topology.standard(5)
    options = compiler_configuration.hsm_compiler_options()
    phases = []
    context, row = measure(
        "prepare_context",
        functools.partial(knowledge.prepare_context, topology=topology),
        (state, before),
        options,
    )
    phases.append(row)
    _, row = measure(
        "project_ready",
        functools.partial(knowledge.project_ready, topology=topology),
        (context, state.clues),
        options,
    )
    phases.append(row)
    _, row = measure(
        "selected_clues",
        functools.partial(jobs.selected_clues, topology=topology),
        (
            state,
            before,
            jnp.asarray([history["actions"][turn]], jnp.int32),
            driver.legal,
        ),
        options,
    )
    phases.append(row)
    phases.extend(detail_phases(context, state.clues, options))
    return dict(
        seed=seed,
        turn=turn,
        phases=phases,
        machine=metrics.machine_description(),
        sources=metrics.source_fingerprints(executable.directory),
        note=("Isolated phase probes; complete-turn acceptance uses "
              "unchanged benchmark."),
    )


def main():
    """Read command-line options and save one boundary's diagnostic evidence.

    Returns:
        None. The requested JSON path receives the phase report.
    """
    # Resolve one public history boundary and leave acceptance measurements
    # to their dedicated complete-turn benchmark commands.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--turn", type=int, default=47)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics.write_report(args.output, run(args.seed, args.turn))


if __name__ == "__main__":
    main()
