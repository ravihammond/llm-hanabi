"""Measure mixed public transitions through one large canonical HSM batch."""

import gc
import json
from pathlib import Path
import statistics
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rl.game.authority_state import normalize_authority
from rl.hsm_profiler import boundary_inspection, compiler_configuration
from . import cold, metrics, runtime


CHECKPOINTS = {0: (12, 29, 35), 1: (9, 10, 31), 2: (25, 30, 40)}


class Case(NamedTuple):
    """Keep one independently advanced public transition and its own answer."""

    arguments: tuple
    key: jax.Array
    expected: object
    metadata: dict


class EnvironmentUpdate(NamedTuple):
    """Retain the actual authority transition and its seat-to-roster routing."""

    after: object
    legal: jax.Array
    actors: jax.Array
    rosters: jax.Array
    keys: jax.Array


def _compile_singleton(destination, report):
    """Prepare reusable public operations for the nine independent histories.

    Args:
        destination: Incrementally written benchmark report.
        report: Driver-only metadata and compilation measurements.

    Returns:
        Shared public singleton executables, without compiling inspection.
    """
    # Only real authority inputs create the initial semantic state. These
    # preparation compilations stay separate from the large-batch measurement.
    functions, before, after, _ = cold.prepare_inputs()
    options = compiler_configuration.hsm_compiler_options()
    initialize, state = cold.record_operation("singleton_initialize",
        functions.initialize, (before,), options, destination, report)
    inputs = (state, before, after, jnp.asarray([28], jnp.int32),
              jnp.asarray([True]), jnp.asarray([False]))
    selected, _ = cold.record_operation("singleton_selected", functions.selected,
                                         inputs, options, destination, report)
    report["source_fingerprints"] = metrics.source_fingerprints(functions.directory)
    return functions._replace(initialize=initialize, selected=selected)


def _metadata(seed, boundary, action, state, authority, update):
    """Describe the actual checkpoint without reading any approved semantics.

    Args:
        seed: Public game seed used for the real reset.
        boundary: Number of actual preceding public actions.
        action: Next recorded public selected ID.
        state: Independently prepared public tracker state.
        authority: Actual unbatched authority before the selected action.
        update: Independently computed singleton HSMUpdate.

    Returns:
        Public coordinates, routing, action kind, and observed workload features.
    """
    # These facts document the workload rather than selecting an engine rule.
    actor = int(np.argmax(authority.cur_player_idx))
    hand = authority.player_hands.shape[1]
    kind = "discard" if action < hand else "play" if action < 2 * hand else "clue"
    return dict(seed=seed, boundary=boundary, action=action, kind=kind,
        actor=actor, roster=int(authority.seat_order[actor]),
        early_game_active=bool(state.early_game[0, actor]),
        conditional_cards_before=int(np.count_nonzero(state.ready.condition_flags)),
        conditional_cards_after=int(np.count_nonzero(update.next_state.ready.condition_flags)),
        save_cards_before=int(np.count_nonzero(state.ready.role_masks[..., 3:])),
        follows=bool(update.follows[0]), violations=bool(update.violations[0]),
        unresolved=bool(update.unresolved[0]), capacity_overflow=bool(update.capacity_overflow[0]))


def _prepare_cases(executable):
    """Replay three canonical histories and retain only the nine chosen states.

    Args:
        executable: Public singleton initialization and selected executables.

    Returns:
        Nine genuine transitions with singleton answers and routing metadata.
    """
    # Preparing a handful of histories is independent of the requested batch
    # size. No approved deck, note, convention mask or verdict enters the HSM.
    driver = runtime.JaxRuntime(executable)
    cases = []
    for history in runtime.public_histories():
        seed = history["seed"]
        driver.reset(seed)
        for boundary, action in enumerate(history["actions"]):
            if boundary > max(CHECKPOINTS[seed]):
                break
            state, before, key = driver.state, driver.before, driver.driver.rng
            physical = driver.driver.authority
            update = driver.advance(action)
            if boundary in CHECKPOINTS[seed]:
                arguments = (state, before, driver.before,
                    jnp.asarray([action], jnp.int32), jnp.asarray([True]), jnp.asarray([False]))
                cases.append(Case(arguments, key, update,
                    _metadata(seed, boundary, action, state, physical, update)))
    kinds = {case.metadata["kind"] for case in cases}
    if kinds != {"clue", "play", "discard"}:
        raise AssertionError(f"Mixed workload omitted an action kind: {kinds}")
    if not any(row.metadata["kind"] == "discard" and row.metadata["early_game_active"]
               for row in cases):
        raise AssertionError("Mixed workload has no real Early Game discard")
    if not any(row.metadata["conditional_cards_before"] or row.metadata["conditional_cards_after"]
               for row in cases):
        raise AssertionError("Mixed workload has no original conditional response")
    if not any(row.metadata["save_cards_before"] for row in cases):
        raise AssertionError("Mixed workload has no retained Save alternatives")
    if any(row.metadata["unresolved"] or row.metadata["capacity_overflow"] for row in cases):
        raise AssertionError("A singleton checkpoint did not complete convention inference")
    return cases, driver.driver.environment


def _environment_operation(environment):
    """Build one genuinely batched environment transition with public routing.

    Args:
        environment: Actual five-player JAXMARL environment.

    Returns:
        Jitted authority advancement accepting before-state, selected IDs and keys.
    """
    # Every game advances in the same parallel operation; this is never a
    # Python loop over a thousand environments or a copied recorded after-state.
    def advance(before, selected, keys):
        """Advance independent real games using their own acting roster player.

        Args:
            before: Batched genuine authority states.
            selected: Public selected canonical actions for the same games.
            keys: Current per-game runtime keys before their step split.

        Returns:
            Actual normalized authorities, legality, routing and next keys.
        """
        # Physical seats select the roster agent, including shuffled orders.
        games = jnp.arange(selected.shape[0])
        actors = jnp.argmax(before.cur_player_idx, axis=-1).astype(jnp.int32)
        rosters = before.seat_order[games, actors]
        moves = jax.vmap(environment.get_legal_moves)(before)
        legal = jnp.stack([moves[agent] for agent in environment.agents], axis=1)
        legal = legal[games, rosters, selected].astype(jnp.bool_)
        split = jax.vmap(jax.random.split)(keys)
        actions = boundary_inspection.environment_actions(environment, rosters, selected)
        _, after, _, _, _ = jax.vmap(environment.step_env)(split[:, 1], before, actions)
        return EnvironmentUpdate(normalize_authority(after), legal, actors, rosters, split[:, 0])

    return jax.jit(advance)


def _join(trees):
    """Join independent singleton results without expanding their scope banks.

    Args:
        trees: Matching array trees, each with a singleton game axis.

    Returns:
        One compact example bank in the original checkpoint order.
    """
    # Only the nine actual persistent states and answers enter this bank.
    return jax.tree.map(lambda *arrays: jnp.concatenate(arrays, axis=0), *trees)


def _assert_equal(actual, expected, order=None):
    """Compare every public array leaf with its independent original game.

    Args:
        actual: Completed actual array tree.
        expected: Matching reference tree, potentially with fewer original games.
        order: Optional original-game index for each actual output row.
    """
    # Compare one field at a time instead of constructing another thousand-game
    # expected state. Mismatches identify their public record path explicitly.
    actual_leaves, structure = jax.tree_util.tree_flatten_with_path(actual)
    expected_leaves, expected_structure = jax.tree_util.tree_flatten_with_path(expected)
    if structure != expected_structure:
        raise AssertionError("Public result tree structure changed across batching")
    for (path, value), (_, original) in zip(actual_leaves, expected_leaves, strict=True):
        wanted = _host_array(original)
        if order is not None:
            wanted = wanted[order]
        np.testing.assert_array_equal(_host_array(value), wanted,
                                      err_msg=jax.tree_util.keystr(path))


def _host_array(value):
    """Expose actual array contents while preserving typed PRNG key bits.

    Args:
        value: One concrete JAX result leaf.

    Returns:
        Host array for exact comparison, including a key's underlying words.
    """
    # Typed keys deliberately reject NumPy conversion; their public key-data
    # accessor keeps every generator bit available to the same comparison.
    if jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
        value = jax.random.key_data(value)
    return np.asarray(value)


def _check_environment(physical, arguments, metadata, order):
    """Require real after-states and seat routing to match independent replays.

    Args:
        physical: Batched environment transition.
        arguments: The repeated public selected-update inputs.
        metadata: Nine independently observed checkpoint descriptions.
        order: Original checkpoint index for each batch lane.
    """
    # Authority and convention checks remain separate, so a routing mistake
    # cannot appear correct merely because two HSM calls share that mistake.
    _assert_equal(physical.after, arguments[2])
    np.testing.assert_array_equal(physical.legal, arguments[4])
    np.testing.assert_array_equal(physical.actors, np.asarray([row["actor"] for row in metadata])[order])
    np.testing.assert_array_equal(physical.rosters, np.asarray([row["roster"] for row in metadata])[order])


def _check_permutation(selected, environment, arguments, keys, physical, original):
    """Reuse the same executables after permuting every game's complete inputs.

    Args:
        selected: Compiled public HSM.step_selected for the full batch.
        environment: Compiled real batched authority advancement.
        arguments: Original public selected inputs.
        keys: Original per-game runtime keys.
        physical: Real environment result in original order.
        original: Public HSMUpdate in original order.

    Returns:
        Checked public update leaf count and the warmed complete-turn sample.
    """
    # A reverse followed by a rotation changes neighbors and tile boundaries.
    batch = keys.shape[0]
    order = np.roll(np.arange(batch)[::-1], batch // 3)
    moved = jax.tree.map(lambda value: value[order], arguments)
    moved, moved_keys = jax.block_until_ready((moved, keys[order]))

    def advance():
        """Time only actual advancement after every input gather has completed.

        Returns:
            Synchronized physical outputs and the complete public HSMUpdate.
        """
        # Both executables already completed their original-order first call.
        after = environment(moved[1], moved[3], moved_keys)
        updated = selected(moved[0], moved[1], after.after,
                           moved[3], after.legal, moved[5])
        return jax.block_until_ready((after, updated))

    (after, updated), sample = metrics.measure(advance)
    sample.update(scope="complete_turn", phase="permutation", warmed=True,
                  input_order="permuted")
    # Comparisons retain every authority, key, routing and selected-result leaf,
    # but none of their host transfers or assertions enter the timing window.
    _assert_equal(after, physical, order)
    _assert_equal(updated, original, order)
    return len(jax.tree.leaves(updated)), sample


def _time_batches(selected, environment, arguments, keys, repeats):
    """Measure optional additional warmed HSM and complete-turn samples.

    Args:
        selected: Compiled public selected-update operation.
        environment: Compiled real batched authority transition.
        arguments: Actual full-batch selected-update inputs.
        keys: Runtime keys for the actual repeated transitions.
        repeats: Number of additional measurements for each timing scope.

    Returns:
        Raw synchronous HSM-only and complete-turn timing and RSS samples.
    """
    # Each sample starts from the same difficult mixed ready boundary. These
    # repetitions measure one transition, not a thousand serial whole games.
    def full_turn():
        """Include authority advancement and preparation of every next boundary.

        Returns:
            Synchronized physical transition and complete selected HSMUpdate.
        """
        # Waiting on both trees includes all physical outputs and all observers.
        after = environment(arguments[1], arguments[3], keys)
        update = selected(arguments[0], arguments[1], after.after,
                          arguments[3], after.legal, arguments[5])
        return jax.block_until_ready((after, update))

    # The required original and permuted transitions already warmed both calls.
    result = dict(selected_update=[], complete_turn=[])
    for _ in range(repeats):
        value, sample = metrics.measure(lambda: jax.block_until_ready(selected(*arguments)))
        sample.update(scope="selected_update", phase="additional_repeat",
                      warmed=True, input_order="original")
        result["selected_update"].append(sample)
        del value
        value, sample = metrics.measure(full_turn)
        sample.update(scope="complete_turn", phase="additional_repeat",
                      warmed=True, input_order="original")
        result["complete_turn"].append(sample)
        del value
    return result


def _summary(samples, batch_size, checked_leaves):
    """Summarize full-batch latency without disguising it as single-game latency.

    Args:
        samples: Raw synchronized sample lists for both timing scopes.
        batch_size: Number of simultaneous actual game transitions.
        checked_leaves: Number of exact public update leaf comparisons.

    Returns:
        Batch scope, exact-comparison outcome, means and raw observed maxima.
    """
    # Throughput is a separate derived quantity; whole-batch latency is primary.
    result = dict(batch_size=batch_size, required_1000_game_batch=batch_size == 1000,
                  all_update_leaves_match=True, compared_update_leaves=checked_leaves,
                  seat_to_roster_matches=True, permutation_matches=True,
                  process_peak_rss_bytes=metrics.process_peak_rss())
    for name, rows in samples.items():
        if not rows:
            continue
        seconds = [row["seconds"] for row in rows]
        result[name] = dict(repeats=len(rows), mean_batch_seconds=statistics.mean(seconds),
            median_batch_seconds=statistics.median(seconds), max_batch_seconds=max(seconds),
            games_per_second=batch_size / statistics.mean(seconds))
    return result


def _complete_phase(destination, report, phase, **checks):
    """Persist completed correctness evidence before another expensive phase.

    Args:
        destination: Incremental JSON report path.
        report: Driver-owned measurements and correctness results.
        phase: Name of the phase that has just completed successfully.
        **checks: Explicit correctness flags established by that phase.
    """
    # Save and print only after assertions succeed, always outside timed calls.
    report["correctness"].update(checks)
    report["completed_phase"] = phase
    metrics.write_report(destination, report)
    print(json.dumps(dict(phase=phase, **checks)), flush=True)


def _initial_report(backend, batch_size, repeats):
    """Describe measurement scopes before starting expensive batch operations.

    Args:
        backend: Separately measured backend initialization.
        batch_size: Requested number of independent game transitions.
        repeats: Optional additional samples after the required permutation.

    Returns:
        Report with explicit incomplete checks and source provenance.
    """
    # Partial artifacts never imply that an uncompleted comparison has passed.
    checks = dict(environment_matches_singletons=False, seat_to_roster_matches=False,
        all_update_leaves_match_singletons=False, all_permuted_authority_leaves_match=False,
        all_permuted_update_leaves_match=False)
    notes = ["Singletons are independent canonical public replays, not approved semantic inputs.",
        "Only nine checkpoints are retained and expanded; every authority advances in one batched call.",
        "The original batch first execution is reported separately and is not labelled warmed.",
        "The required permutation supplies one warmed environment-plus-HSM sample by default.",
        "Permuted input gathers finish before timing; all comparisons and reporting follow timing.",
        "Optional additional samples use original input order; each sample identifies its phase and scope.",
        "Executable temp/code buffers are backend estimates; sampled compiler RSS is not exact native allocation.",
        "Array storage excludes Python objects and allocator pools; RSS includes all preparation executables."]
    return dict(mode="batch", implementation="h_group", batch_size=batch_size,
        additional_repeats=repeats, summary={}, operations={}, correctness=checks,
        machine=metrics.machine_description(), backend_initialization=backend, notes=notes,
        benchmark_source_fingerprints=metrics.source_fingerprints(Path(__file__).parent))


def run(destination, batch_size=1000, repeats=0):
    """Measure and verify a thousand-game mixed canonical selected transition.

    Args:
        destination: Incrementally written JSON measurement artifact.
        batch_size: Requested batch width, at least the nine distinct checkpoints.
        repeats: Additional warmed samples per scope; zero uses only permutation.

    Returns:
        Compilation, memory, correctness and synchronized latency evidence.
    """
    # Save each completed phase before the next expensive operation starts.
    if batch_size < 9 or repeats < 0:
        raise ValueError("batch benchmark requires at least nine games and nonnegative repeats")
    _, backend = metrics.measure(jax.devices)
    report = _initial_report(backend, batch_size, repeats)
    metrics.write_report(destination, report)
    executable = _compile_singleton(destination, report)
    prepared, report["checkpoint_preparation"] = metrics.measure(lambda: _prepare_cases(executable))
    cases, environment = prepared
    report["checkpoints"] = [case.metadata for case in cases]
    order = np.arange(batch_size) % len(cases)
    bank = _join([case.arguments for case in cases])
    arguments = jax.tree.map(lambda value: value[order], bank)
    keys = jnp.stack([case.key for case in cases])[order]
    report["checkpoint_indices"] = order.tolist()
    options = compiler_configuration.hsm_compiler_options()
    report["compiler_options"] = options
    authority_step, physical = cold.record_operation("batch_environment",
        _environment_operation(environment), (arguments[1], arguments[3], keys),
        {}, destination, report)
    _check_environment(physical, arguments, report["checkpoints"], order)
    _complete_phase(destination, report, "environment_checked",
                    environment_matches_singletons=True, seat_to_roster_matches=True)
    arguments = (arguments[0], arguments[1], physical.after,
                 arguments[3], physical.legal, arguments[5])
    selected, updated = cold.record_operation("batch_selected",
        runtime.operations().selected, arguments, options, destination, report)
    _assert_equal(updated, _join([case.expected for case in cases]), order)
    report["persistent_tracker_arrays"] = metrics.array_storage(arguments[0])
    report["updated_tracker_arrays"] = metrics.array_storage(updated.next_state)
    report["complete_input_arrays"] = metrics.array_storage((arguments, keys))
    _complete_phase(destination, report, "singleton_parity_checked",
                    all_update_leaves_match_singletons=True,
                    compared_update_leaves=len(jax.tree.leaves(updated)))
    checked, sample = _check_permutation(selected, authority_step, arguments, keys, physical, updated)
    report["samples"] = dict(selected_update=[], complete_turn=[sample])
    report["summary"] = _summary(report["samples"], batch_size, checked)
    _complete_phase(destination, report, "permutation_checked",
                    all_permuted_authority_leaves_match=True, all_permuted_update_leaves_match=True)
    del updated
    gc.collect()
    extra = _time_batches(selected, authority_step, arguments, keys, repeats)
    for name, rows in extra.items():
        report["samples"][name].extend(rows)
    report["summary"] = _summary(report["samples"], batch_size, checked)
    _complete_phase(destination, report, "complete")
    return report
