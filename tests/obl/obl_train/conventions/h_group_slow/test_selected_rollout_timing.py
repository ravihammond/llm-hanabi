"""Complete compiled Selected Rollout Timing behavior."""

import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
import pytest

from llm_hanabi.game_seed import key_from_game_seed
from obl.obl_train.conventions.h_group.profiler import selected_rollout
from obl.obl_train.conventions.h_group.profiler.rollout_callbacks import (
    bracket_selected_action,
)
from obl.obl_train.conventions.h_group.profiler.rollout_execution import (
    execute_compiled_rollout,
)
from obl.obl_train.conventions.h_group.profiler.progress import (
    SelectedRolloutTimingProgressPlan,
)
from obl.obl_train.conventions.h_group.profiler.protocol import BoundaryCataloguePhase
from obl.obl_train.conventions.h_group.profiler.selected_rollout import (
    execute_selected_rollout,
)
from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
    TrustedPresetGame,
    load_trusted_preset_games,
)
from obl.obl_train.conventions.h_group.profiler.timing_collector import (
    TimedTurnCollector,
    TimedTurnMeasurement,
)
from obl.obl_train.conventions.h_group.profiler.timing_failure import (
    SelectedRolloutTimingError,
    TimingFailureCode,
    TimingFailureGroup,
)
from obl.obl_train.conventions.h_group.profiler.timing_report import (
    SelectedRolloutTimingFailure,
    SelectedRolloutTimingReport,
    build_selected_rollout_success,
)
from obl.obl_train.conventions.h_group.profiler.timing_structured import (
    selected_rollout_timing_structured_result,
)
from obl.obl_train.conventions.h_group.profiler.timing_text import (
    render_selected_rollout_timing_text,
)
from obl.obl_train.conventions.h_group.projections import (
    selected as selected_projection,
)
from obl.obl_train.conventions.h_group.projections.selected import (
    evaluate_selected_action,
)
from obl.obl_train.conventions.h_group.replay import CanonicalReplay


@pytest.fixture(scope="module")
def corpus():
    """Load trusted action sequences once for complete-call tests."""

    return load_trusted_preset_games(10)


def _trusted_games(
    corpus: tuple[TrustedPresetGame, ...], count: int
) -> tuple[TrustedPresetGame, ...]:
    """Select a requested trusted action-sequence prefix."""

    return corpus[:count]


@pytest.fixture(scope="module")
def two_game_result(corpus):
    """Execute the smallest real heterogeneous corpus prefix once."""

    timestamps = iter(range(106))
    result = execute_selected_rollout(
        load_trusted_preset_games(2),
        hsm_enabled=False,
        clock_ns=lambda: next(timestamps),
    )
    with pytest.raises(StopIteration):
        next(timestamps)
    return result


@pytest.fixture(scope="module")
def rollout_jaxprs(corpus):
    """Trace both static timing specializations at the heterogeneous width."""

    actions, counts = selected_rollout._rectangular_actions(_trusted_games(corpus, 2))
    environment = jaxmarl.make("hanabi", num_agents=5)
    replay = CanonicalReplay()
    initial = selected_rollout._initialize_carry(environment, replay, 2)

    def trace(hsm_enabled):
        rollout = selected_rollout._make_rollout(
            environment,
            replay,
            actions,
            counts,
            TimedTurnCollector(capacity=72),
            hsm_enabled=hsm_enabled,
        )
        return jax.make_jaxpr(rollout)(initial)

    return initial, trace(False), trace(True)


def _closed_children(equation):
    """Return every closed subgraph directly owned by one equation."""

    children = []
    for value in equation.params.values():
        children.extend(value if isinstance(value, (tuple, list)) else (value,))
    return [child for child in children if isinstance(child, jax.core.ClosedJaxpr)]


def _all_equations(closed):
    """Yield all equations recursively from one compiled graph."""

    for equation in closed.jaxpr.eqns:
        yield equation
        for child in _closed_children(equation):
            yield from _all_equations(child)


def _timing_context(closed):
    """Find the rollout branch containing the start-controlled conditional."""

    for equation in closed.jaxpr.eqns:
        for child in _closed_children(equation):
            callbacks = [
                candidate
                for candidate in child.jaxpr.eqns
                if candidate.primitive.name == "io_callback"
            ]
            gates = [
                candidate
                for candidate in child.jaxpr.eqns
                if candidate.primitive.name == "cond"
            ]
            if len(callbacks) == 1:
                for gate in gates:
                    denied, permitted = gate.params["branches"]
                    permitted_callbacks = [
                        candidate
                        for candidate in permitted.jaxpr.eqns
                        if candidate.primitive.name == "io_callback"
                    ]
                    if len(permitted_callbacks) == 1:
                        return (
                            closed,
                            equation,
                            child,
                            callbacks[0],
                            gate,
                            permitted,
                            denied,
                            permitted_callbacks[0],
                        )
            found = _timing_context(child)
            if found is not None:
                return found
    return None


def _descendant_output_paths(closed, source, initial):
    """Return carry output paths with data ancestry from one local variable."""

    descendants = {id(source)}
    for equation in closed.jaxpr.eqns:
        if any(id(value) in descendants for value in equation.invars):
            descendants.update(id(value) for value in equation.outvars)
    paths = [
        jax.tree_util.keystr(path)
        for path, _ in jax.tree_util.tree_flatten_with_path(initial)[0]
    ]
    return {
        paths[index]
        for index, value in enumerate(closed.jaxpr.outvars)
        if id(value) in descendants
    }


def _data_descendants(equations, sources):
    """Return local data descendants of source variables."""

    descendants = {id(source) for source in sources}
    for equation in equations:
        if any(id(value) in descendants for value in equation.invars):
            descendants.update(id(value) for value in equation.outvars)
    return descendants


def _replay_lanes_to_boundary(
    corpus: tuple[TrustedPresetGame, ...], boundary: int
) -> tuple[CanonicalReplay, list]:
    """Build independent lane archives immediately before one corpus action."""

    environment = jaxmarl.make("hanabi", num_agents=5)
    replay = CanonicalReplay()
    lanes = []
    for game in corpus[:2]:
        reset_key = key_from_game_seed(game.game_seed)
        _, authority_state = environment.reset(reset_key)
        lane = replay.initialize_from_authority(
            generation_id=replay.generation_id(reset_key),
            authority_state=authority_state,
        )
        for action_id in game.canonical_action_ids[:boundary]:
            lane = replay.advance(
                lane,
                selected_action_id=jnp.asarray(action_id, dtype=jnp.int32),
            )
        lanes.append(lane)
    return replay, lanes


def test_collector_records_one_exact_concurrent_timed_turn() -> None:
    """One callback pair measures the batch once with its active lanes."""

    timestamps = iter((1_000, 1_037))
    collector = TimedTurnCollector(capacity=72, clock_ns=lambda: next(timestamps))

    collector.start(0, np.asarray([True, False, True]))
    collector.stop(0)

    assert collector.snapshot() == (
        TimedTurnMeasurement(
            turn=0,
            duration_ns=37,
            active_lanes=(0, 2),
        ),
    )


def test_start_callback_opens_turn_before_returning_scalar_permit() -> None:
    """The device permit exists only after progress and timestamp publication."""

    events = []

    class EventSink:
        def timed_turn_start(self, turn):
            events.append(("published", turn))

        def timed_turn_complete(self, turn, duration_ns):
            events.append(("completed", turn, duration_ns))

    collector = TimedTurnCollector(
        capacity=1,
        clock_ns=lambda: events.append(("timestamped", 0)) or 1_000,
        event_sink=EventSink(),
    )

    permit = collector.start_callback(
        np.asarray(0, dtype=np.int32),
        np.asarray([True, False], dtype=np.bool_),
    )

    assert permit.shape == ()
    assert permit.dtype == np.bool_
    assert bool(permit)
    assert events == [("published", 0), ("timestamped", 0)]
    with pytest.raises(ValueError, match="unmatched start"):
        collector.snapshot()


@pytest.mark.parametrize(
    "scenario",
    (
        "skipped_start",
        "stop_without_start",
        "overlapping_start",
        "mismatched_stop",
        "duplicate_start",
        "open_snapshot",
        "reversed_clock",
        "overflow",
    ),
)
def test_collector_rejects_malformed_pairs_and_overflow(scenario: str) -> None:
    """Malformed callback histories cannot become timing evidence."""

    timestamps = iter((10, 20, 30, 40))
    if scenario == "reversed_clock":
        timestamps = iter((20, 10))
    collector = TimedTurnCollector(capacity=1, clock_ns=lambda: next(timestamps))
    mask = np.asarray([True, False])

    with pytest.raises(ValueError, match="Timed Turn"):
        if scenario == "skipped_start":
            collector.start(1, mask)
        elif scenario == "stop_without_start":
            collector.stop(0)
        elif scenario == "overlapping_start":
            collector.start(0, mask)
            collector.start(0, mask)
        elif scenario == "mismatched_stop":
            collector.start(0, mask)
            collector.stop(1)
        elif scenario == "duplicate_start":
            collector.start(0, mask)
            collector.stop(0)
            collector.start(0, mask)
        elif scenario == "open_snapshot":
            collector.start(0, mask)
            collector.snapshot()
        elif scenario == "reversed_clock":
            collector.start(0, mask)
            collector.stop(0)
        else:
            collector.start(0, mask)
            collector.stop(0)
            collector.start(1, mask)


def test_complete_rollout_compiles_and_synchronizes_before_snapshot() -> None:
    """The one invocation and its effects complete before timing materialization."""

    events = []

    class Executable:
        def __call__(self, value):
            events.append(("invoke", value))
            return "result-tree"

    class Lowered:
        def compile(self):
            events.append("compile")
            return Executable()

    class JittedRollout:
        def lower(self, value):
            events.append(("lower", value))
            return Lowered()

    class Collector:
        def snapshot(self):
            events.append("snapshot")
            return ("timing",)

    final, timings = execute_compiled_rollout(
        JittedRollout(),
        "initial-tree",
        Collector(),
        phase_callback=lambda phase: events.append(("phase", phase.value)),
        block_until_ready=lambda tree: events.append(("block", tree)) or tree,
        effects_barrier=lambda: events.append("barrier"),
    )

    assert final == "result-tree"
    assert timings == ("timing",)
    assert events == [
        ("phase", "lowering"),
        ("lower", "initial-tree"),
        ("phase", "compilation"),
        "compile",
        ("phase", "execution"),
        ("invoke", "initial-tree"),
        ("block", "result-tree"),
        "barrier",
        "snapshot",
    ]


def test_closed_jaxpr_control_gates_hsm_between_callbacks(
    rollout_jaxprs,
) -> None:
    """The start permit controls all HSM work and downstream owners."""

    initial, _disabled, enabled = rollout_jaxprs
    context = _timing_context(enabled)
    assert context is not None
    parent, conditional, branch, start, gate, permitted, denied, stop = context
    permitted_equations = permitted.jaxpr.eqns
    selected_equations = [
        (index, equation)
        for index, equation in enumerate(permitted_equations)
        if "selected_action_hsm" in str(equation.source_info.name_stack)
    ]
    all_equations = list(_all_equations(enabled))
    all_callbacks = [
        equation
        for equation in all_equations
        if equation.primitive.name == "io_callback"
    ]
    permitted_ids = {id(equation) for equation in _all_equations(permitted)}

    assert {id(callback) for callback in all_callbacks} == {id(start), id(stop)}
    assert start.params["ordered"] and stop.params["ordered"]
    assert "vmap" not in str(start.source_info.name_stack)
    assert "vmap" not in str(stop.source_info.name_stack)
    assert [value.aval.shape for value in start.outvars] == [()]
    assert start.outvars[0].aval.dtype == jnp.bool_
    assert [value.aval.shape for value in stop.outvars] == [(2,), (2,), (2,)]
    descendants = _data_descendants(branch.jaxpr.eqns, start.outvars)
    assert id(gate.invars[0]) in descendants
    assert selected_equations
    assert all(
        index < permitted_equations.index(stop) for index, _ in selected_equations
    )
    assert not any(
        "selected_action_hsm" in str(equation.source_info.name_stack)
        for equation in all_equations
        if id(equation) not in permitted_ids
    )
    assert tuple(stop.outvars) == tuple(permitted.jaxpr.outvars)
    assert tuple(gate.outvars) == tuple(branch.jaxpr.outvars)
    assert not any(
        equation.primitive.name == "io_callback"
        or "selected_action_hsm" in str(equation.source_info.name_stack)
        for equation in _all_equations(denied)
    )
    assert not any(
        equation.primitive.name == "optimization_barrier"
        for equation in all_equations
    )
    paths = _descendant_output_paths(parent, conditional.outvars[0], initial)
    assert ".authority_state.turn" in paths
    assert ".hsm_lane.archive.transition_action_id" in paths
    assert ".follows" in _descendant_output_paths(
        parent, conditional.outvars[1], initial
    )
    assert ".violates" in _descendant_output_paths(
        parent, conditional.outvars[2], initial
    )


def test_hsm_off_jaxpr_has_callbacks_but_no_traced_hsm_engine(rollout_jaxprs) -> None:
    """The instrumentation floor keeps the control gate without HSM work."""

    _initial, disabled, _enabled = rollout_jaxprs
    context = _timing_context(disabled)
    assert context is not None
    _parent, _conditional, branch, start, gate, permitted, denied, stop = context
    all_equations = list(_all_equations(disabled))
    all_callbacks = [
        equation
        for equation in all_equations
        if equation.primitive.name == "io_callback"
    ]

    assert {id(callback) for callback in all_callbacks} == {id(start), id(stop)}
    assert start.params["ordered"] and stop.params["ordered"]
    assert [value.aval.shape for value in start.outvars] == [()]
    assert start.outvars[0].aval.dtype == jnp.bool_
    descendants = _data_descendants(branch.jaxpr.eqns, start.outvars)
    assert id(gate.invars[0]) in descendants
    assert not any(
        "selected_action_hsm" in str(equation.source_info.name_stack)
        for equation in all_equations
    )
    assert tuple(stop.outvars) == tuple(permitted.jaxpr.outvars)
    assert tuple(gate.outvars) == tuple(branch.jaxpr.outvars)
    assert not any(
        equation.primitive.name == "io_callback"
        or "selected_action_hsm" in str(equation.source_info.name_stack)
        for equation in _all_equations(denied)
    )
    assert not any(
        equation.primitive.name == "optimization_barrier"
        for equation in all_equations
    )


def test_hsm_on_matches_direct_selected_action_for_every_active_lane(
    corpus, monkeypatch
) -> None:
    """HSM-on preserves direct results and pre-transition lane chronology."""

    assert selected_rollout.evaluate_selected_action is evaluate_selected_action

    def selected_engine_spy(
        boundary,
        request,
        selected_action_id,
        *,
        runtime_shape,
    ):
        assert runtime_shape.topology.num_players == 5
        chronology_matches = boundary.replay.target_boundary == request.target_boundary
        follows = chronology_matches & (
            (selected_action_id + request.target_boundary) % 2 == 0
        )
        return selected_projection.FollowViolation(
            follows=follows,
            violates=~follows,
        )

    monkeypatch.setattr(
        selected_projection,
        "_evaluate_selected_action",
        selected_engine_spy,
    )
    replay, lanes = _replay_lanes_to_boundary(corpus, 50)
    timestamps = iter(range(6))
    collector = TimedTurnCollector(
        capacity=3,
        clock_ns=lambda: next(timestamps),
    )

    def direct(lane, action):
        return evaluate_selected_action(
            lane,
            selected_action_id=action,
            num_players=5,
            mcvp_enabled=False,
        )

    def timed(timed_turn, lane, action, active):
        return bracket_selected_action(
            timed_turn,
            lane,
            action,
            active,
            classify=selected_rollout._classify_hsm_on,
            collector=collector,
        )

    active_masks = ((True, True), (True, False), (True, False))
    for timed_turn, (boundary, active_values) in enumerate(
        zip(range(50, 53), active_masks, strict=True)
    ):
        active = jnp.asarray(active_values, dtype=jnp.bool_)
        actions = jnp.asarray(
            [
                (
                    corpus[lane_index].canonical_action_ids[boundary]
                    if is_active
                    else -1
                )
                for lane_index, is_active in enumerate(active_values)
            ],
            dtype=jnp.int32,
        )
        batched_lane = jax.tree_util.tree_map(lambda *leaves: jnp.stack(leaves), *lanes)
        timed_action, actual = jax.block_until_ready(
            timed(jnp.asarray(timed_turn), batched_lane, actions, active)
        )
        jax.effects_barrier()

        for lane_index in np.flatnonzero(active_values):
            assert int(lanes[lane_index].archive.transition_count) == boundary
            expected = direct(lanes[lane_index], actions[lane_index])
            assert bool(actual.follows[lane_index]) == bool(expected.follows)
            assert bool(actual.violates[lane_index]) == bool(expected.violates)
            lanes[lane_index] = replay.advance(
                lanes[lane_index],
                selected_action_id=timed_action[lane_index],
            )

    assert [measurement.active_lanes for measurement in collector.snapshot()] == [
        (0, 1),
        (0,),
        (0,),
    ]
    assert [int(lane.archive.transition_count) for lane in lanes] == [53, 51]


def test_two_game_prefix_direct_resets_at_requested_width(two_game_result) -> None:
    """One heterogeneous call owns exactly Game Indexes and Game Seeds zero and one."""

    result = two_game_result

    assert result.batch_width == 2
    assert result.game_indexes.tolist() == [0, 1]
    assert result.game_seeds.tolist() == [0, 1]
    assert result.action_counts.tolist() == [53, 51]
    assert result.retained_action_ids.shape == (2, 72)
    assert all(
        leaf.shape[0] == 2
        for leaf in jax.tree_util.tree_leaves((result.authority_state, result.hsm_lane))
    )
    assert result.generation_ids.tolist() == [1, 2]
    np.testing.assert_array_equal(
        result.authority_state.seat_order,
        np.asarray([[2, 3, 1, 0, 4], [0, 1, 4, 3, 2]]),
    )
    assert result.authority_terminal.tolist() == [True, True]
    assert result.archive_terminal.tolist() == [True, True]


def test_callbacks_measure_each_concurrent_timed_turn_once(two_game_result) -> None:
    """Timing belongs to each concurrent Turn and never to individual games."""

    timed_turns = two_game_result.timed_turns

    assert [measurement.turn for measurement in timed_turns] == list(range(53))
    assert [measurement.duration_ns for measurement in timed_turns] == [1] * 53
    assert [measurement.active_lanes for measurement in timed_turns[:51]] == [
        (0, 1)
    ] * 51
    assert [measurement.active_lanes for measurement in timed_turns[51:]] == [(0,)] * 2


def test_timing_success_has_a_separate_versioned_structured_identity(
    two_game_result,
    corpus,
) -> None:
    """Timing publishes its own closed success envelope and complete context."""

    report = build_selected_rollout_success(
        two_game_result,
        games=_trusted_games(corpus, 2),
        hsm_enabled=False,
    )

    assert selected_rollout_timing_structured_result(report) == {
        "schema_version": 1,
        "workload": "selected_rollout_timing",
        "outcome": {
            "kind": "success",
            "context": {
                "corpus_id": "willflame_hgroup_level1_5p_v1",
                "corpus_version": 1,
                "run_seed": 0,
                "num_players": 5,
                "requested_game_count": 2,
                "game_indexes": [0, 1],
                "game_seeds": [0, 1],
                "jax_backend": "cpu",
                "jax_device": jax.devices()[0].device_kind,
                "hsm_enabled": False,
                "measurement": (
                    "instrumented_host_observed_concurrent_selected_action_"
                    "hsm_makespan"
                ),
            },
            "timed_turns": list(report.outcome.timed_turns),
            "summary": report.outcome.summary,
            "games": list(report.outcome.games),
        },
    }


def test_timing_success_projects_exact_turn_records_and_aggregates(
    two_game_result,
    corpus,
) -> None:
    """Every concurrent Turn contributes one exact record to exact aggregates."""

    outcome = build_selected_rollout_success(
        two_game_result,
        games=_trusted_games(corpus, 2),
        hsm_enabled=False,
    ).outcome

    assert outcome.timed_turns[:2] == (
        {"turn": 0, "active_game_seeds": [0, 1], "duration_ns": 1},
        {"turn": 1, "active_game_seeds": [0, 1], "duration_ns": 1},
    )
    assert outcome.timed_turns[50:] == (
        {"turn": 50, "active_game_seeds": [0, 1], "duration_ns": 1},
        {"turn": 51, "active_game_seeds": [0], "duration_ns": 1},
        {"turn": 52, "active_game_seeds": [0], "duration_ns": 1},
    )
    assert outcome.summary == {
        "timed_turn_count": 53,
        "total_duration_ns": 53,
        "arithmetic_mean_duration_ns": 1.0,
    }


def test_timing_success_projects_ordered_execution_derived_game_completions(
    two_game_result,
    corpus,
) -> None:
    """Each selected seed publishes distinct authority and terminal facts."""

    outcome = build_selected_rollout_success(
        two_game_result,
        games=_trusted_games(corpus, 2),
        hsm_enabled=False,
    ).outcome

    assert outcome.games[0] == {
        "corpus_case_id": "willflame_hgroup_level1_5p_v1_game_0",
        "game_index": 0,
        "game_seed": 0,
        "status": "completed",
        "action_count": 53,
        "terminal_timed_turn": 52,
        "authority_turn_count": 53,
        "canonical_transition_count": 53,
        "raw_jaxmarl_score": 23,
        "physical_fireworks_score": 23,
        "firework_heights": [5, 5, 3, 5, 5],
        "information_tokens": 4,
        "life_tokens": 3,
        "remaining_deck_count": 0,
        "raw_last_round_count": 6,
        "life_exhausted": False,
        "fireworks_complete": False,
        "deck_exhausted": True,
    }
    assert outcome.games[1]["corpus_case_id"] == (
        "willflame_hgroup_level1_5p_v1_game_1"
    )
    assert outcome.games[1]["game_seed"] == 1
    assert outcome.games[1]["action_count"] == 51
    assert outcome.games[1]["terminal_timed_turn"] == 50
    assert outcome.games[1]["raw_jaxmarl_score"] == 22
    assert outcome.games[1]["physical_fireworks_score"] == 22
    assert len(outcome.games) == 2


def test_timing_human_output_prioritizes_measurements_and_completion(
    two_game_result,
    corpus,
) -> None:
    """The preamble and terminal report use reader-focused timing vocabulary."""

    plan = SelectedRolloutTimingProgressPlan(
        game_seeds=(0, 1),
        hsm_enabled=False,
    )
    report = build_selected_rollout_success(
        two_game_result,
        games=_trusted_games(corpus, 2),
        hsm_enabled=False,
    )
    rendered = render_selected_rollout_timing_text(report)

    assert plan.setup_lines == (
        "Games: 2",
        "Game Seeds: 0, 1",
        "Backend: CPU",
        "HSM: disabled — instrumentation floor",
    )
    assert rendered.index("TIMED TURNS") < rendered.index("TIMING SUMMARY")
    assert rendered.index("TIMING SUMMARY") < rendered.index("GAME COMPLETION")
    assert "Turn 0: 0.000000001 s" in rendered
    assert "Timed Turns: 53" in rendered
    assert "Total: 0.000000053 s" in rendered
    assert (
        "Game Seed 0 — 53 actions | raw score 23 | fireworks 23 | lives 3 | "
        "clues 4 | deck 0 | terminal: deck exhausted"
    ) in rendered
    assert rendered.endswith(
        "Values are instrumented, host-observed concurrent selected-action HSM "
        "makespans.\n"
    )
    lowered = rendered.lower()
    assert "zero hsm time" not in lowered
    assert "subtract" not in lowered
    assert "exact hsm cost" not in lowered


def test_timing_result_union_is_closed_and_omits_other_workflow_facts(
    two_game_result,
    corpus,
) -> None:
    """Only timing success/failure outcomes enter the timing-owned projection."""

    failure = SelectedRolloutTimingReport(
        SelectedRolloutTimingFailure(
            code="ROLLOUT_RUNTIME",
            message="The finite rollout failed.",
        )
    )
    assert selected_rollout_timing_structured_result(failure) == {
        "schema_version": 1,
        "workload": "selected_rollout_timing",
        "outcome": {
            "kind": "failure",
            "group": "rollout_runtime",
            "code": "ROLLOUT_RUNTIME",
            "message": "The finite rollout failed.",
        },
    }
    with pytest.raises(TypeError, match="outcome"):
        SelectedRolloutTimingReport(object())

    success = build_selected_rollout_success(
        two_game_result,
        games=_trusted_games(corpus, 2),
        hsm_enabled=True,
    )
    encoded = json.dumps(selected_rollout_timing_structured_result(success)).lower()
    for forbidden in (
        "catalogue",
        "belief",
        "explanation",
        "search",
        "optimization",
        "training",
        "follows",
        "violates",
    ):
        assert forbidden not in encoded


@pytest.mark.parametrize(
    ("defect", "expected_code"),
    (
        ("collector_mask", TimingFailureCode.CALLBACK_MASK),
        ("replay_count", TimingFailureCode.HISTORY_DIVERGENCE),
    ),
)
def test_timing_success_revalidates_every_authoritative_owner(
    two_game_result,
    corpus,
    defect: str,
    expected_code: TimingFailureCode,
) -> None:
    """No report exists when corpus, callback, authority, or replay facts drift."""

    result = two_game_result
    if defect == "collector_mask":
        masks = result.active_masks.at[0, 0].set(False)
        result = result._replace(active_masks=masks)
    else:
        counts = result.transition_counts.at[0].add(1)
        result = result._replace(transition_counts=counts)

    with pytest.raises(SelectedRolloutTimingError) as failure:
        build_selected_rollout_success(
            result,
            games=_trusted_games(corpus, 2),
            hsm_enabled=False,
        )
    assert failure.value.code is expected_code


def test_heterogeneous_prefix_retains_terminal_actions_and_facts(
    two_game_result,
    corpus,
) -> None:
    """Short lanes freeze only after their final classified transition is retained."""

    result = two_game_result

    assert result.active_masks[:51].all()
    assert result.active_masks[51:53].tolist() == [[True, False], [True, False]]
    assert not result.active_masks[53:].any()
    assert result.terminal_turns.tolist() == [52, 50]
    assert result.classified[[0, 1], result.terminal_turns].tolist() == [True, True]
    assert result.retained_action_ids[[0, 1], result.terminal_turns].tolist() == [0, 4]
    assert (result.retained_action_ids[0, 53:] == -1).all()
    assert (result.retained_action_ids[1, 51:] == -1).all()
    for lane, count in enumerate((53, 51)):
        np.testing.assert_array_equal(
            result.hsm_lane.archive.transition_action_id[lane, :count],
            corpus[lane].canonical_action_ids,
        )
    assert result.transition_counts.tolist() == [53, 51]
    assert result.authority_turn_counts.tolist() == [53, 51]
    assert result.inactive_carry_unchanged.tolist() == [True, True]
    assert result.raw_jaxmarl_score.tolist() == [23, 22]
    assert result.physical_fireworks_score.tolist() == [23, 22]
    assert result.firework_heights.tolist() == [[5, 5, 3, 5, 5], [2, 5, 5, 5, 5]]
    assert result.information_tokens.tolist() == [4, 1]
    assert result.life_tokens.tolist() == [3, 3]
    assert result.remaining_deck_count.tolist() == [0, 0]
    assert result.raw_last_round_count.tolist() == [6, 6]
    assert result.life_exhausted.tolist() == [False, False]
    assert result.fireworks_complete.tolist() == [False, False]
    assert result.deck_exhausted.tolist() == [True, True]
    assert result.archive_life_exhausted.tolist() == [False, False]
    assert result.archive_fireworks_complete.tolist() == [False, False]
    assert result.archive_deck_exhausted.tolist() == [True, True]
    assert not (result.follows & result.violates).any()


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    (
        ("illegal", TimingFailureCode.ILLEGAL_ACTION),
        ("nonterminal_final", TimingFailureCode.TERMINAL_CHRONOLOGY),
        ("early_terminal_with_trailing", TimingFailureCode.TERMINAL_CHRONOLOGY),
    ),
)
def test_divergent_history_rejects_complete_invocation(
    corpus,
    mutation: str,
    expected_code: TimingFailureCode,
) -> None:
    """No invalid lane can produce a partial successful rollout result."""

    game = _trusted_games(corpus, 1)[0]
    actions = game.canonical_action_ids
    if mutation == "illegal":
        game = replace(game, canonical_action_ids=(0, *actions[1:]))
    elif mutation == "nonterminal_final":
        game = replace(game, canonical_action_ids=actions[:-1])
    elif mutation == "early_terminal_with_trailing":
        game = replace(game, canonical_action_ids=(*actions, 0))

    with pytest.raises(SelectedRolloutTimingError) as failure:
        execute_selected_rollout((game,), hsm_enabled=False)
    assert failure.value.code is expected_code
    assert failure.value.group is TimingFailureGroup.EXECUTION_INTEGRITY
    assert failure.value.diagnostic is not None
    assert failure.value.diagnostic.game_index == 0


@pytest.mark.parametrize("games", (False, (), (None,) * 11))
def test_invalid_selected_games_reject_before_execution(games) -> None:
    """Only tuples containing one through ten trusted games enter preparation."""

    with pytest.raises(ValueError, match="one through ten"):
        execute_selected_rollout(games, hsm_enabled=False)
