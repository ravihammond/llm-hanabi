"""JAXPR and HLO topology for the isolated parallel-v2 common caller."""

from __future__ import annotations

from functools import partial
import re

import jax
import jax.numpy as jnp
import pytest

import parallel_v2_common_caller_test_support as support


caller = support.load_caller()


def _permitted_jaxpr():
    """Trace one G=3, N=4 permitted turn through a small jitted v2 stand-in."""

    lanes, retained, actions, active = support.toy_inputs()
    collector = caller.TimedTurnCollector(capacity=1)
    program = support.fake_program(caller, width=4)

    def permitted(selected_lanes, selected_retained, selected_actions, selected_active):
        return caller._parallel_permitted(
            (
                jnp.asarray(0, dtype=jnp.int32),
                selected_lanes,
                selected_retained,
                selected_actions,
                selected_active,
            ),
            collector=collector,
            program=program,
            padded_width=4,
        )

    return jax.make_jaxpr(permitted)(lanes, retained, actions, active)


@pytest.mark.jax
def test_stop_has_data_ancestry_from_every_proposed_retained_leaf() -> None:
    """The stop cannot execute before any v2 proposed-state leaf completes."""

    closed = _permitted_jaxpr()
    equations = closed.jaxpr.eqns
    program_calls = [
        equation
        for equation in equations
        if equation.primitive.name == "pjit"
        and "parallel_v2_selected_action" in str(equation.source_info.name_stack)
    ]
    stops = [equation for equation in equations if equation.primitive.name == "io_callback"]
    assert len(program_calls) == 1
    assert len(stops) == 1
    program_call = program_calls[0]
    stop = stops[0]

    # FakeResult flattens as three result leaves, two lane leaves, two retained
    # leaves, then failure/execution/final.  Both retained leaves must reach stop.
    proposed_retained = program_call.outvars[5:7]
    assert len(proposed_retained) == 2
    for proposed_leaf in proposed_retained:
        reached = support.descendants(equations, (proposed_leaf,))
        assert any(id(value) in reached for value in stop.invars)


@pytest.mark.jax
def test_denied_permit_branch_has_no_parallel_call_or_stop_effect() -> None:
    """A false execution permit leaves only fail-closed public values."""

    lanes, retained, actions, active = support.toy_inputs()

    def denied(selected_lanes, selected_retained, selected_actions, selected_active):
        return caller._parallel_denied(
            (
                jnp.asarray(0, dtype=jnp.int32),
                selected_lanes,
                selected_retained,
                selected_actions,
                selected_active,
            )
        )

    closed = jax.make_jaxpr(denied)(lanes, retained, actions, active)
    names = [equation.primitive.name for equation in support.all_equations(closed)]
    assert "pjit" not in names
    assert "io_callback" not in names


@pytest.mark.jax
def test_start_gate_contains_exactly_one_permitted_v2_and_one_stop() -> None:
    """The ordered start controls one N-wide call, with an effect-free denial."""

    lanes, retained, actions, active = support.toy_inputs()
    collector = caller.TimedTurnCollector(capacity=1)
    program = support.fake_program(caller, width=4)

    def bracket(selected_lanes, selected_retained, selected_actions, selected_active):
        return caller._bracket_parallel_v2(
            jnp.asarray(0, dtype=jnp.int32),
            selected_lanes,
            selected_retained,
            selected_actions,
            selected_active,
            collector=collector,
            program=program,
            padded_width=4,
        )

    closed = jax.make_jaxpr(bracket)(lanes, retained, actions, active)
    equations = list(support.all_equations(closed))
    callbacks = [equation for equation in equations if equation.primitive.name == "io_callback"]
    calls = [
        equation
        for equation in equations
        if equation.primitive.name == "pjit"
        and "parallel_v2_selected_action" in str(equation.source_info.name_stack)
    ]
    assert len(callbacks) == 2
    assert len(calls) == 1
    assert all(callback.params["ordered"] for callback in callbacks)
    assert [value.aval.shape for value in callbacks[0].outvars] == [()]
    assert [value.aval.shape for value in callbacks[1].outvars] == [
        (3,),
        (3,),
        (3,),
        (3,),
        (3,),
        (),
    ]


@pytest.mark.jax
def test_fake_v2_lowering_keeps_one_scalar_outer_while_and_n4_marker(
    monkeypatch,
) -> None:
    """Lowered workflow topology retains one outer while and one N=4 call site."""

    _games, actions, counts, environment, replay, initial = support.rollout_inputs(
        caller, 3
    )

    def make_program(*, outer_width, mcvp_enabled):
        assert outer_width == 4
        assert mcvp_enabled is False
        return support.inert_program(caller, outer_width)

    monkeypatch.setattr(
        caller.parallel_v2, "make_parallel_batch_program", make_program
    )
    rollout = caller._make_rollout(
        environment,
        replay,
        actions,
        counts,
        caller.TimedTurnCollector(capacity=caller.production.MAX_TRANSITIONS),
        hsm_enabled=True,
        mcvp_enabled=False,
        padded_width=4,
    )
    lowered = jax.jit(rollout).lower(initial)
    hlo = lowered.compiler_ir(dialect="hlo").as_hlo_text()

    assert re.search(r"\bwhile(?:\.|\()", hlo)
    assert "parallel_v2_selected_action" in hlo
    assert re.search(r"(?:pred|s32)\[4\]", hlo)


@pytest.mark.jax
def test_hsm_off_rollout_keeps_callbacks_but_has_no_v2_equations(
    monkeypatch,
) -> None:
    """Instrumentation floor preserves control topology without semantic work."""

    _games, actions, counts, environment, replay, initial = support.rollout_inputs(
        caller, 1
    )

    def make_program(*, outer_width, mcvp_enabled):
        assert outer_width == 1
        assert mcvp_enabled is False
        return support.fake_program(caller, outer_width)

    monkeypatch.setattr(
        caller.parallel_v2, "make_parallel_batch_program", make_program
    )
    rollout = caller._make_rollout(
        environment,
        replay,
        actions,
        counts,
        caller.TimedTurnCollector(capacity=caller.production.MAX_TRANSITIONS),
        hsm_enabled=False,
        mcvp_enabled=False,
        padded_width=1,
    )
    closed = jax.make_jaxpr(rollout)(initial)
    equations = list(support.all_equations(closed))
    callbacks = [equation for equation in equations if equation.primitive.name == "io_callback"]

    assert len(callbacks) == 2
    assert not any(
        "parallel_v2_selected_action" in str(equation.source_info.name_stack)
        for equation in equations
    )


@pytest.mark.jax
@pytest.mark.parametrize("mcvp_enabled", (False, True))
def test_real_g10_n16_rollout_jaxpr_has_one_v2_call_site_per_body(
    mcvp_enabled: bool,
) -> None:
    """Both real N=16 profiles have one call site, not ten scalar calls."""

    _games, actions, counts, environment, replay, initial = support.rollout_inputs(
        caller, 10
    )
    rollout = caller._make_rollout(
        environment,
        replay,
        actions,
        counts,
        caller.TimedTurnCollector(capacity=caller.production.MAX_TRANSITIONS),
        hsm_enabled=True,
        mcvp_enabled=mcvp_enabled,
        padded_width=16,
    )
    closed = jax.make_jaxpr(rollout)(initial)
    equations = list(support.all_equations(closed))
    program_calls = [
        equation
        for equation in equations
        if "parallel_v2_selected_action" in str(equation.source_info.name_stack)
        and equation.primitive.name == "pjit"
    ]
    callbacks = [equation for equation in equations if equation.primitive.name == "io_callback"]
    outer_whiles = [
        equation for equation in closed.jaxpr.eqns if equation.primitive.name == "while"
    ]

    assert len(outer_whiles) == 1
    assert len(program_calls) == 1
    assert len(callbacks) == 2
    assert not any(
        "vmap" in str(callback.source_info.name_stack) for callback in callbacks
    )
    v2_rolls = [
        equation
        for child in support.closed_children(program_calls[0])
        for equation in support.all_equations(child)
        if equation.primitive.name in {"scan", "while"}
    ]
    assert any(
        any(getattr(value.aval, "shape", ())[:2] == (2, 8) for value in equation.invars)
        for equation in v2_rolls
    )
