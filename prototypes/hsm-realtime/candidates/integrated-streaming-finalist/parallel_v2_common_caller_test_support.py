"""Static test support for the isolated parallel-v2 common-caller prototype."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jaxmarl

from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
    TrustedPresetGame,
    load_trusted_preset_games,
)
from obl.obl_train.conventions.h_group.replay import CanonicalReplay


HERE = Path(__file__).resolve().parent
CALLER_PATH = HERE / "parallel_v2_common_caller.py"
MAX_HISTORY_PATH = HERE.parents[1] / "validation/max-history-corpus/corpus.json"
EXPECTED_MAX_HISTORY_HASH = (
    "f0a64496c6a22a2f9181db8636e0f9e4126dd326e7986bf08ecd516475b569e1"
)
EXPECTED_CALLER_HASH = (
    "5ef7b550481216534d0aea8502aaa681865bce517e94d25632fb02beeadc07a2"
)


def load_caller():
    """Load the hash-pinned caller under one path-owned test module name."""

    actual = hashlib.sha256(CALLER_PATH.read_bytes()).hexdigest()
    if actual != EXPECTED_CALLER_HASH:
        raise ImportError(
            f"common-caller source drift: expected {EXPECTED_CALLER_HASH}, got {actual}"
        )
    name = "parallel_v2_common_caller_under_test"
    existing = sys.modules.get(name)
    if existing is not None:
        loaded = Path(getattr(existing, "__file__", "")).resolve()
        if loaded != CALLER_PATH.resolve():
            raise ImportError(f"module name {name} owns {loaded}")
        return existing
    spec = importlib.util.spec_from_file_location(name, CALLER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {CALLER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FakeResult(NamedTuple):
    """Small lookalike exposing exactly the v2 result fields the adapter reads."""

    follows: jax.Array
    violates: jax.Array
    valid_input: jax.Array
    next_carry: object
    failure_bits: jax.Array
    execution_active: jax.Array
    final_complete: jax.Array


def fake_program(caller, width: int):
    """Return one traceable N-wide semantic stand-in with retained leaf work."""

    def program(carry, actions, active):
        del actions

        def propose(leaf):
            mask = active.reshape(active.shape + (1,) * (leaf.ndim - 1))
            changed = jnp.logical_not(leaf) if leaf.dtype == jnp.bool_ else leaf + 1
            return jnp.where(mask, changed, leaf)

        proposed = jax.tree.map(propose, carry.retained)
        return FakeResult(
            follows=active,
            violates=jnp.zeros_like(active),
            valid_input=active,
            next_carry=caller.parallel_v2.BatchSelectedCarry(carry.lanes, proposed),
            failure_bits=jnp.zeros((width,), dtype=jnp.uint16),
            execution_active=active,
            final_complete=active,
        )

    return jax.jit(program)


def inert_program(caller, width: int):
    """Return a valid stand-in that leaves retained state unchanged."""

    def program(carry, actions, active):
        del actions
        return FakeResult(
            follows=jnp.zeros_like(active),
            violates=jnp.zeros_like(active),
            valid_input=active,
            next_carry=caller.parallel_v2.BatchSelectedCarry(
                carry.lanes, carry.retained
            ),
            failure_bits=jnp.zeros((width,), dtype=jnp.uint16),
            execution_active=active,
            final_complete=active,
        )

    return jax.jit(program)


def toy_inputs():
    """Return G=3 trees with lane one as the sole execution-active donor."""

    lanes = {
        "a": jnp.asarray([10, 20, 30], dtype=jnp.int16),
        "b": jnp.asarray([[1, 2], [3, 4], [5, 6]], dtype=jnp.int8),
    }
    retained = {
        "x": jnp.asarray([100, 200, 300], dtype=jnp.int32),
        "y": jnp.asarray([[False], [True], [False]], dtype=jnp.bool_),
    }
    actions = jnp.asarray([-1, 7, -1], dtype=jnp.int32)
    active = jnp.asarray([False, True, False], dtype=jnp.bool_)
    return lanes, retained, actions, active


def rollout_inputs(caller, game_count: int):
    """Build authentic G-wide production owners for structural tracing."""

    games = load_trusted_preset_games(game_count)
    actions, counts = caller.production._rectangular_actions(games)
    environment = jaxmarl.make("hanabi", num_agents=5)
    replay = CanonicalReplay()
    initial = caller._initialize_carry(environment, replay, game_count)
    return games, actions, counts, environment, replay, initial


def max_history_games() -> tuple[TrustedPresetGame, ...]:
    """Load four hash-pinned authority-validated 72-action games."""

    actual = hashlib.sha256(MAX_HISTORY_PATH.read_bytes()).hexdigest()
    if actual != EXPECTED_MAX_HISTORY_HASH:
        raise ImportError(
            f"max-history corpus drift: expected {EXPECTED_MAX_HISTORY_HASH}, got {actual}"
        )
    payload = json.loads(MAX_HISTORY_PATH.read_text())
    assert payload["status"] == "AUTHORITY_VALIDATED_MAX_HISTORY_CORPUS"
    assert payload["topology"] == {"num_players": 5, "hand_size": 4}
    games = []
    for game_index, row in enumerate(payload["games"]):
        actions = tuple(int(value) for value in row["canonical_action_ids"])
        assert len(actions) == 72
        assert row["last_selected_boundary"] == 71
        assert row["final_transition_count"] == 72
        assert row["terminal"] is True
        games.append(
            TrustedPresetGame(
                case_id=f"authority_max_history_seed_{game_index}",
                game_index=game_index,
                game_seed=int(row["game_seed"]),
                canonical_action_ids=actions,
            )
        )
    assert len(games) == 4
    return tuple(games)


def synthetic_max_inputs(caller):
    """Build explicit G=10 peer stress by cycling four authentic max games."""

    games = max_history_games()
    environment = jaxmarl.make("hanabi", num_agents=5)
    replay = CanonicalReplay()
    authentic = caller._initialize_carry(environment, replay, len(games))
    peer_ids = jnp.arange(10, dtype=jnp.int32) % len(games)
    gather = lambda tree: jax.tree.map(lambda leaf: leaf[peer_ids], tree)
    carry = caller._CommonCallerCarry(
        turn=authentic.turn,
        authority_state=gather(authentic.authority_state),
        hsm_lane=gather(authentic.hsm_lane),
        rng=gather(authentic.rng),
        retained=gather(authentic.retained),
        active=authentic.active[peer_ids],
        valid=authentic.valid[peer_ids],
        terminal_turns=authentic.terminal_turns[peer_ids],
        active_masks=authentic.active_masks[peer_ids],
        classified=authentic.classified[peer_ids],
        retained_action_ids=authentic.retained_action_ids[peer_ids],
        semantic_failure_bits=authentic.semantic_failure_bits[peer_ids],
        inactive_carry_unchanged=authentic.inactive_carry_unchanged[peer_ids],
        follows=authentic.follows[peer_ids],
        violates=authentic.violates[peer_ids],
    )
    actions = jnp.asarray(
        [games[int(index)].canonical_action_ids for index in peer_ids],
        dtype=jnp.int32,
    )
    counts = jnp.full((10,), 72, dtype=jnp.int32)
    return games, peer_ids, actions, counts, environment, replay, carry


def closed_children(equation):
    """Return every directly nested closed jaxpr owned by an equation."""

    children = []
    for value in equation.params.values():
        children.extend(value if isinstance(value, (tuple, list)) else (value,))
    return [child for child in children if isinstance(child, jax.core.ClosedJaxpr)]


def all_equations(closed):
    """Yield every equation recursively from one closed jaxpr."""

    for equation in closed.jaxpr.eqns:
        yield equation
        for child in closed_children(equation):
            yield from all_equations(child)


def descendants(equations, sources):
    """Return local data descendants of source variables."""

    reached = {id(source) for source in sources}
    for equation in equations:
        if any(id(value) in reached for value in equation.invars):
            reached.update(id(value) for value in equation.outvars)
    return reached
