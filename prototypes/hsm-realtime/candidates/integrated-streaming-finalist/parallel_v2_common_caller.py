"""PROTOTYPE: compiled Selected Rollout Timing caller for parallel batch v2.

The question is whether the reviewed parallel-v2 selected-action module can sit
inside the genuine profiler rollout control flow: one scalar compiled loop,
one N-wide semantic call between ordered callbacks per Timed Turn, and one
atomic post-callback commit of authority, archive, RNG, and retained state.

This file is research evidence, not a production implementation.  ADR 0024
requires one canonical HSM engine, so production cannot import this candidate
until the candidate is promoted into that canonical implementation.
"""

from __future__ import annotations

from functools import partial
import hashlib
import importlib.util
from pathlib import Path
from time import perf_counter_ns
import sys
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import io_callback
import jaxmarl
import numpy as np

from obl.obl_train.conventions.h_group.profiler import selected_rollout as production
from obl.obl_train.conventions.h_group.profiler import transition
from obl.obl_train.conventions.h_group.profiler.protocol import (
    BoundaryCataloguePhase,
)
from obl.obl_train.conventions.h_group.profiler.timing_collector import (
    TimedTurnCollector,
    TimedTurnEventSink,
)
from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
    TrustedPresetGame,
)
from obl.obl_train.conventions.h_group.replay import CanonicalReplay


_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[3]
_V2_PATH = _HERE / "parallel_batch_v2.py"
_PINNED_SOURCES = {
    _V2_PATH: "c7f4c0787dea4f2693472d84305a6ede33295e95f4a9c3fc5af599d6090f6c79",
    _HERE / "parallel_batch_v2_common.py": (
        "393e6e0fe0c9e21040c16fa51382c3d45ce80c148672045caba46ab79d3d11ed"
    ),
    _HERE / "parallel_batch_v2_chronology.py": (
        "e782080c37ce1e82528eab6c7527997f15499786711be9e1177f1f56ff8f7ad7"
    ),
    _HERE / "parallel_batch_v2_history.py": (
        "48eff3b0e740361e18c1e87ed1ae7a8010fe95449b845c93788c3c0d850559bc"
    ),
    _HERE / "parallel_batch_v2_current.py": (
        "23dc8b1238d5f78789c5420171177841ea97f35d431178e3c10e22223630d4ae"
    ),
    _HERE / "parallel_batch_v2_semantics.py": (
        "f45cd64500fcc610d2d8cf7cff03286e09415897cd4bf5351400ff7adfc22769"
    ),
    _REPO_ROOT
    / "src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py": (
        "188eed135c07a8436cf83b194014fba71d36c4e29087e2b3ddcafc27b131bdd9"
    ),
    _REPO_ROOT / "src/obl/obl_train/conventions/h_group/profiler/transition.py": (
        "4be34ee28e43c4759f23244fd067d81850b72660fa0a0db968deb06d67122283"
    ),
    _REPO_ROOT
    / "src/obl/obl_train/conventions/h_group/profiler/rollout_execution.py": (
        "2265e0e35c993f57a6b1d664ddd87aa8ae0c032b4f33dba36e90a54d8c0aa1cd"
    ),
    _REPO_ROOT
    / "src/obl/obl_train/conventions/h_group/profiler/timing_collector.py": (
        "e7701070406bb27ee3a536243c0a4c0f3d469775354797aad877e68da56e9121"
    ),
    _REPO_ROOT
    / "docs/adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md": (
        "f5b4a14078a4b6437d73eeb03befe438edac7220b4c02fda127829bb4e613baf"
    ),
    _REPO_ROOT / "src/llm_hanabi/game_seed.py": (
        "c109caa1fa9fc1f9c493c0e18b040028bbe6eb566fbc8a84610ca579142e3d58"
    ),
    _REPO_ROOT / "src/llm_hanabi/game_seed_contract.py": (
        "60a54602f54f70516f9d822609aee3f7829f98b536a738a11c234285a5efc58e"
    ),
    _REPO_ROOT / "pyproject.toml": (
        "92947b466aaa44945402e648bd5796c3a49fda29284722a92d800f71c6224720"
    ),
    _REPO_ROOT / "uv.lock": (
        "3fc25408a947da0e68387262e47feecaf02df9571edf29a6f609f4c1f6bb6756"
    ),
}
_H_GROUP_SOURCE_TREE = (
    _REPO_ROOT / "src/obl/obl_train/conventions/h_group",
    "93eeb042ed19f6fd916368bb63f193c5c0c6fa42148952c5be721d8d9f0abb0b",
)
_PADDED_WIDTHS = (1, 2, 4, 8, 16)


def _verify_pinned_sources() -> None:
    """Reject drift from the exact runtime and workflow contract under study."""

    mismatches = []
    for path, expected in _PINNED_SOURCES.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            mismatches.append(f"{path.name}: expected {expected}, got {actual}")
    tree_root, tree_expected = _H_GROUP_SOURCE_TREE
    tree_actual = _source_tree_digest(tree_root)
    if tree_actual != tree_expected:
        mismatches.append(
            f"h_group source tree: expected {tree_expected}, got {tree_actual}"
        )
    if mismatches:
        raise ImportError("parallel-v2 common-caller drift: " + "; ".join(mismatches))


def _source_tree_digest(root: Path) -> str:
    """Hash the sorted SHA-256 manifest of executable H-Group sources/data."""

    paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix in {".py", ".json"}
    )
    records = []
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        relative = path.relative_to(_REPO_ROOT).as_posix()
        records.append(f"{digest}  {relative}\n")
    return hashlib.sha256("".join(records).encode()).hexdigest()


def _load_v2():
    """Load the exact parallel executable under a path-owned module name."""

    name = "integrated_streaming_finalist_parallel_v2_common_caller"
    existing = sys.modules.get(name)
    if existing is not None:
        loaded = Path(getattr(existing, "__file__", "")).resolve()
        if loaded != _V2_PATH.resolve():
            raise ImportError(f"module name {name} owns {loaded}")
        return existing
    spec = importlib.util.spec_from_file_location(name, _V2_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load parallel-v2 runtime {_V2_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_verify_pinned_sources()
parallel_v2 = _load_v2()


class _CommonCallerCarry(NamedTuple):
    """G-wide workflow state threaded through one scalar compiled rollout."""

    turn: jax.Array
    authority_state: Any
    hsm_lane: Any
    rng: jax.Array
    retained: Any
    active: jax.Array
    valid: jax.Array
    terminal_turns: jax.Array
    active_masks: jax.Array
    classified: jax.Array
    retained_action_ids: jax.Array
    semantic_failure_bits: jax.Array
    inactive_carry_unchanged: jax.Array
    follows: jax.Array
    violates: jax.Array


class _TimedSemantic(NamedTuple):
    """Post-stop semantic values and proposed G-wide retained state."""

    action: jax.Array
    follows: jax.Array
    violates: jax.Array
    stop_valid: jax.Array
    failure_bits: jax.Array
    retained: Any


class _TransitionAttempt(NamedTuple):
    """Uncommitted G-wide transition values and exact acceptance evidence."""

    authority_state: Any
    hsm_lane: Any
    rng: jax.Array
    accepted: jax.Array
    archive_consistent: jax.Array
    terminal: jax.Array


def _padded_width(game_count: int) -> int:
    """Map one through ten authentic games to the reviewed power-of-two width."""

    if type(game_count) is not int or not 1 <= game_count <= 10:
        raise ValueError("common-caller game count must be one through ten")
    return next(width for width in _PADDED_WIDTHS if width >= game_count)


def _initialize_carry(environment: Any, replay: CanonicalReplay, game_count: int):
    """Initialize G authentic owners and one retained state per authentic lane."""

    base = production._initialize_carry(environment, replay, game_count)
    retained = parallel_v2.initialize_batch_carry(base.hsm_lane).retained
    return _CommonCallerCarry(
        base.turn,
        base.authority_state,
        base.hsm_lane,
        base.rng,
        retained,
        base.active,
        base.valid,
        base.terminal_turns,
        base.active_masks,
        base.classified,
        base.retained_action_ids,
        jnp.zeros_like(base.retained_action_ids, dtype=jnp.uint16),
        base.inactive_carry_unchanged,
        base.follows,
        base.violates,
    )


def _tree_where(mask: jax.Array, selected: Any, fallback: Any) -> Any:
    """Select batched pytree leaves under one shared leading-lane mask."""

    return jax.tree.map(
        lambda new, old: jnp.where(
            mask.reshape(mask.shape + (1,) * (new.ndim - mask.ndim)), new, old
        ),
        selected,
        fallback,
    )


def _substitute_public(values: Any, active: jax.Array, donor: jax.Array) -> Any:
    """Replace every nonexecuting public lane with the first executing donor."""

    def substitute(leaf):
        shape = active.shape + (1,) * (leaf.ndim - active.ndim)
        return jnp.where(active.reshape(shape), leaf, leaf[donor])

    return jax.tree.map(substitute, values)


def _pad_donor(values: Any, donor: jax.Array, padded_width: int) -> Any:
    """Append donor copies until every leaf has the static N leading width."""

    game_count = jax.tree.leaves(values)[0].shape[0]
    padding = padded_width - game_count

    def pad(leaf):
        copies = jnp.broadcast_to(leaf[donor], (padding,) + leaf.shape[1:])
        return jnp.concatenate((leaf, copies), axis=0)

    return jax.tree.map(pad, values)


def _safe_parallel_inputs(
    lanes: Any,
    retained: Any,
    actions: jax.Array,
    active: jax.Array,
    padded_width: int,
) -> tuple[Any, jax.Array, jax.Array]:
    """Build valid N-wide inputs while keeping only G lanes execution-active."""

    donor = jnp.argmax(active.astype(jnp.int32))
    safe_lanes = _substitute_public(lanes, active, donor)
    safe_retained = _substitute_public(retained, active, donor)
    safe_actions = jnp.where(active, actions, actions[donor])
    carry = parallel_v2.BatchSelectedCarry(
        _pad_donor(safe_lanes, donor, padded_width),
        _pad_donor(safe_retained, donor, padded_width),
    )
    padded_actions = _pad_donor(safe_actions, donor, padded_width)
    padded_active = jnp.pad(active, (0, padded_width - active.size))
    return carry, padded_actions, padded_active


def _public_prefix(values: Any, game_count: int) -> Any:
    """Slice one N-wide pytree back to its authentic G-wide public prefix."""

    return jax.tree.map(lambda leaf: leaf[:game_count], values)


def _tree_equal_per_lane(before: Any, after: Any) -> jax.Array:
    """Compare every corresponding batched leaf independently per public lane."""

    comparisons = []
    before_leaves, before_tree = jax.tree.flatten(before)
    after_leaves, after_tree = jax.tree.flatten(after)
    if before_tree != after_tree:
        raise TypeError("common-caller pytree structures differ")
    for old, new in zip(before_leaves, after_leaves, strict=True):
        axes = tuple(range(1, old.ndim))
        comparisons.append(jnp.all(old == new, axis=axes))
    return jnp.all(jnp.stack(comparisons), axis=0)


def _completion_dependency(proposed_retained: Any) -> jax.Array:
    """Fold every proposed retained leaf into one device-to-stop dependency."""

    token = jnp.asarray(2166136261, dtype=jnp.uint32)
    for index, leaf in enumerate(jax.tree.leaves(proposed_retained), start=1):
        folded = jnp.sum(leaf.astype(jnp.uint32), dtype=jnp.uint32)
        salt = jnp.asarray((index * 2654435761) & 0xFFFFFFFF, dtype=jnp.uint32)
        token = jax.lax.bitwise_xor(token, folded + salt)
        token = token * jnp.asarray(16777619, dtype=jnp.uint32)
    return token


def _stop_after_completion(
    collector: TimedTurnCollector,
    turn: np.ndarray,
    action: np.ndarray,
    follows: np.ndarray,
    violates: np.ndarray,
    valid: np.ndarray,
    failure_bits: np.ndarray,
    dependency: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Stop the host clock after the retained-state dependency arrives."""

    stopped = collector.stop_callback(turn, action, follows, violates)
    return (
        *stopped,
        np.asarray(valid, dtype=np.bool_),
        np.asarray(failure_bits, dtype=np.uint16),
        np.asarray(dependency, dtype=np.uint32),
    )


def _stop_shapes(action: jax.Array, active: jax.Array) -> tuple[Any, ...]:
    """Describe the exact callback pass-through result shapes."""

    return (
        jax.ShapeDtypeStruct(action.shape, action.dtype),
        jax.ShapeDtypeStruct(active.shape, jnp.bool_),
        jax.ShapeDtypeStruct(active.shape, jnp.bool_),
        jax.ShapeDtypeStruct(active.shape, jnp.bool_),
        jax.ShapeDtypeStruct(active.shape, jnp.uint16),
        jax.ShapeDtypeStruct((), jnp.uint32),
    )


def _parallel_permitted(
    operands: tuple[Any, ...],
    *,
    collector: TimedTurnCollector,
    program: Callable[..., Any],
    padded_width: int,
) -> _TimedSemantic:
    """Run exactly one N-wide v2 call and stop only after all retained leaves."""

    turn, lanes, retained, action, active = operands
    game_count = active.size
    safe_carry, safe_action, padded_active = _safe_parallel_inputs(
        lanes, retained, action, active, padded_width
    )
    evaluated = jax.named_call(
        program, name="parallel_v2_selected_action"
    )(safe_carry, safe_action, padded_active)
    proposed_all = evaluated.next_carry.retained
    proposed = _public_prefix(proposed_all, game_count)
    proposed = _tree_where(active, proposed, retained)
    returned_lanes = _public_prefix(evaluated.next_carry.lanes, game_count)
    returned_lanes = _tree_where(active, returned_lanes, lanes)
    pretransition = _tree_equal_per_lane(lanes, returned_lanes)
    executed = evaluated.execution_active[:game_count] == active
    semantic_valid = (
        active
        & evaluated.valid_input[:game_count]
        & evaluated.final_complete[:game_count]
        & (evaluated.failure_bits[:game_count] == 0)
        & executed
        & pretransition
    )
    follows = jnp.where(active, evaluated.follows[:game_count], False)
    violates = jnp.where(active, evaluated.violates[:game_count], False)
    failure_bits = jnp.where(
        active, evaluated.failure_bits[:game_count], jnp.uint16(0)
    )
    dependency = _completion_dependency(proposed_all)
    stopped = io_callback(
        partial(_stop_after_completion, collector),
        _stop_shapes(action, active),
        turn,
        action,
        follows,
        violates,
        semantic_valid,
        failure_bits,
        dependency,
        ordered=True,
    )
    stop_valid = stopped[3] & (stopped[5] == dependency)
    return _TimedSemantic(
        stopped[0], stopped[1], stopped[2], stop_valid, stopped[4], proposed
    )


def _parallel_denied(operands: tuple[Any, ...]) -> _TimedSemantic:
    """Fail closed without running v2 or issuing a stop callback."""

    _turn, _lanes, retained, action, active = operands
    false = jnp.zeros_like(active)
    bits = jnp.zeros(active.shape, dtype=jnp.uint16)
    return _TimedSemantic(action, false, false, false, bits, retained)


def _bracket_parallel_v2(
    turn: jax.Array,
    lanes: Any,
    retained: Any,
    action: jax.Array,
    active: jax.Array,
    *,
    collector: TimedTurnCollector,
    program: Callable[..., Any],
    padded_width: int,
) -> _TimedSemantic:
    """Place one parallel-v2 operation inside the ordered callback interval."""

    permit = io_callback(
        collector.start_callback,
        jax.ShapeDtypeStruct((), jnp.bool_),
        turn,
        active,
        ordered=True,
    )
    operands = (turn, lanes, retained, action, active)
    return jax.lax.cond(
        permit,
        partial(
            _parallel_permitted,
            collector=collector,
            program=program,
            padded_width=padded_width,
        ),
        _parallel_denied,
        operands,
    )


def _floor_permitted(
    operands: tuple[Any, ...], *, collector: TimedTurnCollector
) -> _TimedSemantic:
    """Stop the instrumentation-only specialization without invoking v2."""

    turn, _lanes, retained, action, active = operands
    false = jnp.zeros_like(active)
    dependency = jnp.asarray(0, dtype=jnp.uint32)
    bits = jnp.zeros(active.shape, dtype=jnp.uint16)
    stopped = io_callback(
        partial(_stop_after_completion, collector),
        _stop_shapes(action, active),
        turn,
        action,
        false,
        false,
        active,
        bits,
        dependency,
        ordered=True,
    )
    valid = stopped[3] & (stopped[5] == dependency)
    return _TimedSemantic(
        stopped[0], stopped[1], stopped[2], valid, stopped[4], retained
    )


def _bracket_floor(
    turn: jax.Array,
    lanes: Any,
    retained: Any,
    action: jax.Array,
    active: jax.Array,
    *,
    collector: TimedTurnCollector,
) -> _TimedSemantic:
    """Preserve the production HSM-off callback floor as one specialization."""

    permit = io_callback(
        collector.start_callback,
        jax.ShapeDtypeStruct((), jnp.bool_),
        turn,
        active,
        ordered=True,
    )
    operands = (turn, lanes, retained, action, active)
    return jax.lax.cond(
        permit,
        partial(_floor_permitted, collector=collector),
        _parallel_denied,
        operands,
    )


def _attempt_transitions(
    environment: Any,
    replay: CanonicalReplay,
    carry: _CommonCallerCarry,
    actions: jax.Array,
    selected: jax.Array,
) -> _TransitionAttempt:
    """Produce uncommitted authority/archive/RNG transitions for selected lanes."""

    def attempt(_):
        donor = jnp.argmax(selected.astype(jnp.int32))
        states = _substitute_public(carry.authority_state, selected, donor)
        lanes = _substitute_public(carry.hsm_lane, selected, donor)
        rng = _substitute_public(carry.rng, selected, donor)
        safe_actions = jnp.where(selected, actions, actions[donor])
        result = jax.vmap(
            lambda state, lane, key, action: transition.accept_transition(
                environment,
                replay,
                authority_state=state,
                hsm_lane=lane,
                rng=key,
                action_id=action,
            )
        )(states, lanes, rng, safe_actions)
        evidence = result.evidence
        return _TransitionAttempt(
            result.authority_state,
            result.hsm_lane,
            result.rng,
            selected & evidence.accepted,
            selected & evidence.archive_consistent,
            selected & evidence.returned_episode,
        )

    def preserve(_):
        false = jnp.zeros_like(selected)
        return _TransitionAttempt(
            carry.authority_state, carry.hsm_lane, carry.rng, false, false, false
        )

    return jax.lax.cond(jnp.any(selected), attempt, preserve, None)


def _updated_carry(
    carry: _CommonCallerCarry,
    action_counts: jax.Array,
    selected_actions: jax.Array,
    prevalid: jax.Array,
    timed: _TimedSemantic,
    attempted: _TransitionAttempt,
) -> _CommonCallerCarry:
    """Commit all four owners atomically, then freeze terminal lanes."""

    next_turn = carry.turn + 1
    final_action = next_turn == action_counts
    action_unchanged = timed.action == selected_actions
    commit = (
        prevalid
        & timed.stop_valid
        & action_unchanged
        & attempted.accepted
        & attempted.archive_consistent
        & (attempted.terminal == final_action)
    )
    authority = _tree_where(commit, attempted.authority_state, carry.authority_state)
    lanes = _tree_where(commit, attempted.hsm_lane, carry.hsm_lane)
    rng = _tree_where(commit, attempted.rng, carry.rng)
    retained = _tree_where(commit, timed.retained, carry.retained)
    terminal = commit & attempted.terminal
    step_valid = (~carry.active) | commit
    unchanged = _tree_equal_per_lane(
        (carry.authority_state, carry.hsm_lane, carry.rng, carry.retained),
        (authority, lanes, rng, retained),
    )
    return _CommonCallerCarry(
        next_turn,
        authority,
        lanes,
        rng,
        retained,
        commit & ~terminal & (next_turn < action_counts),
        carry.valid & step_valid,
        jnp.where(terminal, carry.turn, carry.terminal_turns),
        carry.active_masks.at[:, carry.turn].set(carry.active),
        carry.classified.at[:, carry.turn].set(commit),
        carry.retained_action_ids.at[:, carry.turn].set(
            jnp.where(commit, timed.action, -1)
        ),
        carry.semantic_failure_bits.at[:, carry.turn].set(timed.failure_bits),
        carry.inactive_carry_unchanged & (carry.active | unchanged),
        carry.follows.at[:, carry.turn].set(commit & timed.follows),
        carry.violates.at[:, carry.turn].set(commit & timed.violates),
    )


def _make_rollout(
    environment: Any,
    replay: CanonicalReplay,
    action_array: jax.Array,
    action_counts: jax.Array,
    collector: TimedTurnCollector,
    *,
    hsm_enabled: bool,
    mcvp_enabled: bool,
    padded_width: int,
) -> Callable[[_CommonCallerCarry], _CommonCallerCarry]:
    """Build one scalar while whose permitted turn owns one N-wide v2 call."""

    program = parallel_v2.make_parallel_batch_program(
        outer_width=padded_width,
        mcvp_enabled=mcvp_enabled,
    )

    def condition(carry):
        return (carry.turn < production.MAX_TRANSITIONS) & jnp.any(carry.active)

    def body(carry):
        actions = jax.lax.dynamic_index_in_dim(
            action_array, carry.turn, axis=1, keepdims=False
        )
        prevalid = carry.active & production._prevalidate_actions(
            environment,
            carry.authority_state,
            carry.hsm_lane,
            actions,
            carry.active,
        )

        def run_timed(_):
            if hsm_enabled:
                return _bracket_parallel_v2(
                    carry.turn,
                    carry.hsm_lane,
                    carry.retained,
                    actions,
                    prevalid,
                    collector=collector,
                    program=program,
                    padded_width=padded_width,
                )
            return _bracket_floor(
                carry.turn,
                carry.hsm_lane,
                carry.retained,
                actions,
                prevalid,
                collector=collector,
            )

        def skip_timed(_):
            return _parallel_denied(
                (carry.turn, carry.hsm_lane, carry.retained, actions, prevalid)
            )

        timed = jax.lax.cond(jnp.any(prevalid), run_timed, skip_timed, None)
        transition_ready = (
            prevalid & timed.stop_valid & (timed.action == actions)
        )
        attempted = _attempt_transitions(
            environment, replay, carry, timed.action, transition_ready
        )
        return _updated_carry(
            carry, action_counts, actions, prevalid, timed, attempted
        )

    def rollout(carry):
        """Run until every authentic game commits its final terminal action."""

        return jax.lax.while_loop(condition, body, carry)

    return rollout


def execute_selected_rollout(
    games: tuple[TrustedPresetGame, ...],
    *,
    hsm_enabled: bool = True,
    mcvp_enabled: bool = False,
    clock_ns: Callable[[], int] = perf_counter_ns,
    event_sink: TimedTurnEventSink | None = None,
    phase_callback: Callable[[BoundaryCataloguePhase], None] = lambda phase: None,
):
    """Execute one genuine finite rollout through the isolated v2 caller.

    Args:
        games: One through ten ordered trusted Preset Games.
        hsm_enabled: Static HSM-on or instrumentation-floor specialization.
        mcvp_enabled: Static selected-action MCVP profile for the v2 program.
        clock_ns: Worker clock sampled by the authoritative callback collector.
        event_sink: Optional progress receiver outside the timing interval.
        phase_callback: Receiver for preparation/lowering/compilation/execution.

    Returns:
        The production ``SelectedRolloutResult`` shape after full validation.

    Raises:
        ValueError: If workflow inputs or the CPU-only execution contract fail.
        Exception: If compilation, callbacks, semantics, transition, or final
            production validation fails.
    """

    if type(games) is not tuple or not 1 <= len(games) <= 10:
        raise ValueError("Selected Rollout requires one through ten trusted games.")
    if type(hsm_enabled) is not bool:
        raise ValueError("Selected Rollout HSM state must be Boolean.")
    if type(mcvp_enabled) is not bool:
        raise ValueError("Selected Rollout MCVP state must be Boolean.")
    if jax.default_backend() != "cpu":
        raise ValueError("Selected Rollout Timing supports only the CPU backend.")
    phase_callback(BoundaryCataloguePhase.PREPARATION)
    actions, action_counts = production._rectangular_actions(games)
    environment = jaxmarl.make("hanabi", num_agents=5)
    replay = CanonicalReplay()
    initial = _initialize_carry(environment, replay, len(games))
    collector = TimedTurnCollector(
        capacity=production.MAX_TRANSITIONS,
        clock_ns=clock_ns,
        event_sink=event_sink,
    )
    rollout = jax.jit(
        _make_rollout(
            environment,
            replay,
            actions,
            action_counts,
            collector,
            hsm_enabled=hsm_enabled,
            mcvp_enabled=mcvp_enabled,
            padded_width=_padded_width(len(games)),
        )
    )
    final, timed_turns = production.execute_compiled_rollout(
        rollout, initial, collector, phase_callback=phase_callback
    )
    if not bool(jnp.all(final.valid & ~final.active)):
        raise production._invalid_history_error(final, games)
    result = production._project_result(final, games, action_counts, timed_turns)
    production.validate_selected_rollout_result(result, games)
    return result
