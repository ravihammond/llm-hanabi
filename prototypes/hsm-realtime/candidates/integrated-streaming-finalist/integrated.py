"""Research-only exact scalar selected-action streaming candidate.

The public seam accepts only a canonical lane, selected action, and opaque
retained chronology state.  Literal chronology, accepted history, the direct
current ONTIC context, historical derived relations, the final Source cut,
and current Action Licenses are constructed together inside one JAX call.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.history.interpretation import (
    prepare_current_action,
)
from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from obl.obl_train.conventions.h_group.rules.clues.licenses import (
    clue_action_license_capacity,
)
from obl.obl_train.conventions.h_group.solver.capacities import (
    selected_runtime_shape,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.solve import _prepare_action_plan
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    KnowledgeFrameKind,
)


_HERE = Path(__file__).resolve().parent
_CANDIDATES = _HERE.parent
_SHAPE = selected_runtime_shape(5)
_REPLAY = CanonicalReplay()

_PATHS = {
    "chronology": _CANDIDATES / "chronology-retained" / "chronology_retained.py",
    "factorized": _CANDIDATES / "historical-factorized" / "factorized.py",
    "adapter": _CANDIDATES / "historical-factorized" / "adapter.py",
    "direct": _CANDIDATES
    / "integrated-retained-factorized"
    / "direct_current_context.py",
    "streaming": _CANDIDATES / "historical-derived-streaming" / "streaming.py",
    "current": _CANDIDATES / "integrated-dense-engine" / "current_action.py",
    "final": _CANDIDATES
    / "final-streaming-classifier"
    / "streaming_classifier.py",
    "frontier": _CANDIDATES / "frontier-subset-dp" / "frontier_dp.py",
    "dense": _CANDIDATES / "dense-physical-mask" / "dense_mask.py",
    "historical_dense": _CANDIDATES
    / "integrated-dense-engine"
    / "historical_dense.py",
    "chronology_direct": _CANDIDATES
    / "chronology-direct"
    / "chronology_direct.py",
    "accepted_history": _CANDIDATES
    / "integrated-dense-engine"
    / "accepted_history.py",
    "normalizer": _CANDIDATES / "integrated-dense-engine" / "normalizer.py",
    "selected_classifier": _CANDIDATES
    / "integrated-dense-engine"
    / "selected_classifier.py",
    "frame_solver": _CANDIDATES
    / "integrated-dense-engine"
    / "frame_solver.py",
    "historical_classifier": _CANDIDATES
    / "integrated-dense-engine"
    / "historical_classifier.py",
    "final_certificates": _CANDIDATES
    / "final-streaming-classifier"
    / "certificates.py",
    "sparse_backend": _CANDIDATES
    / "sparse-rectangle-backend"
    / "backend.py",
}
_EXPECTED_HASHES = {
    "chronology": "30ea51a3ebcf0e754040284c0e27184b58710f1b3d74529a8e71245e817c540d",
    "factorized": "00e9cd06945afd159f7b3ccb495398bafa0af76117ec1b24b9a1ab5447aaa889",
    "adapter": "e7ac979a5f0d0a838a04e4addb99ca68087ddd5cd9748f89e3a9f1f739c3c48b",
    "direct": "204109a43e021dfccc8384cd0e56f58656a5831f8c6ee402608960e5b708f399",
    "streaming": "6c8abdb544ce98c1613ddaf5e53e70e844fd495d42a89314347abe9ea41f9993",
    "current": "3e6fcc359d47b63759578f4ebe17c4b69af56f6b37fdcb22edf624cf2b0bdf62",
    "final": "1f389cc608efd59b8d086275e8d92b5aaf762dc81600ef6731b2f62530324bba",
    "frontier": "5a7c893845579c5a6f17c8762db3e20116c96845b3cb56c9275741514ea8d7f4",
    "dense": "180a56c71b46f6109eadf8002d007ced2152575956bc6a8dde54242c525d1476",
    "historical_dense": "c15021c894135d3f9d8978f027792b35a2895c20d16d274236ec12db5d013d68",
    "chronology_direct": "11b43b436e4989d75aef519e36cd35bc8b258aa0a1bf8e3eb7e5ba774ae0555c",
    "accepted_history": "7f1827d5ba806dd68489dbb8ab38279232ca7206af3ae783d7ce1bea88ea6a06",
    "normalizer": "b35b5d8771acc0b62abd701a0b18dc9cb853ec34c318e3e27ce3ce6472c2a340",
    "selected_classifier": "d93c6399ad892059bbf5dd999a586b92ebfcb89b328543bd6fe351ca3d5d0df9",
    "frame_solver": "567289b1fd619741073f509276d65b70a73d1ef86fdc4959b760248352556db5",
    "historical_classifier": "7e24512e5aea3f98043738c6d3dee1b8df4771e7d5e0a2aa81598e26d03a9c91",
    "final_certificates": "eb05019143a2eace8913b332611de7020fea542f52cab4ca4a9ec0f524c0ca67",
    "sparse_backend": "e9b156885bb761e7995b7bfa87ff8ae16b41ae636b4d318c4cc3196b258cb995",
}


def _verify_dependencies() -> None:
    """Reject source drift from the independently reviewed component hashes."""

    mismatches = []
    for name, expected in _EXPECTED_HASHES.items():
        actual = hashlib.sha256(_PATHS[name].read_bytes()).hexdigest()
        if actual != expected:
            mismatches.append(f"{name}: expected {expected}, got {actual}")
    if mismatches:
        raise ImportError("integrated streaming dependency drift: " + "; ".join(mismatches))


def _load(path: Path, name: str):
    """Load one exact prototype path and reject same-name path substitution."""

    existing = sys.modules.get(name)
    if existing is not None:
        loaded_file = getattr(existing, "__file__", None)
        if loaded_file is None or Path(loaded_file).resolve() != path.resolve():
            raise ImportError(f"module name {name} is not owned by {path}")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load prototype dependency {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_verify_dependencies()
factorized = _load(_PATHS["factorized"], "factorized")
chronology_retained = _load(
    _PATHS["chronology"], "integrated_streaming_chronology_retained"
)
historical_adapter = _load(
    _PATHS["adapter"], "integrated_streaming_historical_adapter"
)
_load(_PATHS["frontier"], "direct_current_context_frontier_dp")
_load(_PATHS["dense"], "direct_current_context_dense_mask")
_load(_PATHS["historical_dense"], "direct_current_context_historical_dense")
direct_context = _load(_PATHS["direct"], "integrated_streaming_direct_context")
historical_streaming = _load(
    _PATHS["streaming"], "integrated_streaming_historical_derived"
)
current_action = _load(_PATHS["current"], "integrated_streaming_current_action")
final_streaming = _load(_PATHS["final"], "integrated_streaming_final_fold")


class IntegratedSelectedResult(NamedTuple):
    """Exact semantic result, opaque next state, and stage evidence."""

    follows: jax.Array
    violates: jax.Array
    valid_input: jax.Array
    state: object
    action_valid: jax.Array
    protocol_valid: jax.Array
    chronology_exact: jax.Array
    direct_context_valid: jax.Array
    accepted_complete: jax.Array
    historical_valid: jax.Array
    historical_complete: jax.Array
    current_complete: jax.Array
    compact_complete: jax.Array
    plan_complete: jax.Array
    used_full_rebuild: jax.Array
    solved_root_count: jax.Array
    historical_pass_count: jax.Array
    current_rectangle_count: jax.Array
    current_scan_cost: jax.Array
    current_backend_id: jax.Array


class _PreparedSemanticState(NamedTuple):
    """Private same-coordinate values shared by history and current action."""

    chronology: object
    history: object
    context: object
    mistaken: object
    accepted_complete: jax.Array


def initialize_state(lane):
    """Create the opaque boundary-zero retained chronology state."""

    return chronology_retained.empty_retained_chronology_state(
        lane.archive.generation_id, _SHAPE
    )


def _request_and_boundary(lane, *, mcvp_enabled: bool):
    """Prepare the exact current-actor observer coordinate."""

    target = lane.archive.transition_count.astype(jnp.int16)
    request = _REPLAY.selected_evaluation_request(
        lane.archive,
        boundary=target,
        perspective_player=lane.archive.current_player[target].astype(jnp.int8),
        mcvp_enabled=mcvp_enabled,
    )
    return request, _REPLAY.prepare(lane.archive, request)


def _owner_context(value):
    """Return the selected-classifier's exact pytree type, not a lookalike."""

    owner = historical_adapter.selected_classifier.DensePhysicalContext
    return owner(*value)


def _atomic_inputs(boundary, request, chronology):
    """Build accepted IR and direct ONTIC context in the same private call."""

    compilation = chronology.compilation
    accepted = historical_adapter.accepted_history.interpret_accepted_actions_with_fit(
        boundary, compilation, request
    )
    direct = direct_context._build_direct_current_ontic_context(
        boundary,
        request,
        compilation,
        accepted.history.plan,
        accepted.accepted_complete_fit,
    )
    context = _owner_context(direct)
    played, played_valid = historical_adapter._played_stable_cards(
        boundary, accepted.history
    )
    coordinate = historical_adapter._coordinate_certificate(
        boundary, compilation, request, accepted.history, context
    )
    upstream = chronology.validity.exact_output & chronology.validity.protocol_valid
    return historical_adapter._AtomicInputs(
        accepted.history,
        context,
        played,
        accepted.accepted_complete_fit,
        coordinate & played_valid & upstream,
    )


def _empty_mistaken_result(atomic):
    """Return the exact no-proof result after cheap complete-plan gates."""

    roots = atomic.history.historical_roots
    root_fit, frames_ok = historical_adapter._root_fit_and_frames(
        atomic.history.plan, roots
    )
    within = jnp.all(~roots.valid | root_fit)
    accepted_safe = (
        historical_adapter.historical_dense.accepted_plan_source_guard_certificate(
            atomic.history
        )
    )
    valid = (
        within
        & frames_ok
        & accepted_safe
        & atomic.accepted_complete
        & atomic.coordinate_valid
    )
    return historical_streaming._no_family_result(atomic.history, within, valid)


def _resolve_mistaken_streaming(request, atomic):
    """Guard derived-relation compilation behind the exact positive census."""

    positive = historical_adapter._has_positive_historical_violation(
        request, atomic.history
    )

    def resolve(_):
        empty_cut = jnp.zeros((1, factorized.SOURCE_CAPACITY), dtype=jnp.bool_)
        value = historical_adapter._factorized_from_atomic_inputs(atomic, empty_cut)
        return historical_streaming.resolve_prepared_streaming(
            request, atomic.history, value
        )

    return jax.lax.cond(
        positive, resolve, lambda _: _empty_mistaken_result(atomic), None
    )


def _prepare_semantics(boundary, request, state):
    """Compile retained chronology, direct context, and exact Mistaken state."""

    chronology = chronology_retained.compile_chronological_knowledge_retained(
        boundary, request, state, _SHAPE
    )
    atomic = _atomic_inputs(boundary, request, chronology)
    mistaken = _resolve_mistaken_streaming(request, atomic)
    return _PreparedSemanticState(
        chronology,
        atomic.history,
        atomic.context,
        mistaken,
        atomic.accepted_complete,
    )


def _compile_current(boundary, request, semantics, selected_action_id):
    """Compile and compact the selected current action from the final cut."""

    disabled = semantics.mistaken.resolution.disabled_sources
    compilation = semantics.chronology.compilation
    prepared = prepare_current_action(
        boundary,
        compilation,
        request,
        semantics.history,
        disabled,
    )
    current = current_action.compile_current_action_with_fit(
        boundary,
        compilation,
        request,
        prepared,
        selected_action_id,
    )
    compact, compact_fit = _prepare_action_plan(
        current.finalized.plan,
        root_boundary=request.target_boundary,
        selected_action_id=selected_action_id,
        disabled_sources=disabled,
        license_row_capacity=clue_action_license_capacity(5, 4),
        physical_predicate_width=4,
    )
    return current, compact, compact_fit


def _capacity_fit(semantics, current, compact_fit, action_valid):
    """Conjoin every internally derived exactness and capacity premise."""

    validity = semantics.chronology.validity
    mistaken = semantics.mistaken
    all_false = historical_adapter.historical_dense.plan_all_false_certificate(
        current.finalized.plan
    )
    return (
        action_valid
        & validity.exact_output
        & validity.protocol_valid
        & semantics.accepted_complete
        & mistaken.within_capacity
        & mistaken.valid_input
        & current.current_complete_fit
        & compact_fit
        & all_false
    )


def _classify_current(plan, context, frame_id, action_id, plan_complete):
    """Run exact scalar/axis/pair fold algebra on compiler-owned rows."""

    classifier = historical_adapter.selected_classifier
    enabled, semantic_valid = classifier._license_semantic_gate(
        plan, frame_id, action_id
    )
    gates = final_streaming._LicenseGates(enabled, semantic_valid)
    program = final_streaming._compile_fast_program(plan, context, gates)
    valid = (
        context.valid_input
        & classifier._context_is_canonical(context)
        & (context.frame_id == frame_id)
        & plan_complete
        & program.valid_input
    )

    def physical(_):
        return jax.lax.cond(
            program.scan_cost <= final_streaming._AXIS_SCAN_COST_LIMIT,
            lambda __: final_streaming._axis_stream_fold(program, context, valid),
            lambda __: final_streaming._pair_fold(program, context, valid),
            None,
        )

    def classify(_):
        return jax.lax.cond(
            program.rectangle_count == 0,
            lambda __: final_streaming._scalar_fold(program, context, valid),
            physical,
            None,
        )

    return jax.lax.cond(
        valid, classify, lambda _: final_streaming._invalid_fold(), None
    )


def _adopt_state(valid, candidate, previous):
    """Commit every retained-state leaf only after final-fold validation."""

    return jax.tree.map(
        lambda new, old: jnp.where(valid, new, old), candidate, previous
    )


def _evaluate_from_chronology(
    boundary, request, chronology, selected_action_id, previous_state
):
    """Run the complete downstream semantic path from compiler-owned chronology."""

    atomic = _atomic_inputs(boundary, request, chronology)
    mistaken = _resolve_mistaken_streaming(request, atomic)
    semantics = _PreparedSemanticState(
        chronology,
        atomic.history,
        atomic.context,
        mistaken,
        atomic.accepted_complete,
    )
    current, compact, compact_fit = _compile_current(
        boundary, request, semantics, selected_action_id
    )
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    action_valid = (
        (selected_action_id >= 0) & (selected_action_id < request.noop_action_id)
    )
    plan_complete = _capacity_fit(
        semantics, current, compact_fit, action_valid
    )
    fold = _classify_current(
        compact, semantics.context, frame_id, selected_action_id, plan_complete
    )
    validity = chronology.validity
    state = _adopt_state(fold.valid_input, chronology.state, previous_state)
    return IntegratedSelectedResult(
        fold.final_follow,
        fold.final_violation,
        fold.valid_input,
        state,
        action_valid,
        validity.protocol_valid,
        validity.exact_output,
        semantics.context.valid_input,
        semantics.accepted_complete,
        mistaken.valid_input,
        mistaken.within_capacity & mistaken.valid_input,
        current.current_complete_fit,
        compact_fit,
        plan_complete,
        validity.used_full_rebuild,
        validity.solved_root_count,
        mistaken.pass_count,
        fold.rectangle_count,
        fold.scan_cost,
        fold.backend_id,
    )


def evaluate_selected_action(
    lane, selected_action_id, state, *, mcvp_enabled: bool = False
) -> IntegratedSelectedResult:
    """Evaluate one complete selected action through the private exact seam."""

    request, boundary = _request_and_boundary(
        lane, mcvp_enabled=mcvp_enabled
    )
    chronology = chronology_retained.compile_chronological_knowledge_retained(
        boundary, request, state, _SHAPE
    )
    return _evaluate_from_chronology(
        boundary, request, chronology, selected_action_id, state
    )


evaluate_selected_action_jit = jax.jit(
    evaluate_selected_action, static_argnames=("mcvp_enabled",)
)
