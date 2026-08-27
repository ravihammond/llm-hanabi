"""Source-exact direct current ONTIC context for one trusted selected seam.

This research component specializes only the five-player selected coordinate
``(B, current_actor(B), ONTIC)``.  It authenticates the compiler-owned literal
package and its unchanged accepted-plan copy before replacing the generic
Knowledge Frame solve with exact residual-capacity support over at most four
ambiguous cards.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.replay.limits import (
    MAX_CARDS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    DecisionKind,
    KnowledgeFrameKind,
)


_HERE = Path(__file__).resolve().parent
_CANDIDATES = _HERE.parent
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.int8)
_COPY_COUNTS_I32 = _COPY_COUNTS.astype(jnp.int32)
_IDENTITY_BITS = jnp.left_shift(
    jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
)
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_SUPPORTED_PLAYERS = 5
_SUPPORTED_HAND_SIZE = 4


def _load(path: Path, name: str):
    """Load one research dependency once without changing import paths."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load prototype dependency {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


frontier_dp = _load(
    _CANDIDATES / "frontier-subset-dp" / "frontier_dp.py",
    "direct_current_context_frontier_dp",
)
dense_mask = _load(
    _CANDIDATES / "dense-physical-mask" / "dense_mask.py",
    "direct_current_context_dense_mask",
)
historical_dense = _load(
    _CANDIDATES / "integrated-dense-engine" / "historical_dense.py",
    "direct_current_context_historical_dense",
)


class DensePhysicalContext(NamedTuple):
    """Field-compatible exact physical context for the dense classifiers."""

    valid_input: jax.Array
    base_words: jax.Array
    identity_domains: jax.Array
    card_valid: jax.Array
    frontier_valid: jax.Array
    frontier_cards: jax.Array
    satisfiable: jax.Array
    frame_id: jax.Array


class DirectContextCertificate(NamedTuple):
    """Private same-call certificate for the source-scoped specialization."""

    valid: jax.Array
    frame_id: jax.Array
    born: jax.Array
    evidence_domains: jax.Array


def _valid_prefix(valid: jax.Array, count: jax.Array) -> jax.Array:
    """Return whether a counted table uses its canonical valid prefix."""

    axis = jnp.arange(valid.size, dtype=jnp.int32)
    return (
        (count >= 0)
        & (count <= valid.size)
        & jnp.array_equal(valid, axis < count)
    )


def _coordinate_certificate(boundary, request) -> jax.Array:
    """Authenticate the exact five-player selected observer coordinate."""

    replay = boundary.replay
    target = request.target_boundary.astype(jnp.int32)
    target_ok = (target >= 0) & (target < replay.current_player.size)
    safe_target = jnp.clip(target, 0, replay.current_player.size - 1)
    action_count = 2 * replay.hand_size + 10 * (replay.num_players - 1) + 1
    return (
        target_ok
        & (request.target_boundary == request.evidence_boundary)
        & (replay.target_boundary == request.target_boundary)
        & (replay.evidence_boundary == request.evidence_boundary)
        & (replay.perspective_player == request.perspective_player)
        & (replay.num_players == _SUPPORTED_PLAYERS)
        & (replay.hand_size == _SUPPORTED_HAND_SIZE)
        & (boundary.hand_size == replay.hand_size)
        & (boundary.actor == request.perspective_player)
        & (replay.current_player[safe_target] == request.perspective_player)
        & (request.action_count == action_count)
        & (request.noop_action_id == action_count - 1)
    )


def _birth_geometry(replay, request):
    """Derive evidence-born cards and chronological birth-prefix counts."""

    births = replay.card_birth_boundary.astype(jnp.int32)
    boundary_axis = jnp.arange(replay.current_player.size, dtype=jnp.int32)
    born_by_boundary = (births[None, :] >= 0) & (
        births[None, :] <= boundary_axis[:, None]
    )
    birth_counts = jnp.sum(born_by_boundary, axis=1, dtype=jnp.int32)
    target = jnp.clip(
        request.target_boundary.astype(jnp.int32), 0, boundary_axis.size - 1
    )
    born = born_by_boundary[target]
    domains = jnp.where(born, replay.card_identity_mask, jnp.uint32(0))
    return born, domains, birth_counts, target


def _frame_certificate(plan, frame_id, target, observer) -> jax.Array:
    """Validate the unique dense row owning the selected ONTIC frame."""

    frames = plan.knowledge_frames
    expected_count = (target + 1) * _SUPPORTED_PLAYERS * _FRAME_KIND_COUNT
    in_range = (frame_id >= 0) & (frame_id < frames.valid.size)
    safe_frame = jnp.clip(frame_id, 0, frames.valid.size - 1)
    coordinate = (
        frames.valid
        & (frames.kind == int(KnowledgeFrameKind.ONTIC))
        & (frames.boundary == target)
        & (frames.observer_player == observer)
    )
    return (
        _valid_prefix(frames.valid, frames.count)
        & (frames.count == expected_count)
        & in_range
        & frames.valid[safe_frame]
        & (frames.kind[safe_frame] == int(KnowledgeFrameKind.ONTIC))
        & (frames.boundary[safe_frame] == target)
        & (frames.observer_player[safe_frame] == observer)
        & (frames.source_id[safe_frame] == -1)
        & (jnp.sum(coordinate, dtype=jnp.int32) == 1)
    )


def _decision_certificate(plan, born, domains, allow_appends) -> jax.Array:
    """Authenticate literal Identity Decisions and appended Decision safety."""

    rows = plan.decisions
    axis = jnp.arange(rows.valid.size, dtype=jnp.int32)
    born_count = jnp.sum(born, dtype=jnp.int32)
    base = axis < born_count
    stable_birth_prefix = jnp.array_equal(
        born, jnp.arange(MAX_CARDS, dtype=jnp.int32) < born_count
    )
    base_ok = (
        rows.valid
        & (rows.kind == int(DecisionKind.IDENTITY))
        & (rows.domain_size == NUM_IDENTITIES)
        & (rows.domain_mask == domains[jnp.clip(axis, 0, MAX_CARDS - 1)])
        & (rows.source_id == -1)
    )
    appended = rows.valid & ~base
    branch = appended & (rows.kind == int(DecisionKind.BRANCH))
    appended_ok = jnp.all(
        ~appended
        | jnp.where(
            branch,
            (rows.domain_size == 2) & (rows.domain_mask == jnp.uint32(3)),
            rows.domain_mask != 0,
        )
    )
    count_ok = jnp.where(
        allow_appends, rows.count >= born_count, rows.count == born_count
    )
    return (
        _valid_prefix(rows.valid, rows.count)
        & count_ok
        & stable_birth_prefix
        & jnp.all(~base | base_ok)
        & appended_ok
    )


def _restriction_start(birth_counts, target, observer) -> tuple[jax.Array, jax.Array]:
    """Return the deterministic current-frame restriction slice and total."""

    target_count = birth_counts[target]
    boundary_axis = jnp.arange(birth_counts.size, dtype=jnp.int32)
    before = jnp.sum(
        jnp.where(
            boundary_axis < target,
            _SUPPORTED_PLAYERS * (target_count + 3 * birth_counts),
            0,
        ),
        dtype=jnp.int32,
    )
    start = before + observer.astype(jnp.int32) * _FRAME_KIND_COUNT * target_count
    total = jnp.sum(
        jnp.where(
            boundary_axis <= target,
            _SUPPORTED_PLAYERS * (target_count + 3 * birth_counts),
            0,
        ),
        dtype=jnp.int32,
    )
    return start, total


def _restriction_certificate(
    plan,
    frame_id,
    born,
    domains,
    birth_counts,
    target,
    observer,
    allow_guarded_appends,
) -> jax.Array:
    """Authenticate every literal row of the selected current frame."""

    rows = plan.identity_restrictions
    born_count = jnp.sum(born, dtype=jnp.int32)
    born_cards = jnp.nonzero(born, size=MAX_CARDS, fill_value=0)[0]
    slots = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    start, total = _restriction_start(birth_counts, target, observer)
    indices = jnp.clip(start + slots, 0, rows.valid.size - 1)
    live = slots < born_count
    selected_ok = (
        rows.valid[indices]
        & (rows.frame_id[indices] == frame_id)
        & (rows.card_id[indices] == born_cards)
        & (rows.guard_id[indices] == -1)
        & (rows.source_id[indices] == -1)
        & (rows.allowed_identity_mask[indices] == domains[born_cards])
    )
    frame_rows = rows.valid & (rows.frame_id == frame_id)
    count_ok = jnp.where(
        allow_guarded_appends, rows.count >= total, rows.count == total
    )
    return (
        _valid_prefix(rows.valid, rows.count)
        & count_ok
        & (start >= 0)
        & (start + born_count <= rows.valid.size)
        & jnp.all(~live | selected_ok)
        & (jnp.sum(frame_rows, dtype=jnp.int32) == born_count)
    )


def _cardinality_certificate(plan, frame_id, born, target) -> jax.Array:
    """Authenticate the 25 standard-copy rows of the current ONTIC frame."""

    rows = plan.cardinalities
    born_count = jnp.sum(born, dtype=jnp.int32)
    born_cards = jnp.nonzero(born, size=MAX_CARDS, fill_value=0)[0]
    member_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    expected_members = jnp.where(member_axis < born_count, born_cards, -1)
    start = target * NUM_IDENTITIES
    indices = jnp.clip(
        start + jnp.arange(NUM_IDENTITIES, dtype=jnp.int32),
        0,
        rows.valid.size - 1,
    )
    identity = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    selected_ok = (
        rows.valid[indices]
        & (rows.frame_id[indices] == frame_id)
        & (rows.guard_id[indices] == -1)
        & (rows.source_id[indices] == -1)
        & (rows.member_count[indices] == born_count)
        & jnp.all(rows.member_card_ids[indices] == expected_members, axis=1)
        & (rows.minimum_count[indices] == 0)
        & (rows.maximum_count[indices] == _COPY_COUNTS_I32[identity])
        & (rows.identity_mask[indices] == _IDENTITY_BITS)
    )
    frame_rows = rows.valid & (rows.frame_id == frame_id)
    return (
        _valid_prefix(rows.valid, rows.count)
        & (rows.count == (target + 1) * NUM_IDENTITIES)
        & (start >= 0)
        & (start + NUM_IDENTITIES <= rows.valid.size)
        & jnp.all(selected_ok)
        & (jnp.sum(frame_rows, dtype=jnp.int32) == NUM_IDENTITIES)
    )


def _literal_package_certificate(
    plan,
    frame_id,
    born,
    domains,
    birth_counts,
    target,
    observer,
    allow_guarded_appends,
) -> jax.Array:
    """Validate source-shaped Frame, Restriction, and copy-row ownership."""

    return (
        _decision_certificate(plan, born, domains, allow_guarded_appends)
        & _frame_certificate(plan, frame_id, target, observer)
        & _restriction_certificate(
            plan,
            frame_id,
            born,
            domains,
            birth_counts,
            target,
            observer,
            allow_guarded_appends,
        )
        & _cardinality_certificate(plan, frame_id, born, target)
    )


def _certify_direct_current_ontic_inputs(
    boundary, request, compilation, accepted_plan, accepted_complete
) -> DirectContextCertificate:
    """Build the private trusted-writer certificate in the same JAX call."""

    replay = boundary.replay
    born, domains, birth_counts, target = _birth_geometry(replay, request)
    observer = request.perspective_player.astype(jnp.int32)
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    literal_valid = _literal_package_certificate(
        compilation.plan,
        frame_id,
        born,
        domains,
        birth_counts,
        target,
        observer,
        jnp.asarray(False),
    )
    accepted_valid = _literal_package_certificate(
        accepted_plan,
        frame_id,
        born,
        domains,
        birth_counts,
        target,
        observer,
        jnp.asarray(True),
    )
    writer_valid = historical_dense.plan_all_false_certificate(accepted_plan)
    valid = (
        _coordinate_certificate(boundary, request)
        & literal_valid
        & accepted_valid
        & writer_valid
        & accepted_complete
    )
    return DirectContextCertificate(valid, frame_id, born, domains)


def _post_support_geometry(supported, born):
    """Canonicalize the protected post-support frontier and residual counts."""

    domains = jnp.where(born, supported, jnp.uint32(0))
    widths = jax.lax.population_count(domains).astype(jnp.int32)
    ambiguous = born & (widths > 1)
    frontier_count = jnp.sum(ambiguous, dtype=jnp.int32)
    frontier_cards = jnp.nonzero(ambiguous, size=4, fill_value=-1)[0]
    frontier_valid = jnp.arange(4, dtype=jnp.int32) < frontier_count
    safe_cards = jnp.maximum(frontier_cards, 0)
    frontier_domains = jnp.where(
        frontier_valid, domains[safe_cards], jnp.uint32(0)
    )
    fixed = born & (widths == 1)
    fixed_identity = jnp.argmax(
        (domains[:, None] & _IDENTITY_BITS[None, :]) != 0, axis=1
    )
    fixed_count = (
        jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8)
        .at[fixed_identity]
        .add(fixed.astype(jnp.int8))
    )
    return (
        domains,
        frontier_count,
        frontier_valid,
        frontier_cards,
        frontier_domains,
        _COPY_COUNTS - fixed_count,
    )


def _solve_evidence_support(evidence_domains, born):
    """Run the reviewed exact four-card residual-support kernel."""

    return frontier_dp._frame_4(evidence_domains, born)


def _build_from_certificate(
    certificate: DirectContextCertificate,
) -> DensePhysicalContext:
    """Solve exact physical support and pack the canonical dense relation."""

    support = _solve_evidence_support(
        certificate.evidence_domains, certificate.born
    )
    physically_satisfiable = support.satisfiable & certificate.valid
    supported = jnp.where(
        certificate.valid, support.supported_domains, jnp.uint32(0)
    )
    geometry = _post_support_geometry(supported, certificate.born)
    domains, count, valid, cards, frontier_domains, residual = geometry
    context_valid = (
        certificate.valid
        & support.valid_input
        & support.frontier_within_bound
        & (count <= 4)
        & jnp.all(residual >= 0)
    )
    base = dense_mask.build_physical_base(
        valid,
        frontier_domains,
        residual,
        context_valid & physically_satisfiable,
    )
    return DensePhysicalContext(
        context_valid,
        base,
        domains,
        certificate.born,
        valid,
        cards,
        physically_satisfiable,
        certificate.frame_id,
    )


def _build_direct_current_ontic_context(
    boundary, request, compilation, accepted_plan, accepted_complete
) -> DensePhysicalContext:
    """Construct one authenticated direct context inside the trusted seam.

    This deliberately private API is exact only when ``compilation`` and
    ``accepted_complete`` are immediately produced by the canonical chronology
    and accepted-writer pipeline for ``boundary`` and ``request``.  It still
    validates every current literal/copy row and all-false writer structure so
    injected constraints fail closed.
    """

    certificate = _certify_direct_current_ontic_inputs(
        boundary, request, compilation, accepted_plan, accepted_complete
    )
    return _build_from_certificate(certificate)


build_direct_current_ontic_context_jit = jax.jit(
    _build_direct_current_ontic_context
)
