"""Focused authentic JIT test for same-call retained-state adoption."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.replay.limits import NUM_IDENTITIES
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    KnowledgeFrameKind,
)


_HERE = Path(__file__).resolve().parent
_CANDIDATES = _HERE.parents[1] / "candidates"


def _load(path: Path, name: str):
    """Load one exact prototype owner for this isolated JAX process."""

    existing = sys.modules.get(name)
    if existing is not None:
        if Path(existing.__file__).resolve() != path.resolve():
            raise ImportError(f"module {name} is owned by {existing.__file__}")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


scanner = _load(
    _HERE / "scan_legal_action_envelope.py",
    "same_call_state_jit_scanner",
)
integrated = _load(
    _CANDIDATES / "integrated-streaming-finalist" / "integrated.py",
    "legal_envelope_integrated_streaming_finalist",
)
fixture = _load(
    _CANDIDATES / "integrated-dense-engine" / "trusted_fixture.py",
    "same_call_state_jit_fixture",
)


@pytest.mark.jax
def test_authentic_b0_same_call_jit_adopts_exact_private_state() -> None:
    """Trace one real five-player lane and require both device state flags."""

    _, lane = fixture.lane_at_boundary(0, seed=0)
    actions = fixture.load_trusted_preset_games(1)[0].canonical_action_ids
    action = jnp.asarray(actions[0], dtype=jnp.int8)
    state = integrated.initialize_state(lane)
    runtime = SimpleNamespace(
        jax=jax,
        jnp=jnp,
        integrated=integrated,
        knowledge_frame_id=knowledge_frame_id,
        KnowledgeFrameKind=KnowledgeFrameKind,
        NUM_IDENTITIES=NUM_IDENTITIES,
    )
    executable = scanner._make_same_call_executable(runtime, False)
    result, detail = executable(lane, action, state)
    jax.tree.map(lambda leaf: leaf.block_until_ready(), (result, detail))
    evidence = dict(zip(scanner._DETAIL_FIELDS, detail, strict=True))
    for field in (
        "result_state_tree_structure_matches_private",
        "result_state_matches_private_adoption",
        "same_call_projection_matches",
    ):
        value = evidence[field]
        assert value.shape == ()
        assert value.dtype == jnp.bool_
        assert bool(value)
