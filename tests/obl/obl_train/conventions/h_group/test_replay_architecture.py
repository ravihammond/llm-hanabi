"""Executable architecture invariants and durable replay behavior for #228."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from scripts import generate_h_group_issue_228_architecture_report as architecture
from tests.obl.obl_train.conventions.h_group.test_canonical_replay import (
    _boundary_zero_game,
)


def test_generated_architecture_invariants_hold(tmp_path, monkeypatch) -> None:
    """Enforce module/domain DAG, import, carrier, duplicate, and scope gates."""

    output = tmp_path / "module-map.md"
    monkeypatch.setattr(architecture, "OUTPUT", output)

    architecture.main()

    report = output.read_text(encoding="utf-8")
    assert "Raw module graph:" in report
    assert "zero cycles" in report
    assert "Contracted domain graph: zero cycles" in report
    assert "Every cross-owner private replay implementation import is rejected" in report


def test_private_replay_imports_are_unconditionally_rejected(tmp_path) -> None:
    """No ownership pair can restore a private replay import exception."""

    source_path = tmp_path / "consumer.py"
    source_path.write_text(
        "from .replay.archive import ArchiveReplay\n"
        "from .replay.normalization import JAXMARLHSMAdapter\n"
        "from .replay.state import generation_id_from_game_seed_key\n",
        encoding="utf-8",
    )
    modules = {
        "consumer": source_path,
        "replay.archive": tmp_path / "archive.py",
        "replay.normalization": tmp_path / "normalization.py",
        "replay.state": tmp_path / "state.py",
    }
    trees = {
        "consumer": architecture.ast.parse(source_path.read_text(encoding="utf-8")),
        "replay.archive": architecture.ast.parse(""),
        "replay.normalization": architecture.ast.parse(""),
        "replay.state": architecture.ast.parse(""),
    }

    _, violations = architecture._imports(modules, trees, set())

    assert violations == [
        "consumer -> replay.archive: ['ArchiveReplay']",
        "consumer -> replay.normalization: ['JAXMARLHSMAdapter']",
        "consumer -> replay.state: ['generation_id_from_game_seed_key']",
    ]


def test_selected_and_profile_requests_prepare_identical_candidate_evidence() -> None:
    """Both durable request shapes produce one identical observer boundary."""

    replay = CanonicalReplay()
    lane = replay.initialize(
        generation_id=jnp.asarray(228, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    boundary = jnp.asarray(0, dtype=jnp.int16)
    perspective = jnp.asarray(0, dtype=jnp.int8)
    candidate = jnp.asarray(5, dtype=jnp.int8)
    legal = jnp.zeros((49,), dtype=jnp.bool_).at[candidate].set(True)
    selected_request = replay.selected_evaluation_request(
        lane.archive,
        boundary=boundary,
        perspective_player=perspective,
        selected_action_id=candidate,
        mcvp_enabled=False,
    )
    profile_request = replay.profile_evaluation_request(
        lane.archive,
        boundary=boundary,
        perspective_player=perspective,
        legal_action_mask=legal,
    )

    selected = replay.prepare(lane.archive, selected_request)
    profiled = replay.prepare(lane.archive, profile_request)

    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, selected, profiled)
    )
    assert int(lane.archive.transition_count) == 0
