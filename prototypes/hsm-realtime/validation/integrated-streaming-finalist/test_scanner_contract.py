"""Pure/static tests for the current-finalist scanner contract.

These tests must not import JAX, JAXMARL, protected HSM modules, or candidate
modules. Runtime semantic tests require separate serialized authorization.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


_HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    """Load one scanner helper by exact path for pure contract tests."""

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


contract = _load(_HERE / "scanner_contract.py", "tested_streaming_scanner_contract")
scanner = _load(
    _HERE / "scan_legal_action_envelope.py", "tested_streaming_legal_scanner"
)
supervisor = _load(
    _HERE / "scanner_supervisor.py", "tested_streaming_scanner_supervisor"
)
corpus = _load(_HERE / "scanner_corpus.py", "tested_streaming_scanner_corpus")


def _row(*, valid: bool, count: int, backend: int) -> dict[str, object]:
    """Build one complete pure aggregation row."""

    row = {
        "selected_action_id": 0,
        "valid_input": valid,
        "backend": backend,
        "backend_name": contract.BACKEND_NAMES.get(backend, "unknown"),
        "license_count": count,
        "predicate_set_count": count,
        "rectangle_count": count,
        "scan_cost": count,
        "max_axis_scan_width": count,
        "disabled_source_count": count,
        "historical_pass_count": count,
    }
    row.update({field: True for field in contract.STAGE_FLAGS})
    if not valid:
        row["program_valid"] = False
    return row


def _game(rows, *, missing=(), complete=True) -> dict[str, object]:
    """Wrap pure rows in the smallest complete game schema."""

    return {
        "kind": "preset",
        "seed": 0,
        "completion": {"complete": complete},
        "inspection": {"missing_boundaries": list(missing)},
        "turns": [
            {
                "boundary": 0,
                "authority_certificate": {"certificate_valid": True},
                "counterfactual_inputs_unchanged": True,
                "alternative_states_exactly_equal": True,
                "alternatives": rows,
            }
        ],
    }


def test_invalid_row_cannot_inflate_supported_maxima() -> None:
    """Keep unsupported truncated work out of valid-row maxima."""

    valid = _row(valid=True, count=7, backend=1)
    invalid = _row(valid=False, count=999_999, backend=-1)
    summary = contract.summarize_games([_game([valid, invalid])])
    assert summary["valid_row_maxima"]["scan_cost"]["value"] == 7
    assert summary["invalid_action_count"] == 1
    assert summary["invalid_diagnostics"][0]["scan_cost"] == 999_999
    assert not summary["positive_evidence_gate_passed"]


def test_no_valid_rows_has_no_maximum() -> None:
    """Avoid max(empty) and avoid publishing a supported maximum."""

    summary = contract.summarize_games(
        [_game([_row(valid=False, count=12, backend=-1)])]
    )
    assert summary["valid_action_count"] == 0
    assert summary["valid_row_maxima"] is None
    assert not summary["positive_evidence_gate_passed"]


def test_invalid_backend_must_be_minus_one() -> None:
    """Reject a misleading supported backend on an invalid row."""

    with pytest.raises(ValueError, match="backend -1"):
        contract.summarize_games(
            [_game([_row(valid=False, count=12, backend=1)])]
        )


def test_valid_backend_domain_and_counts_are_exhaustive() -> None:
    """Reject unknown valid routing and count each supported backend exactly."""

    with pytest.raises(ValueError, match="unknown backends"):
        contract.summarize_games([_game([_row(valid=True, count=1, backend=3)])])
    rows = [_row(valid=True, count=index + 1, backend=index) for index in range(3)]
    summary = contract.summarize_games([_game(rows)])
    assert summary["valid_backend_counts"] == {"0": 1, "1": 1, "2": 1}
    assert sum(summary["valid_backend_counts"].values()) == 3


def test_missing_boundary_and_incomplete_game_fail_positive_gate() -> None:
    """Require both requested coverage and declared corpus completion."""

    valid = _row(valid=True, count=3, backend=0)
    missing = contract.summarize_games([_game([valid], missing=(1,))])
    incomplete = contract.summarize_games([_game([valid], complete=False)])
    assert not missing["requested_coverage_complete"]
    assert not missing["positive_evidence_gate_passed"]
    assert not incomplete["all_corpora_complete"]
    assert not incomplete["positive_evidence_gate_passed"]


def test_output_policy_rejects_nonexistent_source_targets(tmp_path: Path) -> None:
    """Apply containment to nonexistent targets, not only existing files."""

    corpora = [contract.PRESET_CORPUS]
    forbidden = (
        contract.REPO / "src/new-result.json",
        contract.REPO / ".git/new-result.json",
        contract.REPO / "unrelated/new-result.json",
        contract.CANDIDATES / "new-candidate/result.json",
        contract.HERE / "future-result.json",
    )
    for path in forbidden:
        with pytest.raises(ValueError, match="forbidden"):
            contract.validate_output_path(path, corpora)
    assert contract.validate_output_path(tmp_path / "result.json", corpora) == (
        tmp_path / "result.json"
    ).resolve()


def test_external_path_label_never_requires_repo_relative_path(tmp_path: Path) -> None:
    """Give external corpus resources a stable absolute label."""

    path = tmp_path / "external-corpus.json"
    assert contract.path_label(path).startswith("external:")


def test_external_preset_copy_must_match_protected_resource(tmp_path: Path) -> None:
    """Allow external location without allowing untrusted preset bytes."""

    constants = SimpleNamespace(
        PRESET_GAME_CORPUS_ID="willflame_hgroup_level1_5p_v1",
        PRESET_GAME_CORPUS_VERSION=1,
        PRESET_GAME_RUN_SEED=0,
    )
    rt = SimpleNamespace(trusted_preset_games=constants)
    external = tmp_path / "preset.json"
    external.write_bytes(contract.PRESET_CORPUS.read_bytes())
    actions, metadata = corpus.read_actions(contract, rt, "preset", 0, external)
    assert actions
    assert metadata["consumed_resource_matches_protected"]
    external.write_text("[]")
    with pytest.raises(ValueError, match="differ from protected"):
        corpus.read_actions(contract, rt, "preset", 0, external)


def test_manifest_inventory_contains_finalist_and_jaxmarl_dispatch() -> None:
    """Bind current finalist files and authority registration pre-import."""

    inventory = contract.manifest_inventory([contract.PRESET_CORPUS])
    labels = {contract.path_label(path) for path in inventory}
    assert any(label.endswith("integrated-streaming-finalist/integrated.py") for label in labels)
    assert any(label.endswith("historical-derived-streaming/streaming.py") for label in labels)
    assert any(label.endswith("result-schema.json") for label in labels)
    assert any(label.endswith("failure-schema.json") for label in labels)
    assert any(label.endswith("jaxmarl/registration.py") for label in labels)
    assert any(label.endswith("jaxmarl/__init__.py") for label in labels)
    jaxmarl_root, _, _ = contract.jaxmarl_inventory()
    owners = contract.expected_module_owners(jaxmarl_root)
    executable = {
        contract.path_label(path): contract.sha256_file(path)
        for path in inventory
        if path.suffix != ".md"
    }
    assert set(owners.values()) <= set(executable)
    assert all(len(executable[label]) == 64 for label in owners.values())
    assert owners["jaxmarl.registration"].endswith("jaxmarl/registration.py")
    assert owners["jaxmarl.environments.hanabi.hanabi"].endswith(
        "jaxmarl/environments/hanabi/hanabi.py"
    )
    assert owners["llm_hanabi.game_seed"].endswith("src/llm_hanabi/game_seed.py")
    assert any(name.endswith("profiler.transition") for name in owners)


def test_scanner_targets_complete_current_finalist_seam() -> None:
    """Reject the predecessor target and compile-only action projection."""

    source = (_HERE / "scan_legal_action_envelope.py").read_text()
    assert "integrated-streaming-finalist/integrated.py" in source
    assert "benchmark_max_history" not in source
    assert "maximum.integrated" not in source
    assert "integrated.evaluate_selected_action(" in source
    assert "_resolve_mistaken_streaming" in source
    assert "fold.universal_final_violation" in source
    assert "--turn-limit" not in source
    assert contract.FINALIST_INTEGRATED_SHA256.startswith("4decfb88357e")


def test_result_serializer_covers_every_nonstate_finalist_field() -> None:
    """Pin the complete frozen IntegratedSelectedResult field order."""

    assert scanner._RESULT_FIELDS == (
        "follows", "violates", "valid_input", "state", "action_valid",
        "protocol_valid", "chronology_exact", "direct_context_valid",
        "accepted_complete", "historical_valid", "historical_complete",
        "current_complete", "compact_complete", "plan_complete",
        "used_full_rebuild", "solved_root_count", "historical_pass_count",
        "current_rectangle_count", "current_scan_cost", "current_backend_id",
    )


def test_same_call_source_checks_private_state_and_actual_scalar_gate() -> None:
    """Pin retained-state adoption equality and the consumed scalar gate."""

    source = (_HERE / "scan_legal_action_envelope.py").read_text()
    assert "integrated._adopt_state(" in source
    assert "result_state_tree_structure_matches_private" in source
    assert "result_state_matches_private_adoption" in source
    assert "tree_flatten_with_path" in source and "tree_util.keystr" in source
    evaluate = source[source.index("def evaluate("):source.index("return rt.jax.jit(evaluate)")]
    assert "jnp.all(jnp.stack(state_equality_leaves))" in evaluate
    assert "tree_all" not in evaluate and "bool(state_matches)" not in evaluate
    assert "semantic_valid," in source
    assert "jnp.all(~enabled | semantic_valid)" not in source


def test_worker_verifies_manifest_before_runtime_import() -> None:
    """Statically pin the controller-measured pre-import ordering."""

    source = (_HERE / "scan_legal_action_envelope.py").read_text()
    tree = ast.parse(source)
    worker = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_run_worker"
    )
    segment = ast.get_source_segment(source, worker)
    assert segment is not None
    assert segment.index("worker pre-import manifest differs") < segment.index(
        "rt = _load_worker_runtime(manifest)"
    )
    assert segment.index("contract.prepare_worker_manifest(") < segment.index(
        "rt = _load_worker_runtime(manifest)"
    )
    assert "manifest_after = finish_post_runtime_manifest()" in segment


def test_worker_and_controller_both_apply_pure_result_validator() -> None:
    """Pin strict validation before child handoff and public replacement."""

    scanner_source = (_HERE / "scan_legal_action_envelope.py").read_text()
    supervisor_source = (_HERE / "scanner_supervisor.py").read_text()
    assert scanner_source.index("validation.validate_worker_result(") < (
        scanner_source.index("contract.atomic_create_json(child_path, result)")
    )
    assert "validation.validate_signed_spec(contract, spec)" in scanner_source
    assert "validation.validate_signed_spec(contract, spec)" in supervisor_source
    assert "validation.validate_worker_result(" in supervisor_source
    assert "guard.validate_worker_paths(" in supervisor_source
    assert "_validated_failure_handoff(" in supervisor_source
    tree = ast.parse(supervisor_source)
    attempt = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_run_private_attempt"
    )
    segment = ast.get_source_segment(supervisor_source, attempt)
    assert segment is not None
    assert segment.index("_validated_failure_handoff(") < segment.index(
        "contract.atomic_create_json(progress, failed)"
    )
    assert 'worker_progress = temporary / "worker-progress.json"' in supervisor_source
    assert '"progress": str(worker_progress.resolve())' in supervisor_source
    assert "atomic_write_json(output" not in supervisor_source
    assert "atomic_write_json(progress" not in supervisor_source
    assert "atomic_create_json(output" in supervisor_source


def test_source_size_and_callable_limits() -> None:
    """Keep every prototype file and Python callable within repo limits."""

    for path in _HERE.iterdir():
        if path.suffix not in {".py", ".md", ".json"}:
            continue
        lines = path.read_text().splitlines()
        assert len(lines) <= 1_000, path
        if path.suffix != ".py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.end_lineno - node.lineno + 1 <= 100, (path, node.name)


def test_supervisor_failure_schema_has_no_positive_maxima(tmp_path: Path) -> None:
    """Prevent process failures from retaining a stale positive envelope."""

    state = {
        "manifest": None,
        "command": ["worker"],
        "process": {
            "pid": 1, "returncode": 1, "signal": None, "timed_out": False,
            "timeout_seconds": 10, "stdout_tail": "", "stderr_tail": "boom",
        },
        "public_progress": tmp_path / "missing-progress.json",
        "worker_failure": None,
        "checkpoint_failure": None,
        "failed_progress": None,
        "failed_progress_relayed": False,
        "quarantined": [],
    }
    payload = supervisor._failure_payload(
        contract, "attempt", "worker", RuntimeError("boom"), state,
    )
    assert payload["schema"] == contract.FAILURE_SCHEMA
    assert payload["status"] == contract.FAILURE_STATUS
    assert payload["positive_evidence"] is None
    assert payload["valid_row_maxima"] is None
    assert payload["summary"] is None and payload["games"] is None
    scanner.validation.validate_failure(contract, payload)
