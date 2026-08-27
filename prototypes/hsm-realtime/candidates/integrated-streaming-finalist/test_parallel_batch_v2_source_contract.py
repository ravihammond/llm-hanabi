"""Import-free source-structure gates for the corrected parallel schedule."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path


HERE = Path(__file__).resolve().parent
FILES = {
    "main": HERE / "parallel_batch_v2.py",
    "common": HERE / "parallel_batch_v2_common.py",
    "chronology": HERE / "parallel_batch_v2_chronology.py",
    "history": HERE / "parallel_batch_v2_history.py",
    "current": HERE / "parallel_batch_v2_current.py",
    "semantics": HERE / "parallel_batch_v2_semantics.py",
}
EXPECTED = {
    "main": "c7f4c0787dea4f2693472d84305a6ede33295e95f4a9c3fc5af599d6090f6c79",
    "common": "393e6e0fe0c9e21040c16fa51382c3d45ce80c148672045caba46ab79d3d11ed",
    "chronology": "e782080c37ce1e82528eab6c7527997f15499786711be9e1177f1f56ff8f7ad7",
    "history": "48eff3b0e740361e18c1e87ed1ae7a8010fe95449b845c93788c3c0d850559bc",
    "current": "23dc8b1238d5f78789c5420171177841ea97f35d431178e3c10e22223630d4ae",
    "semantics": "f45cd64500fcc610d2d8cf7cff03286e09415897cd4bf5351400ff7adfc22769",
}


def _source(name: str) -> str:
    """Read one exact source after checking its frozen hash."""

    path = FILES[name]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == EXPECTED[name]
    return path.read_text()


def _dotted_name(node: ast.AST) -> str | None:
    """Return the source-like dotted name for one AST expression."""

    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _vmap_targets(source: str) -> tuple[str | None, ...]:
    """Collect direct callable targets passed to every ``jax.vmap`` call."""

    targets = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call) or _dotted_name(node.func) != "jax.vmap":
            continue
        targets.append(_dotted_name(node.args[0]) if node.args else None)
    return tuple(targets)


def test_outer_scan_and_large_width_factory_are_explicit() -> None:
    """Require one rolled lane scan and declared N beyond eight."""

    source = _source("main")
    assert "jax.lax.scan(" in source
    assert "_SUPPORTED_OUTER_WIDTHS = (1, 2, 4, 8, 16, 32, 64)" in source
    assert "outer_width // lane_chunk_width" in source
    assert "compile_chronological_knowledge_retained_batch" not in source


def test_chronology_preclassifies_and_never_batches_all_roots() -> None:
    """Require separate compact ordinary/full loops and Kr-sized solves."""

    source = _source("chronology")
    assert "requested = execution_active & action_valid" in source
    assert "ordinary = (" in source
    assert "full = requested" in source
    assert "_run_ordinary" in source
    assert "_run_full" in source
    assert "roots = start + offset.astype(jnp.int16) + root_offsets" in source
    assert source.count("retained._solve_subset_batch(") == 1
    assert "jnp.arange(root_capacity" in source
    assert "compile_chronological_knowledge_retained_batch" not in source


def test_factor_and_source_assembly_are_dynamic_positive_count_loops() -> None:
    """Forbid full-S factor construction or Source assembly vmaps."""

    source = _source("history")
    vmap_targets = _vmap_targets(source)
    assert "def _factor_values" in source
    assert "def _compile_assemblies" in source
    assert source.count("lane, current = state") >= 2
    assert "integrated.historical_adapter._factorized" not in vmap_targets
    assert "_assemble" not in vmap_targets
    assert "history_assembly_scans=assembly_scans" in source


def test_root_evaluable_and_rank_bucket_masks_are_explicit() -> None:
    """Require evaluability in all physical work masks and four pair buckets."""

    source = _source("history")
    assert "evaluable = valid[:, None] & values.root_evaluable" in source
    assert "empty = evaluable & (rank == 0)" in source
    assert "axis = evaluable & (rank > 0)" in source
    assert "pair = evaluable & (rank > 0) & ~axis" in source
    for capacity in (2, 8, 16, 42):
        assert f", {capacity}, pair_width" in source


def test_semantic_and_current_compilers_have_no_padding_vmap() -> None:
    """Require live-count plan/atomic/current construction and homogeneous folds."""

    semantic = _source("semantics")
    current = _source("current")
    assert "def _materialize_group" in semantic
    assert "lane, current = state" in semantic
    assert "jax.vmap(integrated._atomic_inputs)" not in semantic
    assert "def prepare_current_batch" in current
    assert "lane, current = state" in current
    assert "jax.vmap(integrated._compile_current)" not in current
    assert "jax.vmap(final_streaming._axis_stream_fold)" in current
    assert "jax.vmap(final_streaming._pair_fold)" in current


def test_schedule_evidence_exposes_compiler_and_route_occupancy() -> None:
    """Keep every source-audit counter in the public result graph."""

    source = _source("common")
    required = (
        "chronology_ordinary_roots",
        "chronology_full_root_chunks",
        "literal_plan_builds",
        "atomic_input_builds",
        "factor_ir_builds",
        "history_assembly_scans",
        "history_pair_rank2_roots",
        "history_pair_rank8_roots",
        "history_pair_rank16_roots",
        "history_pair_rank42_roots",
        "history_second_passes",
        "current_program_builds",
        "current_pair_chunks",
    )
    for field in required:
        assert field in source


def test_repository_size_contract_holds_for_every_runtime_file() -> None:
    """Enforce the 1,000-line file and 100-line callable limits statically."""

    for path in FILES.values():
        source = path.read_text()
        assert len(source.splitlines()) <= 1000
        tree = ast.parse(source)
        functions = (
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
        for function in functions:
            span = function.end_lineno - function.lineno + 1
            assert span <= 100, f"{path.name}:{function.name} spans {span}"
