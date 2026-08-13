"""Offline privacy and dependency proofs for canonical Replay preparation."""

from __future__ import annotations

import ast
from pathlib import Path

_PACKAGE = Path(__file__).parents[5] / "src/obl/obl_train/conventions/h_group"
_SEMANTIC_OWNERS = ("history", "rules", "solver", "projections")


def _tree(relative_path: str) -> ast.Module:
    """Parse one H-Group production module without importing JAX runtime."""

    return ast.parse((_PACKAGE / relative_path).read_text(encoding="utf-8"))


def _class_fields(tree: ast.Module, class_name: str) -> tuple[str, ...]:
    """Return annotated owner-local fields for one named schema."""

    definition = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return tuple(
        node.target.id
        for node in definition.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    )


def _relative_imports(path: Path) -> tuple[tuple[int, str, tuple[str, ...]], ...]:
    """Return relative modules and imported symbols from one module."""

    return tuple(
        (node.level, node.module or "", tuple(alias.name for alias in node.names))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ImportFrom) and node.level
    )


def test_prepared_schema_cannot_carry_forbidden_privacy_inputs() -> None:
    """Projection schemas admit evidence masks but no forbidden truth channel."""

    projection = _tree("replay/projection.py")
    request_fields = set(_class_fields(projection, "HSMEvaluationRequest"))
    replay_fields = set(_class_fields(projection, "ObserverReplayProjection"))
    forbidden_fragments = {
        "physical_truth_overlay",
        "physical_card_identity",
        "draw_order",
        "later_evidence",
        "assumed_convention_compliance",
        "convention_derived_assumption",
    }

    assert not forbidden_fragments & request_fields
    assert not forbidden_fragments & replay_fields
    assert "card_identity" not in replay_fields
    assert "card_identity_mask" in replay_fields
    assert "observer_identity_mask_by_boundary" in replay_fields


def test_projection_reads_no_hidden_scalar_identity_or_future_draw_order() -> None:
    """Archive truth reaches preparation only as evidence-bounded domains."""

    projection = _tree("replay/projection.py")
    archive_reads = {
        node.attr
        for node in ast.walk(projection)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "archive"
    }

    assert "card_identity" not in archive_reads
    assert "draw_pile_identity" not in archive_reads
    assert "draw_order" not in archive_reads
    assert {
        "literal_identity_mask_before",
        "remembered_identity_mask_before",
        "grounded_repair_valid",
        "grounded_allowed_identity_mask",
        "grounded_excluded_identity_mask",
    } <= archive_reads


def test_semantic_owners_cannot_reach_archive_or_projection_implementations() -> None:
    """Rules and solving depend on prepared boundaries, never archive internals."""

    violations: list[str] = []
    durable_projection_types = {"HSMEvaluationRequest", "ObserverReplayProjection"}
    durable_state_enums = {"ActionKind", "CardZone"}
    for owner in _SEMANTIC_OWNERS:
        for path in (_PACKAGE / owner).rglob("*.py"):
            for _, module, names in _relative_imports(path):
                imported = set(names)
                if "replay.archive" in module:
                    violations.append(f"{path.relative_to(_PACKAGE)} -> {module}")
                if "replay.state" in module and not imported <= durable_state_enums:
                    violations.append(
                        f"{path.relative_to(_PACKAGE)} -> {module}:{sorted(imported)}"
                    )
                if (
                    "replay.projection" in module
                    and not imported <= durable_projection_types
                ):
                    violations.append(
                        f"{path.relative_to(_PACKAGE)} -> {module}:{sorted(imported)}"
                    )

    assert violations == []


def test_historical_rules_consume_canonical_prepared_actor_evidence() -> None:
    """Semantic owners consume prepared domains instead of rebuilding them."""

    forbidden_builders = {
        "observer_identity_domains",
        "remaining_identity_counts",
        "unreachable_identity_mask",
        "known_duplicate_identity_mask",
        "literal_owner_identity_domains",
    }
    violations: list[str] = []
    for owner in _SEMANTIC_OWNERS:
        for path in (_PACKAGE / owner).rglob("*.py"):
            tree = _tree(path.relative_to(_PACKAGE).as_posix())
            called = {
                node.func.id
                for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            }
            rebuilt = sorted(called & forbidden_builders)
            if rebuilt:
                violations.append(
                    f"{path.relative_to(_PACKAGE).as_posix()}:{','.join(rebuilt)}"
                )

    assert violations == []


def test_profiler_owners_have_only_responsibility_specific_dependencies() -> None:
    """Configuration, model, rendering, and reporting avoid execution reach-through."""

    forbidden_by_module = {
        "profiling/configuration.py": ("replay", "rules", "runtime", "solver"),
        "profiling/model.py": ("replay", "rules"),
        "profiling/rendering.py": ("replay", "runtime"),
        "profiling/reporting.py": ("replay", "rules", "runtime", "solver"),
    }
    violations: list[str] = []
    for relative_path, forbidden in forbidden_by_module.items():
        for _, module, _ in _relative_imports(_PACKAGE / relative_path):
            if any(part in module.split(".") for part in forbidden):
                violations.append(f"{relative_path} -> {module}")

    assert violations == []


def test_replay_choreography_is_behind_one_deep_owner() -> None:
    """Runtime composition cannot coordinate replay implementation modules."""

    runtime = _tree("runtime.py")
    root_definitions = {
        node.name
        for node in runtime.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    }

    assert (
        not {
            "HGroupLaneState",
            "HGroupAdvanceResult",
            "initialize_h_group_lane",
            "advance_h_group_lane",
            "advance_h_group_lane_with_reset",
            "admit_h_group_repair",
        }
        & root_definitions
    )
    replay_interface = _tree("replay/__init__.py")
    owner = next(
        node
        for node in replay_interface.body
        if isinstance(node, ast.ClassDef) and node.name == "CanonicalReplay"
    )
    methods = {node.name for node in owner.body if isinstance(node, ast.FunctionDef)}
    assert {
        "initialize_from_authority",
        "advance",
        "advance_with_reset",
        "admit_grounded_repair",
        "boundary",
        "prepare",
        "project_legal_actions",
    } <= methods
    assert {"record_action", "record_authority_action"}.isdisjoint(methods)

    normalizer_callers = []
    for path in _PACKAGE.rglob("*.py"):
        tree = _tree(path.relative_to(_PACKAGE).as_posix())
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "canonical_transition_from_action_id"
            for node in ast.walk(tree)
        ):
            normalizer_callers.append(path.relative_to(_PACKAGE).as_posix())
    assert normalizer_callers == ["replay/normalization.py"]

    profiler = _tree("profiling/replay_execution.py")
    replay_calls = {
        node.func.attr
        for node in ast.walk(profiler)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "replay"
    }
    assert "advance" in replay_calls
    assert "record_authority_action" not in replay_calls

    for caller in ("runtime.py", "wrapper.py", "profiling/replay_execution.py"):
        tree = _tree(caller)
        replay_imports = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module
            and "replay" in node.module
        ]
        assert all(
            node.module in {"replay", "h_group.replay"} for node in replay_imports
        )


def test_supported_workflows_share_replay_and_preparation_stages() -> None:
    """Selected and profiler workflows diverge only at bounded projections."""

    def calls(definition: ast.FunctionDef) -> set[str]:
        """Return simple and attribute call names below one function."""

        return {
            node.func.id if isinstance(node.func, ast.Name) else node.func.attr
            for node in ast.walk(definition)
            if isinstance(node, ast.Call)
            and isinstance(node.func, (ast.Name, ast.Attribute))
        }

    runtime = _tree("runtime.py")
    runtime_functions = {
        node.name: node for node in runtime.body if isinstance(node, ast.FunctionDef)
    }
    selected_calls = calls(runtime_functions["evaluate_h_group_selected_action"])
    profiler_calls = calls(runtime_functions["evaluate_h_group_profiled_catalogue"])
    assert "prepare" in selected_calls & profiler_calls
    assert "evaluate_selected_action_jax" in selected_calls
    assert "evaluate_profiled_catalogue_jax" in profiler_calls

    wrapper = _tree("wrapper.py")
    selected_step = next(
        node
        for node in ast.walk(wrapper)
        if isinstance(node, ast.FunctionDef) and node.name == "step"
    )
    profiler = _tree("profiling/replay_execution.py")
    assert {"evaluate_h_group_selected_action", "advance_with_reset"} <= calls(
        selected_step
    )
    assert {"advance", "evaluate_h_group_profiled_catalogue"} <= {
        name
        for node in ast.walk(profiler)
        if isinstance(node, ast.FunctionDef)
        for name in calls(node)
    }


def test_canonical_behavior_tests_use_durable_workflow_or_replay_seams() -> None:
    """Behavioral evidence uses supported workflows or independent oracles."""

    oracle_test = (
        _PACKAGE.parents[4]
        / "tests/obl/obl_train/conventions/h_group/test_physical_csp_oracle.py"
    )
    source = oracle_test.read_text(encoding="utf-8")
    workflow_test = (
        _PACKAGE.parents[4]
        / "tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py"
    ).read_text(encoding="utf-8")

    assert "evaluate_h_group_selected_action" not in source
    assert "HGroupLaneState" not in source
    assert "ReplayScenarioBuilder" not in source
    assert "ReplayScenarioBuilder" not in workflow_test


def test_root_and_exact_program_have_responsibility_owned_implementations() -> None:
    """Former catch-alls cannot survive as root files or an omnibus schema."""

    for deleted in (
        "canonical_semantics.py",
        "physical_semantics.py",
        "pipeline.py",
        "solver/action_plan.py",
        "solver/copy_matching.py",
        "solver/domains.py",
        "solver/program.py",
        "solver/world_fold.py",
    ):
        assert not (_PACKAGE / deleted).exists()

    expected_owners = {
        "rules/canonical.py": "canonical_gtp",
        "solver/physical_predicates.py": "pack_physical_predicate_sets",
        "projections/evaluation.py": "evaluate_selected_action_jax",
        "solver/decision_schema.py": "DecisionTable",
        "solver/knowledge_schema.py": "KnowledgeFrameTable",
        "rules/relationships/program_schema.py": "PlayConnectionTable",
        "history/program_schema.py": "SourceTable",
        "projections/program_schema.py": "OutputContributionTable",
        "solver/predicate_schema.py": "PhysicalPredicateSetTable",
        "solver/executable.py": "GuardedTemporalConstraintProgram",
    }
    for path, definition in expected_owners.items():
        tree = _tree(path)
        assert any(
            isinstance(node, (ast.ClassDef, ast.FunctionDef))
            and node.name == definition
            for node in tree.body
        )

    production = list(_PACKAGE.rglob("*.py"))
    capacity_owners = {
        "DEFAULT_COMPLETED_STATE_CAPACITY": "solver/cache.py",
        "DEFAULT_KNOWLEDGE_CACHE_CAPACITY": "solver/cache.py",
        "DEFAULT_TIMEOUT_SECONDS": "profiling/supervision_models.py",
        "DEFAULT_STREAM_CAPTURE_LIMIT_BYTES": "profiling/supervision_models.py",
    }
    for constant, expected_path in capacity_owners.items():
        definitions = [
            path.relative_to(_PACKAGE).as_posix()
            for path in production
            if any(
                isinstance(node, (ast.Assign, ast.AnnAssign))
                and (
                    any(
                        isinstance(target, ast.Name) and target.id == constant
                        for target in node.targets
                    )
                    if isinstance(node, ast.Assign)
                    else isinstance(node.target, ast.Name)
                    and node.target.id == constant
                )
                for node in _tree(path.relative_to(_PACKAGE).as_posix()).body
            )
        ]
        assert definitions == [expected_path]


def test_selected_and_historical_use_one_exact_traversal_and_activation() -> None:
    """Workflow collectors share the Semantic Cell and license kernels."""

    collector_calls: dict[str, set[str]] = {}
    for relative_path in ("solver/selected.py", "solver/historical.py"):
        tree = _tree(relative_path)
        collector_calls[relative_path] = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert "stream_exact_semantic_cells" in collector_calls[relative_path]
        assert "interpretation_reducers" in collector_calls[relative_path]

    semantic_cells = _tree("solver/semantic_cells.py")
    activation = _tree("solver/activation.py")
    semantic_definitions = {
        node.name
        for node in ast.walk(semantic_cells)
        if isinstance(node, ast.FunctionDef)
    }
    activation_definitions = {
        node.name for node in ast.walk(activation) if isinstance(node, ast.FunctionDef)
    }
    assert "stream_exact_semantic_cells" in semantic_definitions
    assert "interpretation_reducers" in activation_definitions
    assert "selected_interpretation_reducers" not in semantic_definitions
    assert "_multi_root_rule_violation" not in collector_calls["solver/historical.py"]


def test_h_group_import_graph_is_acyclic_and_root_exports_are_narrow() -> None:
    """Every internal import follows an acyclic graph behind two root exports."""

    modules: dict[str, Path] = {}
    for path in _PACKAGE.rglob("*.py"):
        relative = path.relative_to(_PACKAGE)
        parts = relative.with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        modules[module] = path

    edges: dict[str, set[str]] = {module: set() for module in modules}
    for module, path in modules.items():
        package = (
            module.split(".")[:-1] if path.name != "__init__.py" else module.split(".")
        )
        for level, imported, _ in _relative_imports(path):
            retained = package[: len(package) - (level - 1)]
            target = ".".join(retained + imported.split("."))
            if target in modules:
                edges[module].add(target)

    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(module: str, path: tuple[str, ...]) -> None:
        """Reject a back edge while traversing internal module dependencies."""

        if module in visiting:
            raise AssertionError("import cycle: " + " -> ".join(path + (module,)))
        if module in visited:
            return
        visiting.add(module)
        for target in sorted(edges[module]):
            visit(target, path + (module,))
        visiting.remove(module)
        visited.add(module)

    for module in sorted(modules):
        visit(module, ())

    root = _tree("__init__.py")
    exports = next(
        node.value
        for node in root.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in node.targets
        )
    )
    assert isinstance(exports, (ast.List, ast.Tuple))
    assert [element.value for element in exports.elts] == [
        "FollowViolation",
        "HGroupRuntime",
    ]
