# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep canonical numerical consumers and bounded worker geometry reviewed."""

import ast
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / "scripts/check_hgroup_work_owners.py"
PACKAGE = ROOT / "src/rl/conventions/h_group"


@pytest.fixture
def copied_audit(tmp_path):
    """Copy current source into the ordinary CLI's independent repository layout.

    Args:
        tmp_path: Isolated directory for one deliberately changed source tree.

    Returns:
        The copied public checker and canonical package paths.
    """
    # The real CLI discovers its neighboring source normally; no private checker
    # function or production dependency is patched to arrange these controls.
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    checker = scripts / CHECKER.name
    shutil.copy2(CHECKER, checker)
    package = tmp_path / "src/rl/conventions/h_group"
    shutil.copytree(
        PACKAGE, package, ignore=shutil.ignore_patterns("__pycache__")
    )
    return checker, package


def run_checker(checker):
    """Run the actual static audit with the current virtual-environment Python.

    Args:
        checker: Original or independently copied public CLI script.

    Returns:
        Completed process with its exact exit status and diagnostic output.
    """
    # These scripts parse text only; no canonical source is imported or executed.
    return subprocess.run(
        [sys.executable, str(checker)],
        capture_output=True,
        text=True,
        check=False,
    )


def replace_syntax(path, original, replacement, owner=None):
    """Change one copied syntax node without depending on source formatting.

    Args:
        path: Copied source file to mutate for the public CLI control.
        original: Required statement or expression before the mutation.
        replacement: New source spelling for that one syntax node.
        owner: Optional top-level function containing the intended occurrence.

    Returns:
        None. Only the selected node in the copied source is replaced.
    """
    # Find the same calculation even when a formatter changes spaces or lines.
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    if owner is not None:
        tree = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == owner
        )
    expected = ast.parse(original).body[0]
    if isinstance(expected, ast.Expr):
        expected = expected.value
    fingerprint = ast.dump(expected, include_attributes=False)
    matches = [
        node
        for node in ast.walk(tree)
        if ast.dump(node, include_attributes=False) == fingerprint
    ]
    assert len(matches) == 1, (path.name, owner, original, len(matches))

    # AST columns count UTF-8 bytes. Preserve every byte outside this one edit.
    node = matches[0]
    encoded = source.encode("utf-8")
    rows = encoded.splitlines(keepends=True)
    start = sum(map(len, rows[: node.lineno - 1])) + node.col_offset
    end = sum(map(len, rows[: node.end_lineno - 1])) + node.end_col_offset
    path.write_bytes(
        encoded[:start] + replacement.encode("utf-8") + encoded[end:]
    )


def test_current_graph_owners_and_worker_geometry_are_reviewed() -> None:
    """Accept the current canonical graph owners and fixed worker statements.

    Returns:
        None. Assertions require the real checker to accept current source.
    """
    # The production audit reads actual source without importing or running JAX.
    # Its success proves structural accounting, not an executed runtime budget.
    result = run_checker(CHECKER)

    assert result.returncode == 0, result.stderr
    assert (
        "Graph ownership verified: literal / semantic / cohort" in result.stdout
    )
    assert "runtime counters remain the executed-work evidence" in result.stdout


@pytest.mark.parametrize(
    ("import_statement", "solver"),
    (
        (
            "from rl.conventions.h_group import matching as graph",
            "graph.support",
        ),
        ("import rl.conventions.h_group.matching as graph", "graph.support"),
        (
            "from rl.conventions.h_group.matching import support as solve",
            "solve",
        ),
        ("from . import matching as graph", "graph.support"),
    ),
)
def test_unreviewed_mapped_matching_reference_is_rejected(
    copied_audit, import_statement, solver
) -> None:
    """Reject extra mapped graph work even when its callable uses an alias.

    Args:
        copied_audit: Independent current checker and canonical-source copy.
        import_statement: Absolute or relative alias hiding the same public solver.
        solver: Callable spelling passed to the mapping operation.

    Returns:
        None. Assertions require the unreviewed mapped solver to be rejected.
    """
    # A solver argument still performs graph work. The newly added owner is
    # deliberately absent from the existing reviewed ownership declarations.
    checker, package = copied_audit
    source = package / "unreviewed_consumer.py"
    source.write_text(
        f"import jax\n{import_statement}\n"
        f"def mapped(problems):\n    return jax.vmap({solver})(problems)\n",
        encoding="utf-8",
    )
    result = run_checker(checker)

    assert result.returncode == 1, result.stdout
    assert "Graph ownership changed; update runtime accounting" in result.stderr
    assert "matching.support" in result.stderr
    assert "unreviewed_consumer.mapped" in result.stderr


@pytest.mark.parametrize(
    ("solver", "expression"),
    (
        ("support", "return graph.support(problem)"),
        ("required", "return graph.required(problem)"),
        ("support", "return mapper(graph.support, problem)"),
        ("required", "return mapper(graph.required, problem)"),
    ),
)
def test_nested_candidate_cannot_hide_unreviewed_matching_work(
    copied_audit, solver, expression
) -> None:
    """Charge direct and passed worker solvers to their reviewed outer owner.

    Args:
        copied_audit: Independent current checker and canonical-source copy.
        solver: Matching calculation named by the deliberately added reference.
        expression: Direct call or higher-order callable inside the candidate.

    Returns:
        None. Assertions require the outer owner to be charged and rejected.
    """
    # A tiny candidate answer is still graph work. The current checker charges
    # nested closures to their enclosing owner, rather than old callback names.
    checker, package = copied_audit
    source = package / "unreviewed_consumer.py"
    source.write_text(
        "from rl.conventions.h_group import matching as graph\n"
        "def process_records(problem, mapper):\n"
        "    def candidate(problem):\n"
        f"        {expression}\n"
        "    return candidate(problem)\n",
        encoding="utf-8",
    )
    result = run_checker(checker)

    assert result.returncode == 1, result.stdout
    assert "Graph ownership changed; update runtime accounting" in result.stderr
    assert f"matching.{solver}" in result.stderr
    assert "unreviewed_consumer.process_records" in result.stderr


@pytest.mark.parametrize(
    ("module", "original"),
    (
        ("knowledge.py", "width = 128 // (topology.num_players ** 2)"),
        ("jobs.py", "width = min(128 // (topology.num_players ** 2), batch)"),
        ("jobs.py", "width = min(128 // topology.num_players, batch)"),
    ),
)
def test_each_homogeneous_worker_width_requires_review(
    copied_audit, module, original
) -> None:
    """Reject a changed worker limit while leaving numerical ownership intact.

    Args:
        copied_audit: Independent current checker and canonical-source copy.
        module: Canonical module containing one independently reviewed queue.
        original: Required worker-width statement for that queue geometry.

    Returns:
        None. Assertions require rejection of the enlarged worker width.
    """
    # Each width has its own control. Replacing only that worker limit must not
    # pass merely because every numerical call remains with its existing owner.
    checker, package = copied_audit
    source = package / module
    replace_syntax(source, original, original.replace("128", "256"))
    result = run_checker(checker)

    assert result.returncode == 1, result.stdout
    assert (
        f"Re-audit graph queue geometry in {module}: {original}"
        in result.stderr
    )
    assert "Graph ownership changed" not in result.stderr


@pytest.mark.parametrize(
    ("module", "owner", "original", "replacement"),
    (
        ("observer_scopes.py", "map_owners", "128 // owners", "256 // owners"),
        ("observer_scopes.py", "project", "128 // owners", "256 // owners"),
        (
            "record_geometry.py",
            "prepare",
            "workers.map_batches(jax.vmap(observer), games.reshape(-1), "
            "observer_ids.reshape(-1), width=32)",
            "workers.map_batches(jax.vmap(observer), games.reshape(-1), "
            "observer_ids.reshape(-1), width=64)",
        ),
        (
            "record_geometry.py",
            "prepare",
            "jax.lax.map(group, jnp.arange(state.clues.accepted.shape[-1]), batch_size=4)",
            "jax.lax.map(group, jnp.arange(state.clues.accepted.shape[-1]), batch_size=8)",
        ),
        (
            "record_geometry.py",
            "prepare",
            "jax.vmap(group)(jnp.arange(state.clues.accepted.shape[-1]))",
            "jax.vmap(group)(jnp.arange(2 * state.clues.accepted.shape[-1]))",
        ),
        ("turn_fusion.py", "prepare", "width = min(96, batch)", "width = min(192, batch)"),
    ),
    ids=(
        "foreign-owners",
        "role-owners",
        "geometry-observers",
        "geometry-groups",
        "parallel-geometry-groups",
        "prospective-rows",
    ),
)
def test_nested_worker_widths_require_review(
    copied_audit, module, owner, original, replacement
) -> None:
    """Reject growth of either factor in a reviewed nested worker schedule.

    Args:
        copied_audit: Independent current checker and canonical-source copy.
        module: Module whose nested worker limit is deliberately enlarged.
        owner: Top-level function responsible for this particular worker queue.
        original: Existing expression identifying one factor in the bound.
        replacement: Enlarged factor with every numerical consumer unchanged.

    Returns:
        None. Assertions require rejection through the ordinary checker CLI.
    """
    # Change only one owner at a time. Its sibling still has the original width,
    # so a module-wide search for any unchanged width would miss the regression.
    checker, package = copied_audit
    replace_syntax(package / module, original, replacement, owner)
    result = run_checker(checker)

    assert result.returncode == 1, result.stdout
    assert f"Re-audit graph queue geometry in {module}:" in result.stderr
    assert f"owner {owner}" in result.stderr
    assert "Graph ownership changed" not in result.stderr


@pytest.mark.parametrize(
    "expression",
    (
        "return jnp.bitwise_or.reduce(masks, axis=-1)",
        "return jnp.bitwise_and.reduce(masks, axis=0)",
        "return combine(masks, jnp.bitwise_and.reduce)",
    ),
)
def test_reduction_spelling_cannot_exempt_hidden_matching_work(
    copied_audit, expression
) -> None:
    """Permit harmless reductions but reject graph work hidden in their owner.

    Args:
        copied_audit: Independent current checker and canonical-source copy.
        expression: One original direct or higher-order generic reduction spelling.

    Returns:
        None. Assertions distinguish harmless reductions from hidden graph work.
    """
    # Generic reduction spelling alone is no longer forbidden. The same reducer
    # must nevertheless fail review when it gains an unowned matching question.
    checker, package = copied_audit
    source = package / "unreviewed_consumer.py"
    header = (
        "import jax.numpy as jnp\n"
        "from rl.conventions.h_group import matching as graph\n"
        "def project(masks, problem, combine):\n"
    )
    source.write_text(header + f"    {expression}\n", encoding="utf-8")
    harmless = run_checker(checker)
    assert harmless.returncode == 0, harmless.stderr
    assert "Graph ownership verified" in harmless.stdout

    # Only the extra solver changes. Its rejection proves this is an ownership
    # guard, rather than accidental rejection of a harmless reduction primitive.
    source.write_text(
        header + "    graph.support(problem)\n" + f"    {expression}\n",
        encoding="utf-8",
    )
    hidden = run_checker(checker)
    assert hidden.returncode == 1, hidden.stdout
    assert "Graph ownership changed; update runtime accounting" in hidden.stderr
    assert "matching.support" in hidden.stderr
    assert "unreviewed_consumer.project" in hidden.stderr
