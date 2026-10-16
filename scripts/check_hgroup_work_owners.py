"""Check the structural ownership behind runtime graph-work measurements.

Runtime counters measure executed queues. This complementary source audit rejects
new solver or context consumers until their stage accounting is reviewed. It does
not claim to measure runtime work, local record passes, or backend instructions.
"""

import ast
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/rl/conventions/h_group"
PACKAGE_NAME = "rl.conventions.h_group"
OWNERS = {
    "matching._graph": {"matching.support": 1, "matching.required": 1},
    "matching.support": {"literal._solve_frames": 1, "knowledge._semantic_scope": 1},
    "matching.required": {"knowledge._cohort_scope": 1},
    "literal._solve_frames": {"literal.prepare": 1, "literal.prepare_observers": 1,
        "conditioning._literal_pairs": 1, "conditioning._actor_literal_pair": 1},
    "literal.prepare": {"knowledge.prepare_context": 1, "semantic_model._initial_ground": 1},
    "literal.prepare_observers": {"knowledge.prepare_context": 1},
    "knowledge._semantic_scope": {"knowledge._match_jobs": 1},
    "knowledge._match_jobs": {"knowledge._semantic_jobs": 2,
        "conditioning._match_final": 2, "conditioning._match_actor": 1},
    "knowledge._semantic_jobs": {"knowledge.prepare_context": 1},
    "knowledge._cohort_scope": {"knowledge._cohort_jobs": 1},
    "knowledge._cohort_jobs": {"knowledge.project_ready": 1},
    "knowledge.prepare_context": {"knowledge.prepare_ready": 1,
        "prospective.prepare": 1, "inspection_boundary._collect_tile": 1},
    "knowledge.project_ready": {"knowledge.prepare_ready": 1, "prospective.prepare": 1},
    "knowledge.prepare_ready": {"semantic_model._advance_selected": 1},
    "conditioning.condition_prepared": {"clue_rules._context": 1},
    "prospective.prepare": {"clue_rules.analyze": 1, "prospective.prepare_actor": 1},
    "prospective.prepare_actor": {"jobs._actor_questions": 1},
    "clue_rules._context": {"clue_rules._interpret": 1},
    "clue_rules._interpret": {"clue_rules.analyze": 1,
        "clue_rules.evaluate_prepared": 1, "clue_rules.inspect_prepared": 1},
    "clue_rules.analyze": {"jobs.selected_clues": 1},
    "clue_rules.evaluate_prepared": {"jobs._question_wave": 1},
    "clue_rules.inspect_prepared": {"jobs._question_wave": 1},
}


def _import_origin(node, module):
    """Resolve a relative or canonical absolute import to its package module.

    Args:
        node: ImportFrom syntax node whose origin is being resolved.
        module: Dotted module name relative to the audited package.

    Returns:
        The resolved origin, relative to the canonical package when applicable.

    Raises:
        ValueError: A relative import escapes the audited package.
    """
    # Nested modules resolve a leading dot from their own package. Initializer
    # files naturally keep that package because their final name is __init__.
    origin = node.module or ""
    if node.level:
        parents = module.split(".")[:-1]
        retained = len(parents) - node.level + 1
        if retained < 0:
            raise ValueError(f"Import escapes the audited package in {module}")
        return ".".join(parents[:retained] + ([origin] if origin else []))
    if origin == PACKAGE_NAME:
        return ""
    return origin.removeprefix(PACKAGE_NAME + ".")


def _aliases(tree, module):
    """Resolve local imports so aliases cannot hide another graph consumer.

    Args:
        tree: Parsed module containing local definitions and imports.
        module: Dotted module name relative to the audited package.

    Returns:
        A mapping from locally bound names to their resolved origins.

    Raises:
        ValueError: An import uses an unaudited star, lacks a required package
            alias, or escapes the audited package.
    """
    # Bare local functions and relative module imports share one canonical name.
    aliases = {node.name: f"{module}.{node.name}" for node in tree.body
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if any(item.name == "*" for item in node.names):
                raise ValueError(f"Unaudited star import in {module}")
            for item in node.names:
                origin = _import_origin(node, module)
                aliases[item.asname or item.name] = ".".join(filter(None, (origin, item.name)))
        elif isinstance(node, ast.Import):
            for item in node.names:
                if item.name == PACKAGE_NAME or item.name.startswith(PACKAGE_NAME + "."):
                    if not item.asname:
                        raise ValueError(f"Use an explicit package alias in {module}")
                    aliases[item.asname] = ("" if item.name == PACKAGE_NAME else
                        item.name.removeprefix(PACKAGE_NAME + "."))
    return aliases


def _reference(node, aliases):
    """Resolve a loaded name or attribute, including passed solver functions.

    Args:
        node: Syntax node that may name a function or module attribute.
        aliases: Mapping from local bindings to resolved module origins.

    Returns:
        The resolved dotted name, or an empty string for other syntax nodes.
    """
    # Counting references also catches functions passed into vmap or workers.
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return ".".join(filter(None, (_reference(node.value, aliases), node.attr)))
    return ""


def _collect(node, aliases, owner, found):
    """Attribute nested worker closures to their enclosing numerical owner.

    Args:
        node: Syntax subtree whose references are being counted.
        aliases: Mapping from local bindings to resolved module origins.
        owner: Enclosing function or module-level owner charged for references.
        found: Mutable mapping from audited targets to per-owner counters;
            matching references increment these counters in place.
    """
    # Every syntax node is visited once, so a referenced solver is charged once.
    target = _reference(node, aliases)
    if target in found:
        found[target][owner] += 1
    for child in ast.iter_child_nodes(node):
        _collect(child, aliases, owner, found)


def _references():
    """Read all canonical modules without importing JAX or running inference.

    Returns:
        A mapping from every audited target to its observed per-owner counts.

    Raises:
        ValueError: A canonical module contains an unaudited import form.
    """
    # Module-level references are retained too: moving a solver to an alias is
    # a structural change that needs an explicit ownership review.
    found = {name: Counter() for name in OWNERS}
    for path in PACKAGE.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        module = ".".join(path.relative_to(PACKAGE).with_suffix("").parts)
        aliases = _aliases(tree, module)
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            owner = f"{module}.{getattr(node, 'name', '<module>')}"
            _collect(node, aliases, owner, found)
    return found


def _check_geometry():
    """Guard the fixed queue shapes that keep internal worker padding zero.

    Raises:
        ValueError: A required queue-geometry statement is absent or changed.
    """
    # The counters rely on these geometry-producing statements, not merely on
    # the number of solver call sites. Formatting changes remain harmless.
    required = {
        "knowledge.py": ("width = 128 // (topology.num_players ** 2)",
                         "prefix = shape[:-1]"),
        "jobs.py": ("width = min(128 // (topology.num_players ** 2), batch)",
                    "width = min(128 // topology.num_players, batch)"),
        "conditioning.py": ("words, feasible = literal._solve_frames(domains, valid, capacity)",),
    }
    for name, statements in required.items():
        actual = {ast.dump(node, include_attributes=False)
                  for node in ast.walk(ast.parse((PACKAGE / name).read_text()))}
        for statement in statements:
            expected = ast.dump(ast.parse(statement).body[0], include_attributes=False)
            if expected not in actual:
                raise ValueError(f"Re-audit graph queue geometry in {name}: {statement}")


def main():
    """Reject unaudited graph ownership and report the supported stage model.

    Raises:
        SystemExit: Observed graph references differ from their declared owners.
        ValueError: An import form or queue-geometry statement needs review.
    """
    # Runtime profile tests still supply the actual counts; this closes the gap
    # where another solve could otherwise be inserted beneath a charged stage.
    actual = _references()
    differences = {name: (dict(actual[name]), expected) for name, expected in OWNERS.items()
                   if actual[name] != Counter(expected)}
    if differences:
        raise SystemExit(f"Graph ownership changed; update runtime accounting: {differences}")
    _check_geometry()
    print("Graph ownership verified: literal / semantic / cohort; "
          "runtime counters remain the executed-work evidence.")


if __name__ == "__main__":
    main()
