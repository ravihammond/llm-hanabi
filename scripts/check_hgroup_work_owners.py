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
    "matching.support": {
        "literal._solve_frames": 1,
        "knowledge._semantic_scope": 1,
        # Cold starts return immediately. Only the other path repairs a pair.
        "literal_kernel._solve": 2,
        "semantic_kernel._solve": 1,
        "witness_kernel._first_pair": 1,
    },
    # Each GPU grid replaces one existing stage. Check the entire chain so
    # a second grid cannot borrow the first one's count.
    "literal_kernel._solve": {"literal_kernel._kernel": 1},
    "literal_kernel._kernel": {"literal_kernel.prepare": 1},
    "literal_kernel.prepare": {"literal.prepare": 1, "conditioning._literal_pairs": 1},
    "semantic_kernel._solve": {"semantic_kernel._match": 1, "witness_kernel._match": 1},
    # A discard candidate owns one physical pair and one recipient solve.
    # The packed path must replace both ordinary calls in the same branch.
    "witness_kernel._first_pair": {"witness_kernel._evaluate": 1},
    "witness_kernel._match": {"witness_kernel._kernel": 1},
    "witness_kernel._kernel": {"witness_kernel._evaluate": 1},
    "witness_kernel._evaluate": {"witness_kernel.evaluate_actor": 1},
    "witness_kernel.evaluate_actor": {"conditioning._condition_actor": 1},
    "conditioning._match_actor": {
        "conditioning._condition_actor": 1,
        "conditioning._condition_context": 1,
    },
    "conditioning._actor_pair_words": {
        "conditioning._condition_actor": 1,
        "conditioning._actor_literal_pair": 1,
    },
    "semantic_kernel._match": {"semantic_kernel.publish": 1, "semantic_kernel._settled": 1},
    "semantic_kernel.publish": {"semantic_kernel._kernel": 1, "round_kernel._match": 1},
    "round_kernel._match": {"round_kernel._kernel": 1},
    "round_kernel._kernel": {
        "round_kernel._question": 1,
        "round_kernel._execute": 1,
        "witness_kernel._evaluate": 1,
    },
    "round_kernel._question": {"round_kernel._execute": 1},
    "round_kernel._execute": {
        "round_kernel.advance": 2,
        "round_kernel.condition": 2,
        "round_kernel.evaluate_actor": 1,
    },
    "round_kernel.advance": {"knowledge._deduction_rounds": 1},
    "round_kernel.condition": {"conditioning._condition_stages": 1},
    "round_kernel.evaluate_actor": {"conditioning._replay_stages": 1},
    "semantic_kernel._kernel": {"semantic_kernel._run": 1},
    # The settled path replaces the ordinary pair of grids. Its first grid
    # solves SELF and the second reads those answers for the four other seats.
    "semantic_kernel._run": {
        "semantic_kernel.apply": 2,
        "semantic_kernel.condition": 2,
        "semantic_kernel.settle": 1,
    },
    "semantic_kernel._settled": {"semantic_kernel.settle": 1},
    "semantic_kernel.settle": {"knowledge._settle_context": 1},
    "semantic_kernel.apply": {"knowledge._semantic_jobs": 1},
    "semantic_kernel.condition": {"conditioning._match_final": 1},
    "matching.required": {"knowledge._cohort_scope": 1, "matching_kernel._cohort_kernel": 1},
    "matching_kernel._cohort_kernel": {"matching_kernel.cohorts": 1},
    "matching_kernel.cohorts": {"knowledge._cohort_jobs": 1},
    "literal._solve_frames": {
        "literal.prepare": 1,
        "literal.prepare_observers": 1,
        "conditioning._literal_pairs": 1,
        "conditioning._actor_pair_words": 1,
    },
    "literal.prepare": {
        "knowledge.prepare_context": 1,
        "semantic_model._initial_ground": 1,
    },
    "literal.prepare_observers": {"knowledge.prepare_context": 1},
    "knowledge._semantic_scope": {"knowledge._match_jobs": 1},
    "knowledge._match_jobs": {
        "knowledge._semantic_jobs": 2,
        "conditioning._match_final": 2,
        "conditioning._match_actor": 1,
    },
    "knowledge._semantic_jobs": {"knowledge._settle_context": 1},
    # Training can replace the full preview with a queue of individual
    # observers. The branches are exclusive and reuse the same physical frame.
    "knowledge._settle_context": {
        "knowledge.prepare_context": 1,
        "changed_reader._deduce": 1,
    },
    "knowledge._cohort_scope": {"knowledge._cohort_jobs": 1},
    "knowledge._cohort_jobs": {"knowledge.project_ready": 1},
    "knowledge.prepare_context": {
        "knowledge.prepare_ready": 1,
        "prospective.prepare": 1,
        "inspection_boundary._collect_tile": 1,
    },
    "knowledge.project_ready": {
        "knowledge.prepare_ready": 1,
        "prospective.prepare": 1,
        "changed_reader._publish": 1,
    },
    # Packed training reads the current boundary once. Its commit returns
    # before the ordinary eager solve. Public inspection can request all rows.
    "knowledge.prepare_ready": {
        "semantic_model._advance_selected": 1,
        "training._PackedTrainingState": 1,
    },
    "conditioning.condition_prepared": {"clue_rules._context": 1},
    "prospective.prepare": {
        "clue_rules.analyze": 1,
        "prospective.prepare_actor": 1,
    },
    "prospective.prepare_actor": {"jobs._actor_questions": 1},
    "clue_rules._context": {"clue_rules._interpret": 1},
    "clue_rules._interpret": {
        "clue_rules.analyze": 1,
        "clue_rules.evaluate_prepared": 1,
        "clue_rules.inspect_prepared": 1,
    },
    "clue_rules.analyze": {"jobs.selected_clues": 1},
    "clue_rules.evaluate_prepared": {"jobs._question_wave": 1},
    "clue_rules.inspect_prepared": {"jobs._question_wave": 1},
}

# A nested worker's outer width and inner fan-out form one reviewed budget.
# Keep the complete calls tied to their owner so an unchanged sibling cannot
# conceal a larger queue in another function.
GEOMETRY = {
    ("pallas_backend.py", "call"): (
        'return pl.pallas_call(*args, interpret=jax.default_backend() == "cpu", **kwargs)',
    ),
    ("matching_kernel.py", "cohorts"): (
        "prefix = context.support.shape[:-1]",
        "pallas_backend.call(_cohort_kernel, out_shape=(word, word, proof, flag), "
        "grid=(5, prefix[1], prefix[0]), name='hsm_unit_cohorts', "
        "compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))",
    ),
    ("knowledge.py", "_cohort_jobs"): (
        """if workers.parallel_tiles() and requested_owner.all_hands(context.support, context.geometry):
    from . import matching_kernel
    return matching_kernel.cohorts(context)""",
    ),
    ("requested_owner.py", "all_hands"): (
        """if getattr(mapping, "single_reader", False):
    return support.shape[1:] == (1, 5, 20)""",
        "return support.shape[1:] == (5, 5, 20)",
    ),
    ("changed_reader.py", "schedule"): (
        "case, slots = preview_history._affected_rows(changed.ravel(), min(40, changed.size))",
        "return jnp.where(jnp.any(affected & invalid), 2, case), slots",
    ),
    ("changed_reader.py", "_deduce"): (
        "games, readers = slots // 5, slots % 5",
        "seats = readers[:, None]",
    ),
    ("changed_reader.py", "refresh"): (
        "options = lambda: (original, snapshot), lambda: small(snapshot, original, data, giver, slots), dense",
        "ready, donors = jax.lax.switch(case, options)",
    ),
    # Actor rows have explicit game addresses. Each SELF reader owns four
    # foreign hands at a boundary, or both directions for a proposed clue.
    ("reader_index.py", "count"): (
        "if reader.game is not None: return reader.game.shape[0]",
        "return reader.observer.size * max(1, width)",
    ),
    ("round_kernel.py", "_fanout"): (
        "if imports is None or imports.counts is None: return 0",
        "return 4 if imports.original is None else 8",
    ),
    ("round_kernel.py", "_execute"): (
        "count = reader_index.count(reader, _fanout(imports))",
        "match = prior is not None or (imports is not None and imports.frozen is not None)",
        "pallas_backend.call(_question if match and active is not None else _kernel, "
        "out_shape=output, grid=(count,), name=name, "
        "compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))",
    ),
    ("witness_kernel.py", "evaluate_actor"): (
        "count = queue.owners.shape[0]",
        "pallas_backend.call(_evaluate, out_shape=output, grid=(count,), "
        "name='hsm_actor_witness', "
        "compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))",
    ),
    ("conditioning.py", "_actor_queue"): (
        "games = jnp.arange(clue.target.shape[0])[:, None]",
        "columns = jnp.zeros_like(games)",
        "return _scope_queue(state, inputs, games, columns, original.observer_ids, "
        "clue.target[:, None])",
    ),
    ("conditioning.py", "_condition_actor"): (
        """if original.concealed is not None and isinstance(state.clues, storage.History):
    from . import witness_kernel
    games = jnp.arange(clue.target.shape[0])[:, None]
    queue = ScopeQueue(games, jnp.zeros_like(games), original.observer_ids,
                       clue.target[:, None], original.inputs, None, None)
    support, feasible, simplified, pair = witness_kernel.evaluate_actor(state, original, clue, queue)
else:
    pair, literal_feasible, ledger = _actor_pair_words(state, authority, clue, original)
    queue = _compact_actor_queue(state, clue, original, pair, ledger)
    imports = _foreign_imports(queue, original.inputs)
    words, proof, _, simplified = _replay_stages(
        original, queue, state.clues, imports, support_only=True, active=clue.active)
    words, _, feasible = _match_actor(original, queue, words, proof, imports)
    support, feasible, simplified = _actor_owner_output(
        state, original, queue, words, feasible & ~simplified, literal_feasible)""",
    ),
    ("literal_kernel.py", "prepare"): (
        "pairs, _ = literal._pair_geometry(5)",
        "pallas_backend.call(_kernel, out_shape=outputs, grid=(15, batch), "
        "name='hsm_literal_pairs', compiler_params=plgpu.TritonCompilerParams("
        "num_warps=1, num_stages=1))",
    ),
    ("literal_kernel.py", "_solve"): (
        """if previous is None and preview is None and condition is None:
    result = matching.support(domains, valid, copies, inline=True)
    destination = jnp.where(first == second, offset, slot)
    return result, (game, reader, owner, destination), used""",
        "untouched = (target[game] != first) & (target[game] != second)",
        "stable = untouched | (~missing & ~changed)",
        "jax.lax.cond(stable, lambda: matching.SupportResult(saved, feasible), "
        "lambda: matching.support(allowed, valid, copies, inline=True))",
    ),
    ("semantic_kernel.py", "_run"): (
        "columns = data.observers.size",
        "fanout = 4 if data.frozen is None else 8",
        "pallas_backend.call(_kernel, out_shape=tuple(output), "
        "grid=(columns if own is None else columns * fanout,), "
        "name='hsm_match_self' if own is None else 'hsm_match_foreign', "
        "compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))",
    ),
    ("semantic_kernel.py", "settle"): (
        "own = _run(data)",
        "pallas_backend.call(_settled, out_shape=(spec,), grid=(observers.size * 4,), "
        "input_output_aliases=aliases, name='hsm_settle_foreign', "
        "compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))",
    ),
    ("knowledge.py", "_settle_context"): (
        """if needed is None and requested_owner.all_hands(final[0], geometry) and packed_rounds(state.clues, geometry):
    from . import semantic_kernel
    result = semantic_kernel.settle(final, inputs, observer_ids, physical_valid, imports, base.retained)
    return PreparedContext(physical, base, inputs, *result[:3], *stages, ordinary_sources,
                           result.feasible, observer_ids, result.simplified, geometry)""",
    ),
    ("semantic_model.py", "_advance_selected"): (
        """if defer:
    assert index is not None
    next_state = advanced.replace(ready=None, unresolved=None)
    update = hsm_types.HSMUpdate(next_state, verdict.follows, verdict.violations,
                                verdict.capacity_overflow, verdict.unresolved)
    return update, (previous, index)""",
    ),
    ("training.py", None): (
        "state, donors = self.read(True, actions)",
        "semantic_model._step_selected(state, self.env_state, after, actions, legal, resets, "
        "runtime.topology, history=donors, defer=True)",
    ),
    ("knowledge.py", None): (
        "width = 128 // (topology.num_players ** 2)",
        "prefix = shape[:-1]",
    ),
    ("jobs.py", None): (
        "width = min(128 // (topology.num_players ** 2), batch)",
        "width = min(128 // topology.num_players, batch)",
    ),
    ("conditioning.py", None): (
        "words, feasible = literal._solve_frames(domains, valid, capacity)",
    ),
    ("observer_scopes.py", "map_owners"): (
        "workers.map_batches(jax.vmap(run), queued[0], queued[1], "
        "selected_games, selected_observers, *queued[2:], width=128 // owners)",
    ),
    ("observer_scopes.py", "project"): (
        "workers.map_batches(jax.vmap(run), queued[0], queued[1], "
        "games, observers, *queued[2:], width=128 // owners)",
    ),
    ("record_geometry.py", "prepare"): (
        "workers.map_batches(jax.vmap(observer), games.reshape(-1), "
        "observer_ids.reshape(-1), width=32)",
        "jax.lax.map(group, jnp.arange(64), batch_size=4)",
    ),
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
    aliases = {
        node.name: f"{module}.{node.name}"
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if any(item.name == "*" for item in node.names):
                raise ValueError(f"Unaudited star import in {module}")
            for item in node.names:
                origin = _import_origin(node, module)
                aliases[item.asname or item.name] = ".".join(
                    filter(None, (origin, item.name))
                )
        elif isinstance(node, ast.Import):
            for item in node.names:
                if item.name == PACKAGE_NAME or item.name.startswith(
                    PACKAGE_NAME + "."
                ):
                    if not item.asname:
                        raise ValueError(
                            f"Use an explicit package alias in {module}"
                        )
                    aliases[item.asname] = (
                        ""
                        if item.name == PACKAGE_NAME
                        else item.name.removeprefix(PACKAGE_NAME + ".")
                    )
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
        return ".".join(
            filter(None, (_reference(node.value, aliases), node.attr))
        )
    return ""


def _collect(node, aliases, owner, found):
    """Attribute nested worker closures to their enclosing numerical owner.

    Args:
        node: Syntax subtree whose references are being counted.
        aliases: Mapping from local bindings to resolved module origins.
        owner: Enclosing function or module-level owner charged for references.
        found: Mutable mapping from audited targets to per-owner counters;
            matching references increment these counters in place.

    Returns:
        None. Matching references update the supplied ownership counters.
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
    """Guard fixed queue geometry, including both nested worker dimensions.

    Returns:
        None. Every reviewed statement and owner must retain its geometry.

    Raises:
        ValueError: A required queue-geometry statement is absent or changed.
    """
    # Existing module statements keep their original checks. New shared-owner
    # queues must match inside the responsible function, not merely somewhere
    # else in the same module. Comparing syntax keeps formatting harmless.
    for (name, owner), statements in GEOMETRY.items():
        tree = ast.parse((PACKAGE / name).read_text())
        if owner is not None:
            functions = [
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == owner
            ]
            if len(functions) != 1:
                raise ValueError(
                    f"Re-audit graph queue geometry in {name}: owner {owner}"
                )
            tree = functions[0]
        actual = {
            ast.dump(node, include_attributes=False) for node in ast.walk(tree)
        }
        for statement in statements:
            expected_node = ast.parse(statement).body[0]
            if isinstance(expected_node, ast.Expr):
                expected_node = expected_node.value
            expected = ast.dump(expected_node, include_attributes=False)
            if expected not in actual:
                label = "" if owner is None else f" (owner {owner})"
                raise ValueError(
                    f"Re-audit graph queue geometry in {name}: {statement}{label}"
                )


def main():
    """Reject unaudited graph ownership and report the supported stage model.

    Returns:
        None. A successful audit prints the reviewed accounting scope.

    Raises:
        SystemExit: Observed graph references differ from their declared owners.
        ValueError: An import form or queue-geometry statement needs review.
    """
    # Runtime profile tests still supply the actual counts; this closes the gap
    # where another solve could otherwise be inserted beneath a charged stage.
    actual = _references()
    differences = {
        name: (dict(actual[name]), expected)
        for name, expected in OWNERS.items()
        if actual[name] != Counter(expected)
    }
    if differences:
        raise SystemExit(
            f"Graph ownership changed; update runtime accounting: {differences}"
        )
    _check_geometry()
    print(
        "Graph ownership verified: literal / semantic / cohort; "
        "runtime counters remain the executed-work evidence."
    )


if __name__ == "__main__":
    main()
