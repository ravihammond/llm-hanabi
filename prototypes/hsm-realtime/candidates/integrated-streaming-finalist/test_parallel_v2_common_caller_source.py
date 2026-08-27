"""Source contract for the isolated parallel-v2 common-caller prototype."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
SOURCE_PATH = HERE / "parallel_v2_common_caller.py"
DOC_PATH = HERE / "PARALLEL_V2_COMMON_CALLER.md"
EXPECTED_SOURCE_HASH = (
    "5ef7b550481216534d0aea8502aaa681865bce517e94d25632fb02beeadc07a2"
)
EXPECTED_V2_HASHES = {
    "parallel_batch_v2.py": (
        "c7f4c0787dea4f2693472d84305a6ede33295e95f4a9c3fc5af599d6090f6c79"
    ),
    "parallel_batch_v2_common.py": (
        "393e6e0fe0c9e21040c16fa51382c3d45ce80c148672045caba46ab79d3d11ed"
    ),
    "parallel_batch_v2_chronology.py": (
        "e782080c37ce1e82528eab6c7527997f15499786711be9e1177f1f56ff8f7ad7"
    ),
    "parallel_batch_v2_history.py": (
        "48eff3b0e740361e18c1e87ed1ae7a8010fe95449b845c93788c3c0d850559bc"
    ),
    "parallel_batch_v2_current.py": (
        "23dc8b1238d5f78789c5420171177841ea97f35d431178e3c10e22223630d4ae"
    ),
    "parallel_batch_v2_semantics.py": (
        "f45cd64500fcc610d2d8cf7cff03286e09415897cd4bf5351400ff7adfc22769"
    ),
}
EXPECTED_H_GROUP_TREE_HASH = (
    "93eeb042ed19f6fd916368bb63f193c5c0c6fa42148952c5be721d8d9f0abb0b"
)
MAX_HISTORY_PATH = HERE.parents[1] / "validation/max-history-corpus/corpus.json"
EXPECTED_MAX_HISTORY_HASH = (
    "f0a64496c6a22a2f9181db8636e0f9e4126dd326e7986bf08ecd516475b569e1"
)
EXPECTED_OUTSIDE_HASHES = {
    "src/llm_hanabi/game_seed.py": (
        "c109caa1fa9fc1f9c493c0e18b040028bbe6eb566fbc8a84610ca579142e3d58"
    ),
    "src/llm_hanabi/game_seed_contract.py": (
        "60a54602f54f70516f9d822609aee3f7829f98b536a738a11c234285a5efc58e"
    ),
    "pyproject.toml": (
        "92947b466aaa44945402e648bd5796c3a49fda29284722a92d800f71c6224720"
    ),
    "uv.lock": (
        "3fc25408a947da0e68387262e47feecaf02df9571edf29a6f609f4c1f6bb6756"
    ),
}


def _tree() -> ast.Module:
    """Parse the frozen source without importing its JAX dependency graph."""

    return ast.parse(SOURCE_PATH.read_text())


def _function(name: str) -> ast.FunctionDef:
    """Return one top-level function from the parsed source."""

    matches = [
        node
        for node in _tree().body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert len(matches) == 1
    return matches[0]


def _calls(node: ast.AST, name: str) -> list[ast.Call]:
    """Return descendant calls whose final attribute or name matches."""

    calls = []
    for candidate in ast.walk(node):
        if not isinstance(candidate, ast.Call):
            continue
        function = candidate.func
        observed = function.attr if isinstance(function, ast.Attribute) else None
        observed = function.id if isinstance(function, ast.Name) else observed
        if observed == name:
            calls.append(candidate)
    return calls


def _h_group_tree_hash() -> str:
    """Recompute the sorted source/data manifest without importing runtime code."""

    root = REPO_ROOT / "src/obl/obl_train/conventions/h_group"
    paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix in {".py", ".json"}
    )
    records = []
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append(f"{digest}  {path.relative_to(REPO_ROOT).as_posix()}\n")
    return hashlib.sha256("".join(records).encode()).hexdigest()


def test_source_and_six_runtime_modules_are_hash_frozen() -> None:
    """Static review and later execution refer to one exact source graph."""

    assert hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest() == EXPECTED_SOURCE_HASH
    for name, expected in EXPECTED_V2_HASHES.items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == expected


def test_every_new_prototype_python_artifact_parses_without_importing_jax() -> None:
    """The import-light first gate rejects deterministic syntax defects."""

    paths = (SOURCE_PATH, *sorted(HERE.glob("*common_caller*.py")))
    for path in dict.fromkeys(paths):
        ast.parse(path.read_text(), filename=str(path))


def test_production_and_environment_closure_is_manifest_pinned() -> None:
    """Canonical replay, profiler seams, corpus data, and locks cannot drift."""

    assert _h_group_tree_hash() == EXPECTED_H_GROUP_TREE_HASH
    source = SOURCE_PATH.read_text()
    for relative, expected in EXPECTED_OUTSIDE_HASHES.items():
        assert hashlib.sha256((REPO_ROOT / relative).read_bytes()).hexdigest() == expected
        assert relative in source
        assert expected in source
    assert EXPECTED_H_GROUP_TREE_HASH in source


def test_synthetic_max_history_evidence_corpus_is_hash_pinned() -> None:
    """The B71 peer-stress campaign cannot silently change its four seeds."""

    actual = hashlib.sha256(MAX_HISTORY_PATH.read_bytes()).hexdigest()
    assert actual == EXPECTED_MAX_HISTORY_HASH


def test_execute_selected_rollout_is_the_only_public_callable() -> None:
    """The deep module keeps workflow construction behind one interface."""

    public = [
        node.name
        for node in _tree().body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    ]
    assert public == ["execute_selected_rollout"]


def test_power_of_two_mapping_is_closed_over_one_through_ten_games() -> None:
    """G maps to the smallest reviewed N and never exposes a width knob."""

    source = SOURCE_PATH.read_text()
    assert "_PADDED_WIDTHS = (1, 2, 4, 8, 16)" in source
    assert "1 <= game_count <= 10" in ast.unparse(_function("_padded_width"))
    public = _function("execute_selected_rollout")
    assert "padded_width=_padded_width(len(games))" in ast.unparse(public)
    assert not any(argument.arg == "padded_width" for argument in public.args.args)


def test_mcvp_profile_is_one_static_public_choice_closed_over_by_v2() -> None:
    """Both declared profiles reach the same deep workflow interface."""

    public = _function("execute_selected_rollout")
    keyword_names = [argument.arg for argument in public.args.kwonlyargs]
    assert "mcvp_enabled" in keyword_names
    rollout = ast.unparse(_function("_make_rollout"))
    assert "make_parallel_batch_program(outer_width=padded_width, mcvp_enabled=mcvp_enabled)" in rollout


def test_permitted_branch_has_one_v2_call_then_one_stop_callback() -> None:
    """One Timed Turn cannot fan out into per-game semantic dispatches."""

    permitted = _function("_parallel_permitted")
    denied = _function("_parallel_denied")
    assert len(_calls(permitted, "named_call")) == 1
    assert len(_calls(permitted, "io_callback")) == 1
    assert not _calls(permitted, "vmap")
    assert not _calls(denied, "named_call")
    assert not _calls(denied, "io_callback")


def test_start_permit_owns_the_only_permitted_and_denied_branches() -> None:
    """A denied start has neither v2 work nor a matching stop side effect."""

    bracket = _function("_bracket_parallel_v2")
    text = ast.unparse(bracket)
    assert len(_calls(bracket, "io_callback")) == 1
    assert len(_calls(bracket, "cond")) == 1
    assert "_parallel_permitted" in text
    assert "_parallel_denied" in text
    assert "ordered=True" in text


def test_one_commit_mask_controls_all_four_persistent_owners() -> None:
    """Authority, CanonicalReplay, RNG, and retained state cannot split."""

    updated = ast.unparse(_function("_updated_carry"))
    assignments = {
        line.strip()
        for line in updated.splitlines()
        if line.strip().startswith(("authority =", "lanes =", "rng =", "retained ="))
    }
    assert len(assignments) == 4
    assert all("_tree_where(commit," in line for line in assignments)
    assert "action_unchanged = timed.action == selected_actions" in updated
    assert "& action_unchanged" in updated
    assert "& (attempted.terminal == final_action)" in updated
    assert "terminal = commit & attempted.terminal" in updated
    assert "classified.at[:, carry.turn].set(commit)" in updated


def test_retained_completion_and_pretransition_lane_certificates_are_explicit() -> None:
    """The stop depends on all proposed state while v2 lanes stay pretransition."""

    permitted = ast.unparse(_function("_parallel_permitted"))
    dependency = ast.unparse(_function("_completion_dependency"))
    assert "proposed_all = evaluated.next_carry.retained" in permitted
    assert "dependency = _completion_dependency(proposed_all)" in permitted
    assert "failure_bits = jnp.where" in permitted
    assert "dependency" in ast.unparse(_calls(_function("_parallel_permitted"), "io_callback")[0])
    assert "for index, leaf in enumerate(jax.tree.leaves(proposed_retained)" in dependency
    assert "returned_lanes = _public_prefix(evaluated.next_carry.lanes" in permitted
    assert "pretransition = _tree_equal_per_lane(lanes, returned_lanes)" in permitted


def test_outer_rollout_is_scalar_and_final_transition_precedes_freeze() -> None:
    """The workflow owns one while and freezes only after atomic terminal commit."""

    rollout = ast.unparse(_function("_make_rollout"))
    assert "jax.lax.while_loop(condition, body, carry)" in rollout
    assert rollout.count("make_parallel_batch_program") == 1
    assert "_attempt_transitions" in rollout
    assert "_updated_carry" in rollout
    assert "jax.vmap" not in rollout


def test_public_lifecycle_delegates_one_jit_to_one_compile_execution_owner() -> None:
    """No host turn loop or second lower/compile path exists in the caller."""

    public = _function("execute_selected_rollout")
    assert len(_calls(public, "jit")) == 1
    assert len(_calls(public, "execute_compiled_rollout")) == 1
    assert not _calls(public, "lower")
    assert not _calls(public, "compile")
    assert not any(isinstance(node, (ast.For, ast.While)) for node in ast.walk(public))


def test_documentation_marks_the_adapter_nonproduction_under_adr_0024() -> None:
    """The prototype cannot be mistaken for a second canonical HSM engine."""

    text = DOC_PATH.read_text()
    assert "ADR 0024" in text
    assert "research-only" in text
    assert "does not qualify" in text
