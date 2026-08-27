"""Differential and adversarial tests for the certified current classifier."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from obl.obl_train.conventions.h_group.history.fixed_point import (
    resolve_mistaken_actions,
)
from obl.obl_train.conventions.h_group.history.interpretation import (
    compile_chronological_knowledge,
    interpret_accepted_actions,
    prepare_current_action,
)
from obl.obl_train.conventions.h_group.rules.clues.licenses import (
    clue_action_license_capacity,
)
from obl.obl_train.conventions.h_group.solver.capacities import selected_runtime_shape
from obl.obl_train.conventions.h_group.solver.plan_compilation import knowledge_frame_id
from obl.obl_train.conventions.h_group.solver.solve import (
    _prepare_action_plan,
    classify_action_plan,
)
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    DecisionKind,
    KnowledgeFrameKind,
    LicenseKind,
    PredicateFormulaKind,
)

_HERE = Path(__file__).resolve().parent
_CANDIDATES = _HERE.parent


def _load(name: str, path: Path):
    """Load an isolated prototype module from its repository path."""

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


candidate = _load("test_final_streaming", _HERE / "streaming_classifier.py")
fixture = _load(
    "test_final_streaming_fixture",
    _CANDIDATES / "integrated-dense-engine" / "trusted_fixture.py",
)
dense_classifier = _load(
    "test_final_streaming_dense_classifier",
    _CANDIDATES / "integrated-dense-engine" / "selected_classifier.py",
)
current_action = _load(
    "test_final_streaming_current_action",
    _CANDIDATES / "integrated-dense-engine" / "current_action.py",
)


def _case(boundary_count: int, action_id: int, *, mcvp_enabled: bool = False):
    """Compile one protected current plan and atomic provenance bundle."""

    replay, lane = fixture.lane_at_boundary(boundary_count)
    index = lane.archive.transition_count.astype(jnp.int16)
    request = replay.selected_evaluation_request(
        lane.archive,
        boundary=index,
        perspective_player=lane.archive.current_player[index],
        mcvp_enabled=mcvp_enabled,
    )
    boundary = replay.prepare(lane.archive, request)
    shape = selected_runtime_shape(5)
    compilation = compile_chronological_knowledge(boundary, request, shape)
    history = interpret_accepted_actions(boundary, compilation, request)
    resolution, _, fixed_fit = resolve_mistaken_actions(request, history, shape)
    prepared = prepare_current_action(
        boundary, compilation, request, history, resolution.disabled_sources
    )
    selected = jnp.asarray(action_id, dtype=jnp.int8)
    compiled = current_action.compile_current_action_with_fit(
        boundary, compilation, request, prepared, selected
    )
    raw_plan = compiled.finalized.plan
    selected_rows = (
        raw_plan.action_licenses.valid
        & (raw_plan.action_licenses.root_boundary == request.target_boundary)
        & (raw_plan.action_licenses.action_id == selected)
    )
    raw_count = jnp.sum(selected_rows, dtype=jnp.int32)
    direct_width = jnp.max(
        jnp.where(
            selected_rows,
            raw_plan.action_licenses.physical_predicate_count,
            0,
        )
    )
    compact, compact_fit = _prepare_action_plan(
        raw_plan,
        root_boundary=request.target_boundary,
        selected_action_id=selected,
        disabled_sources=resolution.disabled_sources,
        license_row_capacity=clue_action_license_capacity(5, 4),
        physical_predicate_width=4,
    )
    frame = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    context = dense_classifier.build_dense_physical_context(compact, frame)
    _, _, _, _, frontier_domains, residual = (
        dense_classifier._frontier_and_residual(context)
    )
    evidence_domains, evidence_card_valid = candidate.evidence_from_boundary(
        boundary
    )
    coordinate = candidate.coordinate_from_boundary(boundary, request, frame)
    provenance = candidate.CurrentWriterProvenance(
        coordinate,
        coordinate,
        coordinate,
        coordinate,
        evidence_domains,
        evidence_card_valid,
        frontier_domains,
        residual,
        raw_plan.sources,
        prepared.history.source_by_transition,
        resolution.disabled_sources,
        prepared.history.source_graph.built_through_boundary,
        context.valid_input,
        history.within_capacity,
        history.within_capacity,
        fixed_fit,
        prepared.source_view.relationships.within_capacity,
        compiled.current_complete_fit,
        compact_fit,
        raw_count,
        direct_width,
    )
    return compact, context, selected, provenance, request


def _classify(plan, context, action, provenance):
    """Invoke the isolated compiled scalar candidate."""

    return candidate.classify_streaming_current_action_jit(
        plan,
        context=context,
        selected_action_id=action,
        provenance=provenance,
    )


def _dense_reference(plan, context, action, provenance):
    """Invoke the independently existing exact dense-fragment classifier."""

    return dense_classifier.classify_dense_action_with_context(
        plan,
        context=context,
        frame_id=provenance.request.frame_id,
        selected_action_id=action,
        capacity_fit=jnp.asarray(True),
    )


def _assert_unsupported(value) -> None:
    """Require the complete fail-closed public result, not a partial mask."""

    assert not bool(value.valid_input)
    assert not bool(value.satisfiable)
    assert not bool(jnp.any(value.universal_rule_violation))
    assert not bool(value.final_follow)
    assert not bool(value.final_violation)
    assert not bool(value.universal_final_violation)
    assert int(value.rectangle_count) == -1
    assert int(value.scan_cost) == -1
    assert int(value.backend_id) == candidate.BACKEND_UNSUPPORTED


def _empty_licenses(table):
    """Return canonical empty rows while preserving fixed capacities."""

    return table.replace(
        count=jnp.int32(0),
        valid=jnp.zeros_like(table.valid),
        positive=jnp.zeros_like(table.positive),
        root_boundary=jnp.full_like(table.root_boundary, -1),
        action_id=jnp.full_like(table.action_id, -1),
        classifier_id=jnp.full_like(table.classifier_id, -1),
        decision_id=jnp.full_like(table.decision_id, -1),
        guard_id=jnp.full_like(table.guard_id, -1),
        source_id=jnp.full_like(table.source_id, -1),
        required_source_count=jnp.zeros_like(table.required_source_count),
        required_source_ids=jnp.full_like(table.required_source_ids, -1),
        physical_predicate_count=jnp.zeros_like(table.physical_predicate_count),
        physical_card_ids=jnp.full_like(table.physical_card_ids, -1),
        physical_identity_masks=jnp.zeros_like(table.physical_identity_masks),
        physical_predicate_set_count=jnp.zeros_like(
            table.physical_predicate_set_count
        ),
        physical_predicate_set_ids=jnp.full_like(
            table.physical_predicate_set_ids, -1
        ),
        physical_predicate_set_expected=jnp.ones_like(
            table.physical_predicate_set_expected
        ),
        formula_id=jnp.full_like(table.formula_id, -1),
        formula_expected=jnp.ones_like(table.formula_expected),
        kind=jnp.zeros_like(table.kind),
    )


def _install_rows(plan, provenance, action, rows):
    """Install compact synthetic rows and update exact count evidence."""

    table = _empty_licenses(plan.action_licenses)
    count = len(rows)
    table = table.replace(
        count=jnp.int32(count), valid=table.valid.at[:count].set(True)
    )
    for index, row in enumerate(rows):
        cards = row.get("cards", ())
        masks = row.get("masks", ())
        set_id = row.get("set", -1)
        replacements = {
            "positive": table.positive.at[index].set(row.get("positive", True)),
            "root_boundary": table.root_boundary.at[index].set(
                provenance.request.target_boundary
            ),
            "action_id": table.action_id.at[index].set(action),
            "classifier_id": table.classifier_id.at[index].set(row["classifier"]),
            "decision_id": table.decision_id.at[index].set(row.get("decision", -1)),
            "guard_id": table.guard_id.at[index].set(row.get("guard", -1)),
            "source_id": table.source_id.at[index].set(row.get("source", -1)),
            "physical_predicate_count": table.physical_predicate_count.at[index].set(
                len(cards)
            ),
            "physical_predicate_set_count": (
                table.physical_predicate_set_count.at[index].set(set_id >= 0)
            ),
            "physical_predicate_set_ids": (
                table.physical_predicate_set_ids.at[index, 0].set(set_id)
            ),
            "formula_id": table.formula_id.at[index].set(row.get("formula", -1)),
            "kind": table.kind.at[index].set(row["kind"]),
        }
        if cards:
            replacements["physical_card_ids"] = table.physical_card_ids.at[
                index, : len(cards)
            ].set(jnp.asarray(cards))
            replacements["physical_identity_masks"] = (
                table.physical_identity_masks.at[index, : len(masks)].set(
                    jnp.asarray(masks, dtype=jnp.uint32)
                )
            )
        table = table.replace(**replacements)
    width = max((len(row.get("cards", ())) for row in rows), default=0)
    proof = provenance._replace(
        selected_raw_count=jnp.int32(count),
        direct_predicate_width=jnp.int32(width),
    )
    return plan.replace(action_licenses=table), proof


def _install_prior_source(plan, provenance):
    """Install or reuse one canonical pre-root clue Source."""

    raw = provenance.raw_sources
    count = int(np.asarray(raw.count))
    mapping = provenance.source_by_transition
    if count == 0:
        raw = raw.replace(
            count=jnp.int32(1),
            valid=raw.valid.at[0].set(True),
            literal=raw.literal.at[0].set(False),
            source_transition_index=raw.source_transition_index.at[0].set(0),
            available_from_boundary=raw.available_from_boundary.at[0].set(1),
            provenance_id=raw.provenance_id.at[0].set(-1),
        )
        mapping = mapping.at[0].set(0)
    disabled = provenance.disabled_sources.at[0].set(False)
    root = provenance.request.target_boundary.astype(jnp.int32)
    transition = raw.source_transition_index.astype(jnp.int32)
    prepared_valid = raw.valid & (
        raw.literal | ((transition >= 0) & (transition < root) & ~disabled)
    )
    prepared = raw.replace(valid=prepared_valid)
    proof = provenance._replace(
        raw_sources=raw,
        source_by_transition=mapping,
        disabled_sources=disabled,
    )
    return plan.replace(sources=prepared), proof, 0


def _balanced_mask(context, axis):
    """Choose exactly 12 low identity bits including one supported value."""

    card = int(np.asarray(context.frontier_cards[axis]))
    domain = int(np.asarray(context.identity_domains[card]))
    supported = [identity for identity in range(25) if domain & (1 << identity)]
    assert supported
    alternatives = [
        identity for identity in range(25) if identity != supported[0]
    ]
    chosen = [supported[0]] + alternatives[:11]
    return np.uint32(sum(1 << identity for identity in chosen))


def _source_rectangle_case(rank, *, balanced):
    """Build one authentic-route current Play with a requested rectangle rank."""

    plan, context, action, proof, _ = _case(1, 4)
    plan, proof, source = _install_prior_source(plan, proof)
    assert bool(np.all(np.asarray(context.frontier_valid)))
    cards = tuple(int(card) for card in np.asarray(context.frontier_cards))
    if balanced:
        masks = tuple(_balanced_mask(context, axis) for axis in range(4))
    else:
        masks = tuple(
            np.uint32(
                int(context.identity_domains[cards[axis]])
                & -int(context.identity_domains[cards[axis]])
            )
            for axis in range(4)
        )
    rows = tuple(
        {
            "classifier": 1,
            "kind": int(LicenseKind.VIOLATION),
            "source": source,
            "cards": cards,
            "masks": masks,
        }
        for _ in range(rank)
    )
    plan, proof = _install_rows(plan, proof, action, rows)
    return plan, context, action, proof


def _install_true_physical_set(plan, context):
    """Install one canonical MATCH set true on a fixed visible card."""

    domains = np.asarray(context.identity_domains)
    card_valid = np.asarray(context.card_valid)
    fixed = [
        card for card in range(card_valid.size)
        if card_valid[card] and int(domains[card]).bit_count() == 1
    ]
    assert fixed
    card = fixed[0]
    mask = np.uint32(domains[card])
    sets = plan.physical_predicate_sets
    sets = sets.replace(
        count=jnp.int32(1),
        valid=jnp.zeros_like(sets.valid).at[0].set(True),
        clause_count=jnp.zeros_like(sets.clause_count).at[0].set(1),
        atom_count=jnp.zeros_like(sets.atom_count).at[0, 0].set(1),
        physical_card_ids=(
            jnp.full_like(sets.physical_card_ids, -1).at[0, 0, 0].set(card)
        ),
        identity_masks=jnp.zeros_like(sets.identity_masks).at[0, 0, 0].set(mask),
        polarity=jnp.zeros_like(sets.polarity),
    )
    return plan.replace(physical_predicate_sets=sets)


@pytest.mark.parametrize("boundary_count,action_id", ((0, 8), (1, 4)))
def test_captured_current_plan_matches_protected_classifier(
    boundary_count: int, action_id: int
) -> None:
    """Differentially preserve the complete current selected observable."""

    plan, context, action, proof, request = _case(boundary_count, action_id)
    expected = classify_action_plan(
        plan,
        frame_id=proof.request.frame_id,
        root_boundary=request.target_boundary,
        selected_action_id=action,
        disabled_sources=proof.disabled_sources,
        license_row_capacity=clue_action_license_capacity(5, 4),
        physical_predicate_width=4,
        knowledge_cache_capacity=0,
    )
    actual = _classify(plan, context, action, proof)
    jax.block_until_ready((expected, actual))
    assert bool(actual.valid_input & actual.satisfiable)
    assert bool(actual.final_follow) == bool(expected[0])
    assert bool(actual.final_violation) == bool(expected[1])


def test_static_mcvp_false_and_true_profiles_are_explicit() -> None:
    """Reject MCVP rows when disabled and retain the enabled scalar row."""

    disabled = _case(0, 8, mcvp_enabled=False)
    enabled = _case(0, 8, mcvp_enabled=True)
    disabled_rows = disabled[0].action_licenses.valid & (
        disabled[0].action_licenses.classifier_id == 6
    )
    enabled_rows = enabled[0].action_licenses.valid & (
        enabled[0].action_licenses.classifier_id == 6
    )
    values = tuple(
        _classify(plan, context, action, proof)
        for plan, context, action, proof, _ in (disabled, enabled)
    )
    jax.block_until_ready(values)
    assert not bool(jnp.any(disabled_rows))
    assert int(jnp.sum(enabled_rows)) == 1
    assert all(bool(value.valid_input) for value in values)
    assert all(int(value.backend_id) == candidate.BACKEND_SCALAR for value in values)


@pytest.mark.parametrize(
    "action,mcvp,classifiers",
    ((8, True, (0, 4, 5, 6)), (4, False, (1, 2, 3)), (0, False, (7, 8))),
)
def test_all_nine_current_classifier_rows_survive_scalar_fold(
    action: int, mcvp: bool, classifiers: tuple[int, ...]
) -> None:
    """Exercise every stable classifier ID through an authentic writer route."""

    plan, context, selected, proof, _ = _case(0, action, mcvp_enabled=mcvp)
    rows = tuple(
        {"classifier": classifier, "kind": int(LicenseKind.FOLLOW)}
        for classifier in classifiers
    )
    plan, proof = _install_rows(plan, proof, selected, rows)
    expected = _dense_reference(plan, context, selected, proof)
    actual = _classify(plan, context, selected, proof)
    jax.block_until_ready((expected, actual))
    assert bool(actual.valid_input)
    assert bool(actual.final_follow) == bool(expected.final_follow)
    assert bool(actual.final_violation) == bool(expected.final_violation)


def test_focused_negative_violation_retraction_preserves_follow() -> None:
    """Subtract the current guarded Focused-Clue row after positive union."""

    plan, context, action, proof, _ = _case(0, 8)
    plan = _install_true_physical_set(plan, context)
    rows = (
        {"classifier": 0, "kind": int(LicenseKind.FOLLOW)},
        {"classifier": 0, "kind": int(LicenseKind.VIOLATION)},
        {
            "classifier": 0,
            "kind": int(LicenseKind.VIOLATION),
            "positive": False,
            "set": 0,
        },
    )
    plan, proof = _install_rows(plan, proof, action, rows)
    expected = _dense_reference(plan, context, action, proof)
    actual = _classify(plan, context, action, proof)
    jax.block_until_ready((expected, actual))
    assert bool(actual.valid_input)
    assert bool(actual.final_follow & ~actual.final_violation)
    assert bool(actual.final_follow) == bool(expected.final_follow)


def test_source_gated_current_play_enables_and_disables_exactly() -> None:
    """Bind one current Play rectangle to the final fixed-point Source cut."""

    plan, context, action, proof = _source_rectangle_case(1, balanced=False)
    enabled = _classify(plan, context, action, proof)
    disabled_mask = proof.disabled_sources.at[0].set(True)
    raw = proof.raw_sources
    prepared = plan.sources.replace(valid=raw.valid & ~disabled_mask)
    cut_plan = plan.replace(sources=prepared)
    cut_proof = proof._replace(disabled_sources=disabled_mask)
    disabled = _classify(cut_plan, context, action, cut_proof)
    jax.block_until_ready((enabled, disabled))
    assert bool(enabled.valid_input & enabled.final_violation)
    assert bool(disabled.valid_input)
    assert not bool(disabled.final_violation)


def test_high_scan_cost_uses_exact_pair_fallback() -> None:
    """Force the provisional pair branch and compare compact dense truth."""

    plan, context, action, proof = _source_rectangle_case(10, balanced=True)
    expected = _dense_reference(plan, context, action, proof)
    actual = _classify(plan, context, action, proof)
    jax.block_until_ready((expected, actual))
    assert int(actual.backend_id) == candidate.BACKEND_PAIR
    assert int(actual.scan_cost) > 320
    assert bool(actual.final_follow) == bool(expected.final_follow)
    assert bool(actual.final_violation) == bool(expected.final_violation)


def test_rank_180_balanced_axis_profile_matches_dense_truth() -> None:
    """Exercise the forced-axis hard envelope before backend deletion choice."""

    plan, context, action, proof = _source_rectangle_case(180, balanced=True)
    expected = _dense_reference(plan, context, action, proof)
    actual = candidate.classify_streaming_axis_only_current_action_jit(
        plan, context=context, selected_action_id=action, provenance=proof
    )
    jax.block_until_ready((expected, actual))
    assert bool(actual.valid_input)
    assert int(actual.backend_id) == candidate.BACKEND_AXIS_STREAM
    assert int(actual.rectangle_count) == 180
    assert int(actual.scan_cost) == 180 * 4 * 12
    assert bool(actual.final_violation) == bool(expected.final_violation)


@pytest.mark.parametrize("semantic_field", ("decision_id", "guard_id"))
def test_decision_and_guard_counterexamples_fail_closed(semantic_field: str) -> None:
    """Reject the reviewer's omitted-Decision/Guard-leaf counterexamples."""

    plan, context, action, proof, _ = _case(0, 8)
    plan, proof = _install_rows(
        plan,
        proof,
        action,
        ({"classifier": 0, "kind": int(LicenseKind.VIOLATION)},),
    )
    table = plan.action_licenses
    if semantic_field == "decision_id":
        branch = jnp.argmax(
            plan.decisions.valid & (plan.decisions.kind == int(DecisionKind.BRANCH))
        )
        table = table.replace(decision_id=table.decision_id.at[0].set(branch))
    else:
        guard = jnp.argmax(plan.guards.valid)
        table = table.replace(guard_id=table.guard_id.at[0].set(guard))
    actual = _classify(plan.replace(action_licenses=table), context, action, proof)
    jax.block_until_ready(actual)
    assert not bool(actual.valid_input)
    assert int(actual.backend_id) == candidate.BACKEND_UNSUPPORTED


@pytest.mark.parametrize("stale_only", (False, True))
def test_formula_rows_are_rejected_instead_of_misclassified(stale_only: bool) -> None:
    """Reject live Formula semantics and stale validity at canonical count zero."""

    plan, context, action, proof, _ = _case(0, 8)
    plan, proof = _install_rows(
        plan,
        proof,
        action,
        ({"classifier": 0, "kind": int(LicenseKind.FOLLOW)},),
    )
    formulas = plan.predicate_formulas.replace(
        count=jnp.int32(0 if stale_only else 1),
        valid=plan.predicate_formulas.valid.at[0].set(True),
        kind=plan.predicate_formulas.kind.at[0].set(
            int(PredicateFormulaKind.SOURCE_ACTIVE)
        ),
        source_id=plan.predicate_formulas.source_id.at[0].set(0),
    )
    if not stale_only:
        licenses = plan.action_licenses.replace(
            formula_id=plan.action_licenses.formula_id.at[0].set(0)
        )
        plan = plan.replace(action_licenses=licenses)
    actual = _classify(
        plan.replace(predicate_formulas=formulas), context, action, proof
    )
    jax.block_until_ready(actual)
    assert not bool(actual.valid_input)
    assert not bool(actual.final_follow)


def test_out_of_range_fast_source_fails_closed() -> None:
    """Reject rather than silently disable an out-of-range current Source."""

    plan, context, action, proof = _source_rectangle_case(1, balanced=False)
    rows = plan.action_licenses.replace(
        source_id=plan.action_licenses.source_id.at[0].set(plan.sources.valid.size)
    )
    actual = _classify(plan.replace(action_licenses=rows), context, action, proof)
    jax.block_until_ready(actual)
    assert not bool(actual.valid_input)
    assert not bool(actual.final_violation)


@pytest.mark.parametrize(
    "mutation", ("base", "frame", "observer", "prepared_source", "capacity")
)
def test_atomic_request_and_provenance_counterexamples_fail_closed(
    mutation: str,
) -> None:
    """Reject cross-request reuse, forged base, stale Source, and false fit."""

    plan, context, action, proof = _source_rectangle_case(1, balanced=False)
    if mutation == "base":
        context = context._replace(
            base_words=context.base_words.at[0].set(
                context.base_words[0] ^ jnp.uint32(1)
            )
        )
    elif mutation == "frame":
        context = context._replace(frame_id=context.frame_id + 1)
    elif mutation == "observer":
        coordinate = proof.context_stage._replace(
            perspective_player=(proof.context_stage.perspective_player + 1) % 5
        )
        proof = proof._replace(context_stage=coordinate)
    elif mutation == "prepared_source":
        sources = plan.sources.replace(valid=plan.sources.valid.at[0].set(False))
        plan = plan.replace(sources=sources)
    else:
        proof = proof._replace(compaction_exact=jnp.asarray(False))
    actual = _classify(plan, context, action, proof)
    jax.block_until_ready(actual)
    assert not bool(actual.valid_input)
    assert int(actual.backend_id) == candidate.BACKEND_UNSUPPORTED


def test_rank_181_overflow_fails_closed_without_truncating() -> None:
    """Reject the first rectangle rank outside the current-writer bound."""

    plan, context, action, proof = _source_rectangle_case(181, balanced=False)
    actual = _classify(plan, context, action, proof)
    jax.block_until_ready(actual)
    assert not bool(actual.valid_input)
    assert not bool(actual.final_violation)


def test_bucketed_batch_compacts_scalar_axis_pair_and_invalid_lanes() -> None:
    """Scatter mixed device buckets back to their exact original lane IDs."""

    scalar = _case(0, 0)[:4]
    axis = _source_rectangle_case(1, balanced=False)
    pair = _source_rectangle_case(10, balanced=True)
    invalid = list(_case(0, 0)[:4])
    invalid[3] = invalid[3]._replace(compaction_exact=jnp.asarray(False))
    lanes = (scalar, pair, tuple(invalid), axis)
    plans = jax.tree.map(
        lambda *values: jnp.stack(values), *(lane[0] for lane in lanes)
    )
    contexts = jax.tree.map(
        lambda *values: jnp.stack(values), *(lane[1] for lane in lanes)
    )
    actions = jnp.stack(tuple(lane[2] for lane in lanes))
    proofs = jax.tree.map(
        lambda *values: jnp.stack(values), *(lane[3] for lane in lanes)
    )
    actual = candidate.classify_streaming_batch_jit(plans, contexts, actions, proofs)
    expected = tuple(_classify(*lane) for lane in lanes)
    jax.block_until_ready((actual, expected))
    for index, value in enumerate(expected):
        assert bool(actual.valid_input[index]) == bool(value.valid_input)
        assert bool(actual.final_follow[index]) == bool(value.final_follow)
        assert bool(actual.final_violation[index]) == bool(value.final_violation)
        assert int(actual.backend_id[index]) == int(value.backend_id)


@pytest.mark.parametrize(
    "field", ("derived_frontier_domains", "derived_residual_copy_counts")
)
def test_derived_copy_geometry_contradictions_fail_closed(field: str) -> None:
    """Reject contradictory frontier masks or exact deck-copy residuals."""

    plan, context, action, proof, _ = _case(0, 0)
    value = getattr(proof, field)
    mutated = value.at[0].set(value[0] + jnp.asarray(1, dtype=value.dtype))
    actual = _classify(plan, context, action, proof._replace(**{field: mutated}))
    jax.block_until_ready(actual)
    _assert_unsupported(actual)


def test_pair_chunk_padding_does_not_scatter_into_lane_zero() -> None:
    """Drop the odd pair chunk's padded ID instead of overwriting lane zero."""

    scalar = _case(0, 0)[:4]
    pair = _source_rectangle_case(10, balanced=True)
    lanes = (scalar, pair)
    plans = jax.tree.map(lambda *xs: jnp.stack(xs), *(lane[0] for lane in lanes))
    contexts = jax.tree.map(lambda *xs: jnp.stack(xs), *(lane[1] for lane in lanes))
    actions = jnp.stack(tuple(lane[2] for lane in lanes))
    proofs = jax.tree.map(lambda *xs: jnp.stack(xs), *(lane[3] for lane in lanes))
    actual = candidate.classify_streaming_batch_jit(plans, contexts, actions, proofs)
    expected_scalar = _classify(*scalar)
    expected_pair = _classify(*pair)
    jax.block_until_ready((actual, expected_scalar, expected_pair))
    assert bool(expected_pair.valid_input)
    assert int(expected_pair.backend_id) == candidate.BACKEND_PAIR
    for field in actual._fields:
        np.testing.assert_array_equal(
            np.asarray(getattr(actual, field)[0]),
            np.asarray(getattr(expected_scalar, field)),
        )
    assert int(actual.backend_id[1]) == candidate.BACKEND_PAIR
    assert bool(actual.final_violation[1]) == bool(expected_pair.final_violation)


def test_unsupported_scalar_and_batch_lanes_are_all_false() -> None:
    """Keep every semantic bit false and backend -1 in both public APIs."""

    lane = list(_case(0, 0)[:4])
    lane[3] = lane[3]._replace(compaction_exact=jnp.asarray(False))
    invalid = tuple(lane)
    scalar = _classify(*invalid)
    plans = jax.tree.map(lambda value: value[None], invalid[0])
    contexts = jax.tree.map(lambda value: value[None], invalid[1])
    actions = invalid[2][None]
    proofs = jax.tree.map(lambda value: value[None], invalid[3])
    batch = candidate.classify_streaming_batch_jit(plans, contexts, actions, proofs)
    jax.block_until_ready((scalar, batch))
    _assert_unsupported(scalar)
    _assert_unsupported(jax.tree.map(lambda value: value[0], batch))
