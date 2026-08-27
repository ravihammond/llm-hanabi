"""Synthetic current and historical backend envelopes for the benchmark."""

from __future__ import annotations

from typing import Any


def _empty_licenses(table, jnp):
    """Return canonical empty action-license rows at the existing capacity."""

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


def _widths(rank: int, scan_cost: int) -> tuple[tuple[int, ...], ...]:
    """Allocate an exact scan cost across nonempty four-axis rectangles."""

    if rank < 1 or not rank * 4 <= scan_cost <= rank * 48:
        raise ValueError("requested current/historical scan cost is infeasible")
    remaining = scan_cost - rank * 4
    widths = [[1, 1, 1, 1] for _ in range(rank)]
    for row in widths:
        for axis in range(4):
            extra = min(11, remaining)
            row[axis] += extra
            remaining -= extra
    if remaining:
        raise ValueError("scan-cost allocation was incomplete")
    return tuple(tuple(row) for row in widths)


def _mask(domain: int, width: int) -> int:
    """Build one width-bit mask containing a context-supported identity."""

    supported = [identity for identity in range(25) if domain & (1 << identity)]
    if not supported:
        raise ValueError("frontier domain has no supported identity")
    chosen = [supported[0]]
    chosen.extend(
        identity for identity in range(25) if identity != supported[0]
    )
    return sum(1 << identity for identity in chosen[:width])


def _install_current_rows(
    plan, context, root_boundary, action, rank, scan_cost, modules
):
    """Install exact nonconstant physical rows with a requested scan cost."""

    jnp, np = modules["jnp"], modules["np"]
    from obl.obl_train.conventions.h_group.solver.vocabulary import LicenseKind

    table = _empty_licenses(plan.action_licenses, jnp)
    if rank > table.valid.size:
        raise ValueError("synthetic current rank exceeds license table capacity")
    table = table.replace(
        count=jnp.int32(rank), valid=table.valid.at[:rank].set(True)
    )
    cards = tuple(int(value) for value in np.asarray(context.frontier_cards))
    if not bool(np.all(np.asarray(context.frontier_valid))):
        raise ValueError("synthetic current envelope needs four live frontier cards")
    domains = tuple(int(context.identity_domains[card]) for card in cards)
    for index, axis_widths in enumerate(_widths(rank, scan_cost)):
        masks = tuple(
            _mask(domains[axis], axis_widths[axis]) for axis in range(4)
        )
        table = table.replace(
            positive=table.positive.at[index].set(True),
            root_boundary=table.root_boundary.at[index].set(root_boundary),
            action_id=table.action_id.at[index].set(action),
            classifier_id=table.classifier_id.at[index].set(1),
            physical_predicate_count=table.physical_predicate_count.at[index].set(4),
            physical_card_ids=table.physical_card_ids.at[index, :4].set(
                jnp.asarray(cards, dtype=table.physical_card_ids.dtype)
            ),
            physical_identity_masks=table.physical_identity_masks.at[index, :4].set(
                jnp.asarray(masks, dtype=jnp.uint32)
            ),
            kind=table.kind.at[index].set(int(LicenseKind.VIOLATION)),
        )
    return plan.replace(action_licenses=table)


def _current_case(name: str) -> tuple[int, int, bool]:
    """Return rank, exact scan cost, and expected validity for one case."""

    values = {
        "current_scalar_empty": (0, 0, True),
        "current_scan_319": (7, 319, True),
        "current_scan_320": (7, 320, True),
        "current_scan_321": (7, 321, True),
        "current_pair_balanced": (10, 480, True),
        "current_rank_180": (180, 8_640, True),
        "current_rank_181_invalid": (181, 8_688, False),
    }
    return values[name]


def _invalid_fold_certificate(value, np):
    """Check rank-overflow output against literal fail-closed semantics."""

    observed = {
        "valid_input": bool(value.valid_input),
        "satisfiable": bool(value.satisfiable),
        "universal_rule_violation_all_false": not bool(
            np.any(np.asarray(value.universal_rule_violation))
        ),
        "final_follow": bool(value.final_follow),
        "final_violation": bool(value.final_violation),
        "universal_final_violation": bool(value.universal_final_violation),
        "rectangle_count": int(value.rectangle_count),
        "scan_cost": int(value.scan_cost),
        "backend_id": int(value.backend_id),
    }
    expected = {
        "valid_input": False,
        "satisfiable": False,
        "universal_rule_violation_all_false": True,
        "final_follow": False,
        "final_violation": False,
        "universal_final_violation": False,
        "rectangle_count": -1,
        "scan_cost": -1,
        "backend_id": -1,
    }
    return {
        "expected": expected,
        "fixture_observed": observed,
        "matches": observed == expected,
        "expected_values_are_literal_not_candidate_generated": True,
    }


def build_current(selected_roles, profile, names, modules, sync):
    """Build private current-fold inputs from the authentic B3 finalist context."""

    if not names:
        return {}
    integrated = modules["integrated"]
    jnp = modules["jnp"]
    base = selected_roles["b3"]
    lane, action, state = base["lane"], base["action"], base["incoming_state"]
    request, boundary = integrated._request_and_boundary(
        lane, mcvp_enabled=profile == "on"
    )
    semantics = sync(integrated._prepare_semantics(boundary, request, state))
    _, compact, compact_fit = integrated._compile_current(
        boundary, request, semantics, action
    )
    frame = integrated.knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        integrated.KnowledgeFrameKind.ONTIC,
    )
    if not bool(compact_fit):
        raise ValueError("authentic compact current plan did not fit")
    result = {}
    for name in names:
        rank, scan_cost, expected_valid = _current_case(name)
        plan = (
            compact.replace(
                action_licenses=_empty_licenses(compact.action_licenses, jnp)
            )
            if rank == 0
            else _install_current_rows(
                compact,
                semantics.context,
                request.target_boundary,
                action,
                rank,
                scan_cost,
                modules,
            )
        )
        value = sync(
            integrated._classify_current(
                plan, semantics.context, frame, action, jnp.asarray(True)
            )
        )
        expected_backend = (
            -1
            if not expected_valid
            else (
                integrated.final_streaming.BACKEND_SCALAR
                if rank == 0
                else
                integrated.final_streaming.BACKEND_AXIS_STREAM
                if scan_cost <= integrated.final_streaming._AXIS_SCAN_COST_LIMIT
                else integrated.final_streaming.BACKEND_PAIR
            )
        )
        observed = (
            int(value.rectangle_count),
            int(value.scan_cost),
            int(value.backend_id),
        )
        expected = (
            rank if expected_valid else -1,
            scan_cost if expected_valid else -1,
            expected_backend,
        )
        if bool(value.valid_input) != expected_valid or observed != expected:
            raise ValueError(f"current envelope {name} did not realize {expected}")
        invalid_certificate = (
            _invalid_fold_certificate(value, modules["np"])
            if not expected_valid
            else None
        )
        if invalid_certificate is not None and not invalid_certificate["matches"]:
            raise ValueError("rank181 literal fail-closed semantics changed")
        result[name] = {
            "plan": plan,
            "context": semantics.context,
            "frame_id": frame,
            "action": action,
            "plan_complete": jnp.asarray(True),
            "expected_fold": value,
            "literal_invalid_fold_certificate": invalid_certificate,
            "workload": {
                "synthetic": True,
                "reachable_selected_turn_claim": False,
                "rank": rank,
                "requested_scan_cost": scan_cost,
                "expected_valid": expected_valid,
                "expected_backend_id": int(expected_backend),
            },
        }
    return result


def _pack_base(factorized, jnp, np):
    """Build the canonical nonempty packed base used by synthetic histories."""

    base = np.zeros((factorized.ASSIGNMENT_COUNT,), dtype=bool)
    base[:4096] = True
    return factorized.dense_mask.pack_words(jnp.asarray(base))


def _empty_history(factorized, jnp, np):
    """Build one certificate-valid fixed-capacity synthetic history."""

    roots = np.arange(factorized.ROOT_CAPACITY) < 1
    return factorized.FactorizedHistory(
        _pack_base(factorized, jnp, np),
        jnp.zeros((72, 42), dtype=jnp.bool_),
        jnp.zeros((72, 42, 4), dtype=jnp.uint32),
        jnp.zeros((72, 9), dtype=jnp.bool_),
        jnp.full((72,), -1, dtype=jnp.int32),
        jnp.zeros((72,), dtype=jnp.bool_),
        jnp.zeros((72,), dtype=jnp.bool_),
        jnp.zeros((72,), dtype=jnp.int16),
        jnp.zeros((72,), dtype=jnp.int16),
        jnp.zeros((72,), dtype=jnp.int32),
        jnp.asarray(roots),
        jnp.zeros((72,), dtype=jnp.bool_),
        jnp.arange(72, dtype=jnp.int16),
        jnp.full((72,), -1, dtype=jnp.int32),
        jnp.ones((72,), dtype=jnp.bool_),
        jnp.zeros((1, 72), dtype=jnp.bool_),
        jnp.asarray(True),
        jnp.asarray(True),
        jnp.asarray(True),
        jnp.asarray(True),
    )


def _historical_case(name: str) -> tuple[int, int, str]:
    """Return rank, scan cost, and selected candidate backend mode."""

    if name.startswith("historical_pair_rank_"):
        rank = int(name.rsplit("_", 1)[1])
        return rank, rank * 48, "pair_only"
    scan = int(name.rsplit("_", 1)[1])
    return 42, scan, "hybrid"


def _history_with_rows(base, rank, scan_cost, modules):
    """Install one live root with exact rank and axis scan cost."""

    jnp, np = modules["jnp"], modules["np"]
    valid = np.zeros((72, 42), dtype=bool)
    masks = np.zeros((72, 42, 4), dtype=np.uint32)
    valid[0, :rank] = True
    for index, axis_widths in enumerate(_widths(rank, scan_cost)):
        masks[0, index] = np.asarray(
            [(1 << width) - 1 for width in axis_widths], dtype=np.uint32
        )
    return base._replace(
        descriptor_valid=jnp.asarray(valid),
        descriptor_axis_masks=jnp.asarray(masks),
    )


def build_historical(names, modules, sync):
    """Build scan-threshold and forced-pair rank-bucket historical envelopes."""

    if not names:
        return {}
    integrated = modules["integrated"]
    factorized = integrated.factorized
    streaming = integrated.historical_streaming
    base = _empty_history(factorized, modules["jnp"], modules["np"])
    result = {}
    for name in names:
        rank, scan_cost, mode = _historical_case(name)
        value = _history_with_rows(base, rank, scan_cost, modules)
        compiled = sync(
            streaming.compile_streaming_history_pair(value)
            if mode == "pair_only"
            else streaming.compile_streaming_history(value)
        )
        axis_expected = mode == "hybrid" and scan_cost <= streaming.AXIS_SCAN_COST_LIMIT
        if bool(compiled.axis_backend_selected[0]) != axis_expected:
            raise ValueError(f"historical envelope {name} route mismatch")
        result[name] = {
            "history": value,
            "backend_mode": mode,
            "expected_compilation": compiled,
            "workload": {
                "synthetic": True,
                "reachable_selected_turn_claim": False,
                "rank": rank,
                "requested_scan_cost": scan_cost,
                "axis_backend_expected": axis_expected,
            },
        }
    return result
