"""Read-only census of captured accepted-history plans for the prototype."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp


_HERE = Path(__file__).resolve().parent
_INTEGRATED = _HERE.parent / "integrated-dense-engine"


def _load_fixture():
    """Load the isolated trusted fixture without packaging prototype code."""

    path = _INTEGRATED / "trusted_fixture.py"
    spec = importlib.util.spec_from_file_location("historical_factorized_fixture", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _count_by(values, valid):
    """Return stable string-keyed counts for one valid-gated integer column."""

    selected = jax.device_get(values[valid]).tolist()
    return {str(key): selected.count(key) for key in sorted(set(selected))}


def census_boundary(boundary_count: int) -> dict[str, object]:
    """Capture table and Action-License counts for one trusted seed-0 prefix."""

    fixture = _load_fixture()
    _, request, _, _, history = fixture.prepared_history(boundary_count, seed=0)
    plan = history.plan
    licenses = plan.action_licenses
    valid = licenses.valid
    sources = plan.sources
    interpretations = plan.focused_interpretations
    outputs = plan.output_contributions
    return {
        "boundary": boundary_count,
        "observer": int(request.perspective_player),
        "target_boundary": int(request.target_boundary),
        "actions": jax.device_get(
            history.historical_roots.action_id[history.historical_roots.valid]
        ).tolist(),
        "table_counts": {
            name: int(getattr(plan, name).count)
            for name in (
                "action_licenses",
                "physical_predicate_sets",
                "focused_interpretations",
                "output_contributions",
                "sources",
            )
        },
        "table_capacities": {
            name: int(getattr(plan, name).valid.size)
            for name in (
                "action_licenses",
                "physical_predicate_sets",
                "focused_interpretations",
                "output_contributions",
                "sources",
            )
        },
        "license_classifier": _count_by(licenses.classifier_id, valid),
        "license_kind": _count_by(licenses.kind, valid),
        "license_polarity": _count_by(licenses.positive.astype(jnp.int8), valid),
        "license_source_rows": int(jnp.sum(valid & (licenses.source_id >= 0))),
        "source_count": int(jnp.sum(sources.valid)),
        "interpretation_meaning": _count_by(
            interpretations.meaning, interpretations.valid
        ),
        "interpretation_source_rows": int(
            jnp.sum(interpretations.valid & (interpretations.source_id >= 0))
        ),
        "output_set_rows": int(
            jnp.sum(outputs.valid & (outputs.physical_predicate_set_count > 0))
        ),
        "raw_history_fit": bool(history.within_capacity),
    }


def main() -> None:
    """Print the three required captured-plan censuses as JSON."""

    print(json.dumps([census_boundary(value) for value in (3, 18, 51)], indent=2))


if __name__ == "__main__":
    main()
