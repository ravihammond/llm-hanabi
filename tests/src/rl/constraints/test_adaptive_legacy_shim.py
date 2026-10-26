from __future__ import annotations



from rl.constraints import adaptive as canonical_adaptive
from rl.conventions import adaptive as legacy_adaptive


def test_legacy_adaptive_convention_module_reexports_constraint_helpers() -> None:
    """Check legacy adaptive convention module reexports constraint helpers."""

    # Compare each legacy export with its canonical controller object.
    assert legacy_adaptive.update_controller_state is canonical_adaptive.update_controller_state
    assert (
        legacy_adaptive.compute_decision_constraint_metrics
        is canonical_adaptive.compute_decision_constraint_metrics
    )
