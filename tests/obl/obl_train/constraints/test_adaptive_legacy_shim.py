from __future__ import annotations

import sys
from pathlib import Path

TRAIN_SRC = Path(__file__).resolve().parents[4] / "src" / "obl" / "obl_train"
if str(TRAIN_SRC) not in sys.path:
    sys.path.insert(0, str(TRAIN_SRC))

from constraints import adaptive as canonical_adaptive
from conventions import adaptive as legacy_adaptive


def test_legacy_adaptive_convention_module_reexports_constraint_helpers() -> None:
    assert legacy_adaptive.update_controller_state is canonical_adaptive.update_controller_state
    assert (
        legacy_adaptive.compute_decision_constraint_metrics
        is canonical_adaptive.compute_decision_constraint_metrics
    )
