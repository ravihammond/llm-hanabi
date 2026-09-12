# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check H-group actions and keep convention state between turns.

Use HSM to check which actions follow or violate the conventions and to update
convention state after a turn. Use HGroupRuntime to run those same checks for
the games in a training batch.
"""

from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import semantic_model
from obl.obl_train.conventions.h_group import training

# Preserve the existing import surface for callers.
HSM = semantic_model.HSM
HGroupRuntime = training.HGroupRuntime
HGroupTrainingState = training.HGroupTrainingState
HSMClassification = hsm_types.HSMClassification
HSMState = hsm_types.HSMState
HSMUpdate = hsm_types.HSMUpdate

__all__ = [
    "HGroupRuntime",
    "HGroupTrainingState",
    "HSM",
    "HSMClassification",
    "HSMState",
    "HSMUpdate",
]
