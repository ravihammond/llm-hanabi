"""Authority-neutral production H-Group Semantic Model contract."""

from .api import (
    HSMImplementation,
    admit_grounded_repair,
    evaluate_hsm,
    initialize_archive,
    record_transition,
)
from .archive import (
    ArchiveReplaySpine,
    CardZone,
    HSMArchiveState,
    ReplayBoundaryRef,
    ReplayBoundaryState,
)
from .config import SemanticProfile, semantic_profile_from_config
from .contract import (
    BoundaryZeroGame,
    CanonicalTransition,
    GroundedRepair,
    HSMEvaluationRequest,
    HSMResult,
)
from .scenarios import (
    CanonicalTransitionSequence,
    ChronologicalScenario,
    assert_hsm_results_equal,
    make_transition_sequence,
    run_scenario,
)

__all__ = [
    "BoundaryZeroGame",
    "ArchiveReplaySpine",
    "CardZone",
    "CanonicalTransition",
    "CanonicalTransitionSequence",
    "ChronologicalScenario",
    "GroundedRepair",
    "HSMEvaluationRequest",
    "HSMImplementation",
    "HSMArchiveState",
    "HSMResult",
    "SemanticProfile",
    "ReplayBoundaryRef",
    "ReplayBoundaryState",
    "admit_grounded_repair",
    "assert_hsm_results_equal",
    "evaluate_hsm",
    "initialize_archive",
    "make_transition_sequence",
    "record_transition",
    "run_scenario",
    "semantic_profile_from_config",
]
