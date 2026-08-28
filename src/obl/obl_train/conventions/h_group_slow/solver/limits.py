"""Fixed capacities owned by exact physical and semantic solving."""

from __future__ import annotations

from ..replay.limits import MAX_HAND_SIZE, MAX_PLAYERS

MAX_PHYSICAL_PREDICATE_CLAUSES = MAX_PLAYERS
MAX_PHYSICAL_PREDICATE_ATOMS = (MAX_PLAYERS - 1) * MAX_HAND_SIZE
MAX_DECISION_DIAGNOSTIC_ROWS = 1474
