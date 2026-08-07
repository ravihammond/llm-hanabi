"""Minimal selected-action training ownership."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .config import SemanticProfile

if TYPE_CHECKING:
    from .archive import ArchiveReplaySpine


@dataclass(frozen=True)
class HGroupRuntime:
    """Resolved selected-action implementation and static semantic option."""

    implementation: ArchiveReplaySpine
    semantic_profile: SemanticProfile
    labels: tuple[str, ...] = ("HSM",)
