"""Minimal selected-action training ownership."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jaxmarl.environments.multi_agent_env import MultiAgentEnv

    from .archive import ArchiveReplaySpine
    from .wrapper import HGroupWrapper


@dataclass(frozen=True)
class HGroupRuntime:
    """The resolved selected-action training integration.

    The concrete replay-and-solve owner remains private so the package-root
    training contract cannot expose the command-only profiler projection.

    Attributes:
        labels: Convention labels published to the training configuration.
    """

    _implementation: ArchiveReplaySpine
    labels: tuple[str, ...] = ("HSM",)

    def wrap_environment(self, environment: MultiAgentEnv) -> HGroupWrapper:
        """Wrap an environment with selected-action H-Group training."""

        from .wrapper import HGroupWrapper

        return HGroupWrapper(environment, implementation=self._implementation)
