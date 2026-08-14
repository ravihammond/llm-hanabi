"""Evaluate one authority-legal action for selected-action training.

This workflow projects the replay-owned prepared boundary through the shared
exact semantic engine and returns only Follow/Violation. It owns neither
authority normalization nor profiler catalogue retention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jaxmarl.environments.multi_agent_env import MultiAgentEnv

    from .wrapper import HGroupWrapper


@dataclass(frozen=True)
class HGroupRuntime:
    """The resolved selected-action training integration.

    Replay and semantic composition remain private so the package-root
    training contract cannot expose the command-only profiler projection.

    Attributes:
        mcvp_enabled: Whether the static Minimum Clue Value Principle is enabled.
        labels: Convention labels published to the training configuration.
    """

    mcvp_enabled: bool = False
    labels: tuple[str, ...] = ("HSM",)

    def wrap_environment(self, environment: MultiAgentEnv) -> HGroupWrapper:
        """Wrap an environment with selected-action H-Group training."""

        from .wrapper import HGroupWrapper

        return HGroupWrapper(environment, mcvp_enabled=self.mcvp_enabled)
