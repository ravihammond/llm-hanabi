"""Evaluate one authority-legal action for selected-action training.

This workflow projects the replay-owned prepared boundary through the shared
exact semantic engine and returns only Follow/Violation. It owns neither
authority normalization nor profiler catalogue retention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from .config import mcvp_enabled_from_config, validate_h_group_training_config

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

    @classmethod
    def from_config(cls, config: Any) -> HGroupRuntime:
        """Resolve selected-action training from its owned configuration.

        Args:
            config: Mapping-like canonical H-Group training configuration.

        Returns:
            The selected-action training integration.

        Raises:
            ValueError: If the selected route is not ``h-group``, a legacy flat
                convention field is present, or ``HSM_ENABLE_MCVP`` is not a
                Boolean.
        """

        validate_h_group_training_config(config)
        return cls(mcvp_enabled=mcvp_enabled_from_config(config))

    def wrap_environment(self, environment: MultiAgentEnv) -> HGroupWrapper:
        """Wrap an environment with selected-action H-Group training."""

        from .wrapper import HGroupWrapper

        return HGroupWrapper(environment, mcvp_enabled=self.mcvp_enabled)
