from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from obl.obl_train.checkpoint_storage import load_model_parameters

OBL_TRAIN_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class GreedyAction:
    """One greedy eval-time policy decision."""

    action_index: int
    action_label: str
    hidden_state: Any


@dataclass
class EvalInferencePolicy:
    """Stable internal seam for trained-model eval inference."""

    config: dict[str, Any]
    env: Any
    agent: Any
    params: Any
    checkpoint_path: Path

    def initial_hidden_state(self, *, batch_size: int = 1) -> Any:
        """Return the eval policy hidden state for a new game or actor batch.

        Args:
            batch_size: Number of policy lanes in the initial recurrent state.

        Returns:
            Initial recurrent carry with the saved architecture and requested batch size.
        """

        # Use the saved recurrent type, layer count, and width for the requested policy batch.
        return self.agent.initialize_hidden_state(
            self.config["RNN"],
            self.config["NUM_RNN_LAYERS"],
            batch_size,
            self.config["LAYER_WIDTH"],
        )

    def greedy_action(
        self,
        *,
        observation: Any,
        legal_actions: Any,
        hidden_state: Any,
        done: bool = False,
        rng: jax.Array | None = None,
    ) -> GreedyAction:
        """Select one greedy action through the repository eval policy path.

        Args:
            observation: Current policy observation for the selected agent.
            legal_actions: Current canonical legal-action mask.
            hidden_state: Policy recurrent carry from the preceding observation.
            done: Whether this observation starts after a completed episode.
            rng: Runtime key supplied to the policy or environment step.

        Returns:
            Greedy action ID, environment label, and updated recurrent carry.
        """

        # Supply the default key only when absent, then return the chosen action and next recurrent carry.
        if rng is None:
            rng = jax.random.PRNGKey(0)
        next_hidden_state, action = self.agent.act(
            self.params,
            jnp.asarray(observation),
            jnp.asarray([done]),
            jnp.asarray(legal_actions),
            hidden_state,
            rng,
        )
        action_index = int(np.asarray(action).reshape(-1)[0])
        return GreedyAction(
            action_index=action_index,
            action_label=self.encode_action(action_index),
            hidden_state=next_hidden_state,
        )

    def encode_action(self, action_index: int) -> str:
        """Return the environment action encoding for one action index.

        Args:
            action_index: Canonical action ID selected by evaluation.

        Returns:
            Environment action label, or the numeric action rendered as text.
        """

        # Use the environment encoding when present and fall back to the numeric action.
        action_encoding = getattr(self.env, "action_encoding", None)
        if isinstance(action_encoding, dict):
            return str(action_encoding.get(action_index, action_index))
        return str(action_index)

    def canonical_action_label(self, action_index: int) -> str:
        """Return the live bot protocol label for one eval action index.

        Args:
            action_index: Canonical action ID selected by evaluation.

        Returns:
            Canonical live-protocol label for the discard, play, clue, or no-op.
        """

        # Check no-op and card actions before decoding color and rank clues.
        hand_size = int(self.env.hand_size)
        action_count = int(self.env.action_space(self.env.agents[0]).n)
        if action_index == action_count - 1:
            return "noop"
        if action_index < hand_size:
            return f"discard_slot_{action_index}"
        if action_index < 2 * hand_size:
            return f"play_slot_{action_index - hand_size}"

        color_count = int(self.env.num_colors)
        clue_index = action_index - (2 * hand_size)
        if clue_index < color_count:
            return f"clue_color_{clue_index}"
        return f"clue_rank_{clue_index - color_count}"


def load_eval_inference_policy(
    checkpoint_dir: str | Path,
    *,
    config_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    model_seed: int = 0,
) -> EvalInferencePolicy:
    """Load a trained policy from a checkpoint folder for headless inference.

    Args:
        checkpoint_dir: Folder containing saved policy parameters and configuration.
        config_path: Optional explicit YAML configuration path.
        checkpoint_path: Optional explicit safetensors checkpoint path.
        model_seed: Model Seed used to select a checkpoint filename.

    Returns:
        Loaded policy, environment, configuration, and selected checkpoint path.
    """

    # Resolve configuration and checkpoint selection before rebuilding the environment and policy wrapper.
    _ensure_obl_train_on_path()
    import jaxmarl
    from agent import Agent

    model_dir = Path(checkpoint_dir).expanduser().resolve()
    config = load_saved_config(model_dir, config_path=config_path)
    config["GREEDY_EVAL"] = True
    _apply_eval_derived_flags(config)
    resolved_checkpoint_path = resolve_checkpoint_path(
        model_dir,
        checkpoint_path=checkpoint_path,
        model_seed=model_seed,
    )
    params = load_model_parameters(resolved_checkpoint_path)
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    agent = Agent(config, env)
    return EvalInferencePolicy(
        config=config,
        env=env,
        agent=agent,
        params=params,
        checkpoint_path=resolved_checkpoint_path,
    )


def load_saved_config(
    checkpoint_dir: Path,
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load the saved eval/train config from a model checkpoint folder.

    Args:
        checkpoint_dir: Folder containing saved policy parameters and configuration.
        config_path: Optional explicit YAML configuration path.

    Returns:
        Saved configuration mapping with the checkpoint-folder default applied.
    """

    # Prefer an explicit file, otherwise try the established sidecar names in order.
    if config_path is not None:
        path = Path(config_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Saved config file does not exist: {path}")
        return _read_saved_config(path, checkpoint_dir)

    for filename in ("config.yaml", "pipeline_config.yaml"):
        path = checkpoint_dir / filename
        if path.exists():
            return _read_saved_config(path, checkpoint_dir)
    raise FileNotFoundError(
        f"Checkpoint folder must contain config.yaml or pipeline_config.yaml: "
        f"{checkpoint_dir}"
    )


def _read_saved_config(path: Path, checkpoint_dir: Path) -> dict[str, Any]:
    """Read a saved mapping and retain its checkpoint-folder default.

    Args:
        path: Configuration file to read.
        checkpoint_dir: Folder containing saved policy parameters and configuration.
    """

    # Reject non-mapping YAML before adding the existing actor-checkpoint location.
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Saved config must be a mapping: {path}")
    config = dict(data)
    config.setdefault("ACTOR_CRITIC_FOLDER", str(checkpoint_dir))
    return config


def resolve_checkpoint_path(
    checkpoint_dir: Path,
    *,
    checkpoint_path: str | Path | None = None,
    model_seed: int = 0,
) -> Path:
    """Resolve the concrete safetensors checkpoint used for inference.

    Args:
        checkpoint_dir: Folder containing saved policy parameters and configuration.
        checkpoint_path: Optional explicit safetensors checkpoint path.
        model_seed: Model Seed used to select a checkpoint filename.

    Returns:
        Existing explicit checkpoint or unique checkpoint for the requested Model Seed.
    """

    # Preserve explicit-path precedence and the existing missing or ambiguous seed diagnostics.
    if checkpoint_path is not None:
        path = Path(checkpoint_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint file does not exist: {path}")
        return path

    checkpoints = sorted(checkpoint_dir.glob("*.safetensors"))
    if not checkpoints:
        raise FileNotFoundError(
            f"Checkpoint folder contains no .safetensors files: {checkpoint_dir}"
        )
    matching = [
        checkpoint
        for checkpoint in checkpoints
        if _checkpoint_matches_model_seed(checkpoint, model_seed)
    ]
    if len(matching) == 1:
        return matching[0]
    if len(matching) > 1:
        names = ", ".join(checkpoint.name for checkpoint in matching)
        raise ValueError(f"Multiple checkpoints match Model Seed {model_seed}: {names}")
    available = ", ".join(checkpoint.name for checkpoint in checkpoints)
    raise FileNotFoundError(
        f"No checkpoint matches Model Seed {model_seed}. Available: {available}"
    )


def _checkpoint_matches_model_seed(checkpoint: Path, model_seed: int) -> bool:
    """Return whether a checkpoint stem names the requested model seed.

    Args:
        checkpoint: Checkpoint path whose filename is matched against the Model Seed.
        model_seed: Model Seed used to select a checkpoint filename.
    """

    # Normalize filename case before checking the two supported seed-token forms.
    stem = checkpoint.stem.lower()
    tokens = (f"seed_{model_seed}", f"seed{model_seed}")
    return stem in tokens or any(stem.endswith(f"_{token}") for token in tokens)


def _apply_eval_derived_flags(config: dict[str, Any]) -> None:
    """Apply the existing derived policy flags used during inference.

    Args:
        config: Saved policy configuration whose derived evaluation flags are applied.
    """

    # Retain the legacy OBL flags before adding streams required by a public recurrent state.
    if config.get("OBL", False):
        config["PUBLIC_RNN"] = True
        config["ACTOR_FF_STREAM"] = True
        config["CRITIC_FF_STREAM"] = True
    else:
        config["ACTING_PLAYER_ONLY"] = False

    if config.get("PUBLIC_RNN", False):
        config["ACTOR_FF_STREAM"] = True
        config["CRITIC_FF_STREAM"] = True


def _ensure_obl_train_on_path() -> None:
    """Retain the temporary legacy import bootstrap until namespace migration."""

    # Insert the current training directory only when it is not already on the import path.
    path = str(OBL_TRAIN_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)
