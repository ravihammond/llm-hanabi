from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from flax.traverse_util import unflatten_dict
from safetensors.flax import load_file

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
        """Return the eval policy hidden state for a new game or actor batch."""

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
        """Select one greedy action through the repository eval policy path."""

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
        """Return the environment action encoding for one action index."""

        action_encoding = getattr(self.env, "action_encoding", None)
        if isinstance(action_encoding, dict):
            return str(action_encoding.get(action_index, action_index))
        return str(action_index)


def load_eval_inference_policy(
    checkpoint_dir: str | Path,
    *,
    checkpoint_path: str | Path | None = None,
) -> EvalInferencePolicy:
    """Load a trained policy from a checkpoint folder for headless inference."""

    _ensure_obl_train_on_path()
    import jaxmarl
    from agent import Agent

    model_dir = Path(checkpoint_dir).expanduser().resolve()
    config = load_saved_config(model_dir)
    config["GREEDY_EVAL"] = True
    _apply_eval_derived_flags(config)
    resolved_checkpoint_path = resolve_checkpoint_path(
        model_dir,
        checkpoint_path=checkpoint_path,
    )
    params = unflatten_dict(load_file(str(resolved_checkpoint_path)), sep=",")
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    agent = Agent(config, env)
    return EvalInferencePolicy(
        config=config,
        env=env,
        agent=agent,
        params=params,
        checkpoint_path=resolved_checkpoint_path,
    )


def load_saved_config(checkpoint_dir: Path) -> dict[str, Any]:
    """Load the saved eval/train config from a model checkpoint folder."""

    for filename in ("config.yaml", "pipeline_config.yaml"):
        path = checkpoint_dir / filename
        if path.exists():
            data = yaml.safe_load(path.read_text())
            if not isinstance(data, dict):
                raise ValueError(f"Saved config must be a mapping: {path}")
            config = dict(data)
            config.setdefault("ACTOR_CRITIC_FOLDER", str(checkpoint_dir))
            return config
    raise FileNotFoundError(
        f"Checkpoint folder must contain config.yaml or pipeline_config.yaml: "
        f"{checkpoint_dir}"
    )


def resolve_checkpoint_path(
    checkpoint_dir: Path,
    *,
    checkpoint_path: str | Path | None = None,
) -> Path:
    """Resolve the concrete safetensors checkpoint used for inference."""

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
    return checkpoints[0]


def _apply_eval_derived_flags(config: dict[str, Any]) -> None:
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
    path = str(OBL_TRAIN_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)
