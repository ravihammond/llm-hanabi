from __future__ import annotations

import argparse
from pathlib import Path
import pprint
import random
import sys
from typing import Any, Sequence

import jax
from jax import numpy as jnp
from jaxmarl import make
import numpy as np

from rl.game.game_seed import key_from_game_seed, runtime_key_from_game_seed
from rl.evaluation import eval_inference
from rl.evaluation.eval_inference import _checkpoint_matches_model_seed


def batchify(env, values: dict[str, Any]) -> jax.Array:
    """Stack per-agent values in environment agent order.

    Args:
        env: Existing Hanabi environment used by the manual session.
        values: Per-agent values to stack in environment agent order.

    Returns:
        Array whose leading axis follows the environment agent order.
    """

    # Read agents in their established order before stacking the values.
    return jnp.stack([values[agent] for agent in env.agents])


class ManualPlayer:
    """Interactive controller for one manual roster player."""

    def __init__(self, player_idx: int, env: Any | None = None) -> None:
        """Initialize the configured manual-game controller.

        Args:
            player_idx: Stable roster index owned by this controller.
            env: Existing Hanabi environment used by the manual session.
        """

        # Resolve the controller identity and dependencies before its first turn.
        self._player_idx = player_idx
        self.env = env

    def act(
        self,
        obs: dict[str, Any],
        legal_moves: dict[str, Any],
        curr_player: int,
        *,
        done: bool = False,
        rng: jax.Array | None = None,
    ) -> np.ndarray:
        """Return this controller’s actions through its existing manual-game interface.

        Args:
            obs: Current observations indexed by environment agent name.
            legal_moves: Current legal-action masks indexed by environment agent name.
            curr_player: Stable roster index that acts on this turn.
            done: Whether this observation starts after a completed episode.
            rng: Runtime key supplied to the policy or environment step.

        Returns:
            Per-agent legal actions with this controller’s selected action inserted.
        """

        # Prepare legal fallback actions before selecting the controller’s action.
        del obs, done, rng
        if self.env is None:
            raise ValueError("ManualPlayer requires an environment before acting.")

        actions = _first_legal_actions(self.env, legal_moves)
        if curr_player != self._player_idx:
            return actions

        legal_moves_batch = batchify(self.env, legal_moves)
        valid_actions = np.where(np.asarray(legal_moves_batch[curr_player]) == 1)[0]
        print(
            "valid actions:",
            [(int(a), self.env.action_encoding[int(a)]) for a in valid_actions],
        )

        while True:
            try:
                print("---")
                action = int(input("Insert manual action: "))
                print("action legal:", legal_moves_batch[curr_player][action])
                print("---\n")
                if action in valid_actions:
                    break
                print("Invalid action.")
            except KeyboardInterrupt:
                sys.exit(0)
            except Exception:
                print("Invalid action.")

        actions[curr_player] = action
        return actions


class ManualGameModelAgent:
    """Eval-inference controller for one trained-model manual-game seat."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        model_seed: int = 0,
        player_idx: int,
        env: Any | None = None,
    ) -> None:
        """Initialize the configured manual-game controller.

        Args:
            model_dir: Model folder containing the selected policy and its configuration.
            model_seed: Model Seed used to select a checkpoint filename.
            player_idx: Stable roster index owned by this controller.
            env: Existing Hanabi environment used by the manual session.
        """

        # Resolve the controller identity and dependencies before its first turn.
        self.player_id = player_idx
        self.model_dir = _resolve_model_dir(model_dir)
        self.checkpoint_path = resolve_model_seed_checkpoint(
            self.model_dir,
            model_seed,
        )
        self.config_path = _resolve_config_path(self.model_dir)
        self.inference = eval_inference.load_eval_inference_policy(
            self.model_dir,
            config_path=self.config_path,
            checkpoint_path=self.checkpoint_path,
        )
        self.hidden_state = self.inference.initial_hidden_state(batch_size=1)
        self.env = env

    def act(
        self,
        obs: dict[str, Any],
        legal_moves: dict[str, Any],
        curr_player: int,
        *,
        done: bool = False,
        rng: jax.Array | None = None,
    ) -> np.ndarray:
        """Return this controller’s actions through its existing manual-game interface.

        Args:
            obs: Current observations indexed by environment agent name.
            legal_moves: Current legal-action masks indexed by environment agent name.
            curr_player: Stable roster index that acts on this turn.
            done: Whether this observation starts after a completed episode.
            rng: Runtime key supplied to the policy or environment step.

        Returns:
            Per-agent legal actions with this controller’s selected action inserted.
        """

        # Prepare legal fallback actions before selecting the controller’s action.
        if self.env is None:
            raise ValueError(
                "ManualGameModelAgent requires an environment before acting."
            )

        actions = _first_legal_actions(self.env, legal_moves)
        agent_id = self.env.agents[self.player_id]
        result = self.inference.greedy_action(
            observation=obs[agent_id],
            legal_actions=legal_moves[agent_id],
            hidden_state=self.hidden_state,
            done=done,
            rng=rng,
        )
        self.hidden_state = result.hidden_state
        actions[self.player_id] = result.action_index
        return actions


def resolve_model_seed_checkpoint(model_dir: str | Path, model_seed: int) -> Path:
    """Resolve the checkpoint file for a model folder and model seed.

    Args:
        model_dir: Model folder containing the selected policy and its configuration.
        model_seed: Model Seed used to select a checkpoint filename.

    Returns:
        Unique checkpoint matching the requested Model Seed.
    """

    # Validate the model folder before checking the requested seed and ambiguity cases.
    resolved_model_dir = _resolve_model_dir(model_dir)
    checkpoints = sorted(resolved_model_dir.glob("*.safetensors"))
    if not checkpoints:
        raise ValueError(
            f"Model folder contains no .safetensors checkpoints: {resolved_model_dir}"
        )

    matches = [
        checkpoint
        for checkpoint in checkpoints
        if _checkpoint_matches_model_seed(checkpoint, model_seed)
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        available = ", ".join(checkpoint.name for checkpoint in checkpoints)
        raise ValueError(
            f"Model seed {model_seed} was not found in {resolved_model_dir}. "
            f"Available checkpoints: {available}"
        )
    names = ", ".join(checkpoint.name for checkpoint in matches)
    raise ValueError(
        f"Model seed {model_seed} is ambiguous in {resolved_model_dir}: {names}"
    )


def get_agents(args: argparse.Namespace, env: Any | None = None) -> list[Any]:
    """Build the two manual-game controllers from parsed CLI args.

    Args:
        args: Parsed manual-game command arguments.
        env: Existing Hanabi environment used by the manual session.

    Returns:
        Two manual or trained-model controllers in stable roster order.
    """

    # Visit roster slots in order and require a model path only for an AI controller.
    agents: list[Any] = []
    for player_idx in range(2):
        player_type = getattr(args, f"player{player_idx}")
        if player_type == "manual":
            agents.append(ManualPlayer(player_idx, env=env))
        elif player_type == "ai":
            model_dir = getattr(args, f"model{player_idx}")
            if model_dir is None:
                raise ValueError(
                    f"--model{player_idx} is required when --player{player_idx} ai"
                )
            agents.append(
                ManualGameModelAgent(
                    model_dir,
                    model_seed=getattr(args, f"model_seed{player_idx}"),
                    player_idx=player_idx,
                    env=env,
                )
            )
        else:
            raise ValueError(
                f"Unsupported player type for player{player_idx}: {player_type}"
            )
    return agents


def _make_step_env(env, use_jit):
    """Build the existing optionally compiled authority step.

    Args:
        env: Existing Hanabi environment used by the manual session.
        use_jit: Whether to compile the existing environment step function.

    Returns:
        The optionally compiled authority-step callable.
    """

    # Keep the environment closure intact and apply JIT only when requested.
    def _step_env(rng, env_state, actions):
        """Advance the authority and refresh legal actions with the existing RNG split.

        Args:
            rng: Runtime key supplied to the policy or environment step.
            env_state: Physical Hanabi state before the current turn.
            actions: Canonical actions indexed by environment agent name.

        Returns:
            Next random key, state, observations, rewards, done flags, legal actions, and
            info.
        """

        # Split one step key before stepping the environment and reading its new legal moves.
        rng, step_rng = jax.random.split(rng)
        new_obs, new_env_state, reward, dones, infos = env.step(
            step_rng,
            env_state,
            actions,
        )
        new_legal_moves = env.get_legal_moves(new_env_state)
        return rng, new_env_state, new_obs, reward, dones, new_legal_moves, infos

    if use_jit:
        _step_env = jax.jit(_step_env)

    return _step_env


def _show_turn(env, env_state, legal_moves):
    """Display the current manual-game board and legal acting actions.

    Args:
        env: Existing Hanabi environment used by the manual session.
        env_state: Physical Hanabi state before the current turn.
        legal_moves: Current legal-action masks indexed by environment agent name.

    Returns:
        Roster index of the acting player.
    """

    # Resolve physical seat to roster identity before printing the acting player’s legal choices.
    env.render(env_state)
    current_seat = _current_seat_index(env_state)
    acting_roster_index = _acting_roster_index(
        env_state,
        current_seat=current_seat,
    )

    valid_actions = _legal_action_indices(
        env,
        legal_moves,
        acting_roster_index,
    )
    print(
        "valid actions (legal, acting roster player):",
        [(int(a), env.action_encoding[int(a)]) for a in valid_actions],
    )

    return acting_roster_index


def play_game(args: argparse.Namespace) -> None:
    """Run one interactive two-player Hanabi game.

    Args:
        args: Parsed manual-game command arguments.
    """

    # Resolve the Game Seed before advancing displayed turns with the existing controller and RNG order.
    seed = args.seed if args.seed is not None else random.randint(0, 10000)
    print(f"{'-' * 10}\nStarting new game with random seed: {seed}\n")

    env = make("hanabi")
    agents = get_agents(args, env)
    use_jit = args.use_jit
    with jax.disable_jit(not use_jit):
        rng = runtime_key_from_game_seed(seed)

        obs, env_state = env.reset(key_from_game_seed(seed))
        legal_moves = env.get_legal_moves(env_state)

        _step_env = _make_step_env(env, use_jit)

        done = False
        cum_rew = 0
        t = 0

        print("\n" + "=" * 40 + "\n")

        while not done:
            acting_roster_index = _show_turn(env, env_state, legal_moves)

            rng, actions = _collect_turn_actions(
                env,
                agents,
                obs,
                legal_moves,
                acting_roster_index,
                done=done,
                rng=rng,
            )
            played_action = int(actions[acting_roster_index])
            print(f"Action played: {env.action_encoding[played_action]}")

            action_dict = {
                agent: jnp.array(actions[i]) for i, agent in enumerate(env.agents)
            }

            rng, env_state, obs, reward, dones, legal_moves, _infos = _step_env(
                rng,
                env_state,
                action_dict,
            )

            done = bool(dones["__all__"])
            cum_rew += reward["__all__"]
            t += 1

            print("\n" + "=" * 40 + "\n")

        print("Game Ended. Score:", cum_rew)


def main(args: argparse.Namespace) -> None:
    """Print action encodings and run the configured manual game.

    Args:
        args: Parsed manual-game command arguments.
    """

    # Show the environment’s established encoding before starting the configured session.
    env = make("hanabi")
    print("Starting Hanabi. Remember, actions encoding is:")
    pprint.pprint(env.action_encoding)
    play_game(args)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse manual-game CLI arguments.

    Args:
        argv: Explicit command arguments, or None to read the process arguments.

    Returns:
        Parsed player types, model selections, and game options.
    """

    # Register player, checkpoint, seed, and JIT options before reading and printing the arguments.
    parser = argparse.ArgumentParser()
    parser.add_argument("--player0", choices=["manual", "ai"], default="manual")
    parser.add_argument("--player1", choices=["manual", "ai"], default="ai")
    parser.add_argument("--model0", type=str, default=None)
    parser.add_argument("--model1", type=str, default=None)
    parser.add_argument("--model-seed0", dest="model_seed0", type=int, default=0)
    parser.add_argument("--model-seed1", dest="model_seed1", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--use_jit",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)
    print(args)
    return args


def _resolve_model_dir(model_dir: str | Path) -> Path:
    """Validate the supplied manual-game model directory.

    Args:
        model_dir: Model folder containing the selected policy and its configuration.

    Returns:
        Validated model directory path.
    """

    # Expand the path before preserving the existing missing-folder and wrong-type errors.
    path = Path(model_dir).expanduser()
    if not path.exists():
        raise ValueError(f"Model folder does not exist: {path}")
    if not path.is_dir():
        raise ValueError(f"Model path must be a folder: {path}")
    return path


def _resolve_config_path(model_dir: Path) -> Path | None:
    """Select the first existing conventional configuration sidecar.

    Args:
        model_dir: Model folder containing the selected policy and its configuration.

    Returns:
        First existing configuration sidecar, or None.
    """

    # Try the saved training config before the saved pipeline config.
    for filename in ("config.yaml", "pipeline_config.yaml"):
        candidate = model_dir / filename
        if candidate.exists():
            return candidate
    return None


def _first_legal_actions(env, legal_moves: dict[str, Any]) -> np.ndarray:
    """Choose one legal fallback action for each environment agent.

    Args:
        env: Existing Hanabi environment used by the manual session.
        legal_moves: Current legal-action masks indexed by environment agent name.

    Returns:
        Integer fallback action array in environment-agent order.
    """

    # Visit agents in environment order before collecting their first legal action.
    actions = []
    for agent in env.agents:
        legal_indices = np.where(np.asarray(legal_moves[agent]) == 1)[0]
        actions.append(int(legal_indices[0]) if len(legal_indices) else 0)
    return np.asarray(actions, dtype=np.int32)


def _collect_turn_actions(
    env: Any,
    agents: Sequence[Any],
    obs: dict[str, Any],
    legal_moves: dict[str, Any],
    acting_roster_index: int,
    *,
    done: bool,
    rng: jax.Array,
) -> tuple[jax.Array, np.ndarray]:
    """Advance every controller once and return one action per roster player.

    Args:
        env: Existing Hanabi environment used by the manual session.
        agents: Configured controllers in stable roster order.
        obs: Current observations indexed by environment agent name.
        legal_moves: Current legal-action masks indexed by environment agent name.
        acting_roster_index: Stable roster index that acts on this turn.
        done: Whether this observation starts after a completed episode.
        rng: Runtime key supplied to the policy or environment step.

    Returns:
        Next random key and per-player actions.
    """

    # Split controller keys in roster order so non-acting models still advance their recurrent state.
    actions = _first_legal_actions(env, legal_moves)
    for roster_index, agent in enumerate(agents):
        rng, action_rng = jax.random.split(rng)
        agent_actions = agent.act(
            obs,
            legal_moves,
            acting_roster_index,
            done=done,
            rng=action_rng,
        )
        actions[roster_index] = int(agent_actions[roster_index])
    return rng, actions


def _current_seat_index(env_state: Any) -> int:
    """Read the acting physical seat from authority.

    Args:
        env_state: Physical Hanabi state before the current turn.

    Returns:
        Index of the acting physical seat.
    """

    # Decode the one-hot acting-seat field before converting it to a host index.
    return int(np.argmax(np.asarray(env_state.cur_player_idx)))


def _acting_roster_index(env_state: Any, *, current_seat: int) -> int:
    """Translate the acting seat through the existing seat-order mapping.

    Args:
        env_state: Physical Hanabi state before the current turn.
        current_seat: Physical seat currently marked as acting.

    Returns:
        Roster index corresponding to the acting seat.
    """

    # Use authority seat order when available and preserve the legacy identity fallback.
    seat_order = getattr(env_state, "seat_order", None)
    if seat_order is None:
        return current_seat
    return int(np.asarray(seat_order)[current_seat])


def _legal_action_indices(
    env: Any,
    legal_moves: dict[str, Any],
    roster_index: int,
) -> np.ndarray:
    """Read legal action IDs for the acting roster player.

    Args:
        env: Existing Hanabi environment used by the manual session.
        legal_moves: Current legal-action masks indexed by environment agent name.
        roster_index: Stable roster player whose legal-action mask is inspected.

    Returns:
        Legal action indices for the acting roster player.
    """

    # Select that player’s environment mask before finding its enabled action indices.
    agent_id = env.agents[roster_index]
    return np.where(np.asarray(legal_moves[agent_id]) == 1)[0]


if __name__ == "__main__":
    main(parse_args())
