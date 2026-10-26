from __future__ import annotations

from pathlib import Path

import jax
from jaxmarl import make as jaxmarl_make
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
FIXTURE_CHECKPOINT_DIR = ROOT / "tests" / "src" / "rl" / "models" / "fixtures" / "rcpo_eval_checkpoint"


from tests.src.rl.evaluation.manual_game_test_support import (
    StopAfterFirstAction,
    _mock_manual_routing,
    _record_recurrent_inference,
)


def _hands_from_state(state) -> list[list[tuple[int, int]]]:
    """Decode physical hands into color and rank pairs.

    Args:
        state: Pre-action Hanabi state.

    Returns:
        Physical hands expressed as ordered color/rank pairs."""

    # Visit cards in environment order and decode each one-hot identity without reordering slots.
    hands = []
    for hand in np.asarray(state.player_hands):
        cards = []
        for card in hand:
            flat_index = int(np.argmax(card))
            cards.append(divmod(flat_index, card.shape[1]))
        hands.append(cards)
    return hands


def test_default_manual_vs_ai_loads_player1_seed_zero_model(
    monkeypatch, tmp_path: Path
) -> None:
    """Check default manual vs ai loads player1 seed zero model.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        tmp_path: Isolated directory supplied by pytest.
    """

    # Record the model loader and inspect the default manual-versus-AI roster.
    checkpoint_dir = tmp_path / "rcpo-checkpoint"
    checkpoint_dir.mkdir()
    config_path = checkpoint_dir / "config.yaml"
    config_path.write_text("{}\n", encoding="utf-8")
    seed_zero_checkpoint = checkpoint_dir / "IPPO_2P_seed_0.safetensors"
    seed_zero_checkpoint.write_bytes(b"")
    (checkpoint_dir / "IPPO_2P_seed_1.safetensors").write_bytes(b"")
    captured: dict[str, Path | None] = {}

    import rl.evaluation.eval_inference as eval_inference

    class FakeInference:
        def initial_hidden_state(self, *, batch_size: int = 1):
            """Return the test policy’s explicit recurrent-state marker.

            Args:
                batch_size: Number of policy states to initialize.

            Returns:
                The fixture’s explicit hidden-state marker."""

            # Include the batch size so callers can be checked without a neural-network computation.
            return ("hidden", batch_size)

    def fake_load_eval_inference_policy(
        checkpoint_dir_arg,
        *,
        config_path=None,
        checkpoint_path=None,
    ):
        """Capture policy loading arguments and return the test policy.

        Args:
            checkpoint_dir_arg: Checkpoint directory passed to the policy loader.
            config_path: Optional sidecar configuration file.
            checkpoint_path: Selected checkpoint file.

        Returns:
            Policy double after recording the requested checkpoint paths."""

        # Normalize the received paths before exposing them to the checkpoint-selection assertions.
        captured["checkpoint_dir"] = Path(checkpoint_dir_arg)
        captured["config_path"] = Path(config_path) if config_path is not None else None
        captured["checkpoint_path"] = (
            Path(checkpoint_path) if checkpoint_path is not None else None
        )
        return FakeInference()

    monkeypatch.setattr(
        eval_inference,
        "load_eval_inference_policy",
        fake_load_eval_inference_policy,
    )

    from rl.evaluation import manual_game

    args = manual_game.parse_args(["--model1", str(checkpoint_dir)])
    agents = manual_game.get_agents(args)

    assert isinstance(agents[0], manual_game.ManualPlayer)
    assert isinstance(agents[1], manual_game.ManualGameModelAgent)
    assert agents[1].checkpoint_path == seed_zero_checkpoint
    assert captured == {
        "checkpoint_dir": checkpoint_dir,
        "config_path": config_path,
        "checkpoint_path": seed_zero_checkpoint,
    }


def test_player0_ai_can_load_explicit_model_seed(monkeypatch, tmp_path: Path) -> None:
    """Check player0 ai can load explicit model seed.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        tmp_path: Isolated directory supplied by pytest.
    """

    # Supply the explicit player-zero model seed and inspect the selected checkpoint.
    checkpoint_dir = tmp_path / "rcpo-checkpoint"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.yaml").write_text("{}\n", encoding="utf-8")
    (checkpoint_dir / "IPPO_2P_seed_0.safetensors").write_bytes(b"")
    seed_three_checkpoint = checkpoint_dir / "IPPO_2P_seed_3.safetensors"
    seed_three_checkpoint.write_bytes(b"")
    captured: dict[str, Path | None] = {}

    import rl.evaluation.eval_inference as eval_inference

    class FakeInference:
        def initial_hidden_state(self, *, batch_size: int = 1):
            """Return the test policy’s explicit recurrent-state marker.

            Args:
                batch_size: Number of policy states to initialize.

            Returns:
                The fixture’s explicit hidden-state marker."""

            # Include the batch size so callers can be checked without a neural-network computation.
            return ("hidden", batch_size)

    def fake_load_eval_inference_policy(
        checkpoint_dir_arg,
        *,
        config_path=None,
        checkpoint_path=None,
    ):
        """Capture policy loading arguments and return the test policy.

        Args:
            checkpoint_dir_arg: Checkpoint directory passed to the policy loader.
            config_path: Optional sidecar configuration file.
            checkpoint_path: Selected checkpoint file.

        Returns:
            Policy double after recording the requested checkpoint paths."""

        # Normalize the received paths before exposing them to the checkpoint-selection assertions.
        captured["checkpoint_dir"] = Path(checkpoint_dir_arg)
        captured["checkpoint_path"] = (
            Path(checkpoint_path) if checkpoint_path is not None else None
        )
        return FakeInference()

    monkeypatch.setattr(
        eval_inference,
        "load_eval_inference_policy",
        fake_load_eval_inference_policy,
    )

    from rl.evaluation import manual_game

    args = manual_game.parse_args(
        [
            "--player0",
            "ai",
            "--model0",
            str(checkpoint_dir),
            "--model-seed0",
            "3",
            "--player1",
            "manual",
        ]
    )
    agents = manual_game.get_agents(args)

    assert isinstance(agents[0], manual_game.ManualGameModelAgent)
    assert isinstance(agents[1], manual_game.ManualPlayer)
    assert agents[0].checkpoint_path == seed_three_checkpoint
    assert captured["checkpoint_path"] == seed_three_checkpoint


def test_ai_player_requires_matching_model_argument() -> None:
    """Check ai player requires matching model argument."""

    # Parse the incomplete AI arguments and require the existing model-argument error.
    from rl.evaluation import manual_game

    args = manual_game.parse_args(["--player0", "ai", "--player1", "manual"])

    with pytest.raises(ValueError, match="--model0 is required"):
        manual_game.get_agents(args)


def test_requested_model_seed_must_exist(tmp_path: Path) -> None:
    """Check requested model seed must exist.

    Args:
        tmp_path: Isolated directory supplied by pytest.
    """

    # Create only the available seed files and require an error for the missing seed.
    checkpoint_dir = tmp_path / "rcpo-checkpoint"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "IPPO_2P_seed_0.safetensors").write_bytes(b"")

    from rl.evaluation import manual_game

    with pytest.raises(ValueError, match="Model seed 3 was not found") as error:
        manual_game.resolve_model_seed_checkpoint(checkpoint_dir, 3)

    assert "IPPO_2P_seed_0.safetensors" in str(error.value)


def test_real_fixture_model_agent_returns_legal_action() -> None:
    """Check real fixture model agent returns legal action."""

    # Load the committed policy and check its action against the environment’s legal mask.
    from rl.evaluation import manual_game

    env = jaxmarl_make("hanabi")
    obs, state = env.reset(jax.random.PRNGKey(0))
    legal_moves = env.get_legal_moves(state)
    curr_player = int(np.argmax(np.asarray(state.cur_player_idx)))
    agent = manual_game.ManualGameModelAgent(
        FIXTURE_CHECKPOINT_DIR,
        model_seed=0,
        player_idx=curr_player,
        env=env,
    )

    actions = agent.act(
        obs,
        legal_moves,
        curr_player,
        rng=jax.random.PRNGKey(0),
    )

    assert legal_moves[env.agents[curr_player]][actions[curr_player]] == 1


def test_model_agent_advances_hidden_state_when_not_acting(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Check model agent advances hidden state when not acting.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        tmp_path: Isolated directory supplied by pytest.
    """

    # Call the non-acting model agent and check that inference still advances its hidden state.
    import rl.evaluation.eval_inference as eval_inference
    from rl.evaluation import manual_game

    checkpoint_dir, calls = _record_recurrent_inference(monkeypatch, tmp_path)

    env = jaxmarl_make("hanabi")
    obs, state = env.reset(jax.random.PRNGKey(0))
    legal_moves = env.get_legal_moves(state)
    acting_roster = manual_game._acting_roster_index(
        state,
        current_seat=manual_game._current_seat_index(state),
    )
    non_acting_roster = 1 - acting_roster
    agent = manual_game.ManualGameModelAgent(
        checkpoint_dir,
        model_seed=0,
        player_idx=non_acting_roster,
        env=env,
    )

    actions = agent.act(
        obs,
        legal_moves,
        acting_roster,
        rng=jax.random.PRNGKey(0),
    )

    assert len(calls) == 1
    assert calls[0]["observation"] is obs[env.agents[non_acting_roster]]
    assert calls[0]["legal_actions"] is legal_moves[env.agents[non_acting_roster]]
    assert agent.hidden_state == ("hidden", 1, 1)
    assert actions[non_acting_roster] == 20


@pytest.mark.jax
def test_manual_game_routes_current_seat_to_roster_player(monkeypatch) -> None:
    """Check manual game routes current seat to roster player.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
    """

    # Stop after the first action and check that physical seating maps to the correct roster player.
    from rl.evaluation import manual_game

    captured, fake_agents = _mock_manual_routing(monkeypatch)
    args = manual_game.parse_args(
        [
            "--player0",
            "manual",
            "--player1",
            "ai",
            "--model1",
            str(FIXTURE_CHECKPOINT_DIR),
            "--seed",
            "1300",
            "--no-use_jit",
        ]
    )

    with pytest.raises(StopAfterFirstAction):
        manual_game.play_game(args)

    assert captured["seat_order"] == [1, 0]
    assert [agent.calls for agent in fake_agents] == [[1], [1]]
    assert captured["actions"]["agent_0"] == 20
    assert captured["actions"]["agent_1"] != 20


@pytest.mark.jax
def test_manual_game_seed_matches_hanabi_live_seeded_layout(monkeypatch) -> None:
    """Check manual game seed matches hanabi live seeded layout.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
    """

    # Capture the initial hands and compare them with the shared seeded Live layout.
    from hanabi_live.adapters.jaxmarl_layout import resolve_seeded_initial_layout
    from rl.evaluation import manual_game

    class CapturedInitialState(RuntimeError):
        pass

    class CapturingEnv:
        def __init__(self, env):
            """Keep the environment or roster identity used by this test double.

            Args:
                env: Hanabi environment used by the test.
            """

            # Store the supplied dependencies for the later rendering and action calls.
            self._env = env

        def __getattr__(self, name):
            """Delegate unmodified behavior to the real environment.

            Args:
                name: Attribute delegated to the wrapped environment.

            Returns:
                Attribute forwarded unchanged from the underlying environment."""

            # Forward attributes so the fixture changes only the behavior exercised by the test.
            return getattr(self._env, name)

        def render(self, state):
            """Intercept rendering at the test’s observation boundary.

            Args:
                state: Pre-action Hanabi state.
            """

            # Keep the rendering hook local so the test can inspect the initial game or skip terminal output.
            captured["state"] = state
            raise CapturedInitialState()

    captured = {}

    def fake_make(env_name: str):
        """Wrap the requested Hanabi environment for observation.

        Args:
            env_name: Environment name requested by the caller.

        Returns:
            Requested environment with the scenario’s observation hooks."""

        # Require the original environment name before installing the capture wrapper.
        assert env_name == "hanabi"
        return CapturingEnv(jaxmarl_make(env_name))

    monkeypatch.setattr(manual_game, "make", fake_make)
    args = manual_game.parse_args(
        [
            "--player0",
            "manual",
            "--player1",
            "manual",
            "--seed",
            "1300",
            "--no-use_jit",
        ]
    )

    with pytest.raises(CapturedInitialState):
        manual_game.play_game(args)

    layout = resolve_seeded_initial_layout(1300, num_players=2)
    env = jaxmarl_make("hanabi")
    assert _hands_from_state(captured["state"]) == [
        layout.deck_order[: env.hand_size],
        layout.deck_order[env.hand_size : 2 * env.hand_size],
    ]
    assert np.asarray(captured["state"].seat_order).tolist() == layout.seat_order
