from __future__ import annotations

from pathlib import Path

import jax
from jaxmarl import make as jaxmarl_make
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
FIXTURE_CHECKPOINT_DIR = ROOT / "tests" / "fixtures" / "rcpo_eval_checkpoint"


def _hands_from_state(state) -> list[list[tuple[int, int]]]:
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
    checkpoint_dir = tmp_path / "rcpo-checkpoint"
    checkpoint_dir.mkdir()
    config_path = checkpoint_dir / "config.yaml"
    config_path.write_text("{}\n", encoding="utf-8")
    seed_zero_checkpoint = checkpoint_dir / "IPPO_2P_seed_0.safetensors"
    seed_zero_checkpoint.write_bytes(b"")
    (checkpoint_dir / "IPPO_2P_seed_1.safetensors").write_bytes(b"")
    captured: dict[str, Path | None] = {}

    import obl.obl_train.eval_inference as eval_inference

    class FakeInference:
        def initial_hidden_state(self, *, batch_size: int = 1):
            return ("hidden", batch_size)

    def fake_load_eval_inference_policy(
        checkpoint_dir_arg,
        *,
        config_path=None,
        checkpoint_path=None,
    ):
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

    from obl.obl_train import manual_game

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
    checkpoint_dir = tmp_path / "rcpo-checkpoint"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.yaml").write_text("{}\n", encoding="utf-8")
    (checkpoint_dir / "IPPO_2P_seed_0.safetensors").write_bytes(b"")
    seed_three_checkpoint = checkpoint_dir / "IPPO_2P_seed_3.safetensors"
    seed_three_checkpoint.write_bytes(b"")
    captured: dict[str, Path | None] = {}

    import obl.obl_train.eval_inference as eval_inference

    class FakeInference:
        def initial_hidden_state(self, *, batch_size: int = 1):
            return ("hidden", batch_size)

    def fake_load_eval_inference_policy(
        checkpoint_dir_arg,
        *,
        config_path=None,
        checkpoint_path=None,
    ):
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

    from obl.obl_train import manual_game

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
    from obl.obl_train import manual_game

    args = manual_game.parse_args(["--player0", "ai", "--player1", "manual"])

    with pytest.raises(ValueError, match="--model0 is required"):
        manual_game.get_agents(args)


def test_requested_model_seed_must_exist(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "rcpo-checkpoint"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "IPPO_2P_seed_0.safetensors").write_bytes(b"")

    from obl.obl_train import manual_game

    with pytest.raises(ValueError, match="Model seed 3 was not found") as error:
        manual_game.resolve_model_seed_checkpoint(checkpoint_dir, 3)

    assert "IPPO_2P_seed_0.safetensors" in str(error.value)


def test_real_fixture_model_agent_returns_legal_action() -> None:
    from obl.obl_train import manual_game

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
    import obl.obl_train.eval_inference as eval_inference
    from obl.obl_train import manual_game

    checkpoint_dir = tmp_path / "rcpo-checkpoint"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.yaml").write_text("{}\n", encoding="utf-8")
    (checkpoint_dir / "IPPO_2P_seed_0.safetensors").write_bytes(b"")
    calls = []

    class FakeInference:
        def initial_hidden_state(self, *, batch_size: int = 1):
            return ("hidden", batch_size, 0)

        def greedy_action(self, **kwargs):
            calls.append(kwargs)
            return eval_inference.GreedyAction(
                action_index=20,
                action_label="N",
                hidden_state=("hidden", 1, len(calls)),
            )

    monkeypatch.setattr(
        eval_inference,
        "load_eval_inference_policy",
        lambda *_args, **_kwargs: FakeInference(),
    )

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
    from obl.obl_train import manual_game

    class StopAfterFirstAction(RuntimeError):
        pass

    class CapturingEnv:
        def __init__(self, env):
            self._env = env

        def __getattr__(self, name):
            return getattr(self._env, name)

        def render(self, _state):
            return None

        def step(self, _rng, state, actions):
            captured["seat_order"] = np.asarray(state.seat_order).tolist()
            captured["actions"] = {
                agent: int(np.asarray(action)) for agent, action in actions.items()
            }
            raise StopAfterFirstAction()

    class FakeAgent:
        def __init__(self, *, roster_index: int, env):
            self.roster_index = roster_index
            self.env = env
            self.calls: list[int] = []

        def act(self, obs, legal_moves, curr_player, *, done=False, rng=None):
            del obs, done, rng
            self.calls.append(curr_player)
            actions = manual_game._first_legal_actions(self.env, legal_moves)
            if curr_player != self.roster_index:
                return actions
            agent_id = self.env.agents[self.roster_index]
            legal = np.where(np.asarray(legal_moves[agent_id]) == 1)[0]
            real_actions = [int(action) for action in legal if int(action) != 20]
            if not real_actions:
                raise AssertionError(
                    f"roster {self.roster_index} has no real action on this turn"
                )
            actions[self.roster_index] = real_actions[0]
            return actions

    captured: dict[str, object] = {}
    fake_agents: list[FakeAgent] = []

    def fake_make(env_name: str):
        assert env_name == "hanabi"
        return CapturingEnv(jaxmarl_make(env_name))

    def fake_get_agents(_args, env=None):
        assert env is not None
        fake_agents.extend(
            [
                FakeAgent(roster_index=0, env=env),
                FakeAgent(roster_index=1, env=env),
            ]
        )
        return fake_agents

    monkeypatch.setattr(manual_game, "make", fake_make)
    monkeypatch.setattr(manual_game, "get_agents", fake_get_agents)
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
    from hanabi_live.adapters.jaxmarl_layout import resolve_seeded_initial_layout
    from obl.obl_train import manual_game

    class CapturedInitialState(RuntimeError):
        pass

    class CapturingEnv:
        def __init__(self, env):
            self._env = env

        def __getattr__(self, name):
            return getattr(self._env, name)

        def render(self, state):
            captured["state"] = state
            raise CapturedInitialState()

    captured = {}

    def fake_make(env_name: str):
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
