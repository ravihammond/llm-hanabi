from __future__ import annotations


from jaxmarl import make as jaxmarl_make
import numpy as np


def _record_recurrent_inference(monkeypatch, tmp_path):
    """Prepare a policy double that records hidden-state advancement.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        tmp_path: Isolated directory supplied by pytest.

    Returns:
        Checkpoint directory and the list recording policy calls."""

    # Create the original checkpoint stub and install a loader whose policy counts inference calls.
    import rl.evaluation.eval_inference as eval_inference

    checkpoint_dir = tmp_path / "rcpo-checkpoint"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.yaml").write_text("{}\n", encoding="utf-8")
    (checkpoint_dir / "IPPO_2P_seed_0.safetensors").write_bytes(b"")
    calls = []

    class FakeInference:
        def initial_hidden_state(self, *, batch_size: int = 1):
            """Return the test policy’s explicit recurrent-state marker.

            Args:
                batch_size: Number of policy states to initialize.

            Returns:
                The fixture’s explicit hidden-state marker."""

            # Include the batch size so callers can be checked without a neural-network computation.
            return ("hidden", batch_size, 0)

        def greedy_action(self, **kwargs):
            """Return the test policy’s predetermined action and carry.

            Args:
                **kwargs: Keyword arguments recorded or accepted by the test double.

            Returns:
                Fixed action result carrying the updated hidden-state marker."""

            # Use the case’s fixed response so the adapter’s translation or carry handling can be checked.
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

    return checkpoint_dir, calls


class StopAfterFirstAction(RuntimeError):
    pass


def _capturing_env_type(captured):
    """Build an environment wrapper that records the first action.

    Args:
        captured: Dictionary holding observations made by the test double.

    Returns:
        Environment wrapper class bound to the supplied capture dictionary."""

    # Close over the capture dictionary while forwarding unrelated environment behavior.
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

        def render(self, _state):
            """Intercept rendering at the test’s observation boundary.

            Args:
                _state: State accepted without rendering by this test double.
            """

            # Keep the rendering hook local so the test can inspect the initial game or skip terminal output.
            return None

        def step(self, _rng, state, actions):
            """Capture seat order and actions at the first environment step.

            Args:
                _rng: Unused random key accepted by the environment interface.
                state: Pre-action Hanabi state.
                actions: Per-player action IDs in environment seat order.
            """

            # Record the chosen actions and stop before advancing the game.
            captured["seat_order"] = np.asarray(state.seat_order).tolist()
            captured["actions"] = {
                agent: int(np.asarray(action)) for agent, action in actions.items()
            }
            raise StopAfterFirstAction()

    return CapturingEnv


def _roster_agent_type():
    """Build the original roster-aware legal-action test agent.

    Returns:
        Agent class that tracks roster identity while selecting legal actions."""

    # Keep action selection in the fixture so the test can detect a seat-to-roster mismatch.
    from rl.evaluation import manual_game

    class FakeAgent:
        def __init__(self, *, roster_index: int, env):
            """Keep the environment or roster identity used by this test double.

            Args:
                roster_index: Player identity in the fixed roster.
                env: Hanabi environment used by the test.
            """

            # Store the supplied dependencies for the later rendering and action calls.
            self.roster_index = roster_index
            self.env = env
            self.calls: list[int] = []

        def act(self, obs, legal_moves, curr_player, *, done=False, rng=None):
            """Choose the first real legal action for this fixture’s roster player.

            Args:
                obs: Current policy observations.
                legal_moves: Per-player legal-action masks.
                curr_player: Roster identity of the acting player.
                done: Episode completion flag accepted by the agent interface.
                rng: Random key accepted by the original interface.

            Returns:
                Per-player legal actions with the acting roster player’s choice applied."""

            # Record the acting identity, leaving other players on their default legal actions.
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

    return FakeAgent


def _mock_manual_routing(monkeypatch):
    """Install the first-turn environment and two roster-aware agents.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.

    Returns:
        Capture dictionary and the list holding the two test agents."""

    # Share capture storage between the wrapper and test, then replace only the game’s factories.
    from rl.evaluation import manual_game

    FakeAgent = _roster_agent_type()
    captured: dict[str, object] = {}
    fake_agents: list[FakeAgent] = []
    CapturingEnv = _capturing_env_type(captured)

    def fake_make(env_name: str):
        """Wrap the requested Hanabi environment for observation.

        Args:
            env_name: Environment name requested by the caller.

        Returns:
            Requested environment with the scenario’s observation hooks."""

        # Require the original environment name before installing the capture wrapper.
        assert env_name == "hanabi"
        return CapturingEnv(jaxmarl_make(env_name))

    def fake_get_agents(_args, env=None):
        """Build two roster-aware test agents for the supplied environment.

        Args:
            _args: Unused positional arguments accepted by the test double.
            env: Hanabi environment used by the test.

        Returns:
            The two roster-aware test agents."""

        # Keep both instances so their calls can be checked after the first action.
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
    return captured, fake_agents
