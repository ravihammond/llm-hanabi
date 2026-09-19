from __future__ import annotations


import jax
import jaxmarl
import jax.numpy as jnp
from flax import struct


from rl.conventions.base import BaseConventionRewardWrapper
from rl.conventions.resolved import ResolvedConventionClassifier
from rl.conventions.utils import get_verifier
from rl.envs.wrappers import ConventionRewardLogWrapper


@struct.dataclass
class _EnvState:
    cur_player_idx: jnp.ndarray


class _Verifier:
    verifiers = (object(),)

    def verify(self, state, actions_array, **kwargs):
        """Return an inactive legacy convention result for this fixture.

        Args:
            state: Current fixture environment state.
            actions_array: Per-player actions accepted by the legacy verifier interface.
            **kwargs: Additional verifier inputs accepted by the fixture.

        Returns:
            Four inactive convention flags and their per-convention diagnostics."""

        # Keep every legacy convention flag false so the resolved classifier drives the reward.
        convention_applies = jnp.array(False)
        convention_played = jnp.array(False)
        convention_broken = jnp.array(False)
        convention_action_taken = jnp.array(False)
        all_info = {
            "convention_applies": jnp.array([False]),
            "convention_played": jnp.array([False]),
            "convention_broken": jnp.array([False]),
            "convention_action_taken": jnp.array([False]),
        }
        return (
            convention_applies,
            convention_played,
            convention_broken,
            convention_action_taken,
            all_info,
        )


class _Classification:
    def __init__(self, legal_action_mask: jnp.ndarray, chosen_action: jnp.ndarray) -> None:
        """Build the fixed classification masks and violation diagnostics.

        Args:
            legal_action_mask: Mask selecting actions currently legal for the acting player.
            chosen_action: Action ID selected by the acting player."""

        # Mark action one as a violation, then expose the masks and diagnostics used by the wrapper.
        self.compatible_actions = legal_action_mask.at[1].set(False)
        self.violating_actions = legal_action_mask.at[1].set(True)
        self.followed = jnp.array(False)
        self.not_followed = jnp.array(False)
        self.explicit_violation = jnp.equal(chosen_action, 1)
        self.convention_available = jnp.any(self.compatible_actions)
        self.explicit_violation_available = jnp.any(self.violating_actions)
        self.opportunity = jnp.logical_or(
            self.convention_available,
            self.explicit_violation_available,
        )
        self.raw_explicit_violation_cost = self.explicit_violation.astype(jnp.float32)
        self.main_clue_available = jnp.array(False)
        self.gtp_configured = jnp.array(False)
        self.chop_configured = jnp.array(True)
        self.known_trash_available = jnp.array(False)
        self.diagnostics = {
            "play_compatible_actions": legal_action_mask.at[1].set(False),
        }


class _ResolvedClassifier:
    def classify(self, state, legal_action_mask, *, actions):
        """Classify the current player’s action using the fixed test masks.

        Args:
            state: Current fixture environment state.
            legal_action_mask: Mask selecting actions currently legal for the acting player.
            actions: Per-player selected action IDs.

        Returns:
            Fixed classification for the current player’s chosen action."""

        # Find the acting player before looking up that player’s chosen action.
        acting_player = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        return _Classification(legal_action_mask, actions[acting_player])


class _Env:
    agents = ("agent_0", "agent_1")
    num_agents = 2

    def reset(self, key):
        """Return the empty observation and initial acting-player state.

        Args:
            key: Random key accepted by the environment interface.

        Returns:
            Empty observations and the initial fixture state."""

        # Start with player zero acting and no policy observation payload.
        return {}, _EnvState(jnp.array([1, 0]))

    def get_legal_moves(self, state):
        """Build the acting player’s legal mask and the idle player’s noop mask.

        Args:
            state: Current fixture environment state.

        Returns:
            Per-agent masks for the acting and idle players."""

        # Disable action three for player zero and leave player one with only noop.
        agent_0 = jnp.ones(21, dtype=jnp.float32).at[3].set(0.0)
        agent_1 = jnp.zeros(21, dtype=jnp.float32).at[-1].set(1.0)
        return {"agent_0": agent_0, "agent_1": agent_1}

    def step(self, key, state, action):
        """Advance the acting player while returning fixed rewards and done flags.

        Args:
            key: Random key accepted by the environment interface.
            state: Current fixture environment state.
            action: Per-player action mapping accepted by the environment step.

        Returns:
            Observations, next state, fixed rewards, done flags, and empty diagnostics."""

        # Keep rewards and episode flags fixed while passing the turn to player one.
        reward = {"agent_0": jnp.array(4.0), "agent_1": jnp.array(4.0), "__all__": jnp.array(4.0)}
        done = {"agent_0": jnp.array(False), "agent_1": jnp.array(False), "__all__": jnp.array(False)}
        return {}, state.replace(cur_player_idx=jnp.array([0, 1])), reward, done, {}


def test_adaptive_constraint_shapes_both_rewards_and_exposes_resolved_diagnostics() -> None:
    """Check adaptive constraint shapes both rewards and exposes resolved diagnostics."""

    # Take the fixed violating action, then inspect shaped rewards, player masks, and diagnostics.
    env = BaseConventionRewardWrapper(
        env=_Env(),
        verifier=_Verifier(),
        r_mix=[(0.0, 0.0, 0.0)],
        reward_shaping_mode="adaptive_constraint",
        resolved_classifier=_ResolvedClassifier(),
    )
    _, state = env.reset(jax.random.PRNGKey(0))

    _, _, reward, _, info = env.step(
        jax.random.PRNGKey(1),
        state,
        {"agent_0": jnp.array(1), "agent_1": jnp.array(20)},
        adaptive_constraint_lambda=2.5,
    )

    assert reward["agent_0"] == reward["agent_1"] == 1.5
    assert reward["__all__"] == 1.5
    assert info["env_reward"].tolist() == [4.0, 4.0]
    assert info["raw_explicit_violation_cost"].tolist() == [1.0, 1.0]
    assert info["resolved_explicit_violation"].tolist() == [True, True]
    assert info["resolved_followed"].tolist() == [False, False]
    assert info["is_acting_player"].tolist() == [True, False]
    assert info["resolved_compatible_actions"].shape == (2, 21)
    assert info["resolved_violating_actions"].shape == (2, 21)
    assert bool(info["resolved_diagnostics"]["play_compatible_actions"][0, 0])
    assert not bool(info["resolved_compatible_actions"][0, 3])
    assert not bool(info["resolved_violating_actions"][0, 3])


def test_adaptive_constraint_accepts_disabled_flat_legacy_reward_mix() -> None:
    """Check adaptive constraint accepts disabled flat legacy reward mix."""

    # Disable the legacy reward mix and check that adaptive shaping still uses the resolved cost.
    env = BaseConventionRewardWrapper(
        env=_Env(),
        verifier=_Verifier(),
        r_mix=[0.0, 0.0, 0.0],
        reward_shaping_mode="adaptive_constraint",
        resolved_classifier=_ResolvedClassifier(),
    )
    _, state = env.reset(jax.random.PRNGKey(0))

    _, _, reward, _, info = env.step(
        jax.random.PRNGKey(1),
        state,
        {"agent_0": jnp.array(1), "agent_1": jnp.array(20)},
        adaptive_constraint_lambda=2.5,
    )

    assert reward["agent_0"] == reward["agent_1"] == 1.5
    assert reward["__all__"] == 1.5
    assert info["raw_explicit_violation_cost"].tolist() == [1.0, 1.0]


def test_logged_adaptive_constraint_env_forwards_fixed_lambda() -> None:
    """Check logged adaptive constraint env forwards fixed lambda."""

    # Wrap the adaptive environment with logging and verify its fixed multiplier reaches the reward.
    env = BaseConventionRewardWrapper(
        env=_Env(),
        verifier=_Verifier(),
        r_mix=[(0.0, 0.0, 0.0)],
        reward_shaping_mode="adaptive_constraint",
        resolved_classifier=_ResolvedClassifier(),
    )
    env = ConventionRewardLogWrapper(env)
    _, state = env.reset(jax.random.PRNGKey(0))

    _, _, reward, _, info = env.step(
        jax.random.PRNGKey(1),
        state,
        {"agent_0": jnp.array(1), "agent_1": jnp.array(20)},
        adaptive_constraint_lambda=jnp.array(2.5),
    )

    assert reward["agent_0"] == reward["agent_1"] == 1.5
    assert reward["__all__"] == 1.5
    assert info["raw_explicit_violation_cost"].tolist() == [1.0, 1.0]
    assert info["returned_episode_returns"].tolist() == [0.0, 0.0]


def test_logged_adaptive_constraint_env_forwards_fixed_lambda_under_vmap() -> None:
    """Check logged adaptive constraint env forwards fixed lambda under vmap."""

    # Batch reset and step with the original keys and axes, then check both games’ rewards and costs.
    env = BaseConventionRewardWrapper(
        env=_Env(),
        verifier=_Verifier(),
        r_mix=[(0.0, 0.0, 0.0)],
        reward_shaping_mode="adaptive_constraint",
        resolved_classifier=_ResolvedClassifier(),
    )
    env = ConventionRewardLogWrapper(env)
    reset_keys = jax.random.split(jax.random.PRNGKey(0), 2)
    _, state = jax.vmap(env.reset)(reset_keys)
    step_keys = jax.random.split(jax.random.PRNGKey(1), 2)
    actions = {
        "agent_0": jnp.array([1, 1]),
        "agent_1": jnp.array([20, 20]),
    }

    _, _, reward, _, info = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
        step_keys,
        state,
        actions,
        jnp.array(2.5),
    )

    assert reward["agent_0"].tolist() == [1.5, 1.5]
    assert reward["agent_1"].tolist() == [1.5, 1.5]
    assert info["raw_explicit_violation_cost"].tolist() == [[1.0, 1.0], [1.0, 1.0]]


def test_legacy_reward_mix_path_is_unchanged_when_mode_is_r_mix() -> None:
    """Check legacy reward mix path is unchanged when mode is r mix."""

    # Select legacy reward mixing and require unshaped rewards without adaptive cost metadata.
    env = BaseConventionRewardWrapper(
        env=_Env(),
        verifier=_Verifier(),
        r_mix=[(0.0, 0.0, 0.0)],
        reward_shaping_mode="r_mix",
        resolved_classifier=_ResolvedClassifier(),
    )
    _, state = env.reset(jax.random.PRNGKey(0))

    _, _, reward, _, info = env.step(
        jax.random.PRNGKey(1),
        state,
        {"agent_0": jnp.array(1), "agent_1": jnp.array(20)},
        adaptive_constraint_lambda=2.5,
    )

    assert reward["agent_0"] == reward["agent_1"] == 4.0
    assert reward["__all__"] == 4.0
    assert info["convention_reward"].tolist() == [0.0, 0.0]
    assert "raw_explicit_violation_cost" not in info


def _real_adaptive_env():
    """Build the real two-player environment with the original verifier bundle.

    Returns:
        The adaptive reward wrapper around the real Hanabi environment.
    """

    # Resolve the configured conventions before wrapping the unchanged environment.
    config = {
        "VERIFIER_TYPE": "legacy-h-group-flat",
        "CONVENTIONS": ["play", "critical_save", "gtp", "chop", "2save", "5save"],
    }
    verifier, _ = get_verifier(config)
    base_env = jaxmarl.make("hanabi", num_agents=2)
    env = BaseConventionRewardWrapper(
        env=base_env,
        verifier=verifier,
        r_mix=[(0.0, 0.0, 0.0)] * len(config["CONVENTIONS"]),
        reward_shaping_mode="adaptive_constraint",
        resolved_classifier=ResolvedConventionClassifier(conventions=config["CONVENTIONS"]),
    )
    return env


def test_real_hanabi_adaptive_constraint_smoke_uses_resolved_legal_masks() -> None:
    """Check real hanabi adaptive constraint smoke uses resolved legal masks."""

    # Reset the real wrapper, take the first legal action, and check reward shaping and legal-mask boundaries.
    env = _real_adaptive_env()
    obs, state = env.reset(jax.random.PRNGKey(10))
    del obs
    legal_moves = env.get_legal_moves(state.env_state)
    acting_player = int(jnp.nonzero(state.env_state.cur_player_idx, size=1)[0][0])
    action = int(jnp.argmax(legal_moves[env.agents[acting_player]]))
    actions = {
        env.agents[0]: jnp.array(action if acting_player == 0 else 20),
        env.agents[1]: jnp.array(action if acting_player == 1 else 20),
    }

    _, _, reward, _, info = env.step(
        jax.random.PRNGKey(11),
        state,
        actions,
        adaptive_constraint_lambda=jnp.array(3.0),
    )

    raw_cost = float(info["raw_explicit_violation_cost"][0])
    assert set(
        [
            "resolved_followed",
            "resolved_not_followed",
            "resolved_explicit_violation",
            "resolved_convention_available",
            "resolved_explicit_violation_available",
            "resolved_opportunity",
            "raw_explicit_violation_cost",
            "is_acting_player",
        ]
    ).issubset(info.keys())
    assert info["is_acting_player"].tolist().count(True) == 1
    assert reward[env.agents[0]] == info["env_reward"][0] - 3.0 * raw_cost
    assert reward[env.agents[1]] == info["env_reward"][1] - 3.0 * raw_cost
    assert jnp.logical_and(
        info["resolved_compatible_actions"][0],
        jnp.logical_not(legal_moves[env.agents[acting_player]].astype(jnp.bool_)),
    ).sum() == 0
    assert jnp.logical_and(
        info["resolved_violating_actions"][0],
        jnp.logical_not(legal_moves[env.agents[acting_player]].astype(jnp.bool_)),
    ).sum() == 0
