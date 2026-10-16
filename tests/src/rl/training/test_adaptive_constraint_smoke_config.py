from __future__ import annotations

from functools import partial
from pathlib import Path
import importlib

import jax
import jaxmarl
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

TRAIN_SRC = Path(__file__).resolve().parents[4] / "src" / "rl"

from rl.constraints.adaptive import (
    adaptive_constraint_config,
    build_resolved_classifier_for_config,
    compute_cost_returns_and_advantages,
    compute_decision_constraint_metrics,
    controller_rollout_lambda,
    init_controller_state,
    update_controller_state,
    validate_adaptive_constraint_config,
)
from rl.conventions.base import BaseConventionRewardWrapper
from rl.conventions.resolved import ResolvedConventionClassifier
from rl.conventions.utils import get_verifier
from rl.envs.wrappers import ConventionRewardLogWrapper
from rl.training import training_evaluation, training_loop, training_update

train = importlib.import_module("rl.training.train")


def _compose_constrained_ippo_config(**overrides):
    """Compose the existing constrained IPPO experiment through Hydra.

    Args:
        **overrides: Configuration fields changed by the current scenario.

    Returns:
        Resolved constrained IPPO configuration as a plain mapping."""

    # Clear prior Hydra state before applying the requested experiment overrides.
    GlobalHydra.instance().clear()
    hydra_overrides = [f"{key}={value}" for key, value in overrides.items()]
    with initialize_config_dir(
        version_base=None,
        config_dir=str(TRAIN_SRC / "config"),
    ):
        cfg = compose(
            config_name="ippo_maxent_adaptive_constraint",
            overrides=hydra_overrides,
        )
    return OmegaConf.to_container(cfg, resolve=True)


def _compose_tiny_training_config(**overrides):
    """Bound the production configuration to one small training update.

    Args:
        **overrides: Configuration fields changed by the current scenario.

    Returns:
        Production configuration bounded to the original tiny update."""

    # Keep the production settings while reducing rollout and network sizes for the smoke check.
    config = _compose_constrained_ippo_config(
        NUM_ENVS=1,
        NUM_STEPS=3,
        TOTAL_TIMESTEPS=3,
        LOG_INTERVAL=1,
        UPDATE_EPOCHS=1,
        NUM_MINIBATCHES=1,
        LAYER_WIDTH=8,
        NUM_RNN_LAYERS=1,
        NUM_FF_LAYERS=0,
        NUM_FF_LAYERS_ENCODER=1,
        NUM_FF_LAYERS_DECODER=0,
        RNN=False,
        ANNEAL_LR=False,
        XP_LOGGING=False,
        CHECKPOINTS=False,
        WANDB_MODE="disabled",
        INITIAL_LAMBDA=0.5,
        RCPO_LR=0.25,
        PID_KP=0.25,
        PID_KI=0.1,
        PID_KD=0.5,
        SEED=0,
        **overrides,
    )
    config["SAVE_PATH"] = False
    return config


def _build_logged_env(config):
    """Build the existing convention reward and logging wrappers.

    Args:
        config: Composed training configuration for this scenario.

    Returns:
        Hanabi environment wrapped with adaptive rewards and episode logging."""

    # Construct the verifier before wrapping the environment and its reward logs.
    verifier, _ = get_verifier(config)
    env = BaseConventionRewardWrapper(
        env=jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"]),
        verifier=verifier,
        r_mix=config["R_MIX"],
        reward_shaping_mode=config["REWARD_SHAPING_MODE"],
        resolved_classifier=build_resolved_classifier_for_config(config),
    )
    return ConventionRewardLogWrapper(env)


def _acting_agent_index(hanabi_state) -> int:
    """Translate the acting seat into the environment’s agent index.

    Args:
        hanabi_state: Underlying physical Hanabi state before the action.

    Returns:
        Roster index corresponding to the current acting seat."""

    # Read the physical acting seat before applying the state’s seat order.
    acting_seat = int(jnp.nonzero(hanabi_state.cur_player_idx, size=1)[0][0])
    return int(hanabi_state.seat_order[acting_seat])


def _actions_for_acting_agent(env, acting_agent: int, action: int):
    """Assign the selected action and idle actions to the agent mapping.

    Args:
        env: Wrapped Hanabi environment.
        acting_agent: Index of the agent that acts on this turn.
        action: Action ID assigned to the acting agent.

    Returns:
        Per-agent actions with the chosen action assigned to the acting agent."""

    # Keep agent order while replacing only the acting agent’s idle action.
    return {
        agent: jnp.asarray(action if idx == acting_agent else 20)
        for idx, agent in enumerate(env.agents)
    }


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_tiny_h_group_training_completes_one_update(num_players, monkeypatch) -> None:
    """Two real games reach rollout, RCPO update, and actor optimization.

    Args:
        num_players: Player topology selected by the parametrized scenario.
        monkeypatch: Pytest fixture for scoped replacement of external effects.
    """

    # Carry two real game states through the production rollout and optimizer.
    config = _compose_tiny_training_config(CONSTRAINT_CONTROLLER="rcpo")
    config.update(NUM_ENVS=2, NUM_STEPS=2, TOTAL_TIMESTEPS=4)
    config["ENV_KWARGS"] = {"num_agents": num_players}
    for field in (
        "CONVENTIONS",
        "R_MIX",
        "CONV_BELIEF_INJECTION",
        "CONV_AWARE_OBS",
        "CONV_AWARE_BELIEF_MODEL",
        "CONV_WEIGHT",
        "CONV_PI_INJECTION",
        "CONV_ACTION_LOSS_MASKS",
        "CONV_ACTION_MASKING_COEF",
    ):
        config.pop(field, None)
    config["VERIFIER_TYPE"] = "h-group"
    logged = []
    monkeypatch.setattr(train.wandb, "log", lambda values: logged.append(values))
    monkeypatch.setattr(training_loop, "save_model_checkpoint", lambda *args: None)

    out = train.make_train(
        config,
        run_name=f"h-group-{num_players}p-smoke",
        wandb_run_name=f"h-group-{num_players}p-smoke",
    )(jax.random.PRNGKey(0))

    # Read the completed production carry after its device work has finished.
    runner, completed_updates = jax.tree.map(
        lambda value: value[0], out["update_states"]
    )
    assert int(completed_updates) == 1
    assert int(runner[0].step) == 1
    assert all(np.isfinite(value).all() for value in jax.tree.leaves(runner[0].params))
    assert runner[2].env_state.env_state.turn.tolist() == [2, 2]
    assert runner[2].hsm_state.hand_card_ids.shape == (
        2, num_players, 5 if num_players <= 3 else 4
    )
    assert bool(runner[8].has_prev_j)
    summaries = {key: value for record in logged for key, value in record.items()}
    for name in ("hsm_follow", "hsm_violation", "hsm_unresolved", "hsm_capacity_overflow"):
        assert np.isfinite(summaries[f"0/{name}"])
    # A completed optimizer step must not hide unusable HSM classifications.
    assert float(summaries["0/hsm_capacity_overflow"]) == 0.0
    assert float(summaries["0/hsm_unresolved"]) == 0.0


def test_h_group_training_runs_only_raw_score_evaluation(monkeypatch, capsys) -> None:
    """HSM training schedules one raw score pass without convention metrics.

    Args:
        monkeypatch: Pytest fixture for scoped replacement of external effects.
        capsys: Pytest fixture that captures the emitted evaluation report.
    """

    # Exercise HSM evaluation scheduling and check the emitted raw-score report.

    config = _compose_tiny_training_config(CONSTRAINT_CONTROLLER="rcpo")
    config["XP_LOGGING"] = True
    for field in (
        "CONVENTIONS",
        "R_MIX",
        "CONV_BELIEF_INJECTION",
        "CONV_AWARE_OBS",
        "CONV_AWARE_BELIEF_MODEL",
        "CONV_WEIGHT",
        "CONV_PI_INJECTION",
        "CONV_ACTION_LOSS_MASKS",
        "CONV_ACTION_MASKING_COEF",
    ):
        config.pop(field, None)
    config.update(
        {
            "VERIFIER_TYPE": "h-group",
            "EVAL_NUM_GAMES": 1,
        }
    )
    logged: list[dict] = []
    monkeypatch.setattr(training_update, "log_global_metrics", lambda *args: None)
    monkeypatch.setattr(training_loop, "save_model_checkpoint", lambda *args: None)
    monkeypatch.setattr(train.wandb, "log", lambda values: logged.append(values))

    train.make_train(
        config,
        run_name="h-group-eval-smoke",
        wandb_run_name="h-group-eval-smoke",
    )(jax.random.PRNGKey(0))

    output = capsys.readouterr().out
    assert output.count("[eval] Joint policies") == 1
    assert not any("FracConvention" in key for values in logged for key in values)


def test_h_group_belief_training_does_not_schedule_belief_evaluation(
    monkeypatch,
) -> None:
    """HSM belief training omits the unsupported convention-evaluation job.

    Args:
        monkeypatch: Pytest fixture for scoped replacement of external effects.
    """

    # Guard the legacy belief callback and check the existing HSM scheduling branch.

    config = _compose_tiny_training_config(CONSTRAINT_CONTROLLER="rcpo")
    for field in (
        "CONVENTIONS",
        "R_MIX",
        "CONV_BELIEF_INJECTION",
        "CONV_AWARE_OBS",
        "CONV_AWARE_BELIEF_MODEL",
        "CONV_WEIGHT",
        "CONV_PI_INJECTION",
        "CONV_ACTION_LOSS_MASKS",
        "CONV_ACTION_MASKING_COEF",
    ):
        config.pop(field, None)
    config.update(
        {
            "VERIFIER_TYPE": "h-group",
            "TRAIN_POLICY": False,
            "TRAIN_BELIEF_MODEL": True,
            "BM_NUM_STEPS": 3,
            "BM_TOTAL_TIMESTEPS": 3,
            "DEBUG": True,
        }
    )

    def reject_belief_evaluation(*args, **kwargs):
        """Fail if the scheduling scenario invokes belief evaluation.

        Args:
            **kwargs: Arguments forwarded by the observed production call.
        """

        # Raise immediately so an unexpected legacy callback cannot pass silently.
        raise AssertionError("HSM training scheduled belief-model evaluation")

    monkeypatch.setattr(
        training_evaluation, "evaluate_belief_models", reject_belief_evaluation
    )
    monkeypatch.setattr(training_loop, "save_model_checkpoint", lambda *args: None)
    monkeypatch.setattr(train.wandb, "log", lambda *args, **kwargs: None)

    result = train.make_train(
        config,
        run_name="h-group-belief-smoke",
        wandb_run_name="h-group-belief-smoke",
    )(jax.random.PRNGKey(0))

    assert "update_states" in result


def test_constrained_high_entropy_ippo_config_composes_and_validates() -> None:
    """Verify that constrained high entropy ippo config composes and validates."""

    # Compose the production experiment before checking its resolved training settings.
    config = _compose_constrained_ippo_config()

    validate_adaptive_constraint_config(config)
    adaptive_config = adaptive_constraint_config(config)

    assert config["REWARD_SHAPING_MODE"] == "adaptive_constraint"
    assert adaptive_config.controller == "fixed_lambda"
    assert isinstance(
        build_resolved_classifier_for_config(config),
        ResolvedConventionClassifier,
    )
    assert config["ENV_NAME"] == "hanabi"
    assert config["ENV_KWARGS"] == {"num_agents": 2}
    assert config["ENT_COEF"] == pytest.approx(0.05)
    assert config["GAE_LAMBDA"] == pytest.approx(0.9)
    assert "prompt" not in config["CONVENTIONS"]
    assert config["R_MIX"] is False
    assert config["CONV_PI_INJECTION"] is False
    assert config["CONV_ACTION_LOSS_MASKS"] is False
    assert config["CONV_ACTION_MASKING_COEF"] == pytest.approx(0.0)


@pytest.mark.parametrize("controller", ["fixed_lambda", "rcpo", "pi", "pid"])
def test_constrained_high_entropy_ippo_config_selects_supported_controllers(
    controller,
) -> None:
    """Verify that constrained high entropy ippo config selects supported controllers.

    Args:
        controller: Controller method selected by the scenario.
    """

    # Override the controller through Hydra and validate the resulting configuration.
    config = _compose_constrained_ippo_config(CONSTRAINT_CONTROLLER=controller)

    validate_adaptive_constraint_config(config)

    assert adaptive_constraint_config(config).controller == controller


def test_constrained_config_fixed_lambda_smoke_steps_wrapped_hanabi_env() -> None:
    """Verify that constrained config fixed lambda smoke steps wrapped hanabi env."""

    # Take a legal action with a fixed multiplier and check each agent’s shaped reward.
    config = _compose_constrained_ippo_config(INITIAL_LAMBDA=2.0)
    env = _build_logged_env(config)
    _, state = env.reset(jax.random.PRNGKey(0))
    hanabi_state = state.env_state.env_state
    legal_moves = env.get_legal_moves(hanabi_state)
    acting_agent = _acting_agent_index(hanabi_state)
    action = int(jnp.argmax(legal_moves[env.agents[acting_agent]]))
    actions = _actions_for_acting_agent(env, acting_agent, action)
    controller_state = init_controller_state(config)

    _, _, reward, _, info = env.step(
        jax.random.PRNGKey(1),
        state,
        actions,
        adaptive_constraint_lambda=controller_rollout_lambda(controller_state, config),
    )

    raw_cost = float(info["raw_explicit_violation_cost"][0])
    assert info["is_acting_player"].tolist().count(True) == 1
    assert reward[env.agents[0]] == info["env_reward"][0] - 2.0 * raw_cost
    assert reward[env.agents[1]] == info["env_reward"][1] - 2.0 * raw_cost


def _violating_actions(config, env, hanabi_state, legal_moves, acting_agent):
    """Select a resolved violation for the existing smoke scenario.

    Args:
        config: Composed training configuration for this scenario.
        env: Wrapped Hanabi environment.
        hanabi_state: Underlying physical Hanabi state before the action.
        legal_moves: Current legal action masks indexed by agent name.
        acting_agent: Index of the agent that acts on this turn.

    Returns:
        Per-agent actions selecting the resolved violating action."""

    # Classify the legal action mask before assigning the chosen violation to the acting agent.
    violating_action = int(
        build_resolved_classifier_for_config(config)
        .classify(
            hanabi_state,
            legal_moves[env.agents[acting_agent]],
            actions=jnp.asarray([10, 20]),
        )
        .violating_actions.argmax()
    )
    actions = _actions_for_acting_agent(env, acting_agent, violating_action)
    return actions


@pytest.mark.parametrize("controller", ["rcpo", "pid"])
def test_constrained_config_lagrangian_controller_smoke_updates_from_wrapper_metrics(
    controller,
) -> None:
    """Verify that constrained config lagrangian controller smoke updates from wrapper metrics.

    Args:
        controller: Controller method selected by the scenario.
    """

    # Take a violating action, collect decision metrics, and update the selected controller.
    config = _compose_constrained_ippo_config(
        CONSTRAINT_CONTROLLER=controller,
        INITIAL_LAMBDA=2.0,
    )
    env = _build_logged_env(config)
    _, env_state = env.reset(jax.random.PRNGKey(0))
    state = init_controller_state(config)
    rollout_lambda = controller_rollout_lambda(state, config)
    hanabi_state = env_state.env_state.env_state
    legal_moves = env.get_legal_moves(hanabi_state)
    acting_agent = _acting_agent_index(hanabi_state)
    actions = _violating_actions(config, env, hanabi_state, legal_moves, acting_agent)

    _, _, reward, _, info = env.step(
        jax.random.PRNGKey(1),
        env_state,
        actions,
        adaptive_constraint_lambda=rollout_lambda,
    )
    metrics = compute_decision_constraint_metrics(
        jax.tree.map(lambda value: value[jnp.newaxis, ...], info),
        jnp.zeros((1, env.num_agents), dtype=bool),
        adaptive_lambda=state.lagrange_multiplier,
        objective=adaptive_constraint_config(config).objective,
        alpha_global=adaptive_constraint_config(config).alpha_global,
        alpha_cond=adaptive_constraint_config(config).alpha_cond,
        eps=adaptive_constraint_config(config).eps,
    )

    updated_state, logs = update_controller_state(
        state,
        metrics,
        config,
    )

    assert rollout_lambda == pytest.approx(0.0)
    assert reward[env.agents[0]] == pytest.approx(info["env_reward"][0])
    assert reward[env.agents[1]] == pytest.approx(info["env_reward"][1])
    assert metrics["constraint_T"] == pytest.approx(1.0)
    assert metrics["constraint_V"] == pytest.approx(1.0)
    assert logs["controller_method"] == controller
    assert updated_state.lagrange_multiplier > state.lagrange_multiplier
    assert bool(updated_state.has_prev_j)


def _capture_cost_call(
    calls, controller, reward_shape, raw_cost, actor, opportunity, done, advantages
) -> None:
    """Record cost-target inputs and outputs from the compiled update.

    Args:
        calls: Host-side collection of observed production calls.
        controller: Controller method selected by the scenario.
        reward_shape: Shape of the reward advantages passed to the production update.
        raw_cost: Recorded explicit violation costs.
        actor: Mask identifying each acting player row.
        opportunity: Mask identifying resolved convention opportunities.
        done: Episode completion flags before each recorded transition.
        advantages: Advantages returned by the observed production calculation.
    """

    # Copy callback values to host arrays before recording their shapes and controller.
    calls.append(
        {
            "raw_cost": np.asarray(raw_cost),
            "is_acting_player": np.asarray(actor),
            "resolved_opportunity": np.asarray(opportunity),
            "pre_transition_done": np.asarray(done),
            "cost_advantages": np.asarray(advantages),
            "raw_cost_shape": raw_cost.shape,
            "pre_transition_done_shape": done.shape,
            "reward_advantage_shape": reward_shape,
            "controller": controller,
        }
    )


def _spy_cost_advantages(
    calls, original, info, pre_transition_done, reward_advantages, config, **kwargs
):
    """Observe the existing cost calculation without replacing its result.

    Args:
        calls: Host-side collection of observed production calls.
        original: Original production helper called by the observer.
        info: Wrapper metrics supplied to the cost calculation.
        pre_transition_done: Episode completion flags before each transition.
        reward_advantages: Reward advantages supplied to the actor update.
        config: Composed training configuration for this scenario.
        **kwargs: Arguments forwarded by the observed production call.

    Returns:
        Cost advantages returned unchanged by the observed helper."""

    # Call the real cost helper before recording its inputs and computed advantages.
    advantages = original(
        info, pre_transition_done, reward_advantages, config, **kwargs
    )
    callback = partial(
        _capture_cost_call,
        calls,
        config["CONSTRAINT_CONTROLLER"],
        reward_advantages.shape,
    )
    jax.debug.callback(
        callback,
        info["raw_explicit_violation_cost"],
        info["is_acting_player"],
        info["resolved_opportunity"],
        pre_transition_done,
        advantages,
    )
    return advantages


def _capture_actor_call(
    calls, controller, rewards, mask, costs, multiplier, advantages
) -> None:
    """Record actor-objective inputs and outputs from the compiled update.

    Args:
        calls: Host-side collection of observed production calls.
        controller: Controller method selected by the scenario.
        rewards: Recorded reward advantages.
        mask: Mask selecting acting player rows for the actor objective.
        costs: Cost advantages supplied to the actor update.
        multiplier: Controller multiplier applied to the cost advantages.
        advantages: Advantages returned by the observed production calculation.
    """

    # Copy callback values to host arrays so the completed actor calculation can be checked.
    calls.append(
        {
            "reward_advantages": np.asarray(rewards),
            "actor_mask": np.asarray(mask),
            "cost_advantages": np.asarray(costs),
            "lagrange_multiplier": np.asarray(multiplier),
            "actor_advantages": np.asarray(advantages),
            "reward_advantage_shape": rewards.shape,
            "actor_mask_shape": mask.shape,
            "cost_advantage_shape": costs.shape,
            "controller": controller,
        }
    )


def _spy_actor_advantages(calls, original, rewards, mask, costs, multiplier, config):
    """Observe the existing actor calculation without replacing its result.

    Args:
        calls: Host-side collection of observed production calls.
        original: Original production helper called by the observer.
        rewards: Recorded reward advantages.
        mask: Mask selecting acting player rows for the actor objective.
        costs: Cost advantages supplied to the actor update.
        multiplier: Controller multiplier applied to the cost advantages.
        config: Composed training configuration for this scenario.

    Returns:
        Actor advantages returned unchanged by the observed helper."""

    # Call the real actor helper before recording reward, cost, and multiplier inputs.
    advantages = original(rewards, mask, costs, multiplier, config)
    callback = partial(_capture_actor_call, calls, config["CONSTRAINT_CONTROLLER"])
    jax.debug.callback(callback, rewards, mask, costs, multiplier, advantages)
    return advantages


def _expected_constraint_facts(config, cost_call):
    """Derive the existing expected decision totals from recorded rollout values.

    Args:
        config: Composed training configuration for this scenario.
        cost_call: Recorded inputs and outputs of the production cost helper.

    Returns:
        Raw costs, done mask, active rows, totals, controller settings, and objective."""

    # Exclude finished and non-acting rows before computing the configured objective.
    raw_cost = cost_call["raw_cost"]
    actor = cost_call["is_acting_player"].astype(bool)
    done = cost_call["pre_transition_done"].astype(bool)
    opportunity = cost_call["resolved_opportunity"].astype(bool)
    active = actor & ~done
    totals = (
        float(active.sum()),
        float((active & opportunity).sum()),
        float((active * raw_cost).sum()),
    )
    adaptive = adaptive_constraint_config(config)
    selected = max(
        totals[2] / (adaptive.alpha_global * totals[0] + adaptive.eps),
        totals[2] / (adaptive.alpha_cond * totals[1] + adaptive.eps),
    )
    return raw_cost, done, active, totals, adaptive, selected


def _assert_controller_result(
    controller, config, state, metric, cost_call, raw_cost, done, adaptive, selected
) -> None:
    """Check controller feedback against the recorded rollout costs.

    Args:
        controller: Controller method selected by the scenario.
        config: Composed training configuration for this scenario.
        state: Controller state returned by the completed update.
        metric: Numerical metrics emitted by the completed training update.
        cost_call: Recorded inputs and outputs of the production cost helper.
        raw_cost: Recorded explicit violation costs.
        done: Episode completion flags before each recorded transition.
        adaptive: Normalized adaptive controller settings.
        selected: Expected selected constraint objective.
    """

    # Reconstruct the cost targets before checking fixed or adaptive multiplier behavior.
    _, expected_costs = compute_cost_returns_and_advantages(
        jnp.asarray(raw_cost),
        jnp.asarray(done),
        gamma=config["GAMMA"],
        gae_lambda=config["GAE_LAMBDA"],
    )
    if controller == "fixed_lambda":
        assert np.allclose(cost_call["cost_advantages"], 0.0)
        assert state.lagrange_multiplier == pytest.approx(0.5)
        assert not bool(state.has_prev_j)
        return
    assert np.allclose(cost_call["cost_advantages"], np.asarray(expected_costs))
    assert bool(state.has_prev_j)
    assert metric["lambda_before_update"] == pytest.approx(0.5)
    error = selected - 1.0
    gain = (
        adaptive.rcpo_lr if controller == "rcpo" else adaptive.pid_kp + adaptive.pid_ki
    )
    expected = np.clip(0.5 + gain * error, 0.0, adaptive.max_lambda)
    assert metric["lambda_clamped_after_update"] == pytest.approx(expected)
    assert state.lagrange_multiplier == pytest.approx(expected)


def _assert_training_result(
    controller, config, state, metric, cost_call, actor_call, original_actor
) -> None:
    """Check the recorded rollout, controller, and actor results together.

    Args:
        controller: Controller method selected by the scenario.
        config: Composed training configuration for this scenario.
        state: Controller state returned by the completed update.
        metric: Numerical metrics emitted by the completed training update.
        cost_call: Recorded inputs and outputs of the production cost helper.
        actor_call: Recorded inputs and outputs of the production actor helper.
        original_actor: Original actor helper used to check recorded inputs.
    """

    # Check decision counts before comparing controller feedback and the actor objective.
    raw_cost, done, active, totals, adaptive, selected = _expected_constraint_facts(
        config, cost_call
    )
    assert cost_call["raw_cost_shape"] == (3, 2)
    assert cost_call["pre_transition_done_shape"] == (3, 2)
    assert actor_call["cost_advantage_shape"] == (3, 2)
    assert totals[0] < float((~done).sum())
    assert tuple(
        metric[key] for key in ("constraint_T", "constraint_O", "constraint_V")
    ) == pytest.approx(totals)
    assert bool(done.any()) and not bool((active & done).any())
    _assert_controller_result(
        controller, config, state, metric, cost_call, raw_cost, done, adaptive, selected
    )
    expected_actor = original_actor(
        *(
            jnp.asarray(actor_call[key])
            for key in (
                "reward_advantages",
                "actor_mask",
                "cost_advantages",
                "lagrange_multiplier",
            )
        ),
        config,
    )
    assert np.allclose(actor_call["actor_advantages"], np.asarray(expected_actor))
    assert metric["constraint_selected_objective"] == pytest.approx(selected)
    assert "lambda_before_update" in metric
    assert "lambda_clamped_after_update" in metric
    assert jnp.isfinite(metric["loss"]["loss_actor"])
    assert jnp.isfinite(metric["loss"]["total_loss"])


@pytest.mark.parametrize("controller", ["fixed_lambda", "rcpo", "pi"])
def test_tiny_real_training_update_smokes_adaptive_rollout_to_actor_loss(
    controller, monkeypatch
) -> None:
    """Verify that tiny real training update smokes adaptive rollout to actor loss.

    Args:
        controller: Controller method selected by the scenario.
        monkeypatch: Pytest fixture for scoped replacement of external effects.
    """

    # Record the bounded rollout and actor update before checking controller feedback.
    config = _compose_tiny_training_config(CONSTRAINT_CONTROLLER=controller)
    cost_calls, actor_calls, metrics = [], [], []
    original_cost = training_update.compute_training_cost_advantages
    original_actor = training_update.normalize_and_combine_actor_advantages
    monkeypatch.setattr(
        training_update,
        "compute_training_cost_advantages",
        partial(_spy_cost_advantages, cost_calls, original_cost),
    )
    monkeypatch.setattr(
        training_update,
        "normalize_and_combine_actor_advantages",
        partial(_spy_actor_advantages, actor_calls, original_actor),
    )
    monkeypatch.setattr(training_update, "log_convention_metrics", lambda *args: None)
    monkeypatch.setattr(
        training_update,
        "log_global_metrics",
        lambda value, *args: metrics.append(value),
    )
    monkeypatch.setattr(training_loop, "save_model_checkpoint", lambda *args: None)
    monkeypatch.setattr(train.wandb, "log", lambda *args, **kwargs: None)
    with jax.disable_jit(False):
        output = train.make_train(
            config, run_name="adaptive-smoke", wandb_run_name="adaptive-smoke"
        )(jax.random.PRNGKey(0))
    update_state = jax.tree.map(lambda value: value[0], output["update_states"])
    _assert_training_result(
        controller,
        config,
        update_state[0][8],
        metrics[-1],
        cost_calls[-1],
        actor_calls[-1],
        original_actor,
    )
