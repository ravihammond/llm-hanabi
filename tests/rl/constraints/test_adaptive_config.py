from __future__ import annotations

from pathlib import Path
import importlib

import pytest
import jax.numpy as jnp
import yaml

TRAIN_SRC = Path(__file__).resolve().parents[3] / "src" / "rl"

from rl.constraints.adaptive import (
    adaptive_constraint_config,
    combine_reward_cost_advantages,
    build_resolved_classifier_for_config,
    controller_rollout_lambda,
    compute_cost_returns_and_advantages,
    ppo_lagrangian_advantages_enabled,
    init_controller_state,
    compute_decision_constraint_metrics,
    update_controller_state,
)
from rl.constraints import adaptive as canonical_adaptive
from rl.conventions.resolved import ResolvedConventionClassifier
from rl.training.hdr import ippo_hdr_setup
from rl.training import training_setup

train = importlib.import_module("rl.training.train")
ippo_hdr = importlib.import_module("rl.training.hdr.ippo_hdr")


def test_adaptive_constraint_controller_code_lives_in_constraints_package() -> None:
    """Verify that adaptive constraint controller code lives in constraints package."""

    # Check the public controller function keeps its canonical module owner.
    assert (
        canonical_adaptive.update_controller_state.__module__ == "rl.constraints.adaptive"
    )


def _adaptive_config(**overrides):
    """Build the supported adaptive configuration with explicit overrides.

    Args:
        **overrides: Configuration fields changed by the current scenario.

    Returns:
        Adaptive controller settings with the requested overrides."""

    # Start with the shared adaptive defaults before applying each scenario’s overrides.
    config = {
        "REWARD_SHAPING_MODE": "adaptive_constraint",
        "ENV_KWARGS": {"num_agents": 2},
        "CONVENTIONS": ["play", "gtp", "chop"],
        "R_MIX": [(0.0, 0.0, 0.0)] * 3,
        "CONV_PI_INJECTION": ["None"] * 3,
        "CONV_ACTION_LOSS_MASKS": ["None"] * 3,
        "CONV_ACTION_MASKING_COEF": 0.0,
        "INITIAL_LAMBDA": 0.25,
        "MAX_LAMBDA": 100.0,
    }
    config.update(overrides)
    return config


def _naming_config(**overrides):
    """Build the minimal configuration used by run-name checks.

    Args:
        **overrides: Configuration fields changed by the current scenario.

    Returns:
        Minimal naming configuration with the requested overrides."""

    # Keep naming inputs independent of environment construction.
    config = {
        "TRAIN_POLICY": True,
        "TRAIN_BELIEF_MODEL": False,
        "OBL": False,
        "CRITIC_CENTRALIZED": False,
        "ENV_KWARGS": {"num_agents": 2},
        "CONVENTIONS": ["play", "chop"],
        "R_MIX": False,
    }
    config.update(overrides)
    return config


def _make_train_config(**overrides):
    """Build the configuration needed to reach wrapper construction.

    Args:
        **overrides: Configuration fields changed by the current scenario.

    Returns:
        Training configuration needed to construct the wrapper."""

    # Extend the naming defaults with the existing environment and convention settings.
    config = _naming_config(
        CONVENTIONS=["play", "chop"],
        R_MIX=False,
        CONV_ACTION_LOSS_MASKS=False,
        CONV_PI_INJECTION=False,
        REWARD_SHAPING_MODE="r_mix",
        ENV_NAME="hanabi",
        ENV_KWARGS={"num_agents": 2},
    )
    config.update(overrides)
    return config


def test_builds_resolved_classifier_for_valid_adaptive_config() -> None:
    """Verify that builds resolved classifier for valid adaptive config."""

    # Build the classifier from a supported configuration before checking its public type.
    classifier = build_resolved_classifier_for_config(_adaptive_config())

    assert isinstance(classifier, ResolvedConventionClassifier)


def test_adaptive_config_helper_exposes_controller_defaults() -> None:
    """Verify that adaptive config helper exposes controller defaults."""

    # Read normalized settings and compare each default with the established contract.
    adaptive_config = adaptive_constraint_config(_adaptive_config())

    assert adaptive_config.controller == "fixed_lambda"
    assert adaptive_config.objective == "balanced_max"
    assert adaptive_config.initial_lambda == pytest.approx(0.25)
    assert adaptive_config.max_lambda == pytest.approx(100.0)
    assert adaptive_config.rcpo_lr == pytest.approx(0.01)
    assert adaptive_config.pid_kp == pytest.approx(0.05)
    assert adaptive_config.pid_ki == pytest.approx(0.005)
    assert adaptive_config.pid_kd == pytest.approx(0.0)


def test_fixed_lambda_controller_state_initializes_and_does_not_update() -> None:
    """Verify that fixed lambda controller state initializes and does not update."""

    # Initialize the fixed multiplier, submit metrics, and confirm it remains fixed.
    state = init_controller_state(_adaptive_config(INITIAL_LAMBDA=0.75))

    assert state.lagrange_multiplier == pytest.approx(0.75)
    assert state.previous_selected_objective == pytest.approx(0.0)
    assert state.pid_integral == pytest.approx(0.0)
    assert state.pid_derivative == pytest.approx(0.0)
    assert not bool(state.has_prev_j)
    assert controller_rollout_lambda(
        state, _adaptive_config(INITIAL_LAMBDA=0.75)
    ) == pytest.approx(0.75)

    updated_state, logs = update_controller_state(
        state,
        {"constraint_selected_objective": jnp.array(9.0)},
        _adaptive_config(INITIAL_LAMBDA=0.75),
    )

    assert updated_state == state
    assert logs["controller_method"] == "fixed_lambda"
    assert logs["lambda_before_update"] == pytest.approx(0.75)
    assert logs["lambda_clamped_after_update"] == pytest.approx(0.75)


def test_base_config_defines_controller_defaults() -> None:
    """Verify that base config defines controller defaults."""

    # Load the committed base configuration before checking the controller settings.
    base_config = yaml.safe_load((TRAIN_SRC / "config" / "base.yaml").read_text())

    assert base_config["CONSTRAINT_CONTROLLER"] == "fixed_lambda"
    assert base_config["RCPO_LR"] == pytest.approx(0.01)
    assert base_config["PID_KP"] == pytest.approx(0.05)
    assert base_config["PID_KI"] == pytest.approx(0.005)
    assert base_config["PID_KD"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "r_mix, expected_has_tag",
    [
        (False, False),
        ([0.0, 0.0, 0.0], False),
        ([0.0, 0.2, 0.0], True),
        ([(0.0, 0.0, 0.0)], False),
        ([(0.0, 0.0, 0.0), (0.0, 0.2, 0.0)], True),
    ],
)
@pytest.mark.parametrize("training_module", [train, ippo_hdr])
def test_training_run_naming_uses_normalized_legacy_reward_mix(
    training_module,
    r_mix,
    expected_has_tag,
) -> None:
    """Verify that training run naming uses normalized legacy reward mix.

    Args:
        training_module: Existing trainer module whose configuration boundary is checked.
        r_mix: Legacy reward-mix spelling supplied by the parametrized scenario.
        expected_has_tag: Whether the normalized mix should add a naming tag.
    """

    # Generate the run name and tags from each supported reward-mix spelling.
    run_name, tags = training_module._get_run_name_and_tags(_naming_config(R_MIX=r_mix))

    assert ("_R_MIX" in run_name) is expected_has_tag
    assert ("R_MIX" in tags) is expected_has_tag


@pytest.mark.parametrize(
    "r_mix, expected",
    [
        (False, [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]),
        ([0.0, 0.2, 0.0], [(0.0, 0.2, 0.0), (0.0, 0.2, 0.0)]),
        ([(0.0, 0.2, 0.0)], [(0.0, 0.2, 0.0), (0.0, 0.2, 0.0)]),
        (
            [(0.0, 0.1, 0.0), (0.0, 0.2, 0.0)],
            [(0.0, 0.1, 0.0), (0.0, 0.2, 0.0)],
        ),
    ],
)
@pytest.mark.parametrize("training_module", [train, ippo_hdr])
def test_training_make_train_passes_normalized_reward_mix_to_wrapper(
    monkeypatch,
    training_module,
    r_mix,
    expected,
) -> None:
    """Verify that training make train passes normalized reward mix to wrapper.

    Args:
        monkeypatch: Pytest fixture for scoped replacement of external effects.
        training_module: Existing trainer module whose configuration boundary is checked.
        r_mix: Legacy reward-mix spelling supplied by the parametrized scenario.
        expected: Expected normalized reward mix.
    """

    # Stop at wrapper construction to inspect the normalized mix without running training.
    captured = {}

    class WrapperConstructed(RuntimeError):
        pass

    def capture_wrapper(**kwargs):
        """Record the reward mix and stop before environment execution.

        Args:
            **kwargs: Arguments forwarded by the observed production call.
        """

        # Capture the wrapper argument before raising the local construction sentinel.
        captured["r_mix"] = kwargs["r_mix"]
        raise WrapperConstructed

    setup_module = training_setup if training_module is train else ippo_hdr_setup
    monkeypatch.setattr(setup_module.jaxmarl, "make", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        setup_module,
        "get_verifier",
        lambda config: (object(), ["play", "chop"]),
    )
    monkeypatch.setattr(setup_module, "BaseConventionRewardWrapper", capture_wrapper)

    with pytest.raises(WrapperConstructed):
        training_module.make_train(
            _make_train_config(R_MIX=r_mix),
            run_name="test",
            wandb_run_name="test",
        )

    assert captured["r_mix"] == expected


def test_rejects_unknown_reward_shaping_mode() -> None:
    """Verify that rejects unknown reward shaping mode."""

    # Supply the unsupported setting and check the existing validation error.
    with pytest.raises(ValueError, match="REWARD_SHAPING_MODE"):
        build_resolved_classifier_for_config(
            _adaptive_config(REWARD_SHAPING_MODE="lagrangian")
        )


def test_rejects_unknown_controller_method() -> None:
    """Verify that rejects unknown controller method."""

    # Supply the unsupported setting and check the existing validation error.
    with pytest.raises(ValueError, match="CONSTRAINT_CONTROLLER"):
        build_resolved_classifier_for_config(
            _adaptive_config(CONSTRAINT_CONTROLLER="bang_bang")
        )


def test_rcpo_controller_increases_lambda_from_selected_objective_error() -> None:
    """Verify that rcpo controller increases lambda from selected objective error."""

    # Apply an above-target measurement and check the multiplier and logged update.
    config = _adaptive_config(
        CONSTRAINT_CONTROLLER="rcpo", INITIAL_LAMBDA=0.5, RCPO_LR=0.25
    )
    state = init_controller_state(config)

    updated_state, logs = update_controller_state(
        state,
        {"constraint_selected_objective": jnp.array(3.0)},
        config,
    )

    assert updated_state.lagrange_multiplier == pytest.approx(1.0)
    assert updated_state.previous_selected_objective == pytest.approx(3.0)
    assert bool(updated_state.has_prev_j)
    assert logs["controller_method"] == "rcpo"
    assert logs["selected_objective"] == pytest.approx(3.0)
    assert logs["objective_error"] == pytest.approx(2.0)
    assert logs["rcpo_lr"] == pytest.approx(0.25)
    assert logs["lambda_before_update"] == pytest.approx(0.5)
    assert logs["lambda_raw_after_update"] == pytest.approx(1.0)
    assert logs["lambda_clamped_after_update"] == pytest.approx(1.0)


def test_builds_resolved_classifier_for_rcpo_adaptive_config() -> None:
    """Verify that builds resolved classifier for rcpo adaptive config."""

    # Select RCPO while retaining the same resolved-classifier interface.
    classifier = build_resolved_classifier_for_config(
        _adaptive_config(CONSTRAINT_CONTROLLER="rcpo")
    )

    assert isinstance(classifier, ResolvedConventionClassifier)


@pytest.mark.parametrize(
    "selected_objective, expected_lambda",
    [
        (0.0, 0.25),
        (1.0, 0.5),
    ],
)
def test_rcpo_controller_decreases_or_holds_lambda_from_selected_objective_error(
    selected_objective,
    expected_lambda,
) -> None:
    """Verify that rcpo controller decreases or holds lambda from selected objective error.

    Args:
        selected_objective: Constraint measurement supplied to the controller.
        expected_lambda: Expected multiplier after the update.
    """

    # Vary the objective around its target and compare the resulting multiplier.
    config = _adaptive_config(
        CONSTRAINT_CONTROLLER="rcpo", INITIAL_LAMBDA=0.5, RCPO_LR=0.25
    )
    state = init_controller_state(config)

    updated_state, logs = update_controller_state(
        state,
        {"constraint_selected_objective": jnp.array(selected_objective)},
        config,
    )

    assert updated_state.lagrange_multiplier == pytest.approx(expected_lambda)
    assert logs["lambda_clamped_after_update"] == pytest.approx(expected_lambda)


@pytest.mark.parametrize(
    "initial_lambda, selected_objective, expected_raw, expected_clamped",
    [
        (0.1, 0.0, -0.9, 0.0),
        (0.9, 3.0, 2.9, 1.0),
    ],
)
def test_rcpo_controller_clamps_lambda_to_configured_range(
    initial_lambda,
    selected_objective,
    expected_raw,
    expected_clamped,
) -> None:
    """Verify that rcpo controller clamps lambda to configured range.

    Args:
        initial_lambda: Multiplier before the update.
        selected_objective: Constraint measurement supplied to the controller.
        expected_raw: Expected multiplier before clamping.
        expected_clamped: Expected multiplier after clamping.
    """

    # Drive the raw update past each bound and check both raw and clamped values.
    config = _adaptive_config(
        CONSTRAINT_CONTROLLER="rcpo",
        INITIAL_LAMBDA=initial_lambda,
        MAX_LAMBDA=1.0,
        RCPO_LR=1.0,
    )
    state = init_controller_state(config)

    updated_state, logs = update_controller_state(
        state,
        {"constraint_selected_objective": jnp.array(selected_objective)},
        config,
    )

    assert updated_state.lagrange_multiplier == pytest.approx(expected_clamped)
    assert logs["lambda_raw_after_update"] == pytest.approx(expected_raw)
    assert logs["lambda_clamped_after_update"] == pytest.approx(expected_clamped)


def test_pi_controller_uses_proportional_and_integral_terms_without_derivative() -> (
    None
):
    """Verify that pi controller uses proportional and integral terms without derivative."""

    # Give PI a measurement and verify that the derivative gain contributes nothing.
    config = _adaptive_config(
        CONSTRAINT_CONTROLLER="pi",
        INITIAL_LAMBDA=0.5,
        MAX_LAMBDA=10.0,
        PID_KP=0.25,
        PID_KI=0.1,
        PID_KD=99.0,
    )
    state = init_controller_state(config)

    updated_state, logs = update_controller_state(
        state,
        {"constraint_selected_objective": jnp.array(3.0)},
        config,
    )

    assert build_resolved_classifier_for_config(config) is not None
    assert updated_state.lagrange_multiplier == pytest.approx(1.2)
    assert updated_state.pid_integral == pytest.approx(2.0)
    assert updated_state.pid_derivative == pytest.approx(0.0)
    assert updated_state.previous_selected_objective == pytest.approx(3.0)
    assert bool(updated_state.has_prev_j)
    assert logs["controller_method"] == "pi"
    assert logs["objective_error"] == pytest.approx(2.0)
    assert logs["lambda_before_update"] == pytest.approx(0.5)
    assert logs["lambda_raw_after_update"] == pytest.approx(1.2)
    assert logs["lambda_clamped_after_update"] == pytest.approx(1.2)


def test_pid_controller_first_update_uses_zero_derivative() -> None:
    """Verify that pid controller first update uses zero derivative."""

    # Start without a previous measurement so the first derivative term must be zero.
    config = _adaptive_config(
        CONSTRAINT_CONTROLLER="pid",
        INITIAL_LAMBDA=0.0,
        MAX_LAMBDA=10.0,
        PID_KP=0.25,
        PID_KI=0.1,
        PID_KD=0.5,
    )
    state = init_controller_state(config)

    updated_state, logs = update_controller_state(
        state,
        {"constraint_selected_objective": jnp.array(3.0)},
        config,
    )

    assert build_resolved_classifier_for_config(config) is not None
    assert updated_state.lagrange_multiplier == pytest.approx(0.7)
    assert updated_state.pid_integral == pytest.approx(2.0)
    assert updated_state.pid_derivative == pytest.approx(0.0)
    assert updated_state.previous_selected_objective == pytest.approx(3.0)
    assert bool(updated_state.has_prev_j)
    assert logs["controller_method"] == "pid"
    assert logs["pid_derivative"] == pytest.approx(0.0)


def test_pid_controller_later_update_uses_real_previous_measurement_derivative() -> (
    None
):
    """Verify that pid controller later update uses real previous measurement derivative."""

    # Advance the controller twice to expose the measured change in the derivative term.
    config = _adaptive_config(
        CONSTRAINT_CONTROLLER="pid",
        INITIAL_LAMBDA=0.0,
        MAX_LAMBDA=10.0,
        PID_KP=0.25,
        PID_KI=0.1,
        PID_KD=0.5,
    )
    first_state, _ = update_controller_state(
        init_controller_state(config),
        {"constraint_selected_objective": jnp.array(3.0)},
        config,
    )

    updated_state, logs = update_controller_state(
        first_state,
        {"constraint_selected_objective": jnp.array(4.0)},
        config,
    )

    assert updated_state.pid_integral == pytest.approx(5.0)
    assert updated_state.pid_derivative == pytest.approx(1.0)
    assert updated_state.lagrange_multiplier == pytest.approx(2.45)
    assert updated_state.previous_selected_objective == pytest.approx(4.0)
    assert logs["pid_derivative"] == pytest.approx(1.0)
    assert logs["lambda_raw_after_update"] == pytest.approx(2.45)


def test_pid_integral_anti_windup_caps_raw_integral() -> None:
    """Verify that pid integral anti windup caps raw integral."""

    # Accumulate repeated error and check that the integral stops at its configured cap.
    config = _adaptive_config(
        CONSTRAINT_CONTROLLER="pi",
        INITIAL_LAMBDA=0.0,
        MAX_LAMBDA=1.0,
        CONSTRAINT_EPS=1e-8,
        PID_KP=0.0,
        PID_KI=0.25,
        PID_KD=0.0,
    )
    state = init_controller_state(config)

    updated_state, logs = update_controller_state(
        state,
        {"constraint_selected_objective": jnp.array(100.0)},
        config,
    )

    assert updated_state.pid_integral == pytest.approx(4.0)
    assert updated_state.lagrange_multiplier == pytest.approx(1.0)
    assert logs["lambda_raw_after_update"] == pytest.approx(1.0)
    assert logs["lambda_clamped_after_update"] == pytest.approx(1.0)


def test_pi_controller_keeps_integral_unused_when_integral_gain_is_zero() -> None:
    """Verify that pi controller keeps integral unused when integral gain is zero."""

    # Disable integral gain and inspect the controller state after an update.
    config = _adaptive_config(
        CONSTRAINT_CONTROLLER="pi",
        INITIAL_LAMBDA=0.5,
        MAX_LAMBDA=10.0,
        PID_KP=0.25,
        PID_KI=0.0,
        PID_KD=0.0,
    )

    updated_state, logs = update_controller_state(
        init_controller_state(config),
        {"constraint_selected_objective": jnp.array(3.0)},
        config,
    )

    assert updated_state.pid_integral == pytest.approx(0.0)
    assert updated_state.lagrange_multiplier == pytest.approx(1.0)
    assert logs["pid_integral"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "controller, initial_lambda, selected_objective, expected_raw, expected_clamped",
    [
        ("pi", 0.1, 0.0, -0.25, 0.0),
        ("pid", 0.9, 3.0, 1.6, 1.0),
    ],
)
def test_pi_pid_controllers_clamp_lambda_to_configured_range(
    controller,
    initial_lambda,
    selected_objective,
    expected_raw,
    expected_clamped,
) -> None:
    """Verify that pi pid controllers clamp lambda to configured range.

    Args:
        controller: Controller method selected by the scenario.
        initial_lambda: Multiplier before the update.
        selected_objective: Constraint measurement supplied to the controller.
        expected_raw: Expected multiplier before clamping.
        expected_clamped: Expected multiplier after clamping.
    """

    # Exercise both controllers at their limits and compare the reported clamp values.
    config = _adaptive_config(
        CONSTRAINT_CONTROLLER=controller,
        INITIAL_LAMBDA=initial_lambda,
        MAX_LAMBDA=1.0,
        PID_KP=0.25,
        PID_KI=0.1,
        PID_KD=0.0,
    )

    updated_state, logs = update_controller_state(
        init_controller_state(config),
        {"constraint_selected_objective": jnp.array(selected_objective)},
        config,
    )

    assert updated_state.lagrange_multiplier == pytest.approx(expected_clamped)
    assert logs["lambda_raw_after_update"] == pytest.approx(expected_raw)
    assert logs["lambda_clamped_after_update"] == pytest.approx(expected_clamped)


def test_rejects_unknown_objective() -> None:
    """Verify that rejects unknown objective."""

    # Supply the unsupported setting and check the existing validation error.
    with pytest.raises(ValueError, match="CONSTRAINT_OBJECTIVE"):
        build_resolved_classifier_for_config(
            _adaptive_config(CONSTRAINT_OBJECTIVE="cost")
        )


def test_rejects_non_2_player_hanabi() -> None:
    """Verify that rejects non 2 player hanabi."""

    # Supply the unsupported setting and check the existing validation error.
    with pytest.raises(ValueError, match="2-player"):
        build_resolved_classifier_for_config(
            _adaptive_config(ENV_KWARGS={"num_agents": 3})
        )


def test_rejects_prompt_for_adaptive_v1() -> None:
    """Verify that rejects prompt for adaptive v1."""

    # Supply the unsupported setting and check the existing validation error.
    with pytest.raises(ValueError, match="prompt"):
        build_resolved_classifier_for_config(
            _adaptive_config(CONVENTIONS=["play", "prompt"])
        )


def test_accepts_disabled_legacy_reward_mix_forms() -> None:
    """Verify that accepts disabled legacy reward mix forms."""

    # Try each disabled spelling before checking that adaptive configuration is accepted.
    assert (
        build_resolved_classifier_for_config(_adaptive_config(R_MIX=False)) is not None
    )
    assert (
        build_resolved_classifier_for_config(_adaptive_config(R_MIX=[0.0, 0.0, 0.0]))
        is not None
    )
    assert (
        build_resolved_classifier_for_config(_adaptive_config(R_MIX=[(0.0, 0.0, 0.0)]))
        is not None
    )


def test_rejects_nonzero_legacy_reward_mix() -> None:
    """Verify that rejects nonzero legacy reward mix."""

    # Supply the unsupported setting and check the existing validation error.
    with pytest.raises(ValueError, match="R_MIX"):
        build_resolved_classifier_for_config(_adaptive_config(R_MIX=[(0.0, 0.2, 0.0)]))


def test_rejects_nonzero_flat_legacy_reward_mix() -> None:
    """Verify that rejects nonzero flat legacy reward mix."""

    # Supply the unsupported setting and check the existing validation error.
    with pytest.raises(ValueError, match="R_MIX"):
        build_resolved_classifier_for_config(_adaptive_config(R_MIX=[0.0, 0.0, -0.5]))


def test_rejects_policy_convention_injection() -> None:
    """Verify that rejects policy convention injection."""

    # Supply the unsupported setting and check the existing validation error.
    with pytest.raises(ValueError, match="CONV_PI_INJECTION"):
        build_resolved_classifier_for_config(
            _adaptive_config(CONV_PI_INJECTION=["IF", "None", "None"])
        )


def test_rejects_convention_action_loss_masks() -> None:
    """Verify that rejects convention action loss masks."""

    # Supply the unsupported setting and check the existing validation error.
    with pytest.raises(ValueError, match="CONV_ACTION_LOSS_MASKS"):
        build_resolved_classifier_for_config(
            _adaptive_config(CONV_ACTION_LOSS_MASKS=["None", "state", "None"])
        )


def test_rejects_legacy_action_loss_masks_alias() -> None:
    """Verify that rejects legacy action loss masks alias."""

    # Supply the unsupported setting and check the existing validation error.
    config = _adaptive_config(CONV_ACTION_LOSS_MASKS=False, ACTION_LOSS_MASKS=["state"])

    with pytest.raises(ValueError, match="CONV_ACTION_LOSS_MASKS"):
        build_resolved_classifier_for_config(config)


def test_ippo_maxent_uses_canonical_action_loss_masks_key() -> None:
    """Verify that ippo maxent uses canonical action loss masks key."""

    # Read the committed experiment and check that it uses the supported configuration key.
    ippo_maxent_config = yaml.safe_load(
        (TRAIN_SRC / "config" / "ippo_maxent.yaml").read_text()
    )

    assert "CONV_ACTION_LOSS_MASKS" in ippo_maxent_config
    assert "ACTION_LOSS_MASKS" not in ippo_maxent_config


def test_ippo_maxent_adaptive_rcpo_config_is_named_experiment() -> None:
    """Verify that ippo maxent adaptive rcpo config is named experiment."""

    # Read the RCPO experiment and verify its selected controller and shaping mode.
    config = yaml.safe_load(
        (TRAIN_SRC / "config" / "ippo_maxent_adaptive_rcpo.yaml").read_text()
    )

    assert config["defaults"][0] == "ippo_maxent_adaptive_constraint"
    assert config["CONSTRAINT_CONTROLLER"] == "rcpo"


def test_rejects_nonzero_action_masking_coefficient() -> None:
    """Verify that rejects nonzero action masking coefficient."""

    # Supply the unsupported setting and check the existing validation error.
    with pytest.raises(ValueError, match="CONV_ACTION_MASKING_COEF"):
        build_resolved_classifier_for_config(
            _adaptive_config(CONV_ACTION_MASKING_COEF=0.1)
        )


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"INITIAL_LAMBDA": -0.1}, "INITIAL_LAMBDA"),
        ({"INITIAL_LAMBDA": 2.0, "MAX_LAMBDA": 1.0}, "INITIAL_LAMBDA"),
        ({"MAX_LAMBDA": -1.0}, "MAX_LAMBDA"),
        ({"ALPHA_COND": 0.0}, "ALPHA_COND"),
        ({"ALPHA_GLOBAL": 0.0}, "ALPHA_GLOBAL"),
        ({"CONSTRAINT_EPS": 0.0}, "CONSTRAINT_EPS"),
        ({"RCPO_LR": -0.01}, "RCPO_LR"),
        ({"PID_KP": -0.01}, "PID_KP"),
        ({"PID_KI": -0.01}, "PID_KI"),
        ({"PID_KD": -0.01}, "PID_KD"),
    ],
)
def test_rejects_invalid_controller_numeric_config(overrides, message) -> None:
    """Verify that rejects invalid controller numeric config.

    Args:
        overrides: Configuration fields changed by the current scenario.
        message: Configuration field expected in the validation error.
    """

    # Supply the unsupported setting and check the existing validation error.
    with pytest.raises(ValueError, match=message):
        build_resolved_classifier_for_config(_adaptive_config(**overrides))


def test_non_adaptive_mode_does_not_build_classifier() -> None:
    """Verify that non adaptive mode does not build classifier."""

    # Select legacy reward mixing and confirm no adaptive classifier is constructed.
    config = _adaptive_config(REWARD_SHAPING_MODE="r_mix", R_MIX=[(0.0, 0.2, 0.0)])

    assert build_resolved_classifier_for_config(config) is None


def _decision_rows_info():
    """Build mirrored player metrics with a finished final decision.

    Returns:
        Fixed decision masks and violation costs for the scenario."""

    # Keep the original metric arrays together so acting-row counting is easy to inspect.
    return {
        "is_acting_player": jnp.array([[True, False], [False, True], [True, False]]),
        "raw_explicit_violation_cost": jnp.array([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]]),
        "resolved_opportunity": jnp.array([[True, True], [False, False], [True, True]]),
        "resolved_followed": jnp.array([[False, False], [False, True], [False, False]]),
        "resolved_not_followed": jnp.array(
            [[False, False], [False, False], [False, False]]
        ),
        "resolved_explicit_violation": jnp.array(
            [[True, True], [False, False], [True, True]]
        ),
        "resolved_convention_available": jnp.array(
            [[False, False], [False, False], [True, True]]
        ),
        "resolved_explicit_violation_available": jnp.array(
            [[True, True], [False, False], [True, True]]
        ),
        "resolved_main_clue_available": jnp.array(
            [[False, False], [False, False], [True, True]]
        ),
        "resolved_known_trash_available": jnp.array(
            [[False, False], [False, False], [False, False]]
        ),
    }


def test_decision_constraint_metrics_count_acting_rows_not_player_rewards() -> None:
    """Verify that decision constraint metrics count acting rows not player rewards."""

    # Include mirrored rewards and a finished row so only live acting decisions contribute.
    info = _decision_rows_info()
    pre_transition_done = jnp.array(
        [
            [False, False],
            [False, False],
            [True, True],
        ]
    )

    metrics = compute_decision_constraint_metrics(
        info,
        pre_transition_done,
        adaptive_lambda=jnp.array(0.25),
        objective="balanced_max",
        alpha_global=0.5,
        alpha_cond=0.25,
    )

    assert metrics["constraint_T"] == 2.0
    assert metrics["constraint_O"] == 1.0
    assert metrics["constraint_V"] == 1.0
    assert metrics["constraint_global_rate"] == pytest.approx(1.0)
    assert metrics["constraint_conditional_rate"] == pytest.approx(4.0)
    assert metrics["constraint_balanced_max"] == pytest.approx(4.0)
    assert metrics["constraint_opportunity_rate"] == pytest.approx(0.5)
    assert metrics["constraint_explicit_violation_rate"] == pytest.approx(0.5)
    assert metrics["constraint_followed_rate"] == pytest.approx(0.5)
    assert metrics["constraint_selected_objective"] == pytest.approx(4.0)
    assert metrics["constraint_objective_error"] == pytest.approx(3.0)
    assert metrics["adaptive_lambda"] == pytest.approx(0.25)
    assert metrics["constraint_explicit_violation_count"] == 1.0


def test_decision_constraint_metrics_select_configured_objective() -> None:
    """Verify that decision constraint metrics select configured objective."""

    # Compute the same decision rates and check that the requested objective is selected.
    info = {
        "is_acting_player": jnp.array([[True, False]]),
        "raw_explicit_violation_cost": jnp.array([[1.0, 1.0]]),
        "resolved_opportunity": jnp.array([[True, True]]),
    }
    metrics = compute_decision_constraint_metrics(
        info,
        jnp.array([[False, False]]),
        objective="global_rate",
        alpha_global=0.25,
        alpha_cond=0.25,
    )

    assert metrics["constraint_global_rate"] == pytest.approx(4.0)
    assert metrics["constraint_conditional_rate"] == pytest.approx(4.0)
    assert metrics["constraint_selected_objective"] == pytest.approx(4.0)


def test_cost_returns_and_advantages_use_raw_cost_and_pre_transition_done_masks() -> (
    None
):
    """Verify that cost returns and advantages use raw cost and pre transition done masks."""

    # Place an episode boundary in the trajectory and compare the original cost targets.
    raw_cost = jnp.array(
        [
            [1.0, 1.0],
            [0.0, 0.0],
            [1.0, 1.0],
        ]
    )
    pre_transition_done = jnp.array(
        [
            [False, False],
            [False, False],
            [True, True],
        ]
    )

    returns, advantages = compute_cost_returns_and_advantages(
        raw_cost,
        pre_transition_done,
        gamma=0.5,
        gae_lambda=1.0,
    )

    assert returns.tolist() == [[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]
    assert advantages.tolist() == returns.tolist()


@pytest.mark.parametrize("controller", ["rcpo", "pi", "pid"])
def test_actor_advantage_helper_combines_reward_and_cost_for_lagrangian_controllers(
    controller,
) -> None:
    """Verify that actor advantage helper combines reward and cost for lagrangian controllers.

    Args:
        controller: Controller method selected by the scenario.
    """

    # Use the selected controller to check whether cost advantages enter the actor objective.
    reward_advantages = jnp.array([[2.0, 4.0]])
    cost_advantages = jnp.array([[1.0, 2.0]])
    fixed_config = _adaptive_config(CONSTRAINT_CONTROLLER="fixed_lambda")
    lagrangian_config = _adaptive_config(CONSTRAINT_CONTROLLER=controller)

    assert not ppo_lagrangian_advantages_enabled(fixed_config)
    assert controller_rollout_lambda(
        init_controller_state(lagrangian_config), lagrangian_config
    ) == pytest.approx(0.0)
    assert combine_reward_cost_advantages(
        reward_advantages,
        cost_advantages,
        jnp.array(3.0),
        fixed_config,
    ).tolist() == [[2.0, 4.0]]

    assert ppo_lagrangian_advantages_enabled(lagrangian_config)
    combined = combine_reward_cost_advantages(
        reward_advantages,
        cost_advantages,
        jnp.array(3.0),
        lagrangian_config,
    )

    assert combined.tolist() == [[-0.25, -0.5]]
