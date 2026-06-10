from __future__ import annotations

from pathlib import Path


CONVENTION_SRC = Path(__file__).resolve().parents[4] / "src" / "obl" / "obl_train"


def _source(path: str) -> str:
    return (CONVENTION_SRC / path).read_text()


def _compact(source: str) -> str:
    return " ".join(source.split())


def test_main_obl_ippo_path_threads_dynamic_controller_state_without_training() -> None:
    source = _source("train.py")
    compact_source = _compact(source)

    assert "controller_state = init_controller_state(config)" in source
    assert "controller_rollout_lambda(controller_state, config)" in source
    assert "controller_state, controller_logs = update_controller_state(" in source
    assert "adaptive_lambda=controller_state.lagrange_multiplier" in source
    assert "combine_reward_cost_advantages(" in source
    assert "controller_state.lagrange_multiplier" in source
    assert "runner_state = ( train_state, bm_train_state" in compact_source
    assert "controller_state, rng, )" in compact_source


def test_ippo_hdr_path_threads_dynamic_controller_state_without_training() -> None:
    source = _source("ippo_hdr.py")
    compact_source = _compact(source)

    assert "controller_state = init_controller_state(config)" in source
    assert "controller_rollout_lambda(controller_state, config)" in source
    assert "controller_state, controller_logs = update_controller_state(" in source
    assert "adaptive_lambda=controller_state.lagrange_multiplier" in source
    assert "combine_reward_cost_advantages(" in source
    assert "controller_state.lagrange_multiplier" in source
    assert "runner_state = ( train_state, env_state_E_" in compact_source
    assert "controller_state, rng, )" in compact_source
