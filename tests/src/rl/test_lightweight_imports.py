"""Check installed helper startup without loading the training runtime."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module_name",
    ["rl", "rl.game.game_seed_contract", "rl.game.action_prefix", "rl.cli.cli_progress"],
)
def test_helper_import_does_not_load_jax(module_name: str, tmp_path) -> None:
    """Import each lightweight helper in an otherwise empty Python process.

    Args:
        module_name: Installed public helper import under test.
        tmp_path: Empty working directory that cannot supply local modules.
    """
    # Use the installed package from outside the checkout to expose eager imports.
    program = (
        "import importlib, sys; "
        "importlib.import_module(sys.argv[1]); "
        "assert not any(name == 'jax' or name.startswith('jax.') "
        "for name in sys.modules), 'helper startup loaded JAX'"
    )
    result = subprocess.run(
        [sys.executable, "-c", program, module_name],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
