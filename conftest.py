"""Root pytest bootstrap for stable local test execution.

This keeps the current working repo bootstrap behavior available even when a
single test file is invoked directly by path, which may bypass
``tests/__init__.py`` package import side effects.
"""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Tests that import from env/ (which imports jax) must be marked:
#   @pytest.mark.jax
# This allows agents to deselect JAX tests with: pytest -m "not jax"
