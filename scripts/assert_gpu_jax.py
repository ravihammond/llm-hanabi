"""Assert that the active JAX runtime can see a GPU backend."""

from __future__ import annotations

import jax


def main() -> None:
    """Hard-fail when JAX cannot see at least one GPU device."""
    devices = jax.devices("gpu")
    assert devices, "No JAX GPU devices are visible to JAX"
    print(f"JAX: {jax.__version__}")
    print("GPU devices: " + ", ".join(str(device) for device in devices))


if __name__ == "__main__":
    main()
