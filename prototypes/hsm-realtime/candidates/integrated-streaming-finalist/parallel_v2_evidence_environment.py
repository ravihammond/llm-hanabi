"""JAX runtime environment projection for isolated evidence workers."""

from __future__ import annotations

from typing import Any

import jax
import jaxlib


def runtime_environment() -> dict[str, Any]:
    """Report exact JAX backend and device facts used by one worker."""

    devices = [
        {
            "platform": device.platform,
            "device_kind": getattr(device, "device_kind", None),
            "id": int(device.id),
            "device_repr": str(device),
        }
        for device in jax.devices()
    ]
    return {
        "jax_version": jax.__version__,
        "jaxlib_version": jaxlib.__version__,
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "backend": jax.default_backend(),
        "devices": devices,
        "device_count": len(devices),
    }
