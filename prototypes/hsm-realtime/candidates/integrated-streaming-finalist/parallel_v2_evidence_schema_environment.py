"""Import-light validation for worker runtime and reference-host facts."""

from __future__ import annotations

from typing import Any

import parallel_v2_evidence_schema_common as common
import parallel_v2_evidence_schema_identity as identity_schema


RUNTIME_KEYS = {
    "jax_version", "jaxlib_version", "jax_enable_x64", "backend", "devices",
    "device_count",
}
DEVICE_KEYS = {"platform", "device_kind", "id", "device_repr"}


def _sysctl_fact(value: Any, expected_type: type) -> bool:
    """Validate one typed Darwin sysctl success-or-failure projection."""

    if not isinstance(value, dict) or set(value) != {
        "available", "value", "error"
    }:
        return False
    if value.get("available") is True:
        typed = (
            common.exact_integer(value.get("value"), positive=True)
            if expected_type is int else type(value.get("value")) is expected_type
        )
        return typed and value.get("error") is None
    return (
        value.get("available") is False
        and value.get("value") is None
        and isinstance(value.get("error"), str)
        and bool(value.get("error"))
    )


def validate_host_context(value: Any) -> list[str]:
    """Deeply type contextual host facts without asserting reference identity."""

    row = value if isinstance(value, dict) else {}
    keys = {
        "platform", "machine", "processor", "logical_cpu_count",
        "darwin_sysctl", "contextual_portable_physical_memory_bytes",
        "facts_are_self_reported_not_independently_certified",
    }
    sysctl = row.get("darwin_sysctl")
    sysctl = sysctl if isinstance(sysctl, dict) else {}
    valid = (
        set(row) == keys
        and all(isinstance(row.get(name), str) for name in (
            "platform", "machine", "processor"
        ))
        and (
            row.get("logical_cpu_count") is None
            or common.exact_integer(row.get("logical_cpu_count"), positive=True)
        )
        and (
            row.get("contextual_portable_physical_memory_bytes") is None
            or common.exact_integer(
                row.get("contextual_portable_physical_memory_bytes"), positive=True
            )
        )
        and row.get("facts_are_self_reported_not_independently_certified") is True
        and set(sysctl) == {
            "cpu_brand_string", "physical_memory_bytes", "physical_cpu_count",
            "logical_cpu_count",
        }
        and _sysctl_fact(sysctl.get("cpu_brand_string"), str)
        and _sysctl_fact(sysctl.get("physical_memory_bytes"), int)
        and _sysctl_fact(sysctl.get("physical_cpu_count"), int)
        and _sysctl_fact(sysctl.get("logical_cpu_count"), int)
    )
    return [] if valid else ["provenance.host_context"]


def validate_runtime_environment(value: Any, provenance: dict) -> list[str]:
    """Deeply type and dependency-bind one worker's JAX/device facts."""

    row = value if isinstance(value, dict) else {}
    devices = row.get("devices")
    valid_devices = (
        isinstance(devices, list)
        and bool(devices)
        and all(
            isinstance(device, dict)
            and set(device) == DEVICE_KEYS
            and isinstance(device.get("platform"), str)
            and bool(device.get("platform"))
            and isinstance(device.get("device_kind"), str)
            and bool(device.get("device_kind"))
            and common.exact_integer(device.get("id"))
            and device.get("id") >= 0
            and isinstance(device.get("device_repr"), str)
            and bool(device.get("device_repr"))
            for device in devices
        )
    )
    dependencies = provenance.get("dependency_versions")
    dependencies = dependencies if isinstance(dependencies, dict) else {}
    valid = (
        set(row) == RUNTIME_KEYS
        and isinstance(row.get("jax_version"), str)
        and row.get("jax_version") == dependencies.get("jax")
        and isinstance(row.get("jaxlib_version"), str)
        and row.get("jaxlib_version") == dependencies.get("jaxlib")
        and type(row.get("jax_enable_x64")) is bool
        and isinstance(row.get("backend"), str) and bool(row.get("backend"))
        and common.exact_integer(row.get("device_count"), positive=True)
        and valid_devices and row.get("device_count") == len(devices)
    )
    return [] if valid else ["worker.runtime_environment"]


def reference_host(worker_progress: dict, provenance: dict) -> bool:
    """Recompute exact Apple-M3/16-GiB/TFRT/JAX facts across all roles."""

    try:
        host = provenance["host"]["darwin_sysctl"]
        expected_host = {
            "cpu_brand_string": {
                "available": True, "value": "Apple M3", "error": None,
            },
            "physical_memory_bytes": {
                "available": True, "value": 16 * 1024**3, "error": None,
            },
            "physical_cpu_count": {
                "available": True, "value": 8, "error": None,
            },
            "logical_cpu_count": {
                "available": True, "value": 8, "error": None,
            },
        }
        host_exact = all(
            common.json_exact(host.get(name), expected)
            for name, expected in expected_host.items()
        )
        expected_runtime = {
            "jax_version": "0.4.33", "jaxlib_version": "0.4.33",
            "jax_enable_x64": False, "backend": "cpu", "device_count": 1,
            "devices": [{
                "platform": "cpu", "device_kind": "cpu", "id": 0,
                "device_repr": "TFRT_CPU_0",
            }],
        }
        environments = [
            wrapper["payload"]["runtime_environment"]
            for role in identity_schema.ROLES
            for wrapper in worker_progress[role]
        ]
        return host_exact and all(
            common.json_exact(value, expected_runtime) for value in environments
        )
    except (KeyError, TypeError):
        return False
