"""Result assembly helpers kept separate from scanner execution control."""

from __future__ import annotations


def runtime_environment(rt) -> dict[str, object]:
    """Record imported JAX runtime and device topology."""

    return {
        "jax": rt.jax.__version__,
        "jaxlib": rt.jax.lib.__version__,
        "backend": rt.jax.default_backend(),
        "devices": [str(device) for device in rt.jax.devices()],
        "device_count": len(rt.jax.devices()),
        "x64_enabled": bool(rt.jax.config.x64_enabled),
    }


def worker_result(
    contract,
    spec,
    spec_sha256,
    games,
    rt,
    manifest,
    manifest_after,
    owners_after,
) -> dict[str, object]:
    """Assemble a semantic result after all post-scan authenticity gates."""

    summary = contract.summarize_games(games)
    status = (
        contract.SUCCESS_STATUS
        if summary["positive_evidence_gate_passed"]
        else contract.FAILURE_STATUS
    )
    return {
        "schema": contract.SCHEMA,
        "status": status,
        "attempt_id": spec["attempt_id"],
        "scope": "untimed finite-corpus candidate diagnostic",
        "mcvp_enabled": spec["mcvp_enabled"],
        "signed_spec": spec,
        "spec_sha256": spec_sha256,
        "requested_inspected_boundaries": spec["inspect_boundaries"],
        "runtime_environment": runtime_environment(rt),
        "worker_manifest_pre_import": manifest,
        "worker_manifest_post_scan": manifest_after,
        "module_owners_pre_scan": rt.module_owners_pre_scan,
        "module_owners_post_scan": owners_after,
        "executable_manifest_unchanged": True,
        "narrative_manifest_unchanged": (
            manifest["narrative_files"] == manifest_after["narrative_files"]
        ),
        "summary": summary,
        "corpora": [game["corpus_game"] for game in games],
        "games": games,
    }
