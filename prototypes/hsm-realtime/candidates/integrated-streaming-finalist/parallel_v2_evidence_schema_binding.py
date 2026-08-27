"""Import-light aggregate joins across fixture, timing, and audit workers."""

from __future__ import annotations

import parallel_v2_evidence_schema_common as common


def bind_fixture_coordinates(progress: dict, errors: list[str]) -> None:
    """Join every timed coordinate and downstream identity to its fixture."""

    for index, fixture_wrapper in enumerate(progress["fixture"]):
        result = fixture_wrapper["payload"]["result"]
        manifest = result["fixture_manifest"]
        expected_turns = [
            (case_row["case"]["case_id"], turn)
            for case_row in manifest["cases"]
            for turn in case_row["turns"]
        ]
        measurements = progress["timing"][index]["payload"]["result"][
            "measurements"
        ]
        if len(expected_turns) != len(measurements):
            errors.append(f"aggregate.fixture_coordinate_count.{index}")
            continue
        for position, ((case_id, turn), measurement) in enumerate(
            zip(expected_turns, measurements, strict=True)
        ):
            valid = (
                measurement["case_id"] == case_id
                and common.exact_integer(measurement["rollout_position"])
                and measurement["rollout_position"] == turn["rollout_position"]
                and common.json_exact(
                    measurement["authority_coordinates"], turn["coordinates"]
                )
                and common.json_exact(
                    measurement["selected_action_ids"], turn["selected_action_ids"]
                )
                and common.json_exact(
                    measurement["active_mask"], turn["active_mask"]
                )
            )
            if not valid:
                errors.append(
                    f"aggregate.fixture_coordinate_binding.{index}.{position}"
                )
        fixture_binding = {
            "fixture_sha256": result["fixture_sha256"],
            "fixture_byte_length": result["fixture_byte_length"],
            "fixture_manifest_sha256": result["fixture_manifest_sha256"],
        }
        for role in ("timing", "audit", "memory"):
            identity = progress[role][index]["identity"]
            observed = {name: identity.get(name) for name in fixture_binding}
            if not common.json_exact(observed, fixture_binding):
                errors.append(
                    f"aggregate.fixture_identity_binding.{role}.{index}"
                )


def bind_timing_audit_digests(progress: dict, errors: list[str]) -> None:
    """Join every excluded timing output to its later audit output."""

    for coordinate, (timing, audit) in enumerate(
        zip(progress["timing"], progress["audit"], strict=True)
    ):
        timed = timing["payload"]["result"]["excluded_output_validations"]
        parity = audit["payload"]["result"]["parity_rows"]
        if len(timed) != len(parity):
            errors.append(f"aggregate.digest_binding_count.{coordinate}")
            continue
        for position, (left, right) in enumerate(zip(timed, parity, strict=True)):
            if left["validation_output_sha256"] != right[
                "audit_candidate_output_sha256"
            ]:
                errors.append(f"aggregate.digest_binding.{coordinate}.{position}")
