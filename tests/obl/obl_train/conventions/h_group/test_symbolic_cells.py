"""Exact symbolic-cell search regressions."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp

from obl.obl_train.conventions.h_group import (
    manifests as h_group_manifests,
    program as h_group_program,
    solver as h_group_solver,
)


def test_one_predicate_splits_twenty_five_identities_into_two_cells() -> None:
    """Semantic search verifies two cells, not twenty-five concrete identities."""

    manifest = replace(
        h_group_manifests.generate_capacity_manifest(2),
        compiler=h_group_manifests.CompilerCapacityManifest(
            table_rows=(1,) * len(h_group_manifests.ProgramTable)
        ),
    )
    program = h_group_program.empty_constraint_program(manifest)
    all_identities = jnp.uint32((1 << 25) - 1)
    predicate = jnp.uint32((1 << 5) - 1)
    restrictions = program.identity_restrictions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.identity_restrictions.valid.at[0].set(True),
        frame_id=program.identity_restrictions.frame_id.at[0].set(0),
        card_id=program.identity_restrictions.card_id.at[0].set(0),
        allowed_identity_mask=(
            program.identity_restrictions.allowed_identity_mask.at[0].set(
                all_identities
            )
        ),
    )
    outputs = program.output_contributions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.output_contributions.valid.at[0].set(True),
        positive=program.output_contributions.positive.at[0].set(True),
        physical_card_id=program.output_contributions.physical_card_id.at[0].set(0),
        identity_mask=program.output_contributions.identity_mask.at[0].set(predicate),
    )
    program = program.replace(
        identity_restrictions=restrictions,
        output_contributions=outputs,
    )

    semantic_program = h_group_solver._compile_exact_semantic_program(program)
    assert int(semantic_program.count) == 1
    cells = {
        int(
            h_group_solver._semantic_cell_for_card(
                semantic_program,
                card_id=jnp.asarray(0, dtype=jnp.int32),
                feasible_domain=all_identities,
                representative_identity=jnp.asarray(identity, dtype=jnp.int8),
            )
        )
        for identity in range(25)
    }
    assert cells == {int(predicate), int(all_identities & ~predicate)}
    solved = h_group_solver.solve_exact_program(
        program,
        frame_id=jnp.asarray(0, dtype=jnp.int32),
    )

    assert bool(solved.satisfiable)
    assert int(solved.retained_interpretation_count) == 2
    assert int(solved.diagnoses.count) == 2
