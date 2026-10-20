"""Refine uncertain useful copies without releasing retained response duties."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import clue_sources, provenance, records


def _duty_records(control):
    """Declare an original R2 reading requiring source zero to supply R1.

    Args:
        control: Original alternative or lifecycle premise for this case.

    Returns:
        Native Play and Save records, without projected permissions.
    """
    # The alternate Y2 reading deliberately asks for no response. Keeping it
    # compatible must defeat a purported unanimous R1 supplier obligation.
    original = records.empty_play_routes(())
    alternative = control in ("focus-proof", "retired-alternative")
    identities = original.identities.at[0].set(1).at[1].set(6)
    alive = original.alive.at[0].set(True).at[1].set(alternative)
    routes = records.make_play_routes(
        identities, alive,
        original.stage_identity_masks.at[0, 0].set(1),
        original.stage_roles.at[0, 0].set(3),
        original.candidate_ids.at[0, 0, 0].set(0),
        original.conditional.at[0, 0].set(True),
    )
    if control == "retired":
        routes = routes.replace(retired=routes.retired.at[0].set(True))
    if control == "retired-alternative":
        routes = routes.replace(retired=routes.retired.at[1].set(True))
    if control == "done":
        routes = routes.replace(done=routes.done.at[0, 0].set(True))
    if control == "stage-retired":
        routes = routes.replace(
            stage_retired=routes.stage_retired.at[0, 0].set(True))
    original_save = records.empty_save_routes(())
    saves = records.make_save_routes(
        original_save.identities.at[0].set(1),
        original_save.kinds.at[0].set(4),
        original_save.alive.at[0].set(control == "optional-save"),
    )
    return routes, saves


def _scope_inputs(control):
    """Declare current reader premises independently of the tested producer.

    Args:
        control: Current-domain, provenance, or original-presence premise.

    Returns:
        Arguments for original-group certification and the target's strength.
    """
    # Source zero is an exact R1 in current support but remains originally
    # R1/G1. Focus one is R2; target two independently promises R1 or G1.
    raw = jnp.asarray((1025, 2, 1025), jnp.uint32)
    support = raw.at[0].set(1025 if control == "ambiguous-source" else 1)
    cards = jnp.arange(3, dtype=jnp.int32)
    proof = jnp.zeros((3, 2), jnp.uint32)
    revealed = jnp.full(50, -1, jnp.int32)
    if control in ("focus-proof", "retired-alternative"):
        raw = raw.at[1].set(66)
        support = support.at[1].set(2 if control == "focus-proof" else 66)
    if control in ("source-proof", "focus-proof"):
        reader = 0 if control == "source-proof" else 1
        proof = proof.at[reader, 0].set(4)
    if control in ("exact-target", "dead-alternative"):
        target = 1 if control == "exact-target" else 3
        raw, support = raw.at[2].set(target), support.at[2].set(target)
    if control == "departed-focus":
        cards, revealed = cards.at[1].set(-1), revealed.at[1].set(1)
        raw, support = raw.at[1].set(0), support.at[1].set(0)
    inputs = dict(
        focus=jnp.int32(1), cards=cards, revealed=revealed, raw=raw,
        support=support, ground=raw, proof=proof,
        hidden=cards >= 0, owned=cards >= 0,
        original_proof=jnp.zeros_like(proof), playable=jnp.uint32(1082401),
    )
    strong = jnp.asarray((False, False, control != "weak-target"))
    return inputs, strong


def _project_duty(control):
    """Run native original certification and its useful-copy consumer.

    Args:
        control: One declared original-reading or independent reader control.

    Returns:
        Source certificates, narrowed support, evidence, and original inputs.
    """
    # No supplied ReadyFacts or fabricated source packet participates here.
    routes, saves = _duty_records(control)
    inputs, strong = _scope_inputs(control)
    sources = clue_sources.group_proofs(
        routes, saves, **inputs, active_only=True)
    dead = 2 if control == "dead-alternative" else 0
    words, proof = clue_sources.exclude_active_copies(
        inputs["support"], inputs["proof"], sources, strong,
        jnp.uint32(dead), provenance.card_bits(inputs["cards"]),
    )
    return sources, words, proof, inputs


@pytest.mark.jax
@pytest.mark.parametrize(
    "control,expected",
    (("active", 1024), ("ambiguous-source", 1025), ("weak-target", 1025),
     ("source-proof", 1025), ("focus-proof", 1025), ("exact-target", 1),
     ("dead-alternative", 3)),
)
def test_active_duty_refines_only_independent_uncertain_useful_copies(
    control, expected,
):
    """Retain identity and duties when no independent live alternative remains.

    Args:
        control: Source certainty, target strength, or provenance premise.
        expected: Independently specified remaining identity word on target two.
    """
    # Active R1 excludes the uncertain target's R1 only in the independent
    # positive case. Exact duplicates keep their identity and pending duty.
    sources, words, proof, inputs = _project_duty(control)
    assert sources.masks.tolist() == [1, 0, 0]
    assert not bool(sources.established.any())
    assert int(words[2]) == expected
    assert words[:2].tolist() == inputs["support"][:2].tolist()
    assert inputs["raw"][0].item() == 1025
    if control == "active":
        assert proof[2].tolist() == [3, 0]
    else:
        assert proof.tolist() == inputs["proof"].tolist()
    if control == "focus-proof":
        assert int(sources.dependencies[0, 0]) & 4


@pytest.mark.jax
@pytest.mark.parametrize(
    "control",
    ("optional-save", "retired", "done", "stage-retired",
     "departed-focus", "retired-alternative"),
)
def test_optional_or_expired_readings_cannot_charge_a_useful_copy(control):
    """Keep compatible zero-duty alternatives in the original reduction.

    Args:
        control: Original Save, lifecycle, or compatible retired alternative.
    """
    # Removing an inactive reading would falsely make its active sibling
    # unanimous. A departed focus likewise retains no current supplier duty.
    sources, words, proof, inputs = _project_duty(control)
    assert sources.masks.tolist() == [0, 0, 0]
    assert words.tolist() == inputs["support"].tolist()
    assert proof.tolist() == inputs["proof"].tolist()


@pytest.mark.jax
def test_visible_focus_reader_cannot_exclude_its_hidden_owner_copy():
    """Preserve the physical reader when a certificate crosses owner frames."""
    # The first frame sees target two as R2. Its resulting source certificate
    # cannot exclude R1 from that same target's hidden R1/R2 owner frame.
    routes, saves = _duty_records("active")
    inputs, strong = _scope_inputs("active")
    observed = inputs["support"].at[2].set(2)
    inputs.update(
        focus=jnp.int32(2), support=observed, ground=observed,
        hidden=jnp.asarray((True, False, False)),
        owned=jnp.asarray((True, False, False)),
    )
    sources = clue_sources.group_proofs(
        routes, saves, **inputs, active_only=True)
    assert sources.masks.tolist() == [1, 0, 0]
    assert sources.readers[0].tolist() == [4, 0]
    concealed = observed.at[2].set(3)
    words, proof = clue_sources.exclude_active_copies(
        concealed, inputs["proof"], sources, strong, jnp.uint32(0),
        provenance.card_bits(inputs["cards"]),
    )
    assert words.tolist() == [1, 2, 3]
    assert proof.tolist() == inputs["proof"].tolist()


@pytest.mark.jax
def test_multiple_active_sources_preserve_the_last_live_target_alternatives():
    """Retain an uncertain target when distinct duties cover all its live words."""
    # Two independent original focuses require R1 and G1 respectively. Their
    # combined exclusions cannot manufacture empty support on target two.
    cards = jnp.arange(5, dtype=jnp.int32)
    raw = jnp.asarray((1025, 2, 1025, 1025, 2048), jnp.uint32)
    support = raw.at[0].set(1).at[3].set(1024)
    proof = jnp.zeros((5, 2), jnp.uint32)
    original = records.empty_play_routes(())
    pool = clue_sources.empty(5)
    for identity, required, supplier, focus in ((1, 1, 0, 1), (11, 1024, 3, 4)):
        routes = records.make_play_routes(
            original.identities.at[0].set(identity),
            original.alive.at[0].set(True),
            original.stage_identity_masks.at[0, 0].set(required),
            original.stage_roles.at[0, 0].set(3),
            original.candidate_ids.at[0, 0, 0].set(supplier),
            original.conditional.at[0, 0].set(True),
        )
        sources = clue_sources.group_proofs(
            routes, records.empty_save_routes(()), jnp.int32(focus), cards,
            jnp.full(50, -1, jnp.int32), raw, support, raw, proof,
            cards >= 0, cards >= 0, proof, jnp.uint32(1082401),
            active_only=True,
        )
        pool = clue_sources.choose(pool, sources)
    assert pool.masks.tolist() == [1, 0, 0, 1024, 0]
    words, evidence = clue_sources.exclude_active_copies(
        support, proof, pool,
        jnp.asarray((False, False, True, False, False)),
        jnp.uint32(0), provenance.card_bits(cards),
    )
    assert words.tolist() == [1, 2, 1025, 1024, 2048]
    assert evidence.tolist() == proof.tolist()


@pytest.mark.jax
@pytest.mark.parametrize(
    "control,expected",
    (("independent", 4), ("weak-source", 6), ("weak-target", 6),
     ("target-dependent", 6), ("exact-target", 2), ("only-dead-survives", 3),
     ("all-live-covered", 6)),
)
def test_retained_useful_promise_refines_only_independent_live_alternatives(
    control, expected,
):
    """Keep retained useful evidence distinct from identity and last-copy claims.

    Args:
        control: Source strength, target certainty, or independence condition.
        expected: Independently specified identity word remaining on the target.
    """
    # Source zero retains dead R1 or useful R2. Target one has its own useful
    # R2/R3 promise; source two is unused unless both live options are covered.
    support = jnp.asarray((3, 6, 5), jnp.uint32)
    strong = jnp.asarray((control != "weak-source", control != "weak-target",
                          control == "all-live-covered"))
    proof = jnp.zeros((3, 2), jnp.uint32)
    if control == "target-dependent":
        proof = proof.at[0, 0].set(2)
    if control in ("exact-target", "only-dead-survives"):
        support = support.at[1].set(2 if control == "exact-target" else 3)
    bits = provenance.card_bits(jnp.arange(3))

    # No active response or identity certificate supplies the retained promise.
    # Swapping the card order must leave the same deduction and original proof.
    for order in ((0, 1, 2), (2, 1, 0)):
        positions = jnp.asarray(order)
        words, evidence = clue_sources.exclude_active_copies(
            support[positions], proof[positions], clue_sources.empty(3),
            strong[positions], jnp.uint32(1), bits[positions],
        )
        assert int(words[1]) == expected
        assert int(words[order.index(0)]) == 3
        if control == "independent":
            assert evidence[1].tolist() == [1, 0]
        else:
            assert evidence.tolist() == proof[positions].tolist()
