# Source proof candidate: two-pass Mistaken resolution

Status: coordinator derivation, independently source/proof reviewed and passed
after integrating the accepted-plan-capacity correction; not yet prototyped or
executed. This note is deliberately limited to
capacity-fit tables emitted by the audited snapshot. It is not a latency result
or a claim about every table shape admitted by the schemas.

## Result in one sentence

For a fixed historical root in the current selected-action call graph,
disabling more nonliteral Sources cannot turn a non-Mistaken root into a
Mistaken root: the all-false clue-application world makes root satisfiability
Source-invariant, and every selected Action License whose truth can decrease
with Source removal is a positive Save-response Violation. Therefore the
current synchronous Mistaken loop executes at most two root-evaluation passes:
one at the empty disabled set and, only when that pass disables a Source, one
final equality/publication pass.

## Authority, imports, and scope

Canonical current-system anchors are:

- `AUDIT` §§7.5--7.8 and §§8.7--9.5 for compiler-capacity caveats, narrow
  solving, selected folding, Mistaken control, invocation counts, and evidence
  boundaries;
- `history/fixed_point.py:242-469` for root evaluation and the synchronous
  inflationary loop;
- `solver/solve.py:452-500` for root-local Source activation and Action License
  compaction;
- `rules/clues/branch.py:17-136` and
  `rules/relationships/emission.py:772-972` for Boolean clue Guards and
  historical relationship packages;
- `rules/clues/license_storage.py:11-101`,
  `solver/action_licenses.py:11-96`, and
  `rules/play_discard/plan.py:22-176,179-284` for every current Action License
  writer;
- `solver/activation.py:421-507`, `solver/hierarchy.py:22-41`, and
  `solver/fold.py:56-91` for exact per-world and cross-world reduction; and
- `CONTEXT.md:195-213` for three-valued Convention Applications, peer
  coexistence in the absence of a named Meaning Constraint, and exact
  Justification Formula semantics.

This note imports two separate proof candidates:

1. `frontier-cardinality-lemma.md`, independently source/proof reviewed, for
   the current ONTIC physical frontier and emitted cardinalities; and
2. `decision-branch-collapse-lemma.md`, independently source/proof reviewed,
   for the complete Decision/Guard/Action-License writer census and the
   all-false application-world property.

The composed proof has been independently repeated in
`evidence/reviews/decision-source-collapse-review.md`; runnable differential
evidence is still absent, so it remains `CONCEPTUAL`.

The current semantic authority permits a structurally valid Convention
Application to be false and says peer applications coexist unless a *named*
Meaning Constraint supplies an exact minimum/maximum. No current writer emits
such a minimum-cardinality constraint. A future or missing rule that requires
at least one of a set of applications to be true invalidates the all-false
argument and must take an exact bounded fallback. The candidate cannot be
claimed exact for such a rule merely because the present executable plan does
not emit it.

Every theorem below has an additional capacity precondition, `A_fit`: the
accepted history reports compiler-capacity success **and** every accepted clue
has an atomically fit branch/relationship package. Equivalently for the
specialization validator, each published historical relationship package must
have the non-null true-only clue Guard that the writer census assumes. This is
established for the declared supported retained shapes by the offline capacity
proof, but it is not implied by the root-local `fit` returned later by
`solve_historical_action_plan`. If `append_clue_branch` overflows, the current
historical relationship writer can still publish rows with `guard_id=-1`; that
capacity-truncated shape is outside this theorem and is a required negative
validator case.

## 1. Formal root model

Fix one prepared selected-action coordinate:

```text
q = (archive generation, outer observer, target/evidence boundary,
     historical root r, topology, convention configuration).
```

Let `D` be the set of disabled nonliteral Sources before exact-solving root
`r`. Only Sources strictly earlier than `r` can be active in that root. Let:

```text
b       complete assignment of every clue BRANCH Decision
i       complete assignment of every relevant non-BRANCH Decision
x       complete assignment of the physical identity variables
z       joint assignment (i,x)
W_D     set of feasible complete pairs (z,b) under disabled set D
V_D(w)  hierarchy-resolved final Violation in complete world w
P_r(D)  (W_D is nonempty) and (for every w in W_D, V_D(w))
A_fit   accepted history and every accepted clue package compiled within
        capacity, with no orphan relationship row
```

`P_r(D)` is the root predicate consumed by the Mistaken loop after root
validity and global capacity gating. The actual solver visits Decision leaves
and verified Semantic Cells rather than explicitly materializing `(z,b)`;
expansion to complete worlds is justified only by the Semantic Cell bridge in
`decision-branch-collapse-lemma.md`.

Assuming `A_fit`, for `D subset D'`, the theorem will prove:

```text
P_r(D') implies P_r(D).
```

This is antitonicity with respect to Source disabling. It is not monotonicity
of arbitrary formulas admitted by the schemas.

## 2. Current Source-sensitive writer census

### 2.1 Feasibility-side rows

On `A_fit`, historical clue relationship packages are emitted with both:

- their canonical historical `source_id`; and
- the clue's Boolean true-Guard `guard_id`.

Every connection, prerequisite, obligation, progress, witness, relationship
output, and paired provenance row created by that route uses those positive
gates. The clue's Counterfactual Post-Clue identity restrictions use the same
true Guard. Thus setting all clue BRANCH Decisions false deactivates every
nonliteral-Source-owned physical restriction or relationship constraint,
regardless of which Sources remain enabled.

The remaining ONTIC identity restrictions, standard deck-copy cardinalities,
and literal/grounded physical factors are Source-independent at this snapshot.
The current Predicate Formula table has storage and evaluators but no writer;
no emitted `NOT SOURCE_ACTIVE` formula can reverse this property.

Without `A_fit`, this census is false: `append_clue_branch` can fail and return
`guard_id=-1`, while `append_clue_relationship_rows` can still publish when its
`historical_source_id` is valid. `resolve_mistaken_actions` does not conjoin
`history.within_capacity`, so a root-local capacity success does not repair or
detect that orphan package. The specialization must inspect accepted-plan fit
before using the Source-independence proof.

### 2.2 Selected Action Licenses

The current writer census has exactly three routes:

| Route | Source-sensitive? | Polarity/kind |
| --- | --- | --- |
| clue `append_rule_licenses` | no: Decision, Guard, Source, required Sources, and formula are null | positive or negative Follow/Violation |
| play/discard `append_classification_licenses` | no: emitted classification constants inherit null gates | positive Follow/Violation only |
| `_append_source_save_response_licenses` | yes: one earlier historical clue Source; current focused-interpretation Guard is null | positive `PLAY_RESPONSE` Violation only |

The Save-response route copies a physical predicate, DNF-set reference, and
formula reference from the originating focused output. Current direct clue
output storage always writes `formula_id=-1`, `formula_expected=true`; these
physical gates depend on `x`, not on `D`.

No current selected license has a Source-dependent negative/retracting row, a
Source-dependent Follow row, or a non-null required-Source conjunction outside
the positive Save-response route.

## 3. Root satisfiability is Source-invariant

### Lemma 1: all-false feasibility is independent of `D`

Assume `A_fit`. Let `W0(z)` be joint feasibility with every clue BRANCH false. By the
positive Guard property, all nonliteral semantic relationship constraints are
inactive. `W0` contains only literal/grounded observer-legal evidence, base
identity restrictions, and exact deck-copy constraints. None reads the
disabled Source mask.

Therefore `W0` is identical for every `D`.

### Lemma 2: `W_D` is nonempty exactly when `W0` is nonempty

Assume `A_fit`. If `(z,b)` is feasible, changing every true branch to false only removes
positive constraints, so `(z,false...)` remains feasible. Conversely any
`z` satisfying `W0` is itself a feasible all-false complete world for every
`D`. Hence:

```text
W_D is nonempty  iff  exists z: W0(z),
```

and historical root satisfiability does not change as Sources are disabled.
If fixed literal/grounded evidence is inconsistent, the root is unsatisfiable
for every `D`; Source removal cannot repair it. This closes the otherwise
dangerous empty-to-nonempty case in a generic constraint-removal argument.

The result depends on there being no emitted at-least-one Meaning Constraint.
Such a constraint could exclude the all-false world.

## 4. Violation can only disappear when Sources are disabled

Fix the same complete `(z,b)` under `D subset D'` whenever it is feasible under
both masks. Source-independent clue and play/discard licenses have identical
truth. A Source-sensitive Save-response license that is active under `D'` is
also active under `D`, because `D` disables no additional Source; its physical
and Guard gates are unchanged. Disabling more Sources can therefore only
remove positive Violation assertions.

Within one classifier, the current reducer is:

```text
asserted AND NOT retracted
```

but all Source-sensitive rows are positive assertions, so no disappearing
Source-sensitive retraction can make a classifier violation become true.
Across classifiers, final Violation is OR. Thus:

```text
V_D'(z,b) implies V_D(z,b).
```

At the same time, disabling Sources can deactivate guarded constraints and
expand the feasible-world set:

```text
W_D subseteq W_D'.
```

Both directions make universal Violation harder, never easier.

## 5. Antitone root theorem

### Theorem 1: later Source removal cannot create a new proof

Assuming `A_fit`, for `D subset D'`:

```text
P_r(D') implies P_r(D).
```

**Proof.** Suppose `P_r(D')`. By Lemma 2 the common Source-independent base
relation `W0` is nonempty, so `W_D` is also nonempty. Every world in `W_D` is
also in `W_D'`. It violates under `D'` by the premise, and the per-world result
above implies that it violates under `D`. Therefore every world in nonempty
`W_D` violates, which is exactly `P_r(D)`.

The same argument applies componentwise to each universal per-rule Violation
bit because Source-sensitive rows only add the one `PLAY_RESPONSE` Violation
classifier. Other classifier bits are Source-independent.

### Corollary 1: every root ever provable is provable in pass zero

The current loop starts at `D^0=empty` and only grows `D`. The theorem gives:

```text
P_r(D^t) implies P_r(empty)
```

for every later pass. No root that failed at the first pass can become proven
after retraction.

This is stronger than the general first-disable epoch recurrence. Under the
current emitted tables, every finite first-disable epoch equals one.

## 6. Exact two-pass control theorem

Let `R(P)` be the current Source-graph transfer from a proven-root mask to the
Sources it retracts. At this snapshot the prepared graph induces one fixed,
monotone Boolean scatter/closure/union transfer. Define:

```text
P0 = {r | P_r(empty)}
D1 = R(P0)
P1 = {r | P_r(D1)}
```

Antitonicity gives `P1 subseteq P0`. Monotonicity of the fixed transfer gives:

```text
R(P1) subseteq R(P0) = D1.
```

The current update unions retractions into the existing mask, so a pass at
`D1` produces no new Source. Consequently:

1. If no positive historical Violation row exists, the current loop executes
   zero bodies, exactly as now.
2. If `A_fit` holds but any root fails the root-local capacity proof, the globally gated proven
   mask is empty, no Source grows, and the loop executes one body before
   publishing capacity failure. Capacity fit is Source-invariant here because
   Source activation changes neither the selected row count nor the physical
   predicate width used by `_prepare_action_plan`. This root-local `fit0` says
   nothing about an earlier accepted-plan compiler failure; that is why
   `A_fit` is a separate prerequisite.
3. On the supported branch, the first body computes `P0` and `D1`.
4. If `D1` is empty, it is already the equality pass and the loop stops after
   one body, publishing `P0`.
5. If `D1` is nonempty, a second body computes the required final snapshot
   `P1`; it cannot grow the mask and is the equality pass.

Thus:

```text
0 <= Mistaken pass bodies <= 2
historical narrow root solves <= 2B
```

instead of the generic current ceiling `B(B+1)`. The final publication must
still use `P1`, not `P0`, because disabling an earlier Save source can make a
previously proven later action cease to be Mistaken even though its own Source
remains permanently disabled by the inflationary first pass.

## 7. Direct exact replacement

On the current supported writer set, the loop can be compiled as static
two-stage dataflow:

```text
RESOLVE_MISTAKEN_TWO_STAGE(history, q):
    accepted_fit = VALIDATE_ACCEPTED_PLAN_COMPILER_FIT(history)
    if not accepted_fit:
        reject specialization or invoke a separately specified exact fallback

    if no positive historical Violation license:
        return empty result, zero work, capacity=true

    result0, work0, fit0 = QUERY_ALL_HISTORICAL_ROOTS(disabled=empty)
    proven0 = GATED_PROVEN_ROOTS(result0, fit0)
    disabled1 = DISABLE_WITH_FIXED_GRAPH(proven0, empty)
    if not fit0:
        return empty Mistaken, disabled1, work0, capacity=false

    if any(disabled1):
        result1, work1, fit1 = QUERY_ALL_HISTORICAL_ROOTS(disabled=disabled1)
        require fit1 == fit0
        final_result, final_work = result1, work0 + work1
    else:
        final_result, final_work = result0, work0

    proven_final = GATED_PROVEN_ROOTS(final_result, fit0)
    return MISTAKEN(proven_final), disabled1, final_work, capacity=true
```

A JAX implementation uses a device-side `lax.cond(any(disabled1), ...)`; both
branches have static output shapes and neither requires a host loop. Always
executing stage 2 and masking it is extensional-state equivalent, but would not
preserve the conditional stage count or accumulated narrow-solver work when
`disabled1` is empty. This proof establishes semantic outputs, not byte-for-byte
equality of every current `KnowledgeWorkCounts` field or rich profiler Output
Contribution. The integrated prototype must separately define which diagnostics
are observable, differentially validate their replacement semantics, and use
the device conditional if current conditional-stage accounting is retained.
It must also assert the proved Source-invariance of `fit1`, or propagate any
failure rather than silently discarding it. Sharing root factors and evaluating
Source masks as bit lanes is a further optimization requiring its own proof and
measurements.

Combined with the independently source/proof-reviewed branch-collapse theorem
and reviewed `n<=4` ONTIC frontier, each historical root is a candidate exact
bounded joint Decision/physical counterexample query rather than Decision x
Semantic Cell x witness search. Identity/physical fusion still needs proof and
differential evidence. The integration is a prototype target, not established
performance.

## 8. Semantic and schema limits

This theorem must fall back to a separately qualifying exact path if any of the
following is emitted or required:

- `history.within_capacity` is false, an accepted clue's branch/relationship
  package did not fit atomically, or an orphan relationship row has no Guard;
- a Meaning Constraint with minimum true cardinality greater than zero;
- a false-activating Guard or any feasibility row activated by branch false;
- a Source-sensitive negative/retracting Violation license;
- a Source-sensitive positive Follow whose interaction changes a required
  published result;
- a Source-sensitive formula under negation that can activate a constraint or
  Violation as its Source disappears;
- a Source transfer rebuilt from the disabled mask, dependent on that mask, or
  otherwise nonmonotone in its proven-root input; or
- a new selected-license writer not covered by the census.

The general schemas can represent several of these cases even though the
current writers do not emit them. A production redesign would need compiler
validation that selects this specialization only for the proved fragment and
a hard-bounded exact fallback for every supported extension. Since this task
does not authorize production changes, validation belongs only in the
isolated prototype.

Normative documentation conflicts recorded in
`evidence/conventions/semantic-matrix-review.md` remain unresolved. This
structural theorem does not decide which optional or underspecified convention
rules should emit licenses.

## 9. Required independent review and falsification

Before promotion to `VIABLE`:

1. independently repeat every current feasibility, Decision, Guard, formula,
   Source, provenance, and Action License writer census;
2. prove or refute that every nonliteral feasibility constraint has a positive
   clue Guard and that `W0` is Source-independent;
3. verify that the current Predicate Formula table truly has no writer and
   that no hidden Source-dependent negative license exists;
4. check the theorem for clue, play, discard, Save response, empty world,
   root-local capacity failure, accepted-plan capacity failure, an injected
   orphan unguarded relationship package, root without Source, and root without
   dependency nodes;
5. exhaustively compare arbitrary reduced antitone root systems with both the
   current synchronous loop and the two-stage algorithm;
6. construct schema-valid counterexamples for every fallback trigger above and
   require specialization rejection;
7. differentially compare captured reachable HSM histories at every observer
   and boundary, including a root true at `D0` but false at `D1`;
8. test Grounded Repairs that make base evidence tighter or inconsistent;
9. confirm exact final Mistaken and universal per-rule masks, disabled Sources,
   accepted-plan and root-local capacity status, and work-independent observable
   outputs; define and separately validate any diagnostic counter contract; and
10. integrate the complete current root query before timing; an isolated
    fixed-point microbenchmark cannot qualify.

## Present funnel verdict

`CONCEPTUAL`, independently source/proof reviewed after the corrections in
`evidence/reviews/decision-source-collapse-review.md`, but pending runnable
differential evidence. If prototyped and validated, this theorem eliminates the
late-history fixed-point pass multiplier for the current-emitted fragment, but
it does not address Turn 0, rule-plan construction, or the cost of one exact
root query by itself.
