# Independent review: Decision/Source collapse candidates

Date: 2026-08-26

Reviewer: W1-R (`/root/wave1_dynamic`), independent of the coordinator author

Execution: source inspection only; no Python, JAX, or tests were run

## Verdicts

| Candidate | Verdict | Core result | Required disposition |
| --- | --- | --- | --- |
| `decision-branch-collapse-lemma.md` | **REVISE** | The branch-elimination result is sound for the current emitted selected/historical narrow plan, but the note invents a nonempty class of Guard-dependent Save licenses. That class is empty. Its formal world variable also omits the still-distinct Identity Decision assignment. | Replace the guarded-counterexample theorem with the stronger base-only theorem below; retain an explicitly separate conditional theorem for future schema rows only if desired. |
| `source-monotone-mistaken-lemma.md` | **REVISE** | The antitone-root and at-most-two-pass theorems are sound for current emitted rows. The direct algorithm must conditionally execute stage 2 to preserve current work/profiler observables, must state the Source-invariance of capacity fit, and needs only a fixed monotone transfer, not transition locality. | Apply the control-flow and proof corrections below, then prototype and differentially test. |

Neither candidate is `VIABLE`: neither has a runnable prototype or differential
evidence. Both remain `CONCEPTUAL` after source review.

## Review boundary and authorities reread

I personally reread the following before reaching the verdicts:

- canonical `AUDIT` §7.6 (lines 2194 onward), §7.7 (2368 onward), §7.8
  (2543 onward), §8.7 (3072 onward), §8.8 (3165 onward), §8.9 (3190
  onward), and §§9.1--9.5 (3301--3593);
- `CONTEXT.md:195-213`, especially three-valued Convention Applications,
  explicit minimum/maximum Meaning Constraints, and acyclic exact
  Justification Formulas;
- every current Decision and Guard writer and the relevance, ordering, state,
  propagation, cardinality, formula, provenance, Semantic Cell, witness, and
  fold consumers;
- all three Action License emission routes, both output/provenance routes, the
  focused-interpretation writer, plan preparation, and selected/historical
  narrow solve;
- `history/source_graph.py` and `history/fixed_point.py` in full; and
- the relevant source-level tests in `test_workflow_scenarios.py`,
  `test_capacity_proofs.py`, and `test_replay_architecture.py`.

The test review supplies useful scenario evidence but not a proof of either
candidate. In particular:

- `test_false_application_and_physical_witness_reach_training` establishes that
  a false application can remain physically feasible;
- `test_hidden_duplicate_truth_does_not_retroactively_disable_clue_source`
  checks observer-relative non-retraction in one scenario;
- the historical fixed-point selected/profiler parity scenario checks a
  dependent candidate retraction; and
- `test_mistaken_action_fixed_point_is_bounded_for_each_topology` checks only
  the existing generic `B+1` capacity proof, not the proposed two-pass bound.

There is no current test that exhaustively establishes the writer fragment,
all-false projection, zero Guard-dependent selected licenses, antitonicity, or
two-stage equivalence.

## Independent writer and consumer census

### Decisions

The Decision census in the first candidate is confirmed, with the base writer
implemented as a whole-table replacement rather than an `.at` emission:

1. `solver/plan_compilation.py:242-260` creates one `IDENTITY` row for each
   evidence-born Stable Card from the grounded observer domain.
2. `rules/clues/branch.py:33-67` emits one `BRANCH` row with domain `0b11`.
3. `rules/relationships/emission.py:200-246` emits connection `PROGRESS` and
   prerequisite `WITNESS` Decisions with one-hot domains.
4. `rules/relationships/emission.py:343-392` emits obligation `OWNER` and
   `PROGRESS` Decisions with one-hot domains.

No other current source mutates Decision validity, kind, domain size, or domain
mask. The imported reviewed frontier bound is therefore the only dependency of
the claim that at most four current outer-hand `IDENTITY` rows are multivalued.

### Guards and feasibility consumers

`rules/clues/branch.py:68-80` is the sole Guard-table writer. Every valid Guard
references the clue `BRANCH` Decision and accepts only bit 1 (`0b10`). The false
singleton therefore has status `IMPOSSIBLE`, while the true singleton has
status `TRUE` (`solver/state.py:41-66`).

The inspected feasibility consumers activate a row only through
`guard_is_true` or `GuardStatus.TRUE`:

- identity restrictions and typed relationships in
  `solver/propagation.py`;
- cardinalities in `solver/cardinality.py`;
- provenance in `solver/predicates.py:373-400`; and
- Action Licenses and outputs in `solver/activation.py`.

No false-allowed Guard is emitted. No negated Guard consumer was found.
Current provenance is a positive conjunction of validity, boundary, parents,
Guard, and Source. Current provenance writers set parent count to zero and do
not create a negative gate. Thus fixing all other variables and changing a true
clue branch to false removes constraints; it does not activate or tighten one.

### Formula writers

`solver/plan_storage.py` allocates an empty `PredicateFormulaTable`, and
`solver/predicates.py` can evaluate `PHYSICAL_SET`, `SOURCE_ACTIVE`, `NOT`,
`AND`, and `OR`. No current compiler mutates the formula table. All current
connection, output, clue-license, and direct-output writers set `formula_id=-1`
or merely copy a value originating from such a row. Consequently no current
emitted `NOT SOURCE_ACTIVE` path exists. This is a snapshot fact, not a schema
invariant.

### Action Licenses: decisive correction

The three emission routes are confirmed:

1. `rules/clues/license_storage.py:11-101` writes clue Follow/Violation rows,
   including either polarity, but writes null Decision, Guard, Source,
   required-Source, and formula references.
2. `solver/action_licenses.py:11-96` appends only true positive resolved
   play/discard Follow or Violation constants. All reference fields retain the
   empty table's null values.
3. `rules/play_discard/plan.py:22-176` writes positive `PLAY_RESPONSE`
   Violation Save-response rows and copies Source, Guard, and physical fields
   from a focused interpretation/output.

The first candidate stops one writer too early for route 3. Independent search
finds `_append_focused_interpretations` in
`rules/clues/outputs.py:430-485` to be the sole writer of
`FocusedInterpretationTable.meaning_decision_id` and `.guard_id`. It always
writes both as `-1` (`outputs.py:467-472`). Therefore route 3 copies an always-
null Guard into `ActionLicenseTable.guard_id`.

**Current emitted selected/historical narrow-plan fact:** every Action License
has `decision_id=-1`, and every Action License has `guard_id=-1`. The number of
selected Guard-dependent Save-Violation rows is exactly zero, not merely bounded
by `L_s`:

```text
M_sv_guarded = 0.
```

Save-response licenses remain Source-sensitive and physically conditional.
That distinction is central to the second candidate.

### Source-sensitive feasibility and output rows

The historical relationship emission route gives every Connection,
Prerequisite, Witness, Obligation, Progress row, paired relationship output,
and paired provenance row the clue's Source and true-Guard. Counterfactual
Post-Clue restrictions receive the same Source/Guard pair. With every clue
branch false, these constraints are inactive independently of the disabled
Source mask.

Direct clue outputs/provenance can be Source-sensitive and unguarded, but the
selected/historical narrow classifier fold does not consume output
contributions. They therefore do not refute the narrow theorem. They would
matter to a theorem about the rich profiler evidence projection.

The remaining ONTIC restrictions, grounded/literal evidence, and exact deck-copy
cardinalities are Source-independent in the inspected compiler. The only
Source-sensitive selected Action License is the unguarded, positive
Save-response `PLAY_RESPONSE` Violation route.

## Candidate 1: Decision/branch collapse

### What passes source review

The following source-scoped claims pass:

- only the base identity and clue `BRANCH` Decisions can be multivalued;
- the imported frontier result bounds multivalued base identities by four;
- every relationship-owned Decision is singleton and may be constant-folded
  while retaining its references in the exact IR;
- branch-false only removes current emitted feasibility constraints;
- for any fixed assignment of every non-BRANCH Decision and physical variable,
  feasibility is downward-closed in the set of true clue branches; and
- every feasible complete world has a feasible all-false clue-branch
  counterpart with the same non-BRANCH/physical assignment.

Selected output still depends **indirectly** on branches in the current generic
implementation: true Guards activate counterfactual restrictions and
relationship packages, changing which complete physical/non-BRANCH assignments
are feasible. It does not depend on branches directly through selected Action
Licenses. The downward-closure/all-false projection is what removes that
indirect search dimension; the absence of Guarded licenses alone would not.

### Required formal correction: include non-BRANCH Decisions

The draft defines `x` as only a physical assignment but then proves statements
while “holding identity Decisions” fixed. Those are distinct arrays in the
current solver, and the draft itself correctly refuses to assume their fusion
without differential evidence. The mathematical world variable must therefore
be:

```text
z = (i, x)
i = complete assignment of every relevant non-BRANCH Decision
x = complete physical identity assignment for every frame-valid card
W(z,b) = exact feasibility of the joint assignment
W0(z) = W(z, all clue branches false).
```

The proof works unchanged for `z`. A later prototype may prove and test an
identity-Decision/physical-variable fusion, but the theorem cannot assume it.

### Corrected current-emitted theorem

Let `Z0={z | W0(z)}`. Because all selected license Decision and Guard
references are null, let `H_F(z)` and `H_V(z)` be the hierarchy-resolved Follow
and Violation under the unguarded selected licenses. Then the exact current
selected fold is:

```text
sat       = EXISTS z in Z0
follows   = sat AND FOR_ALL z in Z0: H_F(z)
violates  = EXISTS z in Z0: H_V(z)
```

The exact historical result is:

```text
historical_satisfiable       = sat
universal_final_violation    = sat AND FOR_ALL z in Z0: H_V(z)
universal_rule_violation[k]  = sat AND FOR_ALL z in Z0: rule_V[k](z)
```

Proof: downward closure makes `Z0` exactly the projection of feasible complete
worlds onto `z`; the all-false world supplies a representative for every `z`;
and classifier output is branch-independent for fixed `z`. Multiplicity of
branch assignments is irrelevant to existential and universal Boolean folds.

This is strictly stronger and cheaper than the draft theorem. Delete `S_j`,
`W_j`, `X_j`, `guarded_violation`, the per-Guard relation construction, and the
`(1+M_sv)` query factor from the current-emitted specialization. Its operation
count is one exact base relation query family:

```text
current selected: O(T_base(z)) with shared existential/universal reductions
historical root:  O(T_base(z))
M_sv_guarded = 0.
```

This is an operation-count consequence, not a latency result.

### Semantic Cell quantifier audit

The bridge is sound for current selected classification subject to the stated
capacity assumptions:

- `compile_selected_semantic_partition` includes every direct selected license
  physical predicate, every referenced DNF atom, and every transitively
  referenced formula physical leaf;
- `traverse_semantic_cells` re-solves each cell and requires both satisfiability
  and the exact physical witness predicate before folding it; and
- selected license truth is constant within a cell, so folding one
  representative per nonempty cell preserves existential and universal truth.

Two qualifications must remain explicit:

1. The current selected caller does not consume
   `SemanticPartition.within_capacity`. Current selected compilation uses the
   full physical-set table width, so the flag is expected to be true for
   compiler-emitted references; a replacement must validate that expectation
   rather than silently inherit it.
2. Cell equivalence proves constancy of requested output atoms, not independence
   of physical variables. Exact re-solving and matching remain mandatory.

### Patch-ready corrections to candidate 1

1. Change the result sentence from “the only selected Action Licenses that a
   branch can activate are positive play Violations” to “no current selected
   Action License has a Guard or Decision reference; branches affect output only
   by restricting feasible worlds.”
2. Replace the physical-only `x` definition with joint `z=(i,x)` as above.
3. Amend route 3 to state that the Save writer copies
   `FocusedInterpretation.guard_id`, whose sole writer always stores `-1`.
4. Replace Lemma 5 with “selected license truth is branch-independent at fixed
   `z`.”
5. Replace Theorems 1--2 with the base-only formulas above.
6. Remove guarded-row compilation from the pseudocode and set
   `M_sv_guarded=0`; retain it only in a separately labelled conditional future-
   schema theorem.
7. Add an explicit compiler-fragment validator and exact fallback requirement;
   current writer census is not a normative H-Group proof.

### Counterexamples and scope limits

The current schema can express cases outside the theorem:

- a Guard accepting bit 0 makes the all-false assignment activate, rather than
  remove, a constraint;
- a Guarded negative Violation row can make a true branch retract a base
  Violation;
- a Guarded Follow or non-null license Decision makes output branch-dependent;
  and
- a named Meaning Constraint with minimum truth greater than zero excludes the
  all-false application world.

None is emitted now. `CONTEXT.md` expressly reserves named min/max Meaning
Constraints, while the executable source contains only a Source-graph metadata
node named `MEANING_CONSTRAINT`, not a solver constraint writer. A redesign that
claims the intended full H-Group contract must reconcile this gap; current-
emitted equivalence alone is insufficient.

### Prototype gate for candidate 1

Before promotion to `VIABLE`, require a runnable isolated prototype that:

1. rejects every out-of-fragment Guard/license/formula/Meaning-Constraint shape
   or routes it to an exact hard-bounded fallback;
2. compares base-only results with the current selected and historical solvers
   on captured reachable plans for every observer/root/action class;
3. exhaustively compares all branch assignments on reduced generated plans,
   including unsatisfiable all-false bases and feasible false applications;
4. treats non-BRANCH Identity Decisions explicitly until fusion equivalence is
   differentially established;
5. checks physical DNF, duplicate-copy, exact matching, empty-world, and all
   fixed-capacity behavior; and
6. measures complete plan-to-relation construction plus query and batch memory,
   not an isolated bitset kernel.

## Candidate 2: Source-monotone Mistaken resolution

### Antitone theorem passes source review

For disabled Source sets `D subseteq D'`, all-false feasibility is the same
Source-independent base relation `Z0`. Hence satisfiability cannot change with
`D`, including the all-false-unsatisfiable case.

For any world feasible under both masks, disabling more Sources can only remove
current Source-sensitive positive Save-response Violation assertions. It cannot
remove a negative/retracting Violation row because none is Source-sensitive.
It also removes feasibility constraints, so:

```text
W_D subseteq W_D'
V_D'(z,b) implies V_D(z,b).
```

Both changes make universal Violation harder. Therefore, for every root:

```text
P_r(D') implies P_r(D).
```

The same proof applies componentwise to universal rule-Violation bits. Only
`PLAY_RESPONSE` has a Source-sensitive assertion; all other current classifier
rows are Source-independent.

This proof correctly covers the dangerous all-false satisfiability case:
Source removal cannot repair an inconsistent Source-independent base. It would
not cover an emitted positive-minimum Meaning Constraint or a Source-sensitive
constraint active when its Source is absent.

### Source-graph and cross-transition audit

`history/source_graph.py:178-255` constructs six node kinds per flattened
transition/lane. Every dependency edge connects nodes derived from the same
lane, so every edge remains within one transition. In
`history/fixed_point.py:159-239`, a proven root seeds Convention Application and
Derived Belief nodes at its transition; closure remains at that transition and
maps through `source_by_transition` to that transition's authorized nonliteral
Source. Cross-transition transfer is not currently emitted.

The proof does not actually require transition locality. It requires the
prepared graph/transfer to remain fixed and monotone in the proven-root mask:

```text
P1 subseteq P0  implies  R(P1) subseteq R(P0).
```

The current Boolean scatter, dependency closure, and union transfer satisfy
this. Replace “transition-local transfer then gives” with “fixed monotone
transfer gives.” A future cross-transition edge would not alone invalidate the
theorem; a disabled-set-dependent, rebuilt, or nonmonotone transfer could.

### Two-pass theorem passes, with control corrections

Let `P0=P(empty)`, `D1=R(P0)`, and `P1=P(D1)`. Antitonicity gives
`P1 subseteq P0`; monotonicity of fixed `R` gives `R(P1) subseteq D1`. The
inflationary update therefore cannot grow beyond `D1` on the second body.
Current publication uses the latest proof snapshot, so it must publish `P1`
when `D1` is nonempty and `P0` otherwise. The bound of zero, one, or two bodies
is sound.

The direct pseudocode needs three corrections:

1. **Conditional stage 2.** Always executing stage 2 and masking its result is
   extensional state-equivalent but not equivalent to current work/profiler
   semantics when `D1` is empty. It increments historical root solves and
   `mistaken_action_fixed_point_passes`. Use device-side `lax.cond(any(D1),
   QUERY_STAGE_2, reuse_stage_1)` if those observables are preserved.
2. **Capacity-fit invariant.** Stage-2 fit is omitted. In the current code,
   `_prepare_action_plan` capacity depends on selected row count and physical
   predicate width, neither of which changes when Source validity changes.
   State this proof and either assert `fit1==fit0` in the prototype or propagate
   `fit1`. Do not silently discard it.
3. **Proven-root input.** `DISABLE` must consume the exact root predicate gated
   by root validity, satisfiability, universal final Violation, and global
   `pass_within_capacity`, matching `_proven_historical_roots`; a raw universal
   mask is insufficient unless its type guarantees those gates.

Corrected static control is:

```text
RESOLVE_MISTAKEN_TWO_STAGE(history, q):
    if not historical_violation_possible:
        return empty result, zero work, capacity=true

    result0, work0, fit0 = QUERY_ALL_ROOTS(D=empty)
    P0 = GATED_PROVEN_ROOTS(result0, fit0)
    D1 = DISABLE_WITH_FIXED_GRAPH(P0, empty)
    if not fit0:
        return empty Mistaken, D1 /* necessarily empty */, work0, capacity=false

    if any(D1):
        result1, work1, fit1 = QUERY_ALL_ROOTS(D=D1)
        require fit1 == fit0  # proved fragment; otherwise propagate failure
        final_result, final_work = result1, work0 + work1
    else:
        final_result, final_work = result0, work0

    Pfinal = GATED_PROVEN_ROOTS(final_result, fit0)
    return MISTAKEN(Pfinal), D1, final_work, capacity=true
```

This remains JAX-compatible: both branches have static shapes and the condition
is device-side. It is not performance evidence.

### Patch-ready corrections to candidate 2

1. Replace the imported Guarded-Save description with the independently
   confirmed fact that Save-response licenses are unguarded but Source-sensitive
   positive Violations.
2. Define worlds with `z=(non-BRANCH Decisions, physical assignment)`, not only
   physical `x`.
3. Replace the transition-local premise with fixed monotonicity of `R`; retain
   transition locality as a source fact.
4. Replace the unconditional-two-stage option with the `lax.cond` algorithm if
   work/profiler outputs are within equivalence scope.
5. State and test Source-invariance of root-local capacity fit.
6. Tighten the fallback list: cross-transition edges alone are safe when `R`
   remains fixed and monotone; rebuilt, disabled-dependent, or nonmonotone
   transfer is not.
7. Keep the current-emitted/normative boundary prominent. A compiler validator
   plus hard-bounded exact fallback remains mandatory.

### Counterexamples and scope limits

These small schema-valid systems falsify any general-schema version:

- **Source-sensitive negative license:** one unconditional positive Violation
  and one Source-active negative Violation. With the Source enabled the negative
  row retracts the Violation (`P(empty)=false`); after disabling it the positive
  row survives (`P(D')=true`). Antitonicity fails.
- **Absent-Source formula:** `NOT SOURCE_ACTIVE(s)` gates a positive Violation.
  Disabling `s` can create a proof.
- **Positive-minimum meaning:** require at least one clue application true and
  make every true application Source-sensitive. The Source-independent
  all-false witness is unavailable.
- **Nonmonotone transfer:** let removing one proven root add a different Source
  not in `R(P0)`. Then `P1 subseteq P0` no longer implies stabilization. The
  current fixed graph cannot express this transfer.

The current schema supports the first two shapes even though current writers do
not emit them. Intended Meaning Constraints reserve the third. These must be
rejection tests, not assumed impossible states.

### Prototype gate for candidate 2

Before promotion to `VIABLE`, require a runnable isolated prototype that:

1. compares the current loop and corrected device-conditional two-stage path on
   generated antitone systems and captured reachable plans;
2. includes a root proven at `D0` and disproven at `D1`, so final publication is
   demonstrably not the first snapshot;
3. matches Mistaken mask, per-rule masks, disabled Sources, capacity status,
   pass/root-solve work counters, and empty-loop behavior exactly;
4. checks roots without Sources/dependency nodes, inconsistent grounded bases,
   maximum history, and every observer/root boundary;
5. rejects all counterexample fragments above or uses a separately qualifying
   exact fallback; and
6. benchmarks the integrated root query and both stages at batch widths, not
   only fixed-point set propagation.

## Final review conclusion

No source counterexample was found to the **current-emitted** base-only branch
collapse or Source-antitone/two-pass results after the corrections above. The
decisive census correction makes the branch result stronger: current branch
variables affect selected/historical output only through feasibility, and their
all-false projection suffices.

Neither result establishes the intended full H-Group semantic contract. The
general schemas and `CONTEXT.md` admit important shapes absent from current
writers, notably formula negation and named minimum-cardinality Meaning
Constraints. Promotion requires fragment validation, an exact bounded fallback,
runnable differential evidence, and independent adversarial review.

## Superseding re-review after coordinator revisions

This section supersedes the two draft verdicts above where it says so. I reread
the revised candidates, repeated the decisive writer/consumer searches, and
then audited the two additional coordinator candidates. No code or tests were
executed.

The W1-1 research artifact was also corrected independently of these verdicts.
Its temporal example now says that the first pass proves universal Violation and
sets `ever_disabled=true`, while the final cut may have `current_root=false`
without clearing `ever_disabled`. The earlier reversed truth labels were a
documentation typo, not evidence for either theorem.

### Revised candidate 1 verdict: PASS for the stated current fragment

**Verdict: PASS**, limited to the current-emitted, capacity-supported selected
and historical narrow semantic query. It remains `CONCEPTUAL`, not `VIABLE`.

The revised `decision-branch-collapse-lemma.md` integrated every material
correction from the first review:

- worlds are now the joint assignment `z=(i,x)`;
- the Save-response writer is traced through the sole focused-interpretation
  writer, establishing `decision_id=guard_id=-1` for every selected license and
  `M_sv_guarded=0`;
- branch effects are correctly described as indirect feasibility effects;
- the Semantic Cell bridge retains exact joint feasibility rather than assuming
  independent supported domains;
- Identity/physical fusion is expressly deferred to a separate proof and
  differential test; and
- current-writer scope, capacity qualifications, fragment validation, and exact
  fallback obligations remain explicit.

No remaining source counterexample was found to its downward-closure and
all-false quantifier projection. Partially emitted, unguarded rows after a
capacity failure do not refute this narrower branch theorem: such rows are
constant with respect to the failed/missing branch, while true-Guarded rows can
only deactivate as a branch changes from true to false. They do, however, matter
to the Source-independence theorems below.

The prototype gate in the revised note remains mandatory. In particular, the
current selected caller ignores its returned compiler/partition capacity flags;
the specialization must validate its fragment and proof-derived capacities
before applying the theorem. Work counters and rich profiler Output
Contributions are not part of this narrow semantic theorem.

### Revised candidate 2 verdict: REVISE for capacity-path precision

**Verdict: REVISE.** The revised `source-monotone-mistaken-lemma.md` correctly
integrated `z=(i,x)`, the unguarded positive Save-response census, fixed monotone
`R`, `GATED_PROVEN_ROOTS`, Source-invariant root-local fit, device-side
`lax.cond`, final-snapshot publication, and schema fallback scope. Its antitone
and two-pass theorems pass for the capacity-supported current writer fragment.
One newly found capacity path makes two unqualified source claims false.

`append_clue_branch` returns `guard_id=-1` when its Decision, Guard, or
restriction package does not fit. The subsequent historical relationship writer
computes:

```text
publishable = historical_source_id >= 0       # historical branch
```

rather than requiring `guard_id>=0`. If its own tables have room, it can
therefore commit Connection/Prerequisite/Witness/Obligation/Progress rows with
`guard_id=-1`. The enclosing clue compiler returns `branch_fit=false`, but
`resolve_mistaken_actions` initializes its capacity state to true and does not
conjoin `history.within_capacity`; `_evaluate_historical_roots` reports only the
root-local selected-license/physical-width fit. This matches the capacity caveat
recorded in `AUDIT` §7.5.

Accordingly, these statements are valid only when accepted-plan compilation fit
is established:

- every historical relationship package has a non-null true-only clue Guard;
- the all-false base `W0` is Source-independent; and
- a failed root-local `fit0` covers every relevant compiler failure.

Patch-ready correction:

1. Condition Lemmas 1--2, the Source-sensitive feasibility census, and the
   direct specialization on `history.within_capacity` and every accepted clue's
   atomic branch/relationship fit. Cite the offline runtime-shape proof as the
   reason this holds for the declared supported fragment.
2. State explicitly that `fit0` from `solve_historical_action_plan` is only the
   compact selected-plan fit; it does not subsume accepted-plan compiler fit.
3. Make the prototype consume/validate accepted compilation fit before applying
   the two-pass specialization. For an injected truncated plan, require rejection
   or a separately specified exact fallback; do not assert Source invariance.
4. Retain the existing proof that root-local fit is Source-invariant once the
   accepted plan is known to fit.

This revision does not change the supported-fragment two-pass bound. It closes a
false universal claim about capacity-truncated plans and prevents a validator
from accepting an unguarded historical relationship row. The prototype gate is
otherwise unchanged, including exact comparison of final proofs, disabled
Sources, per-rule masks, capacity state, and conditional-stage work counters.

### Candidate 3: all-false non-BRANCH Decision quotient

**Verdict: REVISE.** The semantic quotient is sound for a capacity-supported
current-emitted narrow plan, but the note must repair the same historical
capacity assertion before it can claim completed source review. It remains
`CONCEPTUAL` and has no runnable evidence.

The repeated Decision census confirms:

- the only multivalued non-BRANCH rows are base `IDENTITY` Decisions;
- relationship `OWNER`, `PROGRESS`, and `WITNESS` rows are one-hot;
- every valid Guard reads only a clue `BRANCH` and accepts true;
- all physical reads of relationship Identity/Owner/Progress/Witness Decisions
  are behind the relationship's Guard on a capacity-fit emitted plan;
- literal ONTIC restrictions and standard-copy Cardinalities do not read a
  Decision;
- current provenance does not inherit a Decision, and no Predicate Formula is
  emitted; and
- every selected license has null Decision and Guard, while the narrow route
  does not consume rich Output Contributions.

Thus, after all clue branches are false, both physical feasibility and selected
classifier truth are independent of `i`. This is a quotient, not Identity/
physical fusion. It preserves exact correlated copy feasibility over `x`.

Two patch-ready corrections are required:

1. Replace “historical rows always carry the same non-null clue Guard” with
   “on an accepted-plan compiler-capacity success, historical relationship rows
   carry the same non-null clue Guard.” Add the orphan-row capacity path above to
   the validator's negative corpus. The formal theorem already says “supported”
   and lists capacity-proof failure as a fallback; the writer-census prose and
   falsification item must match that scope.
2. Expand the empty-domain proof by one explicit step: emitted relationship
   Decisions are one-hot and therefore nonempty, so any valid empty non-BRANCH
   domain is a base Identity row. That row stores `E_B(k)=0`, and every ONTIC
   physical restriction for the same Stable Card is
   `E_B(k) & E_r(k)=0`. Only then does the empty physical relation follow.

Also state that the quotient is semantic-output equivalence, not equality of the
current Decision/Semantic-Cell `KnowledgeWorkCounts` or rich profiler evidence.
If those diagnostics enter the declared observable contract, the integrated
prototype must define and validate their replacement semantics rather than
claiming byte-for-byte counter parity.

Subject to those corrections, the hard-universe arithmetic is correct:
`25^4=390,625`, `ceil(390,625/32)=12,208`, 48,832 bytes per `uint32` mask, and
one valid bit in the last word. This is an operation/memory envelope, not a
latency result. Promotion requires the candidate's listed exhaustive reduced,
captured-plan differential, malformed-fragment rejection, full-frontier,
copy-conflict, empty-world, and batched JAX prototype tests.

### Candidate 4: shared ONTIC physical base

**Verdict: PASS** for supported archives and capacity-fit current-emitted
selected/historical narrow roots. The `25^4` evaluator consequence remains
conditional on candidate 3's quotient and runnable validation, so this candidate
also remains `CONCEPTUAL`.

The domain-sharing theorem survives each requested attack:

- before birth, literal state is the full identity universe and a Grounded
  Repair cannot legally precede birth;
- clue transitions only intersect the recipient's literal domain;
- play, discard, and failed play all reveal the departed card's true singleton;
- draws install a singleton memory for every observer except the owner and leave
  the owner's new literal domain full until clues narrow it;
- cards never transfer between hands, so no visible singleton later becomes an
  unrelated owned-card domain;
- admitted Repairs apply from their boundary onward and intersect allowed masks/
  union excluded masks, so they cannot widen a domain;
- historical roots store the selected outer perspective as `roots.observer`, and
  both historical and current narrow solvers select `(r,o,ONTIC)` frames; and
- every ONTIC frame includes the evidence-born card set, while the sole copy-row
  writer uses the same members, singleton identity mask, zero minimum, and deck
  maximum at every root; only `frame_id` differs.

Consequently `E_B(k) subseteq E_r(k)` and
`E_B(k) & E_r(k)=E_B(k)` for every evidence-born card and `r<=B`. Frame-local
card validity, domains, copy bounds, and therefore the complete correlated
all-false physical relation are identical across roots. Failed plays and late
Repairs do not create an exception.

One non-blocking factual cleanup is advisable: the note says an “inconsistent
later Repair” may make `E_B` empty, but supported `admit_grounded_repair` rejects
both an empty accumulated mask and exclusion of physical truth. Keep the empty-
domain equality as a defensive statement for malformed/direct projections, and
describe supported Repairs only as monotone narrowing.

The capacity boundary must remain explicit here too. A truncated historical
branch may leave an unguarded relationship row, but the candidate already limits
itself to supported archives, excludes malformed/capacity-truncated output, and
does not import the quotient for the domain-sharing theorem itself. The
prototype must nonetheless validate compilation fit before reusing the base.

Required prototype evidence is exactly the proposed per-boundary comparison of
base domain matrices, valid-card sets, copy constraints, satisfiability, and
complete shared relations, including pre-birth cards, every zone transition,
failed plays, late Repairs, other-observer rejection, capacity failures, both
Mistaken Source stages, and root-specific classifier results. Existing replay,
capacity, workflow, and physical-CSP tests cover pieces of those facts but do not
establish the cross-root equality theorem.

### Superseding disposition

| Candidate | Superseding verdict | Remaining gate |
| --- | --- | --- |
| Decision/branch collapse | **PASS** for current capacity-supported narrow semantics | Runnable fragment validator, differential/exhaustive prototype, and performance evidence |
| Source-antitone/two-pass Mistaken | **REVISE** | Condition the Guard/Source proof on accepted-plan compiler fit and validate that fit |
| All-false Decision quotient | **REVISE** | Correct capacity-scoped Guard claim, complete empty-domain step, then prototype |
| Shared ONTIC physical base | **PASS** for supported/capacity-fit current roots | Differential shared-base prototype; `25^4` consequence waits on quotient validation |

None is approved as `VIABLE`, `FINALIST`, or `QUALIFYING`. These verdicts are
source/proof review only and do not supply execution, semantic-corpus,
adversarial, JAX, batch, or latency evidence.

## Candidate 5: Action-License rectangle normal form

**Verdict: PASS** for capacity-supported current-emitted selected/historical
license rows after the reviewed frontier/all-false reductions. It remains
`CONCEPTUAL`; its four-axis consequence also waits on the Decision quotient and
shared-base prototype evidence.

The independent writer census confirms exactly three Action License routes:

1. `append_rule_licenses` stores every clue row with null Decision, Guard,
   Source, required Sources, and Formula. It packs at most one predicate-set
   reference and forces that reference's expected truth to true.
2. `append_classification_licenses` stores only true, positive play/discard
   Follow/Violation constants. Appended tail rows retain canonical null physical
   and semantic references.
3. `_append_source_save_response_licenses` stores only positive
   `PLAY_RESPONSE` Violations, one direct focus mask at most, one historical
   Source, zero required Sources, and fields copied from one focused direct
   output. The sole focused writer supplies null Decision/Guard; direct output
   storage supplies zero-or-one true-expected set and null Formula.

The negative-row census is also correct: only focused-clue set rows write
`positive=false`, and each is a negative Violation paired with a positive Follow
on the same set. No negative Follow or Source-sensitive negative row is emitted.

The sole table writer packs a current physical set as at most five OR clauses,
each with at most twenty signed unary `(Stable Card, identity mask)` atoms. At a
complete physical assignment, possible and proven atom/set truth coincide.
Intersecting same-card MATCH masks and complements of EXCLUDE masks therefore
turns one clause into one four-axis Cartesian rectangle; fixed-card atoms reduce
to constants. Distributing the direct unsigned conjunction into the at-most-five
clauses preserves the five-rectangle bound. Exact copy correlations remain in
the shared base and are not replaced by marginal domains.

The arithmetic is correct for five players:

```text
L_s = 181
rectangle rows <= 5 * 181 = 905
four uint32 masks per rectangle = 905 * 4 * 4 = 14,480 bytes
full-plan loose bound = 5 * 19,862 = 99,310 rectangles.
```

Three clarifications should be integrated even though they do not change the
theorem:

1. Make `physical_predicate_set_expected=true` an explicit premise. A false-
   expected reference complements an entire DNF and need not have a five-box
   representation; the general schema permits it although current writers do
   not emit it.
2. Normalize the stored `physical_predicate_count` prefix exactly. Do not rebuild
   the prefix by filtering nonzero pairs. A declared invalid/padded card or zero
   mask has the current clipped/false behavior and must make the rectangle empty
   or trigger fragment rejection; malformed/noncanonical prefixes belong in the
   negative corpus.
3. Validate that every active atom card is an evidence-born fixed card or one of
   the four frontier axes and every mask is confined to 25 bits. Current builders
   establish this through their validity masks, but the general table schema
   alone does not.

The result is only a compact row-condition IR. Union, retraction, hierarchy,
complement, and intersection with exact copy feasibility can still require a
dense bitset, MDD, DP, or another exact bounded backend; no five-rectangle bound
is proved for a whole classifier after Boolean difference. The prototype must
therefore compare pointwise current activation on complete assignments,
including mixed-polarity repeated-card atoms, all five clauses/twenty atoms,
negative focused rows, disappearing Save Sources, malformed expected-false
references, capacity failure, and the maximum 905 surviving rectangles before
any performance promotion.

## Narrow post-integration re-review

This supersedes the two remaining `REVISE` dispositions above and checks only
the coordinator's amended capacity, empty-domain, diagnostic, Repair, and
rectangle passages. I repeated the decisive reads in `rules/clues/branch.py`,
`rules/relationships/emission.py`, `history/interpretation.py`,
`history/fixed_point.py`, `replay/archive.py`, `solver/predicates.py`,
`solver/activation.py`, and `solver/semantic_cells.py`.

### Source-antitone/two-pass Mistaken: PASS

The amended theorem now makes `A_fit` an explicit independent precondition:
accepted-history compiler fit plus an atomically fit, non-null true-Guarded
relationship package for every accepted clue. It records the exact orphan path
(`append_clue_branch` fails while a historical Source still makes relationship
publication possible), correctly says root-local selected-plan `fit` does not
imply `A_fit`, and requires specialization rejection or a separately specified
exact fallback. The two-stage pseudocode globally gates proven roots on root
fit, retains fixed monotone Source transfer, uses a device `lax.cond`, preserves
the final-cut result, and limits its equivalence claim to semantic outputs rather
than current work counters. No proof-text correction remains. Runnable fragment
validation, differential fixed-point tests, and bounded JAX timing still gate any
promotion beyond `CONCEPTUAL`.

### All-false Decision quotient: PASS

The amended quotient carries the same `A_fit` boundary through the writer
census, proof, validator, and negative corpus. Its empty-domain step is now
complete: every relationship Decision is one-hot/nonempty, so an empty valid
non-BRANCH domain is a base Identity domain `E_B(k)=0`, and the corresponding
ONTIC physical restriction is also zero. It also explicitly limits the result
to semantic selected/historical outputs and excludes Decision/Semantic-Cell work
counters and rich profiler evidence. No proof-text correction remains. Identity/
physical fusion is still not claimed, and the captured-plan/exhaustive/JAX
prototype gate remains mandatory.

### Shared ONTIC base: PASS

The Repair passage now matches admission: supported Repairs cannot precede
birth, cannot empty the accumulated domain, cannot exclude physical truth, and
only narrow later boundaries. Empty `E_B` is retained solely as a defensive
malformed/direct-projection case. The shared-base theorem and its capacity-fit
all-false composition therefore need no further proof-text correction; runnable
cross-root differential evidence is still absent.

### License rectangle normal form: PASS, one wording precision

The expected-true premise, exact stored-prefix traversal, active-card/mask
validation, and whole-classifier fusion caveat are now present, so the theorem's
current-emitted capacity-fit scope is sound. One nonblocking wording precision
would remove ambiguity: for a declared direct predicate, a zero mask is false
and yields an empty rectangle, but an out-of-range card ID is clipped by
`physical_predicate_conjunction_holds` and is not inherently false. The
specialization must reject that malformed active card (as the candidate's
validator and schema-limit sections already require), rather than model it as
empty. This does not change the PASS because valid current writers emit neither
case and the stated validator rejects the malformed row.

### Final superseding disposition

All five candidates pass their narrow source/proof review for the explicitly
capacity-fit current-emitted fragment. All remain `CONCEPTUAL`: none has a
runnable exact prototype, differential parity evidence, adversarial validation,
JAX batch evidence, or a measured latency result.
