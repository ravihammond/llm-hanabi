# Accepted-history fit-certificate independent review

Date: 2026-08-26  
Reviewer: `/root/formulations_semantic_review`  
Scope: protected-source and proof audit plus bounded read-only diagnostics  
Candidate authorship: none  
Final verdict: **REVISE**

## 1. Question and verdict

This review answers one narrow question: can the current two-stage Mistaken
Action/all-false specialization use ordinary accepted five-player histories
when `PreparedHistory.within_capacity` is false solely because the masked clue
compiler ran on a Play or Discard?

**REVISE.** The specialization is not blocked. The scalar
`history.within_capacity` must not be used as the accepted-plan premise. It is
false after the first ordinary accepted Play or Discard, even when every
semantically demanded row fits and the stored historical plan has the exact
positive-Guard structure required by the two-stage proof.

The replacement needs two separately named facts:

1. `A_safe`: a JAX-executable structural certificate proving the premises used
   by the all-false and Source-monotonicity lemmas on the **stored plan**; and
2. `A_complete`: an activation-normalized compiler certificate proving that
   every semantically demanded active writer fit, if the turn is to be called a
   capacity-supported/no-truncation turn.

`A_safe` is recoverable from the final plan. `A_complete` is not recoverable in
general from the final plan after an atomic failed append erased its demand; it
must be retained while compiling, recomputed from the same per-root demands, or
established by a separately reviewed capacity theorem. The raw aggregate is
neither one.

The current prototype's
`accepted_plan_source_guard_certificate` is a good first `A_safe` implementation
and accepts the captured healthy plan while rejecting the decisive unguarded
Connection mutation. It still needs the narrow validations in section 10 before
it can be the self-contained executable proof premise.

This is independent source/proof evidence. It is not candidate approval,
end-to-end semantic approval, or performance evidence.

## 2. Evidence boundary

### 2.1 Sources read

`SOURCE FACT` was checked directly in:

- `rules/clues/action_plan.py:28-56,59-280`;
- every clue subwriter and shared storage owner named in section 5;
- `rules/clues/branch.py:17-136`;
- `rules/relationships/emission.py:772-972`;
- `history/interpretation.py:317-436,439-533`;
- `history/source_graph.py:48-98`;
- `history/fixed_point.py:336-469` and its root evaluator;
- `solver/predicates.py:28-45,373-400`;
- `solver/propagation.py:236-390`;
- `solver/solve.py:452-497,670-749`;
- `projections/selected.py:49-122`;
- `projections/profiler_knowledge.py:79-180` and
  `projections/profile_projection.py:391-496`;
- the plan, Decision, Guard, Knowledge, relationship, Source, Provenance,
  Output, and Action-License schemas;
- `AUDIT` sections 7.4-7.5, 10.1-10.3, and 13.1, especially lines
  1711-1812, 1908-1977, 2084-2129, 2210-2272, 3594-3717, and 4329-4365;
- the current proof artifacts
  `source-monotone-mistaken-lemma.md`,
  `all-false-decision-quotient-lemma.md`, and their independent
  `decision-source-collapse-review.md`; and
- the current isolated integrated candidate, particularly
  `historical_dense.py:73-199,283-362`.

Paths under `src/obl/obl_train/conventions/h_group/` are abbreviated above.
`AUDIT` always means `docs/reference/hsm-runtime-complexity-audit.md`.

### 2.2 Executions

`MEASURED` here means only a bounded diagnostic result, not a benchmark.

- Environment: JAX/JAXLIB environment reports JAX `0.4.33`, backend `cpu`, one
  `CpuDevice(id=0)`.
- The trusted five-player seed-0 prefix at boundary 3 was prepared through the
  isolated prototype fixture, with protected HSM imports read-only.
- One prototype-local differential node was run during diagnosis; no protected
  H-Group test file or directory was collected.
- Two independent reconstruction processes reproduced the raw fit symptom.
- A third bounded process inspected stored rows; a fourth applied in-memory
  adversarial mutations to the captured plan.
- No repository source or test was modified by these diagnostics.

## 3. Exact reproduction

The accepted action IDs at boundary 3 are:

```text
[28, 6, 9]
```

For the five-player live hand size 4, `rules/play_discard/plan.py:209-220`
decodes action 6 as Play slot 2. The clue decoder sets
`clue_start = 2 * hand_size = 8`; therefore action 6 is not a clue
(`rules/clues/action_plan.py:38-55`). Actions 28 and 9 are historical clues and
are installed as the two nonliteral Sources.

### 3.1 Per-root reconstruction

`MEASURED` by replaying the protected accepted-root body one root at a time:

| Root | Action | `clue.valid` | branch fit | relationship fit | play/discard fit | Live delta |
| ---: | ---: | --- | --- | --- | --- | --- |
| 0 | 28 | true | true | true | true | 2 Decisions, 1 Guard, 4 Restrictions, 1 Focused Interpretation, 1 Connection, 1 Progress, 2 Licenses, 9 Outputs/Provenance |
| 1 | 6 | false | **false** | true | true | 1 play/discard Action License; every clue-owned delta is zero |
| 2 | 9 | true | true | true | true | 2 Decisions, 1 Guard, 4 Restrictions, 1 Focused Interpretation, 1 Connection, 1 Progress, 9 Licenses, 11 Outputs/Provenance |

The reconstructed conjunction was false. `interpret_accepted_actions` returned
false. Protected `resolve_mistaken_actions` returned its own fit true after one
pass. No other reconstructed subwriter fit was false.

### 3.2 Counts exclude an overflow explanation

`MEASURED` final logical counts/capacities were:

| Table | Count | Five-player capacity |
| --- | ---: | ---: |
| Decisions | 25 | 1,058 |
| Guards | 2 | 112 |
| Knowledge Frames | 80 | 1,460 |
| Identity Restrictions | 1,658 | 77,098 |
| Cardinalities | 100 | 1,825 |
| Focused Interpretations | 2 | 288 |
| Play Connections | 2 | 288 |
| Play Prerequisites | 0 | 1,152 |
| Witnesses | 0 | 576 |
| Obligations | 0 | 576 |
| Progress | 2 | 288 |
| Action Licenses | 12 | 19,862 |
| Sources | 2 | 72 |
| Provenance | 20 | 3,600 |
| Output Contributions | 20 | 2,785 |
| Physical Predicate Sets | 0 | 3,360 |
| Predicate Formulas | 0 | 400 |

These agree with the five-player capacity ledger in `AUDIT:3651-3674`. The
failure is not an inferred near-capacity condition.

## 4. Root cause

`SOURCE FACT` `append_clue_branch` computes:

```text
restriction_valid = clue.valid & clue.hand_valid
restriction_count = sum(restriction_valid)
within_capacity =
    clue.valid
    & decision_room
    & guard_room
    & restriction_room
```

See `rules/clues/branch.py:33-46`. With a Play/Discard, `clue.valid=false`, the
demand is zero, and `within_capacity=false` by definition. The write mask is
also false, counts remain unchanged, the returned Guard is `-1`, and there is no
clue-branch mutation (`branch.py:47-135`). Thus this particular false value is a
benign inactive/no-op result, not evidence of overflow or partial storage.

`SOURCE FACT` `compile_clue_action_plan` is deliberately invoked for every valid
accepted root. It unconditionally executes the masked clue pipeline and conjoins
nine fits, including `branch_fit` (`action_plan.py:59-249`).
`interpret_accepted_actions` then conjoins that result into the cumulative bit
for every valid accepted root (`history/interpretation.py:352-421`). `AUDIT`
already establishes that both clue and play/discard routes are invoked for every
accepted root (`AUDIT:1741-1812,4351`).

`PROVED BOUND`: under the current action partition, the first valid accepted
Play or Discard makes this scalar false and it remains false for every later
root, because accumulation is conjunction. This is normal mixed-game control
flow, not a rare counterexample.

## 5. Inactive clue-subwriter fit census

The clue compiler's other fit values implement the normal convention that a
zero-demand append fits. The branch writer is the unique false fit found on an
inactive action.

| Subwriter | Inactive demand derivation | Storage behavior | Fit for action 6 |
| --- | --- | --- | --- |
| Physical predicate sets | Finesse and 2-Save validity include `active=clue.valid` (`relationships/physical.py:147-178,237-244`; `clues/physical.py:280-324`) | required count 0; `start+0<=capacity` (`clues/physical.py:55-64,110-149`) | true |
| Focused clue licenses | ordinary rows include `clue.valid`; guarded rows require predicate-set IDs, which are `-1` when inactive (`licenses.py:46-88`) | shared license appender packs zero rows (`license_storage.py:31-101`) | true |
| Good Touch | ordinary, duplicate, and note validity include `clue.valid` (`good_touch.py:329-431`) | each license/output append has zero demand | true |
| Save Principle | ordinary/guarded license and evidence validity is clue/set gated (`save_principle.py:72-143`) | both appends have zero demand | true |
| Tempo | output validity is `clue.valid & tempo` (`tempo.py:19-60`) | zero output/provenance demand | true |
| MCVP | `active = clue.valid & mcvp_enabled` (`mcvp.py:34-62`) | zero license demand | true |
| Branch | restriction demand is zero, but fit explicitly includes `clue.valid` (`branch.py:33-46`) | no rows written | **false** |
| Relationships | publish includes `clue.valid`; all package demands are zero (`relationships/emission.py:797-914`) | shared atomic package fit is true | true |
| Direct outputs and Focused Interpretations | every direct validity lane is clue/set gated (`outputs.py:40-60,63-84,116-121,173-194,243-251`) | zero outputs, provenance, and focused rows | true |

`SOURCE FACT` the shared license appender is atomic per call and returns true for
zero demand (`license_storage.py:31-101`). The shared output appender atomically
fits or drops its paired Output and Provenance rows and likewise returns true for
zero demand (`output_storage.py:38-178`).

## 6. Protected consumer trace

### 6.1 Mistaken Action does not consume the bit

`SOURCE FACT` `resolve_mistaken_actions` initializes its own
`within_capacity=true`, conjoins only per-pass historical narrow-solve fits, and
never reads `history.within_capacity` (`history/fixed_point.py:358-468`). This is
also explicit in `AUDIT:1960-1977`.

### 6.2 Selected Follow/Violation does not consume the bit

`SOURCE FACT` the selected path discards the fixed-point fit, propagates the raw
history bit through current compilation, and then ignores the finalized history
fit (`projections/selected.py:49-96`; `history/interpretation.py:486-532`).
`classify_action_plan` also discards `_prepare_action_plan`'s compact fit
(`solver/solve.py:719-749`; `AUDIT:2210-2232`). Therefore the protected selected
Follow/Violation result is computed from the stored plan despite this false
aggregate.

### 6.3 Profiler uses it as diagnostics, not a solve gate

`SOURCE FACT` the profiled catalogue path solves the candidate and only conjoins
`candidate.within_capacity` into `capacity_diagnostics.within_proven_capacity`
(`projections/profiler_knowledge.py:102-162`;
`projections/profile_projection.py:391-419,423-496`). Mixed histories can
therefore report a false structural-capacity diagnostic for this inactive
reason while still projecting solver results.

### 6.4 Existing-test coverage

`SOURCE FACT` a repository search of the protected H-Group tests found no direct
assertion over `PreparedHistory.within_capacity`, `interpret_accepted_actions`,
or this inactive branch fit. `capacity_proof_oracle.py` contains static capacity
arithmetic, not this mixed-history behavioral regression. No protected tests
were executed in this review.

## 7. The real orphan case is different

The benign Play/Discard case must not be confused with an active-clue capacity
failure.

For a valid historical clue, branch overflow makes `append_clue_branch` write
nothing and return `guard_id=-1` (`branch.py:38-47,128-135`). The subsequent
relationship writer defines historical `publishable` only as
`historical_source_id >= 0`; unlike its current-action branch, it does not
require `guard_id >= 0` (`relationships/emission.py:804-809`). If relationship
facts exist and its own tables fit, it can therefore commit a Source-owned
Connection package with `guard_id=-1`.

This is semantically active: `guard_is_true` treats every negative Guard ID as
unconditionally active (`solver/predicates.py:28-45`). Such a row invalidates
the all-false Source-independence premise. Neither the raw protected selected
path nor the fixed-point loop repairs it.

The relationship writer itself is atomic across Connection, Prerequisite,
Obligation, Witness, Progress, Decision, relationship Output, and Provenance
capacity through one shared `within_capacity` gate
(`relationships/emission.py:856-972`). Atomicity inside that writer does not
make it atomic with the earlier branch writer; the cross-writer seam is the
orphan risk.

## 8. Other partial-write seams

The accepted clue compiler is a sequence of independently atomic subwriters,
not one transaction. A false active fit can therefore leave earlier subwriter
results stored even though the aggregate is false.

| Seam | Possible stored state after active failure | Narrow theorem impact |
| --- | --- | --- |
| Physical sets -> later licenses/outputs | Failed set append returns `-1` IDs; later ordinary rows may still store, guarded lanes disappear | Stored plan is defined but intended physical alternatives may be truncated; `A_complete` must fail |
| Good Touch or Save license -> output | License append can commit and later output append can fail, or vice versa across calls | Usually no orphan feasibility row, but compiler completeness is not reconstructible from aggregate tables alone |
| Direct outputs -> Focused Interpretations | Outputs/Provenance and Focused Interpretation have separate fits (`outputs.py:389-419,422-483`) | Either side can exist without the other; later Save-response compilation handles missing output IDs but may publish a weaker stored license |
| Branch -> relationships | Branch can fail while historical relationships still publish unguarded | **Breaks `A_safe`; structural validator must reject** |
| Relationship package internals | One shared fit gates all owned tables | No internal partial package under current writer, but references still merit validation against malformed/future inputs |

Direct clue Outputs and their Provenance are legitimately Source-owned with
`guard_id=-1` (`output_storage.py:51-99,136-163`). A validator must not impose
the invalid rule “every Source-bearing Output/Provenance has a Guard.” Only
relationship-owned rows, distinguishable by a valid `connection_id` and paired
relationship Provenance, require the clue branch Guard.

These observations establish why a final-plan structural proof and a
no-truncation compiler proof are different obligations.

## 9. Captured plan proves the narrow structure

`MEASURED` the false-fit boundary-3 plan contains:

```text
Guard 0 -> Decision 21, allowed=2, Source 0
Decision 21: kind=BRANCH, domain_size=2, domain_mask=3, Source 0
Guard 1 -> Decision 23, allowed=2, Source 1
Decision 23: kind=BRANCH, domain_size=2, domain_mask=3, Source 1

Connection 0: relationship 710, Source 0, Guard 0, Progress row 0 Guard 0
Connection 1: relationship 2680, Source 1, Guard 1, Progress row 1 Guard 1
```

All eight nonliteral Counterfactual Post-Clue restrictions use their matching
Source/Guard pair. Both relationship Outputs (`connection_id` 0 and 1) and their
paired Provenance rows use the matching Source/Guard. There are no
Prerequisites, Obligations, or Witnesses in this prefix.

The same plan contains 18 legitimate direct clue Outputs with
`source_id>=0`, `connection_id=-1`, and `guard_id=-1`, confirming that the
relationship discriminator is necessary.

`MEASURED` current prototype certificate result:

```text
history.within_capacity                         false
_source_mapping_certificate                     true
_feasibility_guard_certificate                  true
_source_license_certificate                     true
accepted_plan_source_guard_certificate          true
```

Thus current emitted structure can prove the narrow positive-Guard premise even
though the aggregate bit cannot.

## 10. Minimum exact JAX validator

### 10.1 `A_safe`: theorem premise on the stored plan

The minimum self-contained specialization validator should be a fixed-shape
conjunction with these checks.

#### V1. Canonical prefixes and references

- Counts are in range and `valid == arange(capacity) < count` for Sources,
  Decisions, Guards, Identity Restrictions, Cardinalities, Connections,
  Prerequisites, Witnesses, Obligations, Progress, and Action Licenses.
- Every referenced Source, Guard, Decision, parent relationship row, physical
  predicate set, and selected Knowledge Frame is in range and valid before
  gathering.
- Every nonliteral Source is mapped exactly once to the same accepted clue
  transition; every reverse-map non-null ID points to that valid nonliteral
  Source. Source capacity is 72 while the reverse transition axis is the global
  89, not `H=72`; these axes must not be conflated (`AUDIT:3602-3635`).

#### V2. Canonical positive branch Guards

For every feasibility row with `guard_id>=0`, require:

```text
guard in range and valid
decision = guard.decision_id in range and valid
decision.kind == BRANCH
decision.domain_size == 2
decision.domain_mask == 0b11
guard.allowed_value_mask == 0b10
```

For every Source-owned feasibility row, additionally require a non-null Guard,
an in-range valid nonliteral Source, and:

```text
row.source_id == guard.source_id == decision.source_id
```

Apply this to Identity Restrictions and Cardinalities, and require every valid
Connection, Prerequisite, Witness, Obligation, and Progress row to use such a
positive branch Guard. Progress has no Source column; prove its Source through
its valid parent Connection/Obligation and require the same Guard and stable
relationship keys.

Checking all guarded feasibility rows, not only Source-owned rows, prevents a
future false-activating Guard from invalidating the implication
`W_D nonempty -> W_all_false nonempty`.

#### V3. Relationship package integrity

- Connection prerequisite slices and Obligation witness slices are in range,
  valid prefixes of the declared lengths, and agree on parent row,
  relationship/obligation identity, Source, and Guard.
- Each Progress row has a valid parent Connection or Obligation and agrees on
  relationship/obligation identity and Guard.
- For the stronger whole-package claim made in the proof artifacts, each Output
  with `connection_id>=0` has a valid parent Connection, matching Source/Guard,
  and a valid paired Provenance row whose `output_row_id`, Source, Guard, and
  boundary agree. Do not apply this rule to direct clue Outputs.

The narrow Follow/Violation feasibility proof can omit relationship
Output/Provenance checks only if its statement explicitly excludes rich outputs
and proves that these rows cannot feed feasibility or Action-License gates. The
current prose says the whole relationship package is guarded, so either validate
the stronger claim or narrow the prose.

#### V4. No uncovered Source/Decision channel

- `predicate_formulas.count == 0`, as required by the current-writer census.
- Every current-emitted Knowledge Frame remains Source-independent.
- Every Source-sensitive Action License is exactly an in-range nonliteral
  Source, positive `PLAY_RESPONSE` `VIOLATION`, with null Decision, Guard,
  formula, and required-Source conjunction. Require all current-emitted
  `required_source_count==0`; do not define Source sensitivity only as
  `source_id>=0`.
- Compose with the existing exact license/physical normalizer so every selected
  row has canonical padding, null unsupported Decision/Guard/formula fields,
  in-range physical references, and the reviewed current-emitted physical
  predicate shape.
- Reject any new writer or positive-minimum Meaning Constraint until separately
  proved.

#### V5. Scope and failure behavior

Return a scalar `A_safe`. Use it to gate both zero-pass and one/two-pass paths.
If false, route to a separately hard-bounded exact path; the current catastrophic
protected search is not a qualifying latency fallback. Do not return empty
Mistaken masks or false Follow/Violation merely because validation failed.

### 10.2 JAX shape and cost

`PROVED BOUND` under the audited static schemas, V1-V4 are elementwise masks,
bounded gathers, reductions, and fixed child-slice checks. They need no Python
loop on the timed path, host callback, dynamic shape, or recompilation.

A direct implementation costs
`O(sum inspected table capacities + bounded child payloads)` scalar work and
`O(sum inspected capacities)` transient Boolean storage. It is independent of
logical history except through already fixed prefixes. Five-player capacities
include `H=72`, `C=50`, `I=25`, 1,058 Decisions, 112 Guards, 77,098 Identity
Restrictions, and the relationship/table capacities in section 3.2. This is a
large fixed scan and must be benchmarked/fused, but it does not recreate the
nested Decision x Semantic Cell x witness search.

It is `jit`/`vmap` compatible and can run once after accepted-plan compilation,
before the shared physical base and two-stage Source evaluation.

### 10.3 `A_complete`: active writer completeness

At compiler time retain the exact `ActionLocalClueContext.valid` value already
used by every clue subwriter. It is the conjunction constructed by
`_prepare_root_clue_context` and `prepare_literal_clue_action`, including the
action interval, terminal, giver, and boundary checks
(`clues/action_plan.py:28-56`; `clues/context.py:153-188,234-258`):

```text
initial_active =
    action_id >= 2 * hand_size
    & action_id < noop_action_id
    & ~terminal[root_boundary]
clue_active = PREPARE_LITERAL_CLUE_ACTION(..., active=initial_active).valid

normalized_clue_fit = (~clue_active) | raw_clue_fit
```

The current inactive-subwriter census proves this normalization is exact for the
current pipeline: inactive clue semantics demand no rows, while a false
`raw_clue_fit` on an active clue remains a real subwriter failure. A still more
explicit compiler can normalize each writer as
`(~writer_demand_active) | writer_capacity_fit`.

For completeness across accepted roots retain:

```text
A_complete = sources_fit
for each valid accepted root:
    A_complete &= source_view.relationships.within_capacity
    A_complete &= normalized_clue_fit
    A_complete &= raw_play_discard_fit
```

The current play/discard route already returns true on the captured
clue/no-demand calls and its active append fits must remain conjoined. Do not
normalize that route without a separate complete demand census.

If only the final protected `PreparedHistory` is available, an isolated
prototype may recompute these demand/fit facts with a read-only replay of the
same compilers. It may not equate raw `history.within_capacity` with
`A_complete`.

`PROVED LIMIT`: no final-plan-only validator can generally prove that an active
atomic append did not overflow when that append wrote zero rows and discarded
its demanded count. Two different compilation histories can leave the same
stored table but differ in whether an attempted append fit. Consequently
`A_safe=true` is not evidence that `A_complete=true`.

## 11. Audit of the current prototype certificate

`historical_dense.py:73-199` already implements Source reverse-map checks,
positive true-Guard checks for Source-owned feasibility rows, every Progress
row, the zero-formula premise, and the reviewed positive Source-sensitive
Violation shape. It is materially better than the raw aggregate and correctly
handles the captured ordinary history.

`MEASURED` in-memory adversarial results were:

| Captured-plan mutation | Current certificate |
| --- | --- |
| None; raw history fit false | true |
| Connection 0 `guard_id=-1` | **false** |
| Referenced Branch Decision `domain_size=1`, mask still 3 | true |
| `guards.count=0` while the two referenced `valid` rows remain true | true |
| Valid license with `source_id=-1` but `required_source_count=1`, ID 0 | true |
| Relationship Output and paired Provenance Guard changed to `-1` | true |

These are diagnostic mutations of an in-memory prototype fixture, not reachable
game claims. They identify exact validation omissions:

1. `_canonical_true_guards` checks the mask but not `domain_size==2`.
2. Only the Source table's canonical prefix is checked; referenced
   Decision/Guard/feasibility prefixes are not.
3. `_source_license_certificate` defines Source sensitivity only by
   `license.source_id>=0`, ignoring required-Source conjunctions.
4. Relationship Output/Provenance Guard integrity is not checked, while the
   proof prose currently claims the complete package is guarded.
5. Source-owned row IDs should be range/valid/nonliteral checked explicitly,
   not established only by equality to a Guard/Decision Source field.

Some selected-license shape failures are caught later by the candidate's
physical normalizer for roots that are evaluated. That does not make the
accepted-plan certificate self-contained, and the zero-pass branch must also be
safe. Integrate the missing conditions or explicitly prove which downstream
validator dominates them on every control-flow path.

## 12. Patch-ready proof and candidate corrections

### 12.1 Proof artifacts

Replace every premise equivalent to:

```text
A_fit := history.within_capacity
```

with:

```text
A_safe := accepted-plan structural fragment certificate
A_complete := activation-normalized active-writer capacity certificate
```

Then state precisely:

- all-false Source independence, Source-invariant satisfiability, and the
  two-stage bound require `A_safe`;
- “capacity-supported,” “atomic accepted compilation,” or “no truncation” also
  requires `A_complete`;
- raw `history.within_capacity=false` is not a fallback trigger on ordinary
  mixed histories;
- raw `history.within_capacity=true` is not by itself the structural proof;
- failure of either certificate cannot be converted into empty/false semantic
  outputs; and
- the theorem remains limited to current emitted writers and narrow selected
  Follow/Violation/Mistaken observables unless richer Output semantics are
  separately proved.

This supersedes the direct `history.within_capacity` fallback language in:

- `source-monotone-mistaken-lemma.md:137-142,362-383`;
- `all-false-decision-quotient-lemma.md:280-281,312-326`;
- `decision-source-collapse-review.md:565-584`; and
- any review/candidate text that names that raw bit as the executable capacity
  certificate.

The algebraic antitonicity and at-most-two-stage conclusions do not otherwise
change for plans passing `A_safe`.

### 12.2 Integrated candidate

1. Keep the structural certificate instead of reintroducing the raw bit.
2. Add V1-V4 or document and prove total downstream dominance on both the
   no-pass and pass paths.
3. Carry a separately named `accepted_complete_fit`; do not overload
   `valid_input`, `within_capacity`, or `A_safe`.
4. Ensure the final selected-path validity conjunction does not include the raw
   protected `history.within_capacity`.
5. Preserve the protected fixed-point observable for the captured mixed prefix:
   final disabled Sources, Mistaken Action mask, per-rule/final Violation masks,
   and pass accounting, subject to the already declared diagnostic equivalence.
6. Treat `A_safe=false`/`A_complete=false` as unsupported input requiring exact
   fallback, not as a semantic Violation or unsatisfiable world.

### 12.3 Required prototype-local regressions

Add without changing protected tests:

- trusted seed 0, boundary 3, actions `[28,6,9]`: raw fit false,
  `A_safe=true`, `A_complete=true`, dense/protected Mistaken outputs equal;
- prefixes ending after a Discard and after a Play, with no active clue overflow;
- all-clue prefix control;
- injected active clue branch overflow followed by publishable relationship:
  `A_safe=false`;
- injected invalid Source/Guard/Decision IDs, false-activating Guard,
  `domain_size!=2`, noncanonical prefixes, required-Source license, and partial
  relationship parent slices: reject;
- legitimate direct Source-owned unguarded clue Outputs: accept;
- relationship Output/Provenance unguarded: reject if the whole-package proof is
  retained;
- active writer overflow with no stored orphan: `A_safe` may remain true but
  `A_complete` must be false;
- zero-pass history: certificate is still evaluated and failures do not silently
  become successful empty Mistaken state.

## 13. Final gate assessment

| Question | Verdict | Basis |
| --- | --- | --- |
| Is `history.within_capacity` an exact accepted-plan fit certificate? | **FAIL** | Source and repeated seed-0 mixed-history reproduction |
| Is the false value on action 6 an overflow or orphan? | **NO** | zero clue deltas; branch no-op; all counts far below capacity |
| Does protected Mistaken Action repair or consume it? | **NO** | fixed-point source and protected fit true |
| Can stored structure certify the all-false premise? | **YES, with revision** | matching positive Guards observed; feasible fixed-shape validator specified |
| Can stored structure alone certify no active writer truncation? | **NO** | failed atomic demand is not retained |
| Is the current prototype certificate sufficient as written? | **REVISE** | decisive orphan caught; five exact structural holes enumerated |
| May two-stage dense history proceed on ordinary supported turns? | **REVISE, then yes** | use `A_safe`; add `A_complete` for supported/no-truncation claim |

**Overall verdict: REVISE.** The captured counterexample invalidates the current
raw-bit proof premise and any prototype gate that conjoins it. It does not
invalidate the all-false or two-stage algebra. A static JAX structural validator
can establish the narrow theorem premises for ordinary mixed histories, and an
activation-normalized compiler fit can separately preserve the required
capacity qualification. Neither fact is performance evidence, and candidate
promotion still requires differential, adversarial, end-to-end, and latency
gates.
