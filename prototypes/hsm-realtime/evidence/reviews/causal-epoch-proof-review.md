# Independent review: causal epochs for Mistaken retraction

Date: 2026-08-26  
Reviewed artifact: `../current/causal-epoch-lemma.md`  
Review type: source/proof red-team; no execution or tests  
Author independence: this reviewer did not author the reviewed lemma

## Verdict

**Fixed-coordinate first-disable theorem: PASS, with the gate and indexing
corrections below.** For the current implementation, one fixed prepared history
really does induce a lower-triangular Boolean system. The disabled Source mask
returned by the synchronous loop can be reconstructed from first-disable epochs
without assuming that historical proof predicates are monotone.

**Cross-turn persistence claim: PARTIAL PASS.** The maximal *Source-transducer*
prefix is append-stable under a narrowly stated ordinary-append contract. A
complete historical root plan, ONTIC factor set, or serialized shared-plan row
prefix is not append-stable. Ordinary draws and new observer evidence change old
ONTIC roots even with no Grounded Repair. A prototype must keep those two claims
separate.

**Promotion: remain `CONCEPTUAL`; approve prototyping, not `VIABLE` status.**
The proof is sufficiently sound to justify an isolated epoch prototype, but the
candidate funnel requires a runnable prototype before `VIABLE`. No differential
test, reduced exhaustive comparison, complete compact root query, JAX benchmark,
or end-to-end latency result exists yet.

No protected file was edited and no test was run for this review.

## Source scope checked

The review traced the claims directly through:

- `history/fixed_point.py:82-239,242-469`;
- `history/source_graph.py:48-98,101-255,324-552`;
- `history/source_advancement.py:29-578`;
- `history/interpretation.py:118-533`;
- `solver/solve.py:452-497,567-708`;
- `solver/decisions.py:55-286` and the Source consumers in
  `solver/predicates.py`, `solver/propagation.py`, `solver/cardinality.py`, and
  `solver/activation.py`;
- `solver/plan_compilation.py:36-267`;
- `replay/projection.py:132-357` and `replay/archive.py:335-725`;
- the current capacity oracle and relevant workflow-scenario tests, read only;
- `AUDIT` §§6.7, 7.4-7.7, 8.7-8.9, 9.2-9.5, and 11.3-11.4.

`rg` found exactly one current writer of `ChronologicalSourceGraph.edge_*`:
`history/source_graph.py:_dependency_rows`. It also found no historical exact
solver consumer of `disabled_sources` other than
`solver/solve.py:_prepare_action_plan`; the other uses are fixed-point update,
the final Source-graph rebuild, or profiler projection.

## Claim-by-claim decisions

| Reviewed claim | Decision | Required qualification |
| --- | --- | --- |
| Exact current synchronous recurrence | PASS | State it piecewise for the no-positive-license and global-fit-failure paths. |
| Root `r` depends only on disabled nonliteral Sources from transitions `<r` | PASS | This is Source-mask dependence at fixed prepared plan/evidence, not plan-prefix or cross-turn stability. |
| Relevance closure cannot reintroduce a later Source | PASS | It may retain irrelevant later Decisions and increase work, but every semantic Source consumer observes the already-masked `plan.sources.valid`. |
| Dependency transfer is transition-local | PASS | Current edge writer is lane-local and transition-local; this is not a schema guarantee. |
| One proven canonical root retracts at most its own transition's canonical Source | PASS | Only for the current canonical one-root-per-transition history and current graph writer. |
| First-disable recurrence reproduces final disabled mask | PASS | Apply it only on the current loop's active, all-root-fit branch; use `tau_r <= r+1`. |
| Nonmonotone `P_r` is allowed | PASS | Earliest truth is enough because `D` is inflationary and a repeated earlier-prefix cut cannot change deterministic `P_r`. |
| Inspecting epoch cuts `t=0..r` is sufficient | PASS | The proof should use prefix stabilization, not merely count global changing passes. |
| Final Mistaken publication is separate from ever-disabled Sources | PASS | Preserve the zero-pass and capacity-failure publication behavior exactly. |
| `B+1` pass bound is sufficient | PASS | Under current one-canonical-Source-per-transition construction and supported `B <= H`; do not cite the stale five-node offline prose as runtime authority. |
| Old historical proof truth is append-stable | PASS as a rejection | It is false; current-evidence ONTIC factors make ordinary appends able to change old roots. |
| Maximal Source-transducer prefix is ordinary-append stable | PASS under explicit preconditions | Same generation/observer/config; immutable accepted prefix; no retroactive repair; supported capacities. |
| Complete root-local formula/plan rows are retainable unchanged | FAIL if read literally | Only a canonicalized semantic IR can be retained. Shared table IDs, base Decisions, ONTIC restrictions, and cardinality members change. |
| Final graph can be obtained by deleting disabled maximal rows | FAIL | A disabled earlier Source changes later projection and Source creation; an exact suffix transducer rescan is required. The lemma already proposes that rescan. |
| Static epoch axis is JAX-representable | PASS as a representation claim | Performance and exact compact root evaluation remain unmeasured. |

## 1. Correct piecewise recurrence

The lemma's prose has the right main branch, but a replacement should encode the
current control contract explicitly. Let:

- `E_r(q)` mean that root row `r` is structurally valid, precedes the target,
  has a nonnegative action, and has the requested ONTIC frame;
- `Q_r(D,q)` mean `E_r(q)` and the exact solve is satisfiable and universally
  final-Violation under `D`;
- `f_r(q)` be the selected-license and physical-width capacity result for an
  eligible root;
- `F(q) = AND_{r:E_r(q)} f_r(q)`;
- `V(q)` be the current global positive historical-Violation-license pre-scan;
- `R_r` be the fixed retraction transfer of a proven canonical transition.

Then current behavior is:

```text
if not V(q):
    bodies = 0
    D_out = empty
    Mistaken_out = empty
    capacity_out = true
else:
    # Every eligible root is still exact-solved in the attempted pass.
    if not F(q):
        proven = empty                 # global fit gates every root
        D_out = empty                  # no Source is admitted
        Mistaken_out = empty
        capacity_out = false
    else:
        D^0 = empty
        for pass t while changed and within B+1 bound:
            proven^t[r] = Q_r(D^t,q)
            D^(t+1) = D^t union UNION_{r:proven^t[r]} R_r
        publish the proof/rule snapshot from the equality pass
```

Evidence:

- the pre-scan initializes `changed` at `fixed_point.py:358-366,443-450`;
- every root's fit is accumulated by AND at `fixed_point.py:273-333`;
- that one scalar gates every proof at `fixed_point.py:82-99,411-417`;
- retraction occurs only after all root results are collected at
  `fixed_point.py:404-429`;
- the public proof is additionally gated by terminal capacity at
  `fixed_point.py:453-460`.

The no-positive path does **not** discover latent root compaction failures,
because no pass executes. The global `history.within_capacity` produced while
compiling accepted history is also not conjoined into this fixed-point state;
`AUDIT` §7.5 records that qualification, and selected classification discards
the returned fixed-point capacity bit at `projections/selected.py:59-65`.

### Fit independence from `D`: PASS

`_prepare_action_plan` first masks Source validity, but `root_fit` is computed
only from:

- the count of `licenses.valid & root_boundary & action_id` rows;
- their stored `physical_predicate_count` values; and
- the fixed compact table size.

Those values are not changed by the disabled mask
(`solver/solve.py:467-497`; `solver/action_licenses.py:99-165`). Therefore `F`
is pass-invariant for a fixed plan and may be tested once without changing
current behavior. This does not make broader compiler-capacity flags equivalent
to `F`.

## 2. Strict earlier-Source dependence

### Decision: PASS

At a historical root boundary `r`, `_prepare_action_plan` replaces Source
validity with:

```text
old_valid AND (
    literal OR
    (0 <= source_transition < r AND not disabled)
)
```

(`solver/solve.py:467-475`). No other function in the historical exact solve
reads the disabled mask. Thus toggling a disabled bit whose nonliteral Source
transition is `>=r` leaves the complete selected plan identical.

Every downstream semantic Source check resolves through `plan.sources.valid`:

- `source_is_active` in `solver/predicates.py`;
- connection/restriction/cardinality propagation;
- license and required-Source activation;
- predicate-formula Source leaves;
- provenance activation.

The relevance closure seeds Source references from selected licenses and from
several global relation tables. In particular, it can conservatively retain a
Decision belonging to a later, already-inactive Source
(`solver/decisions.py:55-261`). That can increase exact-search work, but it
cannot make the Source active. Later disabled bits still cannot alter the
masked plan, so they cannot alter `Q_r`.

This proves only:

```text
Q_r(D,q) = Q_r(D restricted to nonliteral Sources at transitions < r, q)
```

for fixed `q`, compiled plan, and physical evidence. It does not say that the
full plan contains no later rows, that runtime work is prefix-only, or that
`Q_r` is stable when evidence changes.

## 3. Retraction transfer

### Transition locality: PASS

`_dependency_rows` flattens `[transition, focus-lane, six node kinds]`. Every
edge endpoint is computed from one `node_base` for the same flattened lane
(`source_graph.py:178-246`). `node_source_transition` repeats that lane's
transition (`source_graph.py:198-204`). No other writer of graph edges exists.

`_dependent_source_nodes`:

1. scatters proven roots to their transition;
2. seeds only valid Convention-Application or Derived-Belief nodes at those
   transitions;
3. performs `len(SourceNodeKind) == 6` OR-propagation passes; and
4. reduces reached nodes back to transition
   (`fixed_point.py:159-208`).

The transfer is union-distributive: its only combining operations are Boolean
OR/max. Consequently the simultaneous transfer of several proven roots equals
the union of their individual transfers.

### Singleton transfer: PASS

`install_clue_sources` installs at most one compact canonical Source row for
each accepted clue transition and one reverse-map entry
(`source_graph.py:48-98`). `_disable_proven_sources` maps an affected transition
through that one entry, then admits only a valid nonliteral row
(`fixed_point.py:211-239`). For the current canonical history:

```text
R_r in {empty, {source_by_transition[r]}}
```

It is empty for play/discard, a clue with no valid dependency seed, a missing or
out-of-range reverse-map entry, or an unauthorized Source row.

The six propagation passes do not retract another transition's canonical
Source. Cross-transition *semantic chronology* still exists: prior Source facts
affect later projections and later Source creation. This is why rebuilding the
final graph after disabling an earlier Source can change later Source facts even
though the disabled bit transfer itself is local.

The current result must be invalidated if another graph-edge writer or a
many-Sources-per-transition representation is introduced.

## 4. First-disable theorem

### Decision: PASS on the `V && F` branch

For a retractable Source owned by transition `r`, define:

```text
D_r(t) = {s_j | j < r, tau_j <= t}
tau_r  = 1 + min {t >= 0 | Q_r(D_r(t), q)}
         or INF if no such t exists
```

For a nonretractable transition, set `tau_r=INF` regardless of proof truth.
This qualification matters for play/discard roots and clue roots with no graph
seed.

### Strengthened induction

The reviewed proof is correct; the following form closes the only possible
timing ambiguity.

Induct over transition `r`.

- Base `r=0`: by strict earlier dependence, `Q_0` has no disabled nonliteral
  Source input. If retractable and true in pass zero, `s_0` enters `D^1`; if
  false, it can never become true at another cut.
- Inductive step: assume every Source transition `<r` has its exact first
  synchronous appearance epoch. In synchronous pass `t`, strict earlier
  dependence makes root `r` see exactly the earlier Sources whose epoch is
  `<=t`, namely `D_r(t)`. The first true pass therefore admits `s_r` into
  `D^(t+1)`. Transition-local singleton transfer proves no other root can admit
  `s_r`.

No monotonicity of `Q_r` is used. If `Q_r` is true at an early cut and false
after a prior Source is disabled, its own Source remains in the inflationary
`D`, exactly as in current source.

### Why `t=0..r` suffices: PASS, with corrected reasoning

The safe argument is prefix stabilization, not the count of all global changing
passes. By induction, every finite earlier epoch satisfies `tau_j <= j+1 <= r`.
Therefore the disabled prefix visible to root `r` is stable by cut `t=r`.
After that point, a pass that changes only Sources at transitions `>=r` cannot
change `Q_r`; a repeated cut cannot turn a deterministic false predicate true.
Hence either `Q_r` first becomes true for some `t in [0,r]`, or it never does.

This also proves:

```text
finite tau_r <= r+1
finite tau_r <= B for r < B
```

The lemma's declared finite domain `{1,...,B}` is correct. A concrete JAX
encoding still needs an explicit `INF` sentinel (for example `uint8(255)`), not
merely the observation that finite epochs fit in `uint8`.

### Global equality bound: PASS

There are at most `B` canonical historical transitions and at most one
retractable canonical Source per transition. Every pass with `changed=true`
adds at least one new Source. There are therefore at most `B` changing passes
and one equality pass. The current bound `min(B+1,H+1)` is sufficient for
supported `B<=H` (`fixed_point.py:367-370,453-456`).

The test-side capacity oracle still describes five ordered semantic node kinds,
while runtime has six enum members and performs six propagation passes. As the
`AUDIT` already records, the stale prose/value must not be used as authority for
the runtime recurrence. It does not invalidate the pass bound because graph
depth is not the number of retractable canonical Sources.

## 5. Final Mistaken snapshot

### Decision: PASS

On the successful active branch, the loop continues after the last growth and
overwrites `proven_roots` and `universal_rule_violation` in the first equality
pass (`fixed_point.py:378-452`). The public `MistakenActions` is constructed
from that latest proof snapshot, not from the union of earlier proof snapshots
(`fixed_point.py:102-156,456-460`). Thus the exact final query is:

```text
final_proven[r] = Q_r(D_star,q)
```

and its rule mask must come from the same solve.

This can differ from finite epochs:

- a clue true early and false at `D_star` remains disabled but is not finally
  Mistaken;
- a play/discard root can be finally Mistaken and own no Source;
- a clue can be finally Mistaken yet have no valid graph seed/retraction.

Required piecewise qualifications:

- if `V=false`, no equality query is executed and publication is the initialized
  empty snapshot;
- if global fit fails, `proven_roots` is globally false, no Source grows, final
  public Mistaken rows are empty, and capacity is false;
- if a future implementation could exhaust the iteration bound while still
  changing, current code suppresses public Mistaken rows but returns the grown
  disabled mask. The current transfer/bound proof rules that case out for
  supported histories, but an exact redesign should preserve or explicitly
  prove away the behavior.

The epoch mask and the final proof/rule mask therefore cannot be one Boolean
vector.

## 6. Cross-turn adversarial audit

### Complete old-root proof/cache stability: FAIL

An ordinary append can change an old root even without a Grounded Repair.

Concrete source-level counterexample class: a play/discard appends a newly born
Stable Card. At the next selected query:

- `compile_action_local_plan` includes every card born by the current evidence
  boundary in the identity Decision prefix
  (`solver/plan_compilation.py:237-260`);
- every historical ONTIC frame's identity restrictions intersect the old
  observer-at-root domain with the *current* outer-observer grounded domain
  (`solver/plan_compilation.py:182-236`);
- every ONTIC copy-cardinality row includes all cards born by current evidence,
  even for an old root (`solver/plan_compilation.py:104-159`).

Thus a new draw changes the exact-deck factor set for every historical ONTIC
root. A later public reveal can additionally narrow a prior ambiguous card. The
workflow scenario `test_compaction_chronology_blind_play_violates_in_installed_profiler`
is a concrete existing corpus shape in which later evidence proves an accepted
blind play Mistaken. These are not repairs and they refute an append-only cache
of `Q_r`, `tau_r`, or a complete old-root physical CSP.

Different selected outer observers also produce different old-boundary domains
(`replay/projection.py:242-287`), so caches must be observer-keyed. Generation
reset invalidates all retained semantic state. A Grounded Repair available at
any later evidence coordinate can dirty old ONTIC roots through the same
current-evidence intersection and deck coupling; root invalidation is not in
general only a chronological suffix.

The lemma correctly rejects proof stability. The algorithmic formulation must
not weaken that rejection when it introduces “dirty root” tracking.

### Maximal Source-transducer prefix: PASS under a narrow contract

For the graph built with empty disabled mask, `compile_source_graph` scans
source boundaries in ascending order and carries Source facts only forward
(`source_graph.py:381-488`). At old boundary `k`, it uses:

- immutable public/checkpoint rows through `k`;
- prior Source facts `<k`;
- literal domains checkpointed at `k`; and
- successful-play evidence before `k`.

The one apparently noncheckpointed input is
`ObserverReplayProjection.card_identity_mask` inside
`project_source_graph_boundary`. It is consulted for a candidate's identity
outcome only together with a successful public play. At the boundary after that
play, archive advancement writes the revealed identity into every observer's
remembered checkpoint (`replay/archive.py:398-418,480-498`), so subsequent
ordinary evidence cannot alter that already singleton public outcome. A
still-in-hand candidate instead uses the boundary-indexed literal owner domain.

Therefore the maximal Source graph prefix is extension-stable if all of these
hold:

1. same archive generation;
2. same outer observer;
3. same topology and static convention configuration;
4. a normal accepted append that leaves existing archive checkpoint rows
   immutable;
5. no newly admitted repair whose checkpoint suffix intersects the retained
   prefix; and
6. supported capacity status remains valid.

Under those conditions, the target projection at old boundary `B` in query
`q_B` equals the projection computed at the start of source step `B` in query
`q_(B+1)`. One new step can extend a retained maximal transducer.

This conclusion is about semantic checkpoint values, not about reusing the
current shared-plan array prefix byte-for-byte.

### Root-local plan/IR retention: correction required

The current shared `ActionLocalPlan` is rebuilt from empty storage. New born
cards increase the base identity-Decision count, so later convention Decision
and Guard row IDs shift. Knowledge Frame counts, ONTIC restriction rows,
cardinality membership, and evidence domains also change. The cumulative table
layout is therefore not an append-stable serialized root formula.

A prototype may retain an old root's *canonicalized convention IR* only if it:

- separates it from current-evidence ONTIC physical factors;
- uses stable semantic keys rather than current shared-table row IDs;
- relinks or rebases every Decision/Guard/Source/provenance reference;
- recomputes deck/card-domain factors at each evidence update, or proves a
  finer exact invalidation rule;
- reproduces capacity/overflow behavior; and
- differentially compares the relinked result with a full current compiler
  recomputation.

Without that machinery, “retain compact immutable formula/IR for each accepted
root” is too strong.

### Final disabled graph: suffix rescan is necessary

The dependency transfer being transition-local does not make Source semantics
transition-independent. `compile_source_graph` feeds earlier Source projections
and effective geometry into later source creation. If Source `j` changes from
enabled to disabled, the exact final graph can diverge from the maximal graph at
`j` and every later checkpoint. Simply masking maximal rows is incorrect.

The lemma's proposed suffix scan from the earliest changed disabled Source is
the right structural operation. A repair that changes graph input at boundary
`a` requires starting no later than `a`, even when the disabled mask itself is
unchanged. Observer or generation changes require selecting another full state
or rebuilding from zero.

## 7. No counterexample to the fixed-coordinate theorem

The red-team attempts did not find a current-source counterexample from:

- nonmonotone root proof functions;
- simultaneous proof publication;
- a global selected-license fit failure;
- a zero-positive-license history;
- a play/discard Mistaken root with no canonical Source;
- a clue Source with zero active dependency lanes;
- multiple active focus lanes at one clue transition;
- relevance closure retaining later Decisions;
- Source-advancement chronology across transitions;
- observer rotation, later evidence, repair, or generation reset.

The last four invalidate persistence assumptions but not the theorem, because
the theorem fixes the complete prepared coordinate `q` and reconstructs the
current synchronous loop at that coordinate.

## 8. Required prototype gates before promotion

The reviewed lemma's falsification list remains necessary. This review adds the
following precise assertions:

1. **Piecewise control oracle:** compare zero-positive, all-fit, one-root-fit
   failure, and source-install/compiler-capacity failure separately. Do not
   merge `history.within_capacity` with fixed-point `root_fit`.
2. **Boolean exhaustive oracle:** enumerate all lower-triangular Boolean
   `Q_r` functions through a reduced `B`, including true-then-false functions,
   nonretractable roots, and simultaneous admissions. Compare pass count,
   every `D^t`, finite epochs, `D_star`, final proof, and capacity status.
3. **Current-plan differential:** for captured reachable histories, compare the
   epoch result with `resolve_mistaken_actions` for every outer observer and
   target/evidence coordinate allowed by the request contract.
4. **Graph transfer differential:** compare individual-root and batched
   `_disable_proven_sources` results; include five-lane clues, no-lane clues,
   nonclues, and source-capacity qualifications.
5. **Prefix differential:** after each ordinary append, compare retained maximal
   Source checkpoints with a full graph rebuild. Separately compare canonical
   relinked root IR with full `interpret_accepted_actions`; raw row-prefix
   equality is not the contract.
6. **Evidence invalidation:** include draws, successful and failed plays,
   discards, clues narrowing old cards, every observer rotation, repairs at
   every available boundary, and generation reset. Expect all old ONTIC roots
   to be potentially dirty unless a stronger dependency proof is implemented.
7. **Final-graph differential:** rebuild/suffix-scan from the earliest changed
   disabled Source or graph-input version and compare every Source fact,
   projection, chronology value, relationship view, and selected Follow/
   Violation result.
8. **End-to-end requirement:** the epoch recurrence alone removes neither the
   expensive root predicate nor Turn-0 exact solve. Only the complete update,
   epoch resolution, final graph, current compilation, and selected exact query
   may be timed against the hard gate.

## Final promotion decision

The fixed-coordinate causal-epoch result is source-faithful and mathematically
sound after making its control gates explicit. It is a valid structural lemma
for an exact redesign and should proceed to prototype.

It is not yet an algorithmic success claim. The strongest safe classification
is:

```text
CONCEPTUAL — proof-reviewed and approved for prototyping
```

Promotion to `VIABLE` requires the runnable differential prototype mandated by
the project funnel. Promotion beyond that additionally requires an exact compact
root query, cross-turn invalidation evidence, full selected-action integration,
adversarial latency below the hard maximum, and independent JAX/benchmark
review.

## Superseding re-review after candidate corrections

Re-review date: 2026-08-26  
Scope: only the passages changed in `../current/causal-epoch-lemma.md`; no tests
or execution

**PASS.** The revised lemma now incorporates every material correction from
this review:

- it gives the exact piecewise no-positive, global-root-fit-failure, and active
  all-fit control branches;
- it states that root fit is Source-mask invariant, distinguishes it from
  accepted-history capacity, and preserves the selected caller's discarded
  capacity qualification;
- it scopes the epoch theorem to `V_possible AND fit_all`;
- it makes `INF` an explicit fixed-shape sentinel and retains the exact
  `t=0..r` cut range;
- it distinguishes the equality-pass Mistaken/rule snapshot from the
  ever-disabled epoch mask and covers zero-pass and fit-failure publication;
- it narrows persistence to the maximal per-observer Source transducer under
  explicit ordinary-append preconditions;
- it rejects complete root-plan and ONTIC append stability, requires stable-key
  relinking for any retained convention IR, and treats every old ONTIC root as
  dirty absent a finer theorem; and
- it requires an exact final Source suffix rescan rather than masking maximal
  rows.

No semantic or proof blocker remains for the lemma's stated
`CONCEPTUAL`/prototype-ready status. It still correctly makes no performance,
end-to-end exactness, or `VIABLE` claim.

Two wording precisions should be carried into later report prose, but neither
changes this PASS:

1. The `t=0..r` sentence should be read as counting passes that change the
   **earlier prefix visible to root `r`**. A globally changing pass that adds
   only Sources at transitions `>=r` repeats `D_r(t)` and cannot change
   deterministic `P_r`. This is the prefix-stabilization argument proved above.
2. A new born card shifts base and convention **Decision IDs** and therefore
   Guard-to-Decision references. It does not by itself shift an already emitted
   clue Guard's row ID, because Guard storage has its own count. The revised
   phrase “shared Decision/Guard row IDs” should be interpreted or later edited
   to “shared Decision IDs and Guard references.” The substantive conclusion—
   raw shared-plan references are not reusable without exact relinking—remains
   correct.

Superseding promotion verdict:

```text
CONCEPTUAL — independently proof-approved for isolated differential prototyping
```
