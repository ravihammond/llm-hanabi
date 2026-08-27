# Phase-4 common-packet semantic-fidelity review

## Scope and evidence

This is an independent dispatch-gate review of all 654 lines of
`formulations/common-problem-packet.md`. It proposes no replacement algorithm.
I checked the packet against:

- the complete Phase-1 semantic matrix and its 29 features, 20 invariants, and
  D01-D20 discrepancy ledger;
- the complete Phase-2 reconciled dossier;
- `AUDIT` §§3, 5-13, with particular attention to the operation boundary,
  capacities, invocation counts, scalar-work formulas, retention, and JAX
  measurement topology; and
- decisive protected owners for selected folding, historical proofs, observer
  projection/preparation, and runtime-shape vocabulary.

No protected source was edited and no test, Python, profiler, or JAX workload
was run.

## Overall verdict

**NO DISPATCH YET.** The packet is structurally strong and contains all 15
required fields, but it has four semantic/source-fidelity blockers that would
be propagated into every research prompt:

1. the authority/evidence preamble omits `CONTEXT.md` and ADR-0024 and omits the
   required `MEASURED` evidence label;
2. the capacity vocabulary assigns `K_h` two incompatible meanings and assigns
   logical symbols `IR` and `Z` to fixed capacities;
3. the observer contract does not state the selected-outer-observer x
   historical-actor x evidence-boundary domain rule; and
4. several compressed invariants and seed qualifications are incomplete,
   especially three-valued applications, counterfactual clue containment,
   D13-D14, the L1 symbol, and L2's local evidence label.

These are narrow, repairable packet defects. They do not reject the research
program. Dispatch is approved once the required corrections below are applied
and rechecked.

## Field-by-field gate

| Field | Verdict | Finding |
| --- | --- | --- |
| 0. Evidence labels and authority | **FAIL** | `CONTEXT.md` and ADR-0024 are absent even though they own the glossary/observer contract and selected-operation boundary. `MEASURED` is absent from the label definitions, while §9 invents `MEASURED BASELINE FACT`. |
| 1. Title | **PASS** | It identifies the online, exact, observer-relative, selected-action, five-player problem and requires a lens subtitle. |
| 2. Plain-English statement | **FAIL** | The core classification is correct, but "preserve explicit ambiguity for unresolved source conflicts" can wrongly turn normative uncertainty into feasible-world ambiguity. The boundary should also be stated as pre-transition boundary `B`, after exactly `B` accepted transitions (including boundary zero). |
| 3. Formal input | **FAIL** | The current signature, action-legality seam, narrow output, and privacy warning are correct. The logical input does not expose the two observer coordinates needed by historical replay, and `persistent_candidate_state` is not qualified as derived, generation-tagged state rather than independent evidence. |
| 4. Online updates | **FAIL** | The delta inventory, reset, repair invalidation, and timed-work rule are good. The displayed equations put update before query even though selected classification is logically before acceptance/transition; make the order explicit. |
| 5. Output and quantifiers | **PASS** | Empty-world behavior, within-world violation-wins, across-world universal Follow/existential Violation, and the selected SAT counterexample identity match `solver/fold.py:31-91` and `solver/solve.py:719-749`. Historical proof is correctly left as a derivation obligation. |
| 6. Five-player capacities | **FAIL** | Numeric values match `AUDIT`, but symbols do not: `AUDIT` defines live hand size as 4 and `K_h=MAX_HAND_SIZE=5`; the packet later asserts `2*K_h=8`. It also labels `IR_cap=77,098` as `IR` and `Z_cap=1,825` as `Z`, then reuses logical `Z=(B+1)I`. The cache and No-op labels need precision. |
| 7. Exact semantic invariants | **FAIL** | Most rule families and the major normative blockers are preserved. Missing explicit requirements are the exact historical projection rule, three-valued Convention Application semantics/no implicit one-hot, Counterfactual Post-Clue containment, and explicit D13-D14 handling. |
| 8. Current pseudocode | **FAIL** | Call order, two graphs, `B+1` chronological solves, Mistaken passes, six dependency bodies, and nested solve are faithful. It hides the fixed `H=72` history scan behind "for each accepted root" and says dependencies are compacted with licenses; current source compacts licenses, then computes relevance closure over full dependency tables. |
| 9. Current complexity | **FAIL** | The formulas and nested risk are correct, and the deepest product is explicitly not a wall-time prediction. `Q_max` is undefined, `N_W` needs its attempted-child/tree-scale qualification at the definition, and the measurement uses a noncanonical evidence label. |
| 10. Preprocessing/retention | **PASS** | Permissions, exact-cache requirements, reset/invalidation, conservative pruning, and complete bounded fallback agree with the task and `AUDIT` §11. |
| 11. Memory | **PASS** | The archive and partial-plan logical-byte references and logical-not-physical meaning agree with `AUDIT` §10; required per-lane/shared/temporary/batch accounting is sufficient. |
| 12. JAX requirements | **PASS** | Static shapes, precompilation, pure array state, bounded staged control, `vmap`/outer `scan`, no timed host semantics, explicit overflow, synchronization, and divergence distinctions are all present. |
| 13. Latency/validation | **PASS** | The full update-plus-query boundary, strict maximum gate, preferred margin, measurement statistics, workloads, batch makespan rule, and finite-test versus hard-cap distinction match the requested benchmark contract. |
| 14. Mapping back to HSM | **PASS** | It requires bidirectional mapping, opened primary sources, assumption failures, and a machine-readable ledger rather than analogy by vocabulary. |
| 15. Agent response schema | **PASS** | All required response elements are present, ordered, and include a funnel verdict and independent-review separation. |
| 16. Seed lemmas | **FAIL** | The section as a whole says seeds are not facts, L1/L3-L5 say `HYPOTHESIS`, and revised L4 correctly rejects cross-turn proof stability when evidence or Repairs change. L2 still lacks an inline evidence label, L1 uses the wrong `K_h`, and L4's fixed query coordinate should name the selected outer observer as well as the evidence boundary. |
| 17. Screening rule | **PASS** | It rejects isolated constant-factor work and catastrophic fallbacks and requires one coherent exact architecture. |

## Required corrections

### C1. Restore the full authority and evidence vocabulary

In §0, add role-specific authorities rather than presenting a total order that
omits two contract owners:

```text
docs/h-group/*.md: normative intended convention prose.
CONTEXT.md: canonical HSM vocabulary, observer/evidence contract, and explicit
  configured meanings, while preserving recorded conflicts with the guides.
ADR-0024: selected-action operation and workflow boundary.
AUDIT: canonical current-runtime map, capacities, complexity, and evidence limits.
current source/tests: concrete read-only oracle only where that contract closes.
WillFlame: ideas only, never an oracle.
```

Add the exact label:

```text
MEASURED means supported by linked raw measurements with the stated boundary.
```

Change `MEASURED BASELINE FACT` at packet line 398 to `MEASURED`. This is not
cosmetic: the task fixes the evidence language, and the 10.923-second value is
one callback-instrumented profiler measurement, not a pure-engine baseline
(`AUDIT` §§3.1-3.3 and 12.2).

### C2. Separate normative uncertainty from modeled world ambiguity

Replace the opening/boundary wording with the following semantics:

```text
At Replay Boundary B, after exactly B accepted transitions and before the
candidate transition B, classify one already authority-legal selected action.
Boundary zero follows the initial deal and precedes the first action.
```

Replace "preserve explicit ambiguity for unresolved source conflicts" with:

```text
Preserve in-game symbolic ambiguity inside the exact feasible-world model.
Carry unresolved authority conflicts explicitly as scope, parameters, and
limitations; do not turn a documentation conflict into extra runtime worlds
unless an authority defines that parameterization.
```

This keeps D01/D03/D04/D07-D10/D15-D20 visible without inventing semantics.

### C3. State the exact observer coordinate

Add this source-fact invariant to the formal input and §7.1:

```text
Historical semantic domains are keyed by generation, selected outer observer,
evidence boundary, historical boundary, historical actor, and Stable Card.
For a card visible to the historical actor, use the selected outer observer's
evidence-bounded checkpoint domain. For the historical actor's own hidden card,
use that actor's literal clue domain. Intersect both with boundary-scoped
Grounded Repairs. Zero checkpoint rows after the evidence boundary and
transition rows at/after it. Never consult archive-wide omniscient remembered
identities or later convention conclusions.
```

This is directly implemented by `replay/projection.py:228-358` and
`replay/preparation.py:196-331`; it is also the central privacy correction in
the Phase-2 review. The current packet's generic "observer-safe" phrase is not
enough to prevent a formulation from collapsing selected observer and
historical actor into one public-belief key.

Qualify `persistent_candidate_state` as an exact derived value whose generation
tag, update history, overflow status, and repair invalidation are validated; it
is never a new evidence authority.

### C4. Make query-before-transition ordering unambiguous

Reorder and annotate §4's recurrence:

```text
answer[B] = QUERY_EXACT(S[B], selected_action_id[B])
if that authority-legal action is accepted:
    S[B+1] = UPDATE_EXACT(S[B], Delta(B -> B+1))
```

All required update work must still be charged to the declared end-to-end turn
pipeline. This correction preserves ADR-0024's before-transition classification
rather than changing the benchmark boundary.

### C5. Repair canonical capacity symbols

Use one meaning per symbol:

```text
K_live = 4                 five-player live hand size
K_h    = 5                 fixed HSM slot width (MAX_HAND_SIZE)
IR_cap = 77,098            fixed Identity Restriction rows
Z_cap  = 1,825             fixed Cardinality rows
IR, Z                       logical valid row counts
Z = (B+1)I                 current literal logical count
```

Change nested `[Z,50]` to `[Z_cap,50]`. Prefer the audited capacity labels
`S_src`, `V_cap`, `PS_cap`, and `Phi_cap` in the same table. Change the cache row
to "selected Knowledge cache / runtime-shape residual-merge cache = 0 / 0; the
merge cache is unused by selected solving." Change the 49/48 row to say the
canonical action space includes No-op padding while the selected semantic seam
receives an authority-legal non-No-op action.

In L1, replace both uses of `K_h` in the proposed live-card frontier with
`K_live`: only then does `2*K_live=8` have the stated arithmetic meaning. The
current scalar-work formulas keep `K_h=5`.

### C6. Restore compressed semantic invariants

Add these two Phase-1 invariants explicitly rather than relying only on a link:

```text
Every structurally valid Convention Application is TRUE in all represented
worlds, FALSE in none, or UNRESOLVED in some. UNRESOLVED is neither probability
nor permission to flatten correlations. Peer applications coexist unless a
named Meaning Constraint supplies exact min/max cardinality.

A candidate clue's Counterfactual Post-Clue Projection may contain its literal
clue facts and jointly supported meaning, but no reveal, draw, turn advance, or
future consequence.
```

Add D13 (five-player/Player-4 coverage gap) and D14 (Good-Touch fixture identity
typo) to §7.4 with their non-semantic/fixture qualifications. They should not be
promoted into runtime ambiguity, but they must remain visible to test authors.

### C7. Correct the current pseudocode's fixed/logical distinction

Replace the historical loop capsule with:

```text
scan all H=72 historical root slots:
  if the slot is a valid accepted non-No-op root < B:
    materialize its Source view and invoke both masked compiler routes,
    including its Early prefix and 40 sibling-clue bodies
```

Replace "compact current root/action licenses and relevant dependencies" with:

```text
scan full L and compact the selected root/action licenses to L_s
compute exact relevance closure over Sources, Provenance, Guards, Decisions,
restrictions, cardinalities, connections, prerequisites, and witnesses
```

The latter tables are searched/masked for relevance; they are not all compacted
by `_prepare_action_plan` (`AUDIT` §§6.7, 7.6, and 8.9).

### C8. Close complexity notation and measurement qualification

Define:

```text
Q_max = max over reached Decision-leaf Semantic traversals of Q[ell], or zero
        when there is no such traversal.
```

At `N_W`, repeat that it is a deliberately loose attempted-child/tree-size
scale and not a realized `while_loop` event count. Keep the displayed
`J_D*Q_max*N_W` expression labelled as only the deepest verification path, not
the complete `X(B)` formula. Apply C1's `MEASURED` label to the profiler fact.

### C9. Label and scope every seed locally

Prefix L2 with `HYPOTHESIS (conditional on the stated row family)` even though
§16 already has a global warning. Revised L4 is materially better than the
earlier append-stability idea: it now fixes one evidence boundary and expressly
states that later public evidence or a Grounded Repair can change old ONTIC
worlds. Preserve that warning. Add the selected outer observer to L4's fixed
query coordinate and to its required attack, because equal boundary numbers do
not make different observers' projections interchangeable. L5 already requires
exact observer invalidation; require any retained representation to partition
or key that state by the same observer coordinate.

## Quantifier and benchmark adjudication

No correction is required to the selected output equations. Current source
folds `final_follow` by AND and `final_violation` by OR across verified cells,
gates both false when the retained count is zero, and computes a separate
`universal_final_violation` for historical Mistaken proof. The packet correctly
requires a future counterexample encoding to derive equivalence rather than
assume it.

No correction is required to the benchmark envelope. It includes persistent
update, projection that remains necessary, cache construction/invalidation,
synchronization, batch makespan, memory, first execution, warmed distributions,
maximums, late/adversarial turns, and hard-cap analysis. It also correctly keeps
the supplied profiler distinct from production JAX composition.

## Dispatch condition

After C1-C9 are applied, recheck only the changed packet passages and symbol
uses (`K_live`, `K_h`, `IR`, `IR_cap`, `Z`, `Z_cap`, `Q_max`, and evidence
labels). If those checks pass, this reviewer gives a **DISPATCH** verdict for
the mathematically distinct formulation agents. Until then, agents would inherit
avoidable ambiguity in exactly the coordinates and symbols their correctness
arguments must preserve.

## Changed-passage recheck — 2026-08-26

### Scope

I rechecked only the passages changed in response to C1-C9 in the current
708-line packet, plus every use of `K_live`, `K_h`, `IR`, `IR_cap`, `Z`,
`Z_cap`, `Q_max`, `N_W`, and the five evidence labels. No test or executable
workload was run.

### Results

| Correction | Recheck | Evidence |
| --- | --- | --- |
| C1 authorities and labels | **PASS** | §0 now gives role-specific entries for the convention guides, `CONTEXT.md`, ADR-0024, `AUDIT`, the protected oracle, and WillFlame. `MEASURED` is defined and the 10.923-second profiler observation uses exactly that label. |
| C2 boundary and normative uncertainty | **PASS** | §2 now fixes boundary `B` after exactly `B` accepted transitions and before transition `B`. It separates modeled in-game ambiguity from unresolved authority scope/parameters/limitations. |
| C3 observer coordinate | **PASS** | §3 and invariant 7.1.4 now state the full generation x selected-outer-observer x evidence-boundary x historical-boundary x historical-actor x Stable-Card key, visible/hidden domain selection, Grounded intersection, suffix masking, and retained-state non-authority rule. |
| C4 operation order | **PASS** | §4 explicitly queries `S[B]` before conditionally applying the accepted transition to form `S[B+1]`, while retaining all required update work in the timed pipeline. |
| C5 capacity vocabulary | **PASS** | `K_live=4` and `K_h=5` have distinct meanings. `IR_cap=77,098` and `Z_cap=1,825` are fixed rows; `IR` and `Z` are logical counts; `[Z_cap,50]` is correct; `Z=(B+1)I` is unambiguous. No-op and zero-cache wording is precise. |
| C6 compressed invariants | **PASS** | §§7.3-7.4 now include exact three-valued applications/no implicit one-hot, counterfactual clue containment, D13 as a five-player coverage gap, and D14 as a fixture typo rather than runtime uncertainty. |
| C7 current pseudocode | **PASS** | §8 distinguishes the fixed `H=72` scan from valid accepted-root bodies, scans full `L` before `L_s` compaction, and places relevance closure over the dependency relations after compaction. |
| C8 complexity notation | **PASS** | §9 defines `Q_max`, qualifies `N_W` as a loose attempted-child/tree scale rather than a realized loop count, preserves the deepest-product qualification, and uses `MEASURED`. |
| C9 seed labeling and scope | **PASS** | L1 and L2 are explicitly hypotheses, with L2 conditional on its row-family premise. L4 fixes both selected outer observer and evidence boundary, rejects cross-turn proof stability under new evidence/Repairs, and requires observer-separated retained state; L5 is generation/observer keyed. |

The tightened L1 distinction is also correctly evidentially scoped: the
`<=8` non-ONTIC chronological-frame and `<=4` ONTIC action-frame statements
remain **HYPOTHESIS**, not source facts or proved bounds, and the required
attack still demands a restriction-writer trace or counterexample.

### Superseding verdict

**DISPATCH.** C1-C9 are satisfied and no semantic-fidelity blocker remains in
the common packet. This supersedes the earlier **NO DISPATCH YET** verdict.
Individual formulation authors must still prove or reject L1-L5; this gate
approves the packet as a research input, not any seed lemma or algorithm.
