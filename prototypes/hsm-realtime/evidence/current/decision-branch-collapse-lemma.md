# Source proof candidate: collapse current Decision and clue-branch search

Status: coordinator derivation, independently source/proof reviewed with the
review corrections integrated; not yet prototyped or executed. This note states
a property of the audited current writers and selected-action call graph. It is
not a latency result or a claim about arbitrary plans admitted by the more
general table schemas.

## Result in one sentence

At the audited snapshot, every genuinely multi-valued Decision is either the
physical identity of one of at most four cards in the selected outer observer's
current hand or a two-valued clue-application branch; every other emitted
Decision is singleton. The branch dimension can be removed from selected and
historical output quantification because branch-false only deactivates
constraints, while no current selected Action License has a Guard or Decision
reference. Branches affect output only indirectly by restricting feasible
worlds. Exact joint Decision/physical feasibility still has to be solved; this
result does not remove that obligation.

## Authority and scope

Canonical current-algorithm anchors are:

- `AUDIT` §§7.6--7.8, especially the Decision DFS, Knowledge solve, Semantic
  Cell traversal, and selected fold at lines 2194--2832;
- `solver/plan_compilation.py:162-267` for base identity Decisions;
- `rules/clues/branch.py:17-136` for the only Guard writer and two-valued clue
  branch;
- `rules/relationships/emission.py:43-270,315-507` for connection,
  prerequisite, witness, owner, and progress Decisions;
- `solver/decisions.py:55-286,390-652` and `solver/state.py:18-137` for
  relevance, domains, Guard truth, and exact enumeration;
- `solver/predicates.py:28-46,373-409`, `solver/propagation.py:49-551`, and
  `solver/cardinality.py:20-116` for every feasibility-side Guard consumer;
- `rules/clues/license_storage.py:11-101`,
  `solver/action_licenses.py:11-96`, and
  `rules/play_discard/plan.py:25-277` for the complete Action License writer
  census; and
- `solver/activation.py:421-507`, `solver/hierarchy.py:22-41`, and
  `solver/fold.py:42-91` for observable selected reduction.

The independently reviewed physical-frontier result in
`frontier-cardinality-lemma.md` is imported only where stated. Exactness
remains conditional on current proof-derived capacities and the selected
caller's documented capacity-status behavior.

Fix one narrow exact solve after Source activation and Action License
compaction. Let:

```text
i       complete assignment of every relevant non-BRANCH Decision
x       complete physical identity assignment for every frame-valid card
z       joint assignment (i,x)
b[j]    value of emitted BRANCH Decision j; 0 is false, 1 is true
W(z,b)  current Knowledge/physical feasibility at that complete assignment
W0(z)   W(z, all branch values false)
H_F(z)  hierarchy-resolved Follow from selected licenses at z
H_V(z)  hierarchy-resolved Violation from selected licenses at z
```

`i` and `x` are distinct arrays in the current solver. A prototype may fuse a
card's Identity Decision with its physical variable only after proving and
differentially testing that correspondence. An implementation may represent a
set of joint assignments by bitsets, a decision diagram, or an exact DP.

## 1. Complete Decision-writer census

`rg` over protected source finds exactly four `DecisionTable` writers:

| Writer | Decision kind | Emitted domain |
| --- | --- | --- |
| `compile_action_local_plan` | `IDENTITY` for every evidence-born Stable Card | current outer-observer grounded identity mask |
| `append_clue_branch` | `BRANCH` | exactly `0b11` |
| `_append_connection_tables` | `PROGRESS`, one `WITNESS` per prerequisite | one bit: current progress state or witness value zero |
| `_append_obligation_tables` | `OWNER`, `PROGRESS` | one bit: compiled owner and current progress state |

No other current function mutates Decision validity, kind, domain size, or
domain mask.

### Lemma 1: only four identity Decisions can branch

**PROVED BOUND, source-scoped.** The base Decision row for Stable Card `c`
uses `ObserverReplayProjection.card_identity_mask[c]`. By the archive and
projection writer proof already reviewed in `frontier-cardinality-lemma.md`,
every evidence-born card outside the selected outer observer's current live
hand is singleton or empty. A supported five-player live hand contains four
cards. Therefore at most four valid base identity Decision domains have
population greater than one.

An empty valid domain makes the root Solver State inconsistent; it is not an
additional branch. Relation tables refer to the base identity Decision by the
Stable Card row convention. A replacement may fuse that symbolic Decision
with the same card's physical variable only after a differential model-
correspondence test; this note does not assume the fusion silently.

### Lemma 2: relationship-owned Decisions do not branch

**SOURCE FACT.** Every current relationship writer stores a one-hot domain
mask even when its declared `domain_size` is two, four, or five. In particular:

- a connection's progress Decision is the one compiled `ProgressState` bit;
- every prerequisite Witness Decision is bit zero;
- an obligation's owner is the one compiled owner bit; and
- its progress is the one compiled state bit.

These rows can still affect Guard/provenance/relation indexing and must remain
in the exact IR. They contribute a factor of one to Decision DFS leaves and can
be constant-folded without changing the represented worlds.

### Lemma 3: the only remaining symbolic branch is Boolean clue application

**SOURCE FACT.** `append_clue_branch` emits one `BRANCH` Decision with domain
`{false,true}` and one Guard whose allowed mask is the true bit. It is invoked
at most once for each valid accepted clue compiled into the cumulative plan and
once for a selected current clue. Thus at target history length `B`, the plan
contains at most `B+1 <= 73` branch Decisions.

The current selected search's generic bound can consequently be tightened to:

```text
J_D <= 2^M * PRODUCT_{c in outer live hand} popcount(domain[c])
    <= 2^(B+1) * 25^4,
```

where `M` is the number of relevant clue branches, not the full Decision-table
count. This is still catastrophically exponential in history and is not an
algorithmic success. Its value is to isolate the only history-growing symbolic
choice family.

## 2. Branch truth only activates current constraints

### Complete Guard-writer and consumer property

**SOURCE FACT.** `append_clue_branch` is the only Guard writer. Every valid
Guard therefore references one `BRANCH` Decision and accepts only its true bit.
Every current feasibility consumer uses either `guard_is_true(...)` or
`GuardStatus.TRUE`. No consumer activates a restriction, Cardinality,
Connection, Prerequisite, Witness, provenance row, output row, formula leaf, or
license when that Guard is false.

Source activity is fixed input to one narrow solve and does not become active
because a branch is false. Current provenance evaluation is a positive
conjunction of parent, Guard, and Source activity. Current provenance writers
in fact emit parent count zero and no inherited Decision, but the following
monotonicity result needs only positivity.

### Lemma 4: joint feasibility is downward-closed in branch truth

**PROVED BOUND, current consumers.** Hold every non-BRANCH Decision assignment
and physical assignment fixed. If `T` is a subset of the true branches in `S`,
then:

```text
W(z,S) implies W(z,T).
```

**Proof.** Changing a branch from true to false changes its Guard from TRUE to
IMPOSSIBLE. It can only deactivate rows. Identity restrictions and typed
relations only intersect domains; Cardinality rows only add bounds; active
connection packages only add conjunctive package requirements; provenance and
formula gates are positive; exact copy matching is run on the resulting
domains. Removing any such row cannot remove a previously valid complete joint
assignment `z`. Solver-state consistency also remains true because the false
branch is a nonempty singleton. Repeating this argument for each removed branch
proves the subset result.

In particular, any feasible world has a feasible all-false counterpart with
the same non-BRANCH Decision and physical assignment:

```text
exists b: W(z,b)  iff  W0(z).
```

This is not a claim that symbolic supported-domain masks are independent. It
is a statement about complete assignments and positive Guard removal.

## 3. Complete selected Action License writer census

There are three current emission routes:

1. **Clue-rule licenses.** `append_rule_licenses` writes the current clue's
   Canonical Action ID. It may write positive or negative Follow/Violation
   contributions and physical predicates, but writes null Decision, Guard,
   Source, and required-Source references.
2. **Resolved play/discard classifications.** The sole call to
   `append_classification_licenses` writes only true positive Follow/Violation
   contributions. New rows inherit the empty table's canonical null reference
   fields; they are unguarded and physically unconditional.
3. **Historical Save response.** `_append_source_save_response_licenses` writes
   a play action, `positive=true`, `kind=VIOLATION`, one historical Source, and
   physical predicate/set/formula fields copied from a focused interpretation.
   `_append_focused_interpretations` is the sole writer of that table's
   `meaning_decision_id` and `guard_id`, and always writes both as `-1`.

Canonical action geometry keeps clue IDs at or above `2*hand_size`, while
play/discard IDs are below it. Therefore a selected clue never selects route 3,
and a selected play/discard never selects clue-rule rows. No current selected
license has a non-null `decision_id` **or** `guard_id`:

```text
M_sv_guarded = 0.
```

### Lemma 5: selected license truth is branch-independent at fixed `z`

All current selected-license Decision and Guard references are null. Source
activity is fixed during one narrow solve. Therefore, for a fixed joint
non-BRANCH/physical assignment `z`, every selected license's activation and
hierarchy result is identical for every feasible branch assignment:

```text
FinalViolation(z,b) = H_V(z)
FinalFollow(z,b)    = H_F(z).
```

Branches can still change which `z` are feasible by activating constraints.
Lemma 4, not license ungating alone, is what makes their elimination exact.

### Bridge from current Semantic Cells to complete assignments

The current fold does not literally enumerate every `z`: it partitions all
selected direct predicates, transitively referenced predicate sets, and formula
leaves into Semantic Cells, re-solves each cell, and folds once when the cell
has a joint witness. Within one verified cell, every selected physical gate is
constant by construction. The reviewed frontier/cardinality result shows that
current emitted-row feasibility has a complete assignment exactly when the
constrained cell solve is satisfiable; the later witness Boolean adds no
different existence test. Therefore expanding a verified cell into its
complete assignments repeats one identical per-world output and cannot change
any existential or universal fold. Conversely every feasible complete
assignment belongs to one traversed cell. The formulas below are thus a change
of exact representation, not an independence assumption about supported
domains.

## 4. Exact quantifier-collapse theorem

Let `Z0={z | W0(z)}`.

### Theorem 1: current selected output needs no branch enumeration

The current fold is exactly:

```text
sat      = (Z0 is nonempty)
violates = exists z in Z0: H_V(z)
follows  = sat AND (for all z in Z0: H_F(z))
```

**Proof.** Lemma 4 makes `Z0` exactly the projection of feasible complete
worlds onto `z`, and the all-false world supplies a representative for every
projected `z`. Lemma 5 makes both classifier outputs branch-independent at a
fixed `z`. Branch-assignment multiplicity is irrelevant to existential and
universal Boolean folds, yielding the formulas above.

### Theorem 2: historical universal Violation ignores branches

For the historical exact result used by Mistaken Action:

```text
historical_satisfiable = (Z0 is nonempty)
universal_final_violation =
    historical_satisfiable AND (for all z in Z0: H_V(z))
```

The same reduction applies to each universal per-rule Violation mask using its
branch-independent per-rule value. Thus the `P_r(D,q)` predicates in the
causal-epoch lemma have no exponential clue-branch dimension at this snapshot.

This theorem preserves the current empty-world behavior: no physical model
returns `satisfiable=false` and every public Follow/Violation Boolean false.

## 5. Candidate direct evaluator

The theorem suggests this exact staged replacement for the current
Decision/Semantic Cell spine:

```text
COMPILE_NARROW_RELATION(plan, frame, action, disabled):
    constant-fold singleton OWNER/PROGRESS/WITNESS Decisions
    retain every relevant non-BRANCH Decision explicitly
    set every BRANCH Decision false to obtain exact joint base relation Z0
    compile all selected-license hierarchy truth over Z0
    validate current-emitted fragment:
      every selected license Decision/Guard is null
      every feasibility Guard accepts only true
      no positive-minimum Meaning Constraint or negated Source gate is emitted
    otherwise invoke an exact, hard-bounded general fallback
    return Z0 and branch-independent Follow/Violation relations

QUERY_CURRENT(compiled):
    sat := EXISTS(Z0)
    bad_follow := EXISTS(Z0 AND NOT H_F)
    violation := EXISTS(Z0 AND H_V)
    return (sat AND NOT bad_follow, violation)

QUERY_HISTORICAL(compiled):
    sat := EXISTS(Z0)
    return sat and absence of counterexamples to every required
      branch-independent final/per-rule Violation predicate
```

After a separate proof and differential test establishes fusion of each
Identity Decision with the corresponding physical variable, an exact relation
can use the reviewed `n<=4` ONTIC frontier. One deliberately simple prototype
representation would then be a base-25 complete-assignment bitset:

```text
25^4 = 390,625 candidate assignments
ceil(390,625 / 32) = 12,208 uint32 words
48,832 bytes per independently materialized bitset
```

Until fusion is proved, the relation must explicitly include `i` as well as
`x`. Domain, exact residual-copy, relation-package, predicate, and formula
factors can then become exact relation masks. Classifier assertion/retraction
and the output queries become OR/AND/NOT plus nonempty reductions. This is a
prototype target, not performance evidence. A subset DP, MDD, or hybrid
sparse/dense relation may be better for batched memory.

## 6. Complexity consequence and remaining work

Let `T_base(z)` be the exact cost of one joint base-relation query. For current
emitted selected/historical rows, `M_sv_guarded=0`. The branch-collapse theorem
replaces the history-growing `2^M` leaf factor by:

```text
current selected query: O(T_base(z)) with shared Boolean reductions
historical universal query: O(T_base(z))
```

If Identity/physical fusion is proved, `z` has the reviewed `n<=4` ONTIC
physical frontier and a dense relation has 12,208 words rather than one axis
per branch assignment. These are parameterized operation counts only.

The result does **not** yet remove:

- replay preparation, chronological non-ONTIC Knowledge solves, two Source
  graph builds, rule compilation, or final Source suffix maintenance;
- physical factor construction and exact deck-copy feasibility;
- fixed full-table scans unless the new retained state/IR removes them;
- all root evaluations in Mistaken Action, although causal epochs and this
  theorem now remove their two separate scheduling/search multipliers;
- fixed-capacity overflow qualifications; or
- compilation, synchronization, batching, and memory costs.

It therefore remains a component of an integrated architecture, not a
qualifying algorithm.

## 7. Required independent review and falsification

Before promotion to `VIABLE`:

1. independently repeat the complete Decision, Guard, provenance, and Action
   License writer census;
2. prove every Guard consumer is positive and that branch-false cannot activate
   or tighten any current feasibility constraint;
3. compare the tightened Decision-domain bound with every reachable compiled
   plan and force all four outer-hand domains ambiguous;
4. exhaustively generate reduced synthetic current-schema plans and compare all
   branch assignments with Theorems 1--2;
5. differentially compare current `classify_action_plan` and
   `solve_historical_action_plan` for clue, play, discard, Source-sensitive Save,
   unguarded Follow/Violation, positive/negative clue rows, and empty worlds;
6. cover multiple Source-sensitive rows, disabled Sources, physical DNF
   sets, formulas with NOT, exact duplicate copies, and unsatisfiable branch
   packages;
7. inject schema-valid but currently unemitted counterexamples: a false-gated
   Guard, a guarded negative license, a guarded Follow, and a non-null license
   Decision; require explicit rejection or a separately bounded exact path;
8. compare the base-25 bitset, frontier subset DP, and current exact matching on
   exhaustive reduced and randomized full-frontier instances;
9. measure complete plan-to-relation conversion, the base query, fresh
   compilation, warmed execution, batches, and maximum memory; and
10. integrate retained replay/Source/rule state before making any complete-path
    latency claim.

## Present funnel verdict

`CONCEPTUAL`, independently source/proof reviewed after the corrections in
`evidence/reviews/decision-source-collapse-review.md`, but pending runnable
differential evidence. If prototyped and validated, this result would remove
both the generic clue-branch DFS multiplier and Semantic Cell/witness nesting
from the current-emitted selected query, rather than merely accelerating one
inner matcher.
