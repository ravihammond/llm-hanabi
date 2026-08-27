# Source proof candidate: quotient every Decision after all-false projection

Status: coordinator derivation, independently source/proof reviewed and passed
after integrating the capacity, empty-domain, and diagnostic-scope corrections;
not yet prototyped or executed. This note is
limited to the capacity-fit current-emitted selected/historical narrow plan. It
is not a prototype, latency result, or normative proof for future writers.

## Result in one sentence

The independently reviewed branch-collapse theorem projects every current
selected/historical exact query onto the world with every clue `BRANCH` false.
In that projected world, no remaining feasibility or selected-classifier
consumer reads any non-BRANCH Decision value: relationship rows are disabled by
their true-only clue Guards, while every selected Action License has null
Decision and Guard references. Consequently the exact current-emitted query is
over physical assignments alone; the at-most-four-card ONTIC frontier yields a
fixed `25^4=390,625` assignment universe without assuming that an Identity
Decision is generally identical to a physical variable.

## Authority, imports, and scope

Canonical current-system anchors are:

- `AUDIT` §§7.3, 7.5--7.8, especially compiler-capacity caveats, literal plan
  compilation, Decision relevance/DFS, Knowledge-domain propagation, Semantic
  Cells, and selected license folding;
- `solver/plan_compilation.py:76-267` for ONTIC frames, literal restrictions,
  standard-copy Cardinalities, and base Identity Decisions;
- `rules/clues/action_plan.py:150-247`, `rules/clues/branch.py:17-136`, and
  `rules/relationships/emission.py:27-284,292-772,780-972` for the clue Guard
  and every relationship Decision/reference writer;
- `solver/decisions.py:55-286` for selected relevance seeding;
- `solver/propagation.py:65-481` and `solver/cardinality.py:20-116` for every
  Decision-dependent physical-feasibility consumer;
- `solver/predicates.py:28-46,373-409` for Guard and provenance truth;
- `solver/activation.py:421-507` for the selected narrow classifier; and
- `projections/selected.py:55-92` and `history/fixed_point.py:250-318` for the
  fact that current and historical narrow queries both select ONTIC frames.

This candidate composes two independently reviewed results:

1. `decision-branch-collapse-lemma.md`: current selected/historical output is
   exactly the all-false branch projection over joint `z=(i,x)` assignments.
2. `frontier-cardinality-lemma.md`: in a compiler-created ONTIC root, only the
   selected outer observer's live hand can have nonsingleton physical domains,
   so at most four physical variables remain ambiguous in five-player play.

The new step here is only the quotient from joint `z=(i,x)` to physical `x`.
It remains `CONCEPTUAL` until a prototype differentially establishes the
quotient.

Every theorem below assumes `A_fit`: the accepted history reports compiler
capacity success, every accepted clue's branch/relationship package fit
atomically, and no relationship row was published without its non-null
true-only clue Guard. The offline capacity proof establishes this for the
declared supported retained shapes. Root-local selected-plan fit does not imply
`A_fit`: after `append_clue_branch` overflows, the historical relationship
writer can still publish rows with `guard_id=-1`.

## 1. Formal quotient target

Fix one prepared current or historical narrow root and the Source mask for that
root. From the reviewed branch theorem, let:

```text
i       complete assignment of all relevant non-BRANCH Decisions
x       complete physical identity assignment for every ONTIC-valid card
b0      every clue BRANCH Decision fixed false
A_fit   accepted-plan compiler fit, including atomic guarded relationships
W0(i,x) exact current feasibility at (i,x,b0)
H_F(i,x), H_V(i,x)
        selected hierarchy-resolved Follow and Violation at (i,x,b0)
```

Let `I_valid` be the Cartesian product of the compiled non-BRANCH Decision
domains. The desired quotient is a physical predicate `P0(x)` and physical
classifier labels `F(x),V(x)` satisfying, whenever the compiled root is
supported:

```text
W0(i,x) = P0(x)                    for every i in I_valid
H_F(i,x) = F(x) and H_V(i,x)=V(x) for every feasible (i,x).
```

If a valid Decision domain is empty, current `SolverState.consistent` is false.
Every emitted relationship `OWNER`, `PROGRESS`, and `WITNESS` Decision is
one-hot and therefore nonempty, so a valid empty non-BRANCH domain can only be
a base `IDENTITY` row for an evidence-born Stable Card `k`. That row stores
`E_B(k)=0`; the compiler-created ONTIC restriction for the same card is
`E_B(k) & E_r(k)=0`. Hence the physical relation `P0` is also empty. This
explicitly preserves the inconsistent-root case rather than silently dropping
an empty symbolic axis.

## 2. Complete non-BRANCH Decision census

The reviewed writer census contains:

| Decision kind | Domain | Current value consumers |
| --- | --- | --- |
| base `IDENTITY` | grounded mask for one evidence-born Stable Card | relationship identity fields; optional output fields |
| relationship `PROGRESS` | one-hot | relationship/progress output and ordering fields |
| relationship `WITNESS` | one-hot | prerequisite/witness relationship fields |
| obligation `OWNER` | one-hot | obligation/witness relationship fields |
| obligation `PROGRESS` | one-hot | obligation/progress relationship fields |

Only base `IDENTITY` can be multivalued. Relationship-owned Decisions are
one-hot and contribute no actual search choice, but this theorem also shows
that their values are not read by the all-false selected query.

Base Identity row IDs deliberately coincide with evidence-born Stable Card IDs:
the compiler writes the born-card prefix first, and relationship emission stores
`focus_card_id`, prerequisite card IDs, and witness card IDs into the relevant
`identity_decision_id` fields. This is a reference convention. It does **not**
by itself prove that the symbolic Decision and physical variable are the same
semantic variable, and this theorem does not rely on such fusion.

## 3. All physical Decision consumers are inactive or constant

### 3.1 Guards read only `BRANCH` Decisions

`append_clue_branch` is the sole Guard writer. Every valid Guard references its
two-valued clue `BRANCH` and accepts only true. No Guard references an Identity,
Owner, Witness, or Progress Decision. At `b0`, every valid Guard is therefore
`IMPOSSIBLE`, independently of `i`.

### 3.2 Every relationship identity consumer has that true-only Guard

On `A_fit`, `append_clue_relationship_rows` is the sole route to Connection,
Prerequisite, Witness, Obligation, Progress, paired relationship-output, and
paired provenance rows. The call occurs only after `append_clue_branch` and
passes its non-null `guard_id` to every child writer. Historical rows also carry
a Source and keep that same clue Guard. Without `A_fit`, branch overflow can
leave an orphan historical relationship package with `guard_id=-1`; the
validator must reject that shape before applying this quotient.

`_apply_identity_relations` is the only physical-domain path that intersects a
relationship's `identity_decision_id` domain into a Stable Card. It activates
each such row through `guard_is_true`. At `b0` every row is inactive, so no
relationship-owned identity mask or Decision value can narrow physical domains.
The connection-package fixed point has no active package for the same reason.

### 3.3 Literal restrictions and copy constraints do not read Decisions

The base Identity Restrictions emitted by `compile_action_local_plan` have null
Guard and Source references and store only an allowed physical mask. The
counterfactual Post-Clue restrictions appended by `append_clue_branch` carry
the true-only clue Guard and are inactive at `b0`.

Standard-deck Cardinality rows are the only current Cardinality writer. They
have null Guard and Source references, and constrain only physical card IDs and
identity masks. Exact matching likewise consumes only physical domains and the
card-valid mask. Neither reads `i`.

### 3.4 Provenance and formulas do not reintroduce Identity Decisions

Current provenance activation reads parents, Guard, Source, and boundary. The
current provenance writers store `inherited_decision_id=-1`; no feasibility
consumer reads an Identity Decision through provenance. The Predicate Formula
table has evaluators but no current writer, so no formula can introduce a
Decision-dependent physical constraint in this snapshot.

### Lemma 1: all-false physical feasibility is independent of `i`

Assuming `A_fit`, for any two valid non-BRANCH assignments `i` and `i'` and
fixed physical `x`:

```text
W0(i,x) = W0(i',x).
```

**Proof.** The complete Decision-domain census above exhausts every read during
Knowledge-domain preparation, Cardinality propagation, and exact copy
matching. At `b0`, every relationship read is inactive; every remaining
physical factor is Decision-independent; and all relationship-owned singleton
Decision domains remain nonempty. The empty base-Identity case was reduced
above to the same empty ONTIC physical relation. Therefore changing `i` changes
neither physical domains nor consistency, satisfiability, or witness
feasibility.

## 4. Selected classifier truth is independent of `i`

The independent Action License review establishes the stronger current fact:

```text
for every selected/historical compact license row:
    decision_id = -1 and guard_id = -1.
```

The selected narrow route deliberately does not evaluate the profiler's Output
Contribution collector. `activate_selected_action_licenses` can read a license
Decision, but every current row takes the null branch. Its remaining gates are
Source, required Sources, physical predicates/sets/formulas, action ID, and
classifier hierarchy. Current formulas have no writer; every physical gate is
a function of `x`, and Source activity is fixed input to this root.

### Lemma 2: all-false selected hierarchy truth is independent of `i`

For any valid `i,i'` and physical `x` feasible at `b0`:

```text
H_F(i,x)=H_F(i',x) and H_V(i,x)=H_V(i',x).
```

The same equality holds componentwise for historical per-rule Violation bits.

## 5. Exact physical-only theorem

Define:

```text
P0(x) = W0(any valid i,x)
X0    = {x | P0(x)}
F(x)  = H_F(any valid i,x)
V(x)  = H_V(any valid i,x).
```

The choice of valid `i` is immaterial by Lemmas 1--2. Combining those lemmas
with the independently reviewed all-false branch projection gives:

```text
selected satisfiable = EXISTS x in X0
selected follows     = satisfiable AND FOR_ALL x in X0: F(x)
selected violates    = EXISTS x in X0: V(x)

historical satisfiable              = EXISTS x in X0
historical universal final          = satisfiable AND FOR_ALL x in X0: V(x)
historical universal rule[k]        =
    satisfiable AND FOR_ALL x in X0: rule_V[k](x).
```

Multiplicity of `i` assignments is irrelevant to every Boolean quantifier.
The empty-world case remains exact: every public Follow/Violation result is
false when `X0` is empty.

This is a quotient proof, not an independence assumption among physical cards.
Each `x` is still one complete joint identity assignment and must satisfy exact
deck-copy and correlated physical conditions.

The equality proved here is equality of semantic selected/historical Boolean
outputs and state derived from them. Omitting Decision DFS and Semantic Cell
enumeration will generally change `KnowledgeWorkCounts` and rich profiler
evidence. Those diagnostics are outside this quotient theorem. If the final
observable contract retains them, the integrated prototype must define and
differentially validate replacement diagnostic semantics; it may not claim
byte-for-byte counter parity from this proof.

## 6. Hard universe and operation consequence

The reviewed ONTIC frontier proves that every evidence-born card outside the
selected outer observer's current live hand is singleton or empty. A supported
five-player hand has four cards. Pad the physical frontier to four axes:

```text
A = 25^4 = 390,625 complete candidate assignments
W = ceil(A/32) = 12,208 uint32 words
one dense relation mask = 48,832 bytes
last-word valid-bit mask = 1.
```

Therefore the current-emitted exact narrow query has no Decision axis and no
clue-branch axis after the two quotients. Its parameterized terminal relation
work is:

```text
O(25^n * R) scalar factor checks, or O(R_mask * ceil(25^n/32)) word work,
n <= 4,
```

where `R`/`R_mask` is the complete exact cost of constructing all physical and
classifier factors. This is a finite operation envelope, not a latency result.
It does not bound replay, compiler work, factor-row scans, chronological
Knowledge, Source maintenance, or historical root multiplicity.

## 7. Direct evaluator specialization

```text
BUILD_PHYSICAL_BASE(plan, frame, action, disabled_sources):
    validate current-emitted quotient fragment
    validate A_fit, including every accepted guarded relationship package
    if any valid Decision domain is empty:
        return empty relation and false classifier masks
    set every clue BRANCH false
    omit every non-BRANCH Decision axis
    enumerate padded x in [0,25)^4:
        require frame-valid literal/grounded physical domains
        require exact residual deck-copy counts
        evaluate selected license physical predicates/sets/formulas at x
        reduce every selected classifier row and hierarchy at x
    return exact masks P0, F, V, rule_V

QUERY_CURRENT(P0,F,V):
    sat := ANY(P0)
    return (sat AND NOT ANY(P0 AND NOT F), ANY(P0 AND V))

QUERY_HISTORICAL(P0,V,rule_V):
    sat := ANY(P0)
    return sat,
           sat AND NOT ANY(P0 AND NOT V),
           sat AND NOT_ANY_PER_RULE(P0 AND NOT rule_V)
```

At `b0`, current feasibility has only literal/grounded ONTIC restrictions and
standard-copy limits: counterfactual restrictions and every relationship
package are true-Guarded, while current Predicate Formulas have no writer.
Physical predicate/set payloads remain classifier gates, not extra feasibility
constraints. The compiler must not materialize `IR_cap * 25^4` or similar dense
row-by-world tensors; base restrictions should first reduce to four domains and
25 residual copy counts, while license payloads are streamed or compiled into
shared masks. The best layout remains an empirical prototype question.

## 8. Scope validator and exact fallback

The specialization must reject or route to a separately hard-bounded exact path
if any of these occur:

- `history.within_capacity` is false, any accepted clue package did not fit
  atomically, or a published relationship row has a null Guard;
- a Guard references a non-BRANCH Decision or accepts false;
- an unguarded feasibility row reads a non-BRANCH Decision;
- a selected Action License has a non-null Decision or Guard;
- provenance inherits a non-BRANCH Decision into a selected feasibility gate;
- a Predicate Formula introduces a Decision-dependent factor;
- a positive-minimum Meaning Constraint excludes the all-false branch world;
- the ONTIC frontier/capacity proof fails; or
- a new compiler writer is not covered by the census.

The general schemas can express several of these cases. `CONTEXT.md` reserves
named minimum/maximum Meaning Constraints although the current executable
compiler emits none. Current-writer equivalence therefore cannot be silently
promoted into a proof of every intended future H-Group rule.

## 9. Required falsification and prototype gate

Before promotion to `VIABLE`:

1. independently repeat every Decision writer/reference/consumer census and
   verify that capacity-fit historical and current relationship rows carry a
   clue true-Guard;
2. exhaustively compare all non-BRANCH Decision assignments with the quotient
   on reduced plans, including empty Decision domains;
3. differentially compare captured current and historical ONTIC plans against
   protected `classify_action_plan` and `solve_historical_action_plan`;
4. force four full 25-identity physical domains, exact duplicate-copy conflicts,
   DNF predicates, empty worlds, every action kind, and every classifier;
5. inject every out-of-fragment schema shape listed above, including branch
   overflow followed by an orphan unguarded relationship package, and require
   explicit rejection or an exact bounded fallback;
6. compare dense bitsets, frontier subset DP, and streamed factor evaluation;
7. define the diagnostic-counter contract and measure complete plan-to-factor
   construction and query, not only Boolean reductions; and
8. integrate two-pass Mistaken resolution, replay/update, and batched JAX before
   making an end-to-end claim.

## Present funnel verdict

`CONCEPTUAL`, pending independent source/proof review and runnable differential
evidence. If validated, this quotient supplies the missing proof behind the
fixed `25^4` dense safety representation: it removes symbolic Identity Decision
axes because they are dormant in the all-false current-emitted query, not
because they were assumed equal to physical-card variables.
