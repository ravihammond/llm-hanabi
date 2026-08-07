# H-Group issue #221 matching-support gate

Issue #221 is an evidence gate, not an authorization to retain a second
physical solver. The gate did not admit the capacity-flow candidate. Production
therefore continues to use the single subset-capacity matching implementation
in `_shared_core/physical.py`; there is no algorithm selector or comparison
mode.

## Candidate considered

The candidate represents each valid symbolic card cell as a unit-capacity
source edge, each Candidate Identity Mask membership as a cell-to-identity
edge, and each Physical Card Identity as an identity-to-sink edge whose
capacity is its remaining copy multiplicity. At most `C` augmentations produce
one complete matching for `C` valid cells.

After a complete matching, exact edge support would be recovered from the
residual graph. A matched edge is supported by the matching itself. An
unmatched cell-to-identity edge is supported exactly when its forced use can be
repaired by an alternating residual path to spare identity capacity or to the
capacity released by that cell's matched edge. Deterministic traversal and
predecessor order would recover one stable witness without distinguishing
equivalent physical copies.

For `I` normalized identities, this network has `V = C + I + 2` vertices and
at most `E = C I + C + I` edges. A fixed-shape augmenting implementation takes
`O(C(V + E))` work to find one complete matching. Computing a dense residual
transitive closure takes `O(V^3)` work and `O(V^2)` temporary storage, so the
whole candidate would take
`O(C(V + E) + V^3)` work. This is an analysis of that specified static-shape
candidate only; it is not a polynomial-time claim for the surrounding exact
CSP.

## Retained implementation

The retained implementation dynamically programs over the `2^C` subsets of
valid cells for each normalized identity. Its dense fixed-shape transition
table considers pairs of subsets, taking `O(I 4^C)` work and `O(4^C)` temporary
storage for one feasibility question. Exact supported edges are obtained by
forcing each of at most `C I` eligible edges and asking that same feasibility
question, for `O(C I^2 4^C)` worst-case matching-support work. Witness recovery
adds `O(I 2^C)` work and does not enumerate indistinguishable copies.

The bound describes matching support inside one physical branch. Cardinality
propagation, semantic branching, and the exact CSP around it retain their own
costs and may still be exponential.

## Gate result

The required same-corpus measurements cannot establish a winning candidate in
this checkout. The authoritative performance contract states that raw baseline
samples have not been captured, while Sandcastle validation prohibits the
multi-minute fixed-corpus benchmark. Consequently there are no admissible
same-coordinate samples for compilation time, five synchronized warm latency
runs, XLA output/temporary/alias bytes, host-result bytes, dispatches, or
sampled process-tree RSS.

Static asymptotics alone do not satisfy the issue's measurable-and-repeatable
gain requirement. In particular, the residual candidate trades repeated work
for a larger dense closure, so neither latency nor memory direction can be
inferred from the bounds at Hanabi's fixed `C <= 5`. The specified default for
inconclusive evidence therefore applies: the simpler existing implementation
remains and the unmeasured candidate is not added to production.

The durable host may reopen this decision only after capturing the baseline
and candidate through both real workflow seams using the immutable corpus and
procedure in
[`h-group-performance-baseline.md`](h-group-performance-baseline.md). That run
must establish exact classifications, supported Candidate Identity Masks,
feasibility, deterministic witnesses, privacy, capacity, and two- through
five-player parity before comparing work, latency, and memory. Until then, no
capacity-flow performance claim is recorded.
