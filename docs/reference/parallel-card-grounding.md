# Parallel exact card grounding: terminology and algorithm research

## Scope

This note identifies the standard computer-science problem represented by HSM
card grounding, the exact filtering algorithms associated with it, and what
the parallel/GPU literature actually supports. It is a research note, not an
implementation decision. No benchmark on the target training GPU was
available when it was written.

## Short answer

`Hall grounding` is not the standard name of the complete problem. Hall's
condition explains *why* independent per-card filtering is insufficient, but
the canonical formulations are:

- **generalized arc consistency (GAC)**, also called **domain consistency**, for
  a **global cardinality constraint (GCC)**;
- **capacitated bipartite matching** or **bipartite b-matching**;
- a **feasible integral flow** (or a maximum flow that saturates every card)
  in the card-to-identity value network; and
- finding every **supported variable-value edge**: every edge that occurs in
  at least one complete capacitated assignment.

The most useful concise name for this repository is **capacitated domain
grounding**. When discussing the algorithm with a competitive programmer, say:

> Bipartite matching with capacities: find a matching that saturates the left
> side, then find every edge that belongs to some such matching.

For HSM-sized instances, the strongest initial design candidate is not a
theoretical all-within-one-graph parallel matching algorithm. It is a compact
exact matching/flow kernel for one tiny graph, vectorized across the many
independent games, observer variants, and modeled-owner frames. The evidence
does not establish one implementation as fastest on the target GPU; that must
be measured.

## 1. Exact problem statement

Let:

- `C` be the number of hidden card variables in one grounding frame;
- `I` be the number of normalized card identities (25 in standard Hanabi);
- `D(c)` be the allowed identity set for card `c`; and
- `u(i)` be the number of physical copies of identity `i` still available to
  the frame.

A complete assignment chooses exactly one `i in D(c)` for each card and uses
identity `i` at most `u(i)` times. A pair `(c, i)` is grounded precisely when
there is at least one complete assignment that chooses it.

This is a GCC whose lower bounds are zero and whose upper bounds are the
remaining copy capacities. Régin defines a GCC as variables whose values must
occur within per-value lower and upper bounds, and defines generalized arc
consistency by requiring every retained variable value to occur at that
position in some satisfying tuple. His algorithm models the constraint as a
flow network. [Régin, AAAI 1996](https://aaai.org/Papers/AAAI/1996/AAAI96-031.pdf)

The equivalent network is:

```text
source --capacity 1--> card --capacity 1--> identity --capacity u(i)--> sink
```

The instance is feasible iff an integral flow of value `C` exists. An integral
flow corresponds to a complete card assignment. Keeping every supported
card-identity edge is therefore exactly GAC/domain-consistency filtering for
this fixed-bound GCC.

### Why Hall appears

With unit capacities, Hall's theorem says a matching saturating every
left-side vertex exists iff every subset of left vertices has at least as many
neighbors as vertices. The familiar failure is:

```text
one R5 copy remains
card A: {R5, B1}
card B: {R5}
```

The subset `{card B}` consumes the only R5, so `(card A, R5)` cannot occur in a
complete assignment. Per-card copy tests miss this joint restriction.

With capacities, the corresponding condition replaces the number of distinct
neighbor identities by the sum of their capacities:

```text
for every card subset S:
    |S| <= sum(u(i) for i in neighbor-identities(S))
```

This is a capacitated Hall condition. The literature normally speaks of
Hall's condition, Hall sets, matching, GCC, and domain consistency—not “Hall
grounding.” Régin's earlier AllDifferent filter is explicitly matching-based
GAC, while GCC is its capacitated flow generalization.
[Régin, AAAI 1994](https://s.aaai.org/Library/AAAI/1994/aaai94-055.php)
[Régin, AAAI 1996](https://aaai.org/Papers/AAAI/1996/AAAI96-031.pdf)

## 2. Canonical terminology

| Term | Fit for this problem |
| --- | --- |
| Global Cardinality Constraint (GCC) | Exact CP model: each identity has an occurrence capacity. |
| GAC / domain consistency | Exact requested output: each retained card-identity pair has a full-assignment witness. |
| Bipartite b-matching / capacitated bipartite matching | Exact graph problem: cards have demand one; identities have capacities. |
| Saturating matching / left-perfect matching | Correct when identity copies are expanded to separate right-side vertices. “Perfect” alone is imprecise because unused copies may remain. |
| Feasible integral flow | Exact aggregate-capacity formulation without cloning physical copies. |
| Supported edge | CP-friendly description of a card-identity edge that occurs in at least one solution. |
| Edge in some saturating matching/flow | Competitive-programming-friendly description of the required output. |
| Allowed edge | Used in matching literature, but definitions vary over whether an edge present in every maximum matching is also called allowed. “Supported” is safer here. |
| Dulmage–Mendelsohn decomposition | Structural decomposition describing maximum matchings in an ordinary bipartite graph; related to, but not the name of, the entire task. |
| Hall set / Hall violator | A certificate of tightness or infeasibility, not the name of the output computation. |

The original Dulmage–Mendelsohn work calls the union of maximum matchings the
graph's core and distinguishes inadmissible edges. It is relevant terminology
for unit-capacity matching support, but GCC's residual-flow statement is the
more direct formulation here.
[Dulmage and Mendelsohn, 1958](https://doi.org/10.4153/CJM-1958-052-0)

## 3. Standard exact algorithm

The standard filtering pipeline is:

1. Construct one feasible integral flow that assigns every valid card.
2. If its value is less than the number of valid cards, the frame is
   infeasible.
3. Build the residual directed graph of that flow.
4. Compute strongly connected components (SCCs).
5. Retain a card-identity edge if it already carries flow or its endpoints are
   in the same residual SCC.

Régin proves the GCC support criterion: for a consistent GCC and a maximum
flow, a zero-flow variable-value edge is unsupported exactly when its endpoints
are not in the same SCC of the residual graph. SCCs take linear graph time once
a feasible flow is known.
[Régin, AAAI 1996, Corollaries 2–3](https://aaai.org/Papers/AAAI/1996/AAAI96-031.pdf)

For the HSM upper-capacity-only case, a conventional max-flow network has
`V = C + I + 2` vertices and at most `E = C*I + C + I` arcs before residual
reverse arcs. Keeping identity capacity aggregated avoids allocating and
processing indistinguishable physical-copy vertices.

### Sequential asymptotic bounds

- Hopcroft–Karp computes ordinary maximum bipartite matching in
  `O((E + V) sqrt(V))`; the customary sparse-graph shorthand is
  `O(E sqrt(V))`.
  [Hopcroft and Karp, 1973](https://doi.org/10.1137/0202019)
- Quimper, López-Ortiz, van Beek, and Golynski exploit the GCC value-network
  structure to establish domain consistency in `O(n^1.5 d)`, where `n` is the
  variable count and `d` the value count. With up to `n*d` variable-value
  edges, this is the GCC analogue of `O(E sqrt(n))`.
  [Quimper et al., CP 2004](https://cs.uwaterloo.ca/~vanbeek/Publications/cp04b.pdf)
- Once one feasible flow/matching is available, residual support filtering is
  linear in the residual graph size via SCCs. Tarjan's original DFS algorithm
  computes SCCs in `O(V + E)`.
  [Tarjan, 1972](https://doi.org/10.1137/0201010)

These are useful asymptotic targets, not a proof that Hopcroft–Karp is fastest
for `C <= 10`. A simple bounded augmenting-path implementation can do more
asymptotic work but less actual work and allocate less state at this scale.

### What a contest implementation would look like

A competitive programmer would usually choose one of:

- **max flow / Dinic** on the aggregate-capacity network;
- **bipartite matching with capacities**, using augmenting paths while tracking
  identity occupancy;
- expand each identity into copy vertices, then use ordinary **maximum
  bipartite matching** (often a DFS augmenting matcher, commonly called
  “Kuhn's algorithm” in contest circles, or Hopcroft–Karp for large inputs);
  and
- after one saturating matching, orient matched/unmatched edges and run
  reachability/SCC logic to find edges in some saturating matching.

They would not normally call the problem “Hall grounding.” They also would not
reach for the Hungarian algorithm unless edges have optimization costs, nor
for Blossom unless the graph is non-bipartite. An official Codeforces
editorial, for example, uses the direct language “all possible maximum
matchings” and solves the related membership question by computing maximum
matchings; this illustrates contest vocabulary rather than a special Hall
problem name.
[Codeforces Round #810 editorial](https://codeforces.com/blog/entry/105232)

## 4. Incremental propagation

The proposal to carry information forward is algorithmically legitimate, but
there are two different things to cache:

1. **Filtered domains.** If the evidence for a stable card only accumulates,
   previously removed card-identity edges remain removed. Starting the next
   call from already filtered masks is sound.
2. **A feasible flow/matching.** This is the valuable computational cache. If
   domain edges or capacities change but the cached assignment is still valid,
   no matching repair is needed. If a used edge is deleted or an identity is
   over capacity, repair only the damaged part with augmenting paths.

The CP literature explicitly treats matching reuse as important. A standard
account states that after domains of `k` variables change, a current
AllDifferent matching can be repaired in `O(min(kE, E sqrt(n)))`, then support
filtering is again linear. Quimper et al. likewise describe dynamic GCC domain
deletions and reuse Régin's incremental matching method.
[van Hoeve and Katriel, Global Constraints](https://www.andrew.cmu.edu/user/vanhoeve/papers/chapter.pdf)
[Quimper et al., CP 2004, section 3.3](https://cs.uwaterloo.ca/~vanbeek/Publications/cp04b.pdf)

Incrementality does not make support filtering disappear. Updated residual
reachability/SCC information still has to reflect the new graph. Nor is
filtered-mask monotonicity unconditional: it applies to the same stable card
in the same epistemic frame when evidence only strengthens. Adding/removing
cards, changing the modeled owner, creating/removing observer variants, or
changing the frame definition requires an explicit lifecycle rule.

For HSM, caching only the masks may shrink graph density but still leaves the
flow calculation. Caching one matching per live grounding frame enables actual
repair, but adds persistent state proportional to
`games * variants * modeled owners * C`. Whether that state traffic wins over
re-solving a graph with at most ten left vertices is an accelerator benchmark
question, not something asymptotic complexity decides.

## 5. What “parallel” can mean

There are two separate axes.

### 5.1 Across independent frames

Different games, observer variants, modeled owners, and candidate actions are
independent once their inputs are fixed. They can be vectorized/batched. This
is the high-value parallelism for thousands of tiny matching instances.

JAX documents `vmap` as a transformation that pushes a batch axis into
primitive operations. In the repository's pinned JAX 0.4.33,
`lax.map(..., batch_size=k)` with positive `k` executes sequential chunks that
use `vmap` internally, while zero is invalid. Use explicit `jax.vmap` to
express the full batch. Chunked `lax.map` therefore does not assert that every
flattened HSM frame is resident and executing at once.
[JAX `vmap` documentation](https://docs.jax.dev/en/latest/automatic-vectorization.html)
[JAX `lax.map` documentation](https://docs.jax.dev/en/latest/_autosummary/jax.lax.map.html)

An augmenting-path loop inside one tiny frame does not prevent different
frames from executing that loop concurrently. Accelerator lanes may advance
in lockstep or be masked when their local work finishes; that is still
parallel across games, even though each individual matching has dependent
rounds.

### 5.2 Inside one graph

Exact matching is parallelizable in the formal sense, but the theoretically
parallel algorithms do not imply the lowest latency or memory for a tiny graph:

- Mulmuley, U. Vazirani, and V. Vazirani reduce matching to integer matrix
  inversion and obtain a randomized `RNC^2` algorithm. It has polylogarithmic
  parallel depth with polynomially many processors, but it is algebraic,
  randomized, and materially denser than a ten-card augmenting kernel.
  [Mulmuley, Vazirani, and Vazirani, 1987](https://doi.org/10.1145/28395.383347)
- Schieber and Moran give CRCW-PRAM maximum-bipartite-matching algorithms,
  including `O(n log n)` time using `m` processors. This is a PRAM complexity
  result, not evidence of a low-memory GPU kernel at HSM scale.
  [Schieber and Moran, 1989](https://doi.org/10.1016/0743-7315(89)90040-3)
- Modern GPU maximum matching remains iterative. ECL-MM uses a deterministic
  maximal initial matching followed by parallel, level-synchronous,
  bidirectional BFS augmenting searches; its authors report leading results on
  their tested large graphs.
  [Akathoott and Burtscher, IPDPS 2025](https://userweb.cs.txstate.edu/~burtscher/research/ECL-MM/)
- An earlier exact GPU implementation uses parallel push-relabel for maximum
  cardinality bipartite matching. It is atomic- and lock-free, but still
  iterates push/relabel work to convergence.
  [Deveci et al., ICPP 2013](https://hal.science/hal-00923464)

The closest empirical work to this task is GPU AllDifferent GAC propagation.
Tardivo et al. parallelize the filtering stages, but report that their
GPU push-relabel maximum-matching attempt did not scale and was slower than
CPU incremental matching. Their GPU SCC implementation targets dense graphs
with hundreds or thousands of nodes using tiled Warshall; the paper explicitly
identifies limited useful parallel work and CPU/GPU transfer overhead as
constraints, and suggests offloading multiple constraints together for small
and medium instances.
[Tardivo et al., 2023](https://doi.org/10.1093/logcom/exad033)

That result does not prove a CPU matcher is best for HSM: HSM already has many
instances resident in a larger JAX computation, so host/device transfer need
not occur per instance. It does support the design principle of exploiting
**inter-instance batch parallelism** while keeping the per-instance exact
kernel compact.

## 6. Mapping to the present HSM code

The current code's grounding cardinality is easy to misread. Standard Hanabi
still has five cards per hand for two/three players and four cards per hand for
four/five players. The exact grounding frame in
`src/obl/obl_train/conventions/h_group/authority.py` can concatenate:

- the outer observer's hidden hand; and
- the modeled owner's hidden hand when that owner differs from the observer.

Therefore the matching kernel in
`src/obl/obl_train/conventions/h_group/copy_grounding.py` receives at most
`2 * hand_size`: ten hidden card variables for two/three-player topology and
eight for four/five-player topology. “Eight/ten hidden cards” describes one
joint epistemic frame, not one player's hand.

The present exact path:

- stores capacities on the 25 aggregate identities;
- constructs a complete assignment with bounded augmenting-path loops;
- derives every supported card-identity edge using alternating reachability;
- vectorizes exact frames in chunks of 128 through
  `lax.map(..., batch_size=128)`; and
- loops over modeled owners in the compiled device program.

The homogeneous shortcut is batch-global: `jnp.all(homogeneous)` chooses one
branch for the entire call. Thus one non-homogeneous frame sends all frames
through the exact branch. In the exact branch, chunks are parallel internally
but chunks and modeled owners are not expressed as one full vectorized axis.
Those facts matter when interpreting “all games run in parallel.”

This source shape is compatible with parallel games plus a small local loop,
but it is not literally a full `vmap` over every flattened grounding frame.

## 7. Practical conclusion for HSM design

There is no source-backed basis for calling one algorithm the “absolute fastest
possible” on the unavailable target GPU. Big-O does not rank these tiny,
fixed-size graphs, and theoretical parallel depth can buy that depth with much
larger work and memory.

A disciplined candidate order is:

1. Preserve exact GCC domain consistency as the semantic contract.
2. Keep aggregate identity capacities; do not clone indistinguishable copies.
3. Find one saturating assignment, then obtain all support from one residual
   reachability/SCC computation; do not solve a new matching independently for
   every card-identity pair.
4. Vectorize independent games/variants/owner frames as far as the target
   device's memory permits.
5. Permit the tiny per-frame matching to use bounded dependent rounds if that
   produces the best measured batch latency and memory.
6. Compare re-solving with carrying a compact matching for incremental repair;
   do not add persistent caches without a measured end-to-end win.
7. Measure warm synchronized latency, compiled temporary/output/alias bytes,
   and peak process/device memory on the actual training hardware before
   selecting the production kernel.

The concise research conclusion is therefore:

> This is batched exact domain-consistency filtering for a capacitated GCC.
> Parallelize the many tiny independent flows; do not require the dependent
> rounds inside each tiny flow to disappear unless target-GPU evidence shows a
> lower-latency, lower-memory exact alternative.
