# Batched capacitated domain grounding design

Status: accepted production design; target-GPU validation remains outstanding.

This note specifies one exact grounding algorithm for the forward H-Group
Semantic Model (HSM). It is deliberately narrower than a general-purpose
constraint solver. Standard Hanabi gives us at most ten hidden card variables,
exactly 25 normalized identities, and identity capacities no larger than
three. The design exploits those fixed limits directly.

The target is one compiled HSM call per synchronized turn over at least 1,024
independent games. Historical transitions remain causally sequential. Within
one boundary, games, observer variants, modeled owners, and candidate actions
are independent axes; grounding is action-independent and must run once before
the action axis is broadcast.

No measurement establishes the desired latency on an unavailable target GPU.
The `<10 ms` whole-batch target remains unresolved until the accelerator and
benchmark coordinate are named.

## 1. Decision

Use a **direct-capacity, bit-packed augmenting matcher followed by contracted
card-graph reachability**.

For every independent grounding frame:

1. Keep the 25 identities grouped and retain their integer capacities. Never
   clone an identity into indistinguishable physical-copy vertices.
2. Find one deterministic matching that assigns every valid hidden card.
3. Contract each matched card/identity pair into a card node.
4. Compute alternating reachability with one small bitset transitive closure.
5. Derive every supported card-identity edge from that one matching and
   closure. Never rematch once per edge.
6. Retain the matching transiently so convention constraints can repair it
   without repeating literal grounding.

Map independent literal `[game, outer_player, modeled_owner]` frames as one
parallel grid, then map their variant-conditioned repairs at fixed width 32. A
bounded dependent augmenting loop is allowed *inside* each tiny frame. No loop
serializes games, and no lane changes the operation graph for the whole batch.

First-version decisions:

- **Persistent incremental grounding cache: no.** Recompute the tiny frame
  from current inputs and retain witnesses only inside the current HSM call.
- **Subset/Hall enumeration: no.** Keep it only as a small test oracle.
- **Expanded-copy matching, Dinic, and Hopcroft--Karp: no for production
  v1.** They remain benchmark references, not coexisting runtime selectors.
- **One authoritative projection: yes.** Runtime rules and profiler rows read
  the same Grounded and concrete note masks.

## 2. Exact contract and static sizes

For one frame, let:

- `N = 2H <= 10` be the allocated card-slot width and `r <= N` its valid count;
- `I = 25` be the identity count;
- `D[c]` be card `c`'s literal 25-bit candidate mask;
- `valid[c]` identify real rather than padded card slots; and
- `cap[i]` be the remaining capacity of identity `i` after public and visible
  cards have been removed.

A complete assignment chooses one identity from `D[c]` for each valid card and
uses identity `i` no more than `cap[i]` times. The required result is:

```text
literal_feasible
grounded[c] = {i | some literal/copy-feasible assignment sets c to i}
```

For one trusted Observer Variant, let `S[c]` restrict `D[c]` by its accepted
meanings, `promised[c]` identify useful promised cards, and `pcap[i] <= 1` be
the remaining useful-promise capacity after visible promised cards. The same
kernel, repaired from the literal witness, returns:

```text
variant_feasible
semantic_support[c] = {i | some complete assignment sets c to i,
                      uses no more than cap[i] physical copies,
                      and uses no more than pcap[i] promised cards}
```

`Grounded` excludes convention promises. Semantic support is their exact joint
marginal, not a probability distribution or independent per-card filtering.
Every accepted meaning within a variant is conjunctive; surviving variants are
a trusted disjunction.

This is generalized arc consistency, also called domain consistency, for the
upper-bound half of a Global Cardinality Constraint (GCC). Equivalently, it is
supported-edge filtering in a capacitated bipartite matching. Régin gives the
flow formulation and residual-support criterion; Quimper et al. give the
corresponding capacitated matching formulation and improved general bounds.
([Régin 1996](https://aaai.org/Papers/AAAI/1996/AAAI96-031.pdf),
[Quimper et al. 2004](https://cs.uwaterloo.ca/~vanbeek/Publications/cp04b.pdf))

The HSM dimensions are:

| Symbol | Meaning | Bound |
| --- | --- | ---: |
| `B` | independent games | `1024` acceptance gate; larger diagnostics |
| `P` | players / modeled owners | `2..5` |
| `H` | cards per hand | `5` for 2/3p; `4` for 4/5p |
| `V_store` | persistent observer-variant rows | always `32` |
| `V` | compiled semantic support execution width | always `32` |
| `N` | allocated O/S card slots | `2H`; padding excluded by `valid` |
| `r` | real variables in a frame | `0..N` |
| `I` | normalized identities | `25` |
| `U` | maximum identity capacity | `3` |
| `G` | semantic partition groups | `5` |

`N` is two hands, not the number of cards in one hand. For outer observer `O`
modeling owner `S`, the relation can contain `O`'s guarded hidden hand and,
when `O != S`, `S`'s owner-knowledge hand. The current construction is in
[`authority.py`](../../src/obl/obl_train/conventions/h_group/authority.py#L170-L209).

The schemas define `I=25`, capacities `[3,2,2,2,1]` per color, persistent
`V_store=32`, and packed `uint32` identity masks in
[`types.py`](../../src/obl/obl_train/conventions/h_group/types.py#L12-L22).

## 3. Condition variants on revealed cards

A selected play or discard conditions each acting observer variant on the
pre-transition semantic support before hand compaction. The real transition supplies
the removed card's revealed identity. The lifecycle applies:

```text
for each accepted play/discard by outer observer O:
    revealed_bit = bit(transition.revealed_identity)
    for every live variant whose outer observer is O:
        oo = pre-transition exact O/O semantic support result for this variant
        if not oo.feasible or oo.semantic_support[removed_slot] excludes revealed_bit:
            delete the variant and remove its fact/route memberships
        else:
            compact its guard and append the draw domain, if a card was drawn
```

The raw guard is insufficient: with `cap(x)=2,cap(y)=1` and
`A={x,y},B={x},C={x}`, raw `A` contains `x`, but only `A=y` is supported.
Revealing `A=x` must delete the variant. Observation removes impossible
variants before compaction; it is not Capacity Overflow and is never
approximated.

## 4. Schedule constraints

The implementation follows these constraints identified by the original
grounding audit:

| Behavior to avoid | Consequence | Production constraint |
| --- | --- | --- |
| Dense `N x I` compatibility and `N x I x N` support broadcasts | Large batch-wide Boolean temporaries | Use packed identity/card words and `O(N+I)` words of frame scratch |
| `lax.map(..., batch_size=128)` over flattened frames | Only 128 frames are vectorized per sequential chunk | Expose one batched compiled frame grid with no explicit chunk loop |
| A `fori_loop` over modeled owners | `P` independent relations are serialized | Add owner to the parallel frame grid |
| `jnp.all(homogeneous)` controls one global branch | One heterogeneous frame sends every frame through exact matching | Make the shortcut frame-local, or run the compact exact core uniformly |
| 25 sequential feasibility solves for required actor identities | Rebuilds a matching 25 times after one was just found | Reuse one witness and repair at most `H` relevant identity queries |
| A batch-global `any` selects width 10 or 32 | Data changes the whole operation graph | Always execute width 32 and mask inactive rows |

`copy_grounding.py` owns the packed matcher and support projection;
`belief_projection.py` owns literal frame construction, promise conditioning,
and witness reuse. Separately, `merge_variants` compares variant pairs across
fact and Route capacity axes and can form a 64 MiB Boolean intermediate at
`B=1024,V=32`.
That is outside capacitated grounding, but it remains a whole-HSM latency and
peak-memory risk that the `<10 ms` benchmark must expose
([`perspective_state.py`](../../src/obl/obl_train/conventions/h_group/perspective_state.py#L296-L376)).

In pinned JAX/JAXlib 0.4.33, a positive `lax.map(batch_size=k)` runs sequential
vmapped chunks and zero is invalid. Use explicit `jax.vmap` for full batching;
the former 128 was a real sequential scheduling choice
([`pyproject.toml`](../../pyproject.toml#L10)).
([JAX `lax.map`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.map.html),
[JAX `vmap`](https://docs.jax.dev/en/latest/automatic-vectorization.html))

Simply applying a full `vmap` to the former dense code was not sufficient. Its
`N x I x N` Boolean support temporary alone is about 250 MiB for the actual
five-player maximum (`B=1024,V=32,P=5,N=8`). The packed rewrite and outer
scheduling change belong together.

The baseline and production work bounds use different primitive operations, so
the comparison must be explicit. In the former dense core, each of up to `N`
augmentations takes up to `N` BFS levels, and each level forms/scans dense
`N x I` Boolean arrays:
`O(N^3 I)` scalar predicates per frame in the worst case. Its support pass adds
`O(N^3 + N^2 I)` predicates. The algorithm below does not merely relabel that
work as parallel. At each BFS level it ORs at most `N` already-packed 25-bit
domain words and scans at most `N` matched cards. It therefore uses
`O(N^3 + I)` 32-bit word operations for the complete matching plus
`O(N^2 + I)` for support. More generally, with word width `w`, the identity
term is `O(N^3 ceil(I/w) + I)`. Here `I=25<=32`, so one word covers all
identities. This is a logical-work and scratch reduction; compiler lowering
and measured target latency still decide whether it is a wall-clock win.

## 5. Packed per-frame representation

Use these local values:

| Value | Representation | Purpose |
| --- | --- | --- |
| `domain[c]` | `uint32[N]` | 25 identity edges per card |
| `valid_cards` | one `uint16` or `uint32` | valid card slots |
| `capacity[i]` | `uint8[I]` | grouped identity capacities |
| `promised[c]` | `bool[N]` | useful-promise load carried by an assignment |
| `promise_capacity[i]` | `uint8[I]` | remaining useful promised cards, at most one |
| `match[c]` | `int8[N]` | identity assigned to each card; `-1` if unmatched |
| `load[i]` | `uint8[I]` | occupied capacity |
| `promise_load[i]` | `uint8[I]` | occupied useful-promise capacity |
| `layer[d]` | `uint16[N+1]` | card frontier at each BFS depth |
| `reach[c]` | `uint16[N]` | reachable contracted card nodes |

Use `uint32` for the card bitsets if the target backend implements 32-bit
integer operations more efficiently than 16-bit operations. That is a lowering
choice, not a semantic alternative.

Identity capacities stay virtual. An official AtCoder editorial describes the
same competitive-programming technique: vertex-capacitated bipartite matching
can be handled without cloning capacity copies, while cloning increases the
edge set.
([AtCoder ARC161 F editorial](https://atcoder.jp/contests/arc161/editorial/6471?lang=en))

All tie-breaking uses the lowest card or identity index. Determinism is useful
for exact parity tests; it does not affect the supported-edge result.
`FIRST(mask)` is total: it returns `(present, index)`, with index zero when the
mask is empty. Every dynamic index/shift uses a clamped value and every update
is gated by `present`; source-language short circuiting is not trusted under
XLA. All branches return the same static `(feasible, uint32[N], int8[N])`
shape. Failure is `(false, zeros, all -1)`; padded `domain`, `layer`, `reach`,
and output rows are zero.

## 6. Per-frame algorithm

### 6.1 Entry point

```text
function GROUND_FRAME(domain[N], valid[N], physical_cap[I],
                      promised[N], promise_cap[I]):
    match[:] = -1
    physical_load[:] = 0
    promise_load[:] = 0

    for root = 0 .. N-1:                  # fixed bound <= 10
        if valid[root] and not AUGMENT(root):
            return feasible=false, support=zeros, witness(all -1)

    support = FILTER_SUPPORTED_EDGES(match, physical_load, promise_load)
    return feasible=true, support, witness(match)
```

Literal Grounded calls use `promised=false` and unconstraining promise
capacities. Semantic-support repair supplies the variant's promised-card flags and
remaining capacity, normally one per identity. The empty padded frame is
feasible. Invalid rows and identities with zero physical capacity are masked
before matching.

### 6.2 Typed grouped-capacity augmentation

The bounded alternating BFS separates incoming promised and unpromised cards.
An identity is a terminal for card `x` exactly when:

```text
physical_load[i] < physical_cap[i]
and promise_load[i] + promised[x] <= promise_cap[i]
```

If `i` is occupied, card `x` may displace matched card `y` only when:

```text
promise_load[i] - promised[y] + promised[x] <= promise_cap[i]
```

Physical load is conserved by an internal displacement, while the promise load
may change with the card type. Path reversal therefore updates both loads at
each fixed-bound step. This is the only addition to the ordinary grouped-
capacity augmenting matcher; it avoids cloning either physical or promise
slots.

All tie-breaking selects the lowest card or identity. JAX expresses traversal
and reversal as fixed-trip masked loops, with total clamped indexing. No Python
loop or input-dependent iteration count changes the compiled graph.

### 6.3 All supported edges from one matching

The support pass contracts matched card/identity pairs and computes bitset
reachability over at most ten card nodes. Its residual edges use the same typed
replacement predicate as augmentation. A card can terminate a path only at an
identity with both the required physical and promise capacity. An original
edge is supported exactly when it is:

- already matched;
- able to terminate directly; or
- able to displace an owner that reaches a terminal or closes an alternating
  cycle.

Thus every returned Grounded or semantic support edge has a complete joint witness.
One matching and one closure produce every marginal; the HSM neither rematches
per edge nor materializes card-to-card correlations. This is the
capacity-compressed residual filtering characterized by Régin and Quimper.
([Régin 1996](https://aaai.org/Papers/AAAI/1996/AAAI96-031.pdf),
[Quimper et al. 2004](https://cs.uwaterloo.ca/~vanbeek/Publications/cp04b.pdf))

## 7. Reuse transient witnesses inside one HSM call

### 7.1 One deletion-repair primitive

Every reuse site calls one total, fixed-shape helper. It never carries stale
occupancy through a restriction:

```text
function REPAIR_AFTER_DOMAIN_DELETIONS(
    domain, valid, physical_cap, promised, promise_cap,
    base_feasible, base_match, max_repairs):

    edge_survives[c] = valid[c] and base_match[c] >= 0 and
        domain[c] contains ID_BIT(CLAMP_ID(base_match[c]))
    match[c] = base_match[c] if edge_survives[c] else -1
    rebuild physical_load and promise_load from retained edges
    unmatched = PACK_CARDS(valid[c] and match[c] < 0)
    failed = not base_feasible

    for repair = 0 .. max_repairs-1:                            # static bound
        present, root = FIRST(unmatched)
        found = AUGMENT_MASKED(present and not failed, root, domain,
                               physical_cap, promised, promise_cap,
                               match, physical_load, promise_load)
        failed |= present and not found
        if present and found: unmatched &= ~CARD_BIT(root)

    feasible = not failed and unmatched == 0
    return feasible, match if feasible else all -1
```

`FIRST`, shifts, gathers, updates, and branch outputs obey section 5's static
safety contract. Rebuilding both loads prevents retained matches from carrying
stale promise occupancy.

### 7.2 Reuse the semantic support actor frame

Good Touch analysis reuses safe frame `(outer, actor)` after the joint promise
projection. When `outer != actor`, it permutes outer-first/actor-second into
actor-first/outer-second by Stable Card ID; when equal, it does not swap.
Transient subject, observer, and clue-recipient witnesses carry the same
physical and promise capacities as their semantic support domains. No second base
grounding pass is required.

### 7.3 Eliminate the 25 required-identity rematches

The Good Touch context asks, for every identity `q`:

> If `q` is removed from every gotten actor card, is the complete relation
> infeasible?

If yes, at least one gotten card must be `q`. This group-necessity question is
not derivable from per-card grounded masks alone. For example, two gotten cards
both with `{q,r}` and unit capacities for `q` and `r` require the group to use
both identities even though neither individual edge is mandatory.

Reuse the semantic actor-frame matching instead:

```text
function REQUIRED_GOTTEN_IDENTITIES(
    domain, valid, physical_cap, promised, promise_cap,
    base_feasible, base_match, gotten_cards):

    query[0:H] = DISTINCT_IN_CARD_ORDER(
        base_match[c] for gotten actor cards c)

    for each valid query identity q in parallel:
        restricted = domain with q removed from every gotten card
        feasible, _ = REPAIR_AFTER_DOMAIN_DELETIONS(
            restricted, valid, physical_cap, promised, promise_cap,
            base_feasible, base_match, U)
        lane_required = ID_BIT(q) if not feasible else 0

    required = OR_REDUCE(lane_required across query lanes)
    return required if base_feasible else 0
```

Why only `H` queries are possible: if base matching `M` assigns no gotten card
to `q`, `M` itself is already a witness that the gotten group avoids `q`.
Only identities used by `M` on gotten cards need testing. After deduplication,
the total number of removed matched edges across every query is no greater
than the number of gotten cards, `H <= 5`.

For a candidate `q`, removing every currently matched gotten-to-`q` edge leaves
a valid partial matching of the *restricted* graph. The restricted graph has a
complete matching iff standard augmenting repair restores all unmatched cards.
This follows from the symmetric-difference/augmenting-path theorem. Quimper
section 4.1 gives an analogous construction that removes every edge incident
to one value; section 3.3 supports repair after arbitrary edge deletion. The
gotten-only reduction here follows the witness argument above.
([Quimper et al. 2004, sections 3.3 and 4.1](https://cs.uwaterloo.ca/~vanbeek/Publications/cp04b.pdf))

Critical details:

- Remove `q` from **all** gotten card domains, not only from the cards matched
  to `q`; repair must not move `q` to a different gotten card.
- Keep non-gotten-to-`q` edges. A valid repair may assign `q` to a non-gotten
  card.
- The base witness must describe exactly the same actor semantic frame and
  capacity vector. A matching found before a different semantic restriction
  is not interchangeable.
- Gate the result on base feasibility and mask padded/not-gotten slots.
- A single residual closure is insufficient when two or three removed edges
  compete for repair paths. Matching repair is the exact compact operation.

### 7.4 Literal-first clue update

For the recipient-as-outer variant whose hidden guard is being split, clue
observation must precede conventional focus meaning. Other outer observers do
not rewrite their own guard and continue through the established trust rule:

```text
literal[c] = oo_semantic_support[c] & (clue_mask if touched[c] else ~clue_mask)
literal_ok, literal_match = REPAIR_AFTER_DOMAIN_DELETIONS(
    literal, oo_valid, oo_capacity, oo_feasible, oo_match, H)
if not literal_ok:
    delete this contradicted variant                         # not overflow
else:
    for semantic group g = 0 .. G-1 in parallel:
        child = literal; child[focus] &= group_mask[g]
        group_ok[g], group_match[g] = REPAIR_AFTER_DOMAIN_DELETIONS(
            child, oo_valid, oo_capacity, true, literal_match, 1)
    if any group_ok: allocate only feasible children with their meanings
    else: retain the literal-conditioned parent with no conventional meaning
```

The literal touches or excludes the clue attribute on *every* recipient card;
only afterward does a group restrict the one focus slot, so each group breaks
at most one matched edge. If `cap(a)=2`, `cap(b)=cap(c)=cap(d)=1`, clue class
is `{a,b}`, focus is `{a,b}`, and two other touched cards are `{a,c}` and
`{a,d}`, pre-literal group `a` looks feasible as `(a,c,d)` but literal group
`a` requires `(a,a,a)` and is impossible; group `b` permits `(b,a,a)`.
Allocating the false child can cause spurious Capacity Overflow. Literal-only
retention when no meaning survives is required by
[ADR 0028](../adr/0028-clue-giver-follow-trusts-conventional-meaning.md).

## 8. Batched safe-view and action integration

### 8.1 Frame construction and schedule

`belief_projection.py` owns one whole-array pipeline:

```text
function PROJECT_BELIEFS(state, authority, subject):
    public_capacity[B,I] = PUBLIC_REMAINING_COPIES(authority)
    physical_counts[B,P,I] = VISIBLE_PHYSICAL_COUNTS(authority)

    for every distinct (game b, outer player o, modeled owner s) in parallel:
        outer_cards = hand_card_ids[b,o]
        owner_cards = hand_card_ids[b,s]
        literal_domains[b,o,s] = outer and owner literal self-knowledge
        physical_cap[b,o,s] = public_capacity[b]
            - visible physical cards outside o and s

    grounded, literal_witness = GROUND(literal_domains, physical_cap)

    for every fixed-width variant v and owner s in parallel:
        base = literal_witness[b, variant_outer[b,v], s]
        semantic_domains = grounded restricted by every accepted meaning in v
        promise_cap = one - exact promised cards visible outside the frame
        semantic_support[b,v,s] = REPAIR(base, semantic_domains, promise_cap)

    compile card notes from grounded, semantic_support, and the same promises
    retain only subject, observer, and recipient witnesses for current rules
    return one safe projection
```

This is observer-relative, not an omniscient projection. In frame `(O,S)`, both
`O`'s hidden hand and, when distinct, `S`'s owner-knowledge hand remain joint
variables. Grounded is computed once per distinct literal frame rather than
once per semantic variant. Semantic support then adds the variant guard, accepted
meaning masks, public Trash exclusions for promised cards, and the useful-
promise capacity.

Independent games and frames have no program-order dependency. A finite device
may schedule them in waves; “parallel across games” does not claim literal
simultaneous execution.

On an NVIDIA target, the first custom-kernel mapping to benchmark is one warp
per frame: up to ten card lanes perform frontier reductions, the initial 25
capacity predicates also fit one warp, and all control decisions can be
warp-uniform. Identity frontiers thereafter remain one packed word rather than
25 persistent lanes. One thread per frame is the essential comparison because
these graphs are tiny and it may deliver better occupancy with fewer shuffle
operations. This is a lowering decision for the same algorithm.
NVIDIA documents grids as independent work items scheduled over finite SMs and
warps as the execution unit whose divergence affects utilization.
([CUDA programming model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html))

The portable implementation uses JAX transforms over the packed kernel. If HLO
shows batch-wide dense temporaries or spills on the named target, a custom
lowering may preserve this algorithm; it must not introduce a second semantic
engine.

### 8.2 No action multiplier

Belief projection and the Good Touch context are boundary facts. Calculate them
once before the action axis, then broadcast compact results when clue/action rules
form `[B,A,V,...]`. The current classifier already begins in that order at
[`machine.py`](../../src/obl/obl_train/conventions/h_group/machine.py#L410-L476).

At Boundary Catalogue Inspection, all legal candidate actions at the selected
boundary remain parallel. A prefix such as `28,7,9,4` remains four causally
ordered calls carrying `HSMState`; the selected-step executable should be
compiled once and reused for all four. Prefix actions cannot be evaluated as
independent alternatives.

### 8.3 Variant width

The grounding kernel contains neither batch-global predicate:

- no `all(frames are homogeneous)` branch; and
- no `any(game needs variants 10..31)` branch.

Persistent state and execution both use `V=32`. Inactive rows are masked, but
portable XLA masking need not save their work. The former 10/32 dispatch is not
a supported optimization. Fixed width guarantees the same operation graph for
equal topology and shapes, not equal device wall-clock duration.

## 9. Runtime and profiler use exactly the same masks

There is no profiler-only belief computation. `Grounded` is the literal/copy
support above; semantic support is the exact joint convention-conditioned support
consumed by runtime semantics.

For the agreed dynamic note projection:

```text
public_trash[v,c] = grounded[v,c] & current_trash_identity_mask[v]
good_touch[v,c] = semantic_support[v,c] & stored_good_touch_support[v,c]
convention_trash[v,c] = eligible_promise[v,c]
                        & ~semantic_support[v,c]
                        & ~public_trash[v,c]
```

Every note is first computed per active subject-observer variant. The profiler
unions positive meanings because one trusted alternative is a witness. It
intersects convention Trash because an identity is established as
Trash only when every surviving trusted variant excludes it. Public/literal
Trash remains independent. Exclusion by a focus card's own Play mask does not
make its alternative Grounded identities Trash.

The profiler renders only nonempty rows from these core-owned masks:

```text
Grounded
Good Touch
Play
Prompt
Finesse
5 Save
2 Save
Critical Save
Trash
```

Grounded appears for every valid card; other empty rows may be
omitted. Play includes ready and delayed routes under one label. The physical
card identity in parentheses remains a host-side truth overlay and never
enters grounding or classification. Boundary output is
`hsm-profiler-boundary-v6`; no legacy alias is retained.

## 10. Complexity

Let `F = B*V*P` be the semantic support frame count. Literal Grounded work has only
`B*P*P` distinct frames.

For one frame, matching is `O(N^3+I)` packed-word work, support is
`O(N^2+I)`, and scratch is `O(N+I)` words. There are `N` augmentations, each
with at most `N` levels scanning `N` card words. For word width `w`, the
general matching bound is `O(N^3 ceil(I/w)+I)`; Hanabi has `I=25<=32`.

With unlimited processors, per-frame dependency span is
`O(N^2 log N+log I)`. Across safe views, total work is
`O(F(N^3+I))`; there is no `A` multiplier before action broadcasting. This
span is not a finite-GPU makespan bound—occupancy, waves, fusion, and memory
traffic are measured on the target.

Only actor meanings can break the selected safe witness. With at most `H`
repairs plus load/spare setup and support filtering, actor-context work is
`O(BV(HN^2+I))` and transient storage is `O(BV(N+I))` words.

For required identities, let `Q<=H` and let `k_q<=cap[q]<=3` be removed base
edges. Query lanes are parallel, but their total work is:

```text
per frame = O(Q(N+I) + sum_q(k_q N^2)), where sum_q k_q <= H
batch     = O(BV * (Q(N+I) + sum_q(k_q N^2)))
storage   = O(BVQ(N+I)) transient words if every lane materializes
```

Literal clue repair and focus groups form two dependent stages. If `k_l<=H`
base edges fail the literal and each of `G<=5` groups breaks at most one edge:

```text
per frame = O((G+1)(N+I) + (k_l+G)N^2)
batch     = O(BV * ((G+1)(N+I) + (k_l+G)N^2))
storage   = O(BV(G+1)(N+I)) transient words if materialized
```

The `G` group lanes are parallel only after literal repair. Their
unlimited-processor span is one literal repair followed by one group repair;
finite-device makespan remains a benchmark result.

## 11. Logical memory estimates

For five players, `H=4`, `N=8`, and fixed `V=32`:

```text
literal frames   = 1024 * 5 * 5  = 25,600
semantic support frames = 1024 * 32 * 5 = 163,840
```

This illustrative source-level ledger assumes all listed values coexist; it is
not a compiler peak-memory prediction:

| Per-frame field (`N=8,I=25`) | Packed bytes | 32-bit-promoted bytes |
| --- | ---: | ---: |
| domains + grounded output | 64 | 64 |
| physical/promise capacities + rebuilt loads | 100 | 400 |
| promised-card flags | 8 | 32 |
| match | 8 | 32 |
| BFS layers + reach rows | 68 | 68 |
| valid/feasible/control allowance | 40 | 64 |
| **Assumed total** | **288** | **660** |

| Shape | Packed logical total if every frame scratch materializes |
| --- | ---: |
| Grounded `B=1024,P=5,P=5,N=8` | about 7.0 MiB |
| semantic support `B=1024,V=32,P=5,N=8` | about 45.0 MiB |

The corresponding 32-bit-promoted logical totals are about 16.1 MiB and
103.1 MiB. These stages need not retain all scratch simultaneously. Each
variant-gathered Grounded or semantic support owner-hand output `[B,V,P,H]` is 2.50
MiB.

These are logical payload calculations, not XLA or CUDA peak-memory claims. A
custom frame kernel keeps scratch in registers/shared/local storage only for
resident work items; multiplying register state by all logical frames
overstates simultaneous device residence. Conversely, pure XLA may create
extra buffers or spill, so its compiler buffer assignment and measured peak
remain authoritative.

The first version adds **zero bytes to persistent `HSMState`**. The existing
five-player state is 5,013 bytes per game, about 4.90 MiB for 1,024 games
(5.13 MB decimal). A matching cache `[B,V,P,N]` alone would add about 1.25 MiB
at the maximum five-player shape before lifecycle metadata; cached grounded
domains would add more and duplicate current projections.

Within a call, the gathered subject and O/O `int8` matches total at most
0.50 MiB at `B=1024,V=32,N=8`. If XLA materializes all owner witnesses before
the gathers fuse, their 1.25 MiB is already represented by the per-frame
logical accounting above.

Required-query domains/capacities are shared and do not acquire `P`. These
source-level figures omit compiler temporaries; measured allocation on the
named target is authoritative.

## 12. Why no persistent incremental cache in v1

For the same Stable Card IDs in the same outer/owner/variant lineage,
previously filtered domains can be a sound starting restriction as evidence
accumulates. Matching literature also supports repairing a retained matching
after edge deletion.
([Quimper et al. 2004, section 3.3](https://cs.uwaterloo.ca/~vanbeek/Publications/cp04b.pdf))

That does not make a cache free or universally reusable:

- cards leave and are drawn;
- hand slots compact and must be tracked by Stable Card ID;
- the acting outer observer changes;
- variants split, merge, and are deleted;
- owner/subject frames have different visible-copy capacities; and
- reset lanes replace the relation completely.

Caching only grounded masks does not remove the need to update a matching and
support closure. Caching matchings adds lineage logic and memory traffic to a
problem with at most ten cards. Until the packed from-scratch kernel is measured
on the target GPU, that complexity violates the requested Occam-style design.

Decision: retain witnesses only within a turn. Reconsider persistence only if
target profiling identifies grounding as the largest contributor and a cache
prototype improves both latency and peak memory without changing any mask.

## 13. Rejected alternatives

| Alternative | Why it is not the v1 production algorithm |
| --- | --- |
| Clone every physical copy + Kuhn/Hopcroft--Karp | Exact and familiar, but duplicates vertices/edges for indistinguishable copies and increases memory traffic. |
| Aggregate Dinic or generalized Hopcroft--Karp | Better large-graph asymptotics but more structures for `N<=10`; keep as a benchmark reference. |
| Full Régin flow network + generic SCC | Exact, but retains `N+I+2` nodes and heavier graph structures when the matched network can be contracted to `N` card nodes. |
| Hall/subset enumeration | Exact and parallel-looking, but needs up to 1,024 subsets per frame; batched materialization conflicts with low memory. Useful as an independent oracle only. |
| Force each card-identity edge and rematch | Up to `N*I` full matchings per frame; the residual support pass already answers all edges at once. |
| Twenty-five full required-identity rematches | Exact but redundant; witness-filtered repair reduces the candidate count to `H` and the total broken base edges to at most `H`. |
| Persistent worlds or card-to-card matrix | Duplicates compact variant, capacity, and Route constraints while increasing state traffic. |
| Large-graph GPU matching (push-relabel, global BFS) | Targets another scale; synchronization, atomics, and load balancing may outweigh useful work here. |
| Determinant/NC/PRAM matching | Low theoretical depth uses much greater work, memory, and complexity; no reviewed evidence favors it here. |
| Persist prior grounded masks/matchings immediately | Possible future optimization, but adds state traffic and difficult card/variant lineage before a measured need exists. |

The GPU AllDifferent literature itself reports that GPU matching was not the
winning component in its setting and emphasizes batching constraints, while
modern large-graph GPU matchers remain iterative. Those results do not choose
the HSM kernel, but they argue against importing a large-graph design without
measurement.
([Tardivo et al. 2023](https://doi.org/10.1093/logcom/exad033),
[ECL-MM](https://userweb.cs.txstate.edu/~burtscher/research/ECL-MM/))

Reviewed contest material likewise uses capacity-aware matching plus SCC/DM;
none provided a more specialized exact algorithm for this batched tiny case.
([AtCoder ARC161 F](https://atcoder.jp/contests/arc161/editorial/6471?lang=en),
[OCPC Summer Potluck slides hosted on Codeforces Gym](https://codeforces.com/gym/105698/attachments/download/29920/day-5-potluck-slides.pdf))

## 14. Implementation invariants

- `belief_projection.py` is the single seam between authority-safe literal
  knowledge and runtime/profiler semantics.
- Literal Grounded frames are solved once and repaired for semantic support; candidate
  actions do not multiply that work.
- Physical and useful-promise capacities are checked by one matching kernel.
- Width 32 and every inner traversal bound are static JAX shapes.
- Matching witnesses, Grounded, semantic support, and correlations remain transient.
- There is no runtime algorithm switch, duplicate profiler solve, persistent
  cache, possible-world enumeration, or legacy schema branch.

## 15. Test plan

Tests must compare semantics, not only aggregate Follow/Violation masks.

Per-frame exactness:

- exhaustive small-domain comparison against assignment enumeration;
- random `N<=10,I<=25,cap<=3` comparison against a trusted max-flow or brute
  oracle at tractable sizes;
- Hall-blocked edges, slack paths, cycles, multiple owners, zero capacities,
  infeasible frames, and an empty/padded frame that is feasible with zero rows;
- homogeneous shortcut parity with the exact path; and
- deterministic witnesses, static branch shapes, and total sentinel handling.

Witness repair:

- required identity with one, two, and three removed gotten matches;
- the correlated `{q,r}/{q,r}` counterexample;
- a repair moving `q` to a non-gotten card and stale-load case
  `A=a,B=b -> A={b},B={a,b}`;
- every required mask compared with the former 25-query definition or brute
  assignment enumeration;
- literal-first clue parity, including the `{a,b}/{a,c}/{a,d}` capacity-two
  counterexample and literal-only retention when no focus group survives.

Batch/safe-view behavior:

- mixed homogeneous and heterogeneous frames in one batch;
- one hard game cannot alter another game's masks or selected internal path;
- parity over `[B,V,P]` against independently invoked frames;
- fixed `V=32` parity when only a prefix of rows is live;
- hidden-physical-identity metamorphic tests preserving observer-visible
  information;
- actor/outer/owner combinations for all two- through five-player topologies;
- no multiplication of grounding work by candidate action count.

Lifecycle and notes:

- raw-present but unsupported reveal `A={x,y},B={x},C={x}` deletes its variant;
- surviving variants, Good Touch facts, and Routes retain exact membership;
- draw/reset/terminal transitions invalidate the right transient relation;
- profiler Grounded and meaning masks equal runtime projection bit-for-bit;
- positive meanings are existential and convention Trash is definite across
  surviving variants;
- one useful promised card per identity, including cross-hand duplicate cases;
- own-focus exclusions are not Trash, while exclusions imposed by another
  promised card are Trash.

Per repository policy, run at most one explicitly relevant H-Group test file
per pytest process. This design task does not authorize or execute tests.

## 16. Target-GPU benchmark and acceptance criteria

No executable performance gate exists until this manifest is frozen:

| Gate coordinate | Required value |
| --- | --- |
| GPU model, VRAM, power mode | **UNRESOLVED** |
| driver, CUDA/backend, XLA flags | **UNRESOLVED** |
| JAX/JAXlib | `0.4.33` current pin; confirm on target |
| synchronized game batch | exactly `B=1024` |
| latency statistic for `<10 ms` | **UNRESOLVED percentile** |
| warm-ups / measured samples | **UNRESOLVED** |
| peak-device-memory ceiling | **UNRESOLVED MiB or baseline percentage** |

Larger batches are scaling diagnostics, not the gate. CPU laptop results are
diagnostic only. Once the coordinate is named:

1. Compile once; report compilation separately and keep inputs/outputs resident.
2. Time only the synchronized whole-batch `step_selected` HSM call, excluding
   JAXMARL, transfers, prefix replay, host projection, and rendering.
3. Cover every topology at fixed `V=32`, mixed/dense/sparse/Hall/literal/group
   cases, and equal-shaped early/mid/late boundaries; synchronize each sample.
4. Report p50/p95/p99/max, peak bytes, compiler buffer assignment, registers,
   spills, and dispatches. Gate `<10 ms` at the selected percentile and the
   frozen memory ceiling simultaneously, never by per-game averaging.
5. Require exact parity, no new overflow/privacy failure, and one HSM call per
   turn. Compare current, packed JAX, and only if needed the same custom kernel.

The full-action Boundary Catalogue is a separately compiled, non-training
benchmark. No threshold above becomes automated while any manifest field is
unresolved.

## 17. Research boundary

The search covered the current HSM implementation, Régin-style GCC filtering,
improved/dynamic GCC matching, allowed-edge and Dulmage--Mendelsohn methods,
official competitive-programming treatments of vertex-capacitated matching,
bitset AllDifferent propagation, JAX mapping semantics, and GPU matching/
AllDifferent work. It did not find a published algorithm tailored exactly to
`B>=1024` independent capacitated graphs with `N<=10` and all-edge support.

Accordingly, the packed contraction is a reasoned synthesis for these fixed
dimensions. Its correctness is guarded by oracle parity; its performance
ranking remains an empirical target-GPU question.
