# Batched capacitated domain grounding design

Status: proposed production design; implementation requires oracle parity and
target-GPU validation.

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

No measurement establishes a fastest implementation on the unavailable target
GPU. This is a compact exact candidate synthesized from the reviewed matching,
constraint-programming, contest, JAX, and GPU material. The `<20 ms`
whole-batch target remains unresolved until the benchmark coordinate is named.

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
6. Retain the matching transiently when a downstream exact query can repair it
   after domain deletion.

Map all independent `[game, observer_variant, modeled_owner]` frames as one
parallel grid. A bounded dependent augmenting loop is allowed *inside* each
tiny frame. No loop serializes games, and no one heterogeneous frame selects
the exact path for the entire batch.

First-version decisions:

- **Persistent incremental grounding cache: no.** Recompute the tiny frame
  from current inputs and retain witnesses only inside the current HSM call.
- **Subset/Hall enumeration: no.** Keep it only as a small test oracle.
- **Expanded-copy matching, Dinic, and Hopcroft--Karp: no for production
  v1.** They remain benchmark references, not coexisting runtime selectors.
- **One authoritative projection: yes.** Runtime rules and profiler rows read
  the same grounded and note masks.

## 2. Exact contract and static sizes

For one frame, let:

- `N = 2H <= 10` be the allocated card-slot width and `r <= N` its valid count;
- `I = 25` be the identity count;
- `D[c]` be card `c`'s 25-bit candidate mask;
- `valid[c]` identify real rather than padded card slots; and
- `cap[i]` be the remaining capacity of identity `i` after public and visible
  cards have been removed.

A complete assignment chooses one identity from `D[c]` for each valid card and
uses identity `i` no more than `cap[i]` times. The required result is:

```text
feasible
grounded[c] = {i | some complete assignment sets card c to identity i}
```

`grounded[c]` is an observer-relative set of possibilities, not a probability
distribution and not an omniscient physical-card lookup.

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
| `V` | compiled grounding execution width | `10` fast graph or `32` maximum |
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

## 3. Correctness prerequisite: condition variants on revealed cards

This optimization must not begin by treating the current state as a trusted
incremental witness. The audit found a missing lifecycle condition that must
be fixed and tested first.

The real transition already contains the removed card's revealed identity
([`authority.py`](../../src/obl/obl_train/conventions/h_group/authority.py#L490-L541)).
However, `advance_variant_hands` compacts an acting outer observer's guard
without conditioning it on the revealed identity
([`perspective_state.py`](../../src/obl/obl_train/conventions/h_group/perspective_state.py#L379-L410)).
The registry then restricts and merges the already-compacted guards
([`machine.py`](../../src/obl/obl_train/conventions/h_group/machine.py#L752-L780)).
Once the slot has been removed, the contradiction cannot be recovered.

Required prerequisite behavior:

```text
for each accepted play/discard by outer observer O:
    revealed_bit = bit(transition.revealed_identity)
    for every live variant whose outer observer is O:
        oo = pre-transition exact O/O grounded result for this variant
        if not oo.feasible or oo.grounded[removed_slot] excludes revealed_bit:
            delete the variant and remove its fact/route memberships
        else:
            compact its guard and append the draw domain, if a card was drawn
```

The raw guard is insufficient: with `cap(x)=2,cap(y)=1` and
`A={x,y},B={x},C={x}`, raw `A` contains `x`, but only `A=y` is supported.
Revealing `A=x` must delete the variant. Observation removes impossible
variants before compaction; it is not Capacity Overflow and is never
approximated.

## 4. Why the current schedule must change

The present kernel is exact in its intended contract, but its layout is hostile
to the target batch:

| Current behavior | Consequence | Required change |
| --- | --- | --- |
| Dense `N x I` compatibility and `N x I x N` support broadcasts | Large batch-wide Boolean temporaries | Use packed identity/card words and `O(N+I)` words of frame scratch |
| `lax.map(..., batch_size=128)` over flattened frames | Only 128 frames are vectorized per sequential chunk | Expose one batched compiled frame grid with no explicit chunk loop |
| A `fori_loop` over modeled owners | `P` independent relations are serialized | Add owner to the parallel frame grid |
| `jnp.all(homogeneous)` controls one global branch | One heterogeneous frame sends every frame through exact matching | Make the shortcut frame-local, or run the compact exact core uniformly |
| 25 sequential feasibility solves for required actor identities | Rebuilds a matching 25 times after one was just found | Reuse one witness and repair at most `H` relevant identity queries |
| A batch-global `any` selects width 10 or 32 | One high-variant game widens the whole HSM batch | Do not use that predicate inside grounding; schedule live frames independently |

The dense matcher and support projection are in
[`copy_grounding.py`](../../src/obl/obl_train/conventions/h_group/copy_grounding.py#L41-L212).
The chunk and batch-global homogeneous branch are at
[`copy_grounding.py`](../../src/obl/obl_train/conventions/h_group/copy_grounding.py#L252-L302).
The modeled-owner loop is at
[`authority.py`](../../src/obl/obl_train/conventions/h_group/authority.py#L212-L307).
The 25-query loop is at
[`good_touch_semantics.py`](../../src/obl/obl_train/conventions/h_group/good_touch_semantics.py#L227-L290).
The whole-HSM 10/32 dispatch is at
[`machine.py`](../../src/obl/obl_train/conventions/h_group/machine.py#L898-L926).
Separately, `merge_variants` compares variant pairs across fact and route
capacity axes and can form a 64 MiB Boolean intermediate at `B=1024,V=32`.
That is outside capacitated grounding, but it remains a whole-HSM latency and
peak-memory risk that the `<20 ms` benchmark must expose
([`perspective_state.py`](../../src/obl/obl_train/conventions/h_group/perspective_state.py#L296-L376)).

In pinned JAX/JAXlib 0.4.33, a positive `lax.map(batch_size=k)` runs sequential
vmapped chunks and zero is invalid. Use explicit `jax.vmap` for full batching;
the current 128 is a real sequential scheduling choice
([`pyproject.toml`](../../pyproject.toml#L10)).
([JAX `lax.map`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.map.html),
[JAX `vmap`](https://docs.jax.dev/en/latest/automatic-vectorization.html))

Simply applying a full `vmap` to the current dense code is not the fix. Its
`N x I x N` Boolean support temporary alone is about 250 MiB for the actual
five-player maximum (`B=1024,V=32,P=5,N=8`). The packed rewrite and outer
scheduling change belong together.

The current and proposed work bounds use different primitive operations, so
the comparison must be explicit. Today, each of up to `N` augmentations takes
up to `N` BFS levels, and each level forms/scans dense `N x I` Boolean arrays:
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
| `match[c]` | `int8[N]` | identity assigned to each card; `-1` if unmatched |
| `load[i]` | `uint8[I]` | occupied capacity |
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
function GROUND_FRAME(domain[N], valid[N], capacity[I]):
    grounded[:] = 0; match[:] = -1; layer[:] = 0; reach[:] = 0
    positive = PACK_IDENTITIES(capacity[i] > 0)
    valid_cards = PACK_CARDS(valid[c])

    for each card c in parallel:
        domain[c] = domain[c] & positive if valid[c] else 0

    if valid_cards == 0:
        return feasible=true, grounded, witness(match)
    if any valid card has domain 0:
        return feasible=false, grounded, witness(match)

    if all valid cards have the same domain:
        return HOMOGENEOUS_FRAME(domain, valid_cards, capacity)

    load[:] = 0
    spare_identities = positive

    for root = 0 .. N-1:                  # fixed bound <= 10
        if card root is valid:
            if not AUGMENT(
                root, domain, capacity, match, load, spare_identities):
                return feasible=false, grounded=zeros, witness(all -1)

    grounded = FILTER_SUPPORTED_EDGES(
        domain, capacity, match, load, valid_cards)
    return feasible=true, grounded, witness(match)
```

The homogeneous shortcut is exact: if all `r` cards share domain `D`, the
frame is feasible iff the total capacity in `D` is at least `r`; conditional
on feasibility, any identity in `D` with positive capacity can be assigned to
any chosen card. Construct a witness by greedily consuming the lowest available
identity capacity.

The shortcut must be **per frame**. In a custom GPU kernel, its branch is
uniform within the work item/warp. If portable JAX lowers a vmapped conditional
by calculating both branches, omit the shortcut there and use the compact exact
core uniformly; do not restore a batch-global predicate.

### 6.2 One grouped-capacity augmentation

```text
function AUGMENT(root, domain, capacity, match, load, spare_identities):
    # root is currently unmatched.
    frontier_cards = CARD_BIT(root)
    seen_cards = frontier_cards
    seen_identities = 0
    end_identity = NONE
    end_depth = NONE
    layer[0] = frontier_cards

    for depth = 0 .. N-1:                 # bounded alternating BFS
        # Domains already are 25-bit words: this union processes all
        # identities without constructing an N x I edge matrix.
        adjacent = OR(domain[c] for c in frontier_cards)
        new_identities = adjacent & ~seen_identities
        free = new_identities & spare_identities
        seen_identities |= new_identities

        has_free, free_identity = FIRST(free)
        if has_free:
            end_identity = free_identity
            end_depth = depth
            break

        next_cards = PACK_CARDS(
            match[c] >= 0 and ID_BIT(CLAMP_ID(match[c])) in new_identities)
        next_cards &= ~seen_cards

        if next_cards == 0:
            return false

        seen_cards |= next_cards
        frontier_cards = next_cards
        layer[depth + 1] = next_cards

    if end_identity is NONE:
        return false

    # Recover one path from the stored card layers. At depth d, the current
    # identity was discovered from at least one card in layer[d].
    identity = end_identity
    for depth = end_depth down to 0:       # bounded path reversal
        candidates = layer[depth] & PACK_CARDS(
            ID_BIT(CLAMP_ID(identity)) in domain[c])
        has_card, card = FIRST(candidates)
        assert has_card
        old_identity = match[card]
        match[card] = identity
        identity = old_identity

    assert identity is NONE                # path ended at unmatched root

    # Internal flips conserve every load. Only the free endpoint gains one.
    load[end_identity] += 1
    if load[end_identity] is now capacity[end_identity]:
        spare_identities &= ~ID_BIT(end_identity)
    return true
```

The production implementation expresses both loops at fixed `N` with masks;
`break`, `return`, and assertions are semantic shorthand. Inactive iterations
use clamped zero indices and cannot mutate state. `layer` is the only path
history. During
backtracking, the old match of a card reached at depth `d` is an identity
discovered from depth `d-1`, so the next predecessor always exists. No dense
predecessor graph, reverse identity index, or owner index is needed.

This is an ordinary augmenting-path matcher with right-side capacities. The
matching/flow literature proves that a matching is maximum exactly when no
augmenting path remains; Quimper et al. state the corresponding result for
capacitated value nodes.
([Quimper et al. 2004, section 3.1](https://cs.uwaterloo.ca/~vanbeek/Publications/cp04b.pdf))

### 6.3 All supported edges from one matching

```text
function FILTER_SUPPORTED_EDGES(
    domain, capacity, match, load, valid_cards):

    reach[:] = 0; grounded[:] = 0
    # Contract every occupied identity slot with its matched card.
    for each valid card u in parallel:
        reach[u] = CARD_BIT(u) | PACK_CARDS(
            match[j] >= 0 and ID_BIT(CLAMP_ID(match[j])) in domain[u])

    # Bitset Warshall closure over at most ten card nodes.
    for pivot = 0 .. N-1:
        for each valid card u in parallel:
            if reach[u] contains CARD_BIT(pivot):
                reach[u] |= reach[pivot]

    spare_identities = PACK_IDENTITIES(load[i] < capacity[i])
    free_cards = PACK_CARDS(domain[u] & spare_identities != 0)
    can_reach_free = PACK_CARDS(reach[u] & free_cards != 0)

    for each valid candidate card x in parallel:
        predecessors = PACK_CARDS(reach[u] contains CARD_BIT(x))
        displaceable = predecessors | can_reach_free
        replaceable_identities = OR_REDUCE(
            ID_BIT(CLAMP_ID(match[u])) for matched card u in displaceable)

        grounded[x] = domain[x] & (
            spare_identities
            | replaceable_identities
            | ID_BIT(CLAMP_ID(match[x]))
        )

    return grounded
```

This is the capacity-compressed form of Régin's residual filtering. Contracting
matched variable/value nodes into a smaller graph and using bit adjacency is
also the central technique in Alldiffbit; its published result is for the
unit-capacity AllDifferent constraint, so the grouped-capacity extension above
rests on the proof below and must be tested independently.
([Li, Wang, and Li 2023](https://www.ijcai.org/proceedings/2023/0221.pdf))

### 6.4 Support proof sketch

Fix the complete matching `M` returned above and a compatible edge `(x,i)`.

- If `(x,i)` is already matched, `M` is a witness.
- If `i` has spare capacity, move `x` directly to `i`; releasing `x`'s old
  slot cannot violate an upper bound.
- Otherwise `i` is full. Assigning `x` to `i` must displace one current owner
  `u` of `i`. A valid reconfiguration then consists of either:
  - an alternating cycle from `u` back to `x`, which ends at the identity slot
    released by `x`; or
  - an alternating path from `u` to a card that can move to a currently spare
    identity.

`reach[u]` encodes exactly those contracted alternating card paths. Therefore
the predicate

```text
{u | match[u] = i} intersects
    (predecessors_of(x) union can_reach_free)
```

is sufficient. It is also necessary. For this proof only, label every capacity
slot and pair each witness gain at a full identity with a distinct `M` loss.
The resulting unit-capacity matchings have a symmetric difference of
alternating paths and cycles. Following the forced edge yields either a cycle
ending at `x` or a path ending at a slot spare under `M`; the contracted card
graph enumerates every owner pairing. Grouping equal slots therefore loses no
witness. Thus every emitted edge has a full assignment witness, and every edge
with a witness is emitted.

The general matching result that allowed edges are characterized by
alternating cycles/paths and can be recovered after one matching is standard;
Tassa gives a linear-time allowed-edge procedure after a maximum matching for
ordinary bipartite graphs.
([Tassa 2012](https://www.openu.ac.il/Lists/MediaServer_Documents/PersonalSites/TamirTassa/maxmatch.pdf))

## 7. Reuse transient witnesses inside one HSM call

### 7.1 One deletion-repair primitive

Every reuse site calls one total, fixed-shape helper. It never carries stale
occupancy through a restriction:

```text
function REPAIR_AFTER_DOMAIN_DELETIONS(
    domain, valid, capacity, base_feasible, base_match, max_repairs):

    edge_survives[c] = valid[c] and base_match[c] >= 0 and
        domain[c] contains ID_BIT(CLAMP_ID(base_match[c]))
    match[c] = base_match[c] if edge_survives[c] else -1
    load[:] = 0
    for c = 0 .. N-1: increment load[CLAMP_ID(match[c])] if match[c]>=0
    spare = PACK_IDENTITIES(load[i] < capacity[i])              # rebuild
    unmatched = PACK_CARDS(valid[c] and match[c] < 0)
    failed = not base_feasible

    for repair = 0 .. max_repairs-1:                            # static bound
        present, root = FIRST(unmatched)
        found = AUGMENT_MASKED(present and not failed, root,
                               domain, capacity, match, load, spare)
        failed |= present and not found
        if present and found: unmatched &= ~CARD_BIT(root)

    feasible = not failed and unmatched == 0
    return feasible, match if feasible else all -1
```

`FIRST`, shifts, gathers, updates, and branch outputs obey section 5's static
safety contract. All current callers retain the same capacities and only
delete edges; a separate capacity-changing caller would also have to unmatch
deterministic excess owners before rebuilding `load`.

### 7.2 Repair the Good Touch actor frame

The classifier currently grounds every `(outer,owner)` relation and then
grounds the actor/outer Good Touch relation again
([`good_touch_semantics.py`](../../src/obl/obl_train/conventions/h_group/good_touch_semantics.py#L90-L114)).
Use safe frame `(outer,actor)`, intersect its grounded actor domains with
meaning restrictions, call deletion repair with `max_repairs=H`, then filter
supports once. When `outer!=actor`, permute outer-first/actor-second into
actor-first/outer-second by Stable Card ID; when equal, do not swap. The base
matching's edges survive safe grounding, so only new meaning deletions can
break it. Retain only subject and O/O matches inside this HSM call; reconstruct
loads when used.

### 7.3 Eliminate the 25 required-identity rematches

The current Good Touch context asks, for every identity `q`:

> If `q` is removed from every gotten actor card, is the complete relation
> infeasible?

If yes, at least one gotten card must be `q`. This group-necessity question is
not derivable from per-card grounded masks alone. For example, two gotten cards
both with `{q,r}` and unit capacities for `q` and `r` require the group to use
both identities even though neither individual edge is mandatory.

Reuse the semantic actor-frame matching instead:

```text
function REQUIRED_GOTTEN_IDENTITIES(
    domain, valid, capacity, base_feasible, base_match, gotten_cards):

    query[0:H] = DISTINCT_IN_CARD_ORDER(
        base_match[c] for gotten actor cards c)

    for each valid query identity q in parallel:
        restricted = domain with q removed from every gotten card
        feasible, _ = REPAIR_AFTER_DOMAIN_DELETIONS(
            restricted, valid, capacity, base_feasible, base_match, U)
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
literal[c] = oo_grounded[c] & (clue_mask if touched[c] else ~clue_mask)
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
The current pre-literal query is in
[`clue_update.py`](../../src/obl/obl_train/conventions/h_group/clue_update.py#L341-L393).

## 8. Batched safe-view and action integration

### 8.1 Frame construction and schedule

Replace the modeled-owner loop with whole-array frame construction:

```text
function GROUND_SAFE_VIEWS(state, authority, subject):
    public_capacity[B,I] = PUBLIC_REMAINING_COPIES(authority)
    physical_counts[B,P,I] = VISIBLE_PHYSICAL_COUNTS(authority)

    for every (game b, variant v, modeled owner s) in parallel:
        outer = state.variant_outer[b,v]
        live = outer >= 0
        safe_outer = CLAMP_PLAYER(outer)
        outer_cards = hand_card_ids[b,safe_outer]
        owner_cards = hand_card_ids[b,s]

        domains[b,v,s,0:H] = outer variant guard
        domains[b,v,s,H:2H] = owner self-knowledge for s
        valid[b,v,s,0:H] = live and outer_cards >= 0
        valid[b,v,s,H:2H] = live and outer != s and owner_cards >= 0

        capacity[b,v,s] = public_capacity[b]
            - physical cards visible outside outer and s

    result[B,V,P] = PARALLEL_GROUND_FRAME(domains, valid, capacity)

    for owner s, scatter grounded[0:H] if outer==s,
        else grounded[H:2H], to that owner's Stable Card IDs
    gather subject-frame and O/O capacities, feasibility, and matches
    variant_active = live and subject_feasible and oo_feasible
    zero every inactive or padded projected row
    discard every other matching witness after projection
    return one safe projection
```

This is deliberately observer-relative, not an omniscient projection of each
owner. In frame `(O,S)`, both `O`'s guarded hand and `S`'s self-knowledge hand
remain variables; authority identities in `O`'s own hand are never silently
subtracted. Thus an outer observer such as Cathy may still attribute `W5` to a
card in Bob's modeled beliefs when Cathy cannot exclude that `W5` is in her
own unseen hand. The final Follow/Violation mask uses `subject` as the current
observing player and reads every modeled owner through that subject's live
outer variants.

Use logical grid order `[owner, variant, game]` with `game` as the fastest
coordinate when that helps coalescing. Every game is represented in every
independent owner/variant wave. A finite GPU cannot execute 163,840 work items
literally at the same instant; “parallel across games” means there is no
program-order dependency between games and the device scheduler may run them
in arbitrary concurrent waves.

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

Portable implementation should first express this as nested/full `vmap` over
the packed kernel. If HLO shows batch-wide dense temporaries, loop-launch
overhead, or spills, lower the unchanged algorithm through Pallas or a CUDA
FFI/custom call. Do not replace it with a large-graph GPU matcher merely to use
a custom kernel.

### 8.2 No action multiplier

Grounding and the Good Touch context are boundary facts. Calculate them once at
shape `[B,V,...]`, then broadcast those compact results when clue/action rules
form `[B,A,V,...]`. The current classifier already begins in that order at
[`machine.py`](../../src/obl/obl_train/conventions/h_group/machine.py#L410-L476).

At Boundary Catalogue Inspection, all legal candidate actions at the selected
boundary remain parallel. A prefix such as `28,7,9,4` remains four causally
ordered calls carrying `HSMState`; the selected-step executable should be
compiled once and reused for all four. Prefix actions cannot be evaluated as
independent alternatives.

### 8.3 Variant width

The grounding kernel must not contain either current batch-global predicate:

- no `all(frames are homogeneous)` branch; and
- no `any(game needs variants 10..31)` branch.

Persistent state remains `V_store=32`; a compiled grounding graph has static
execution width `V=10` or `32`. A fixed-32 custom kernel may return inactive
frames locally, preventing one lane from selecting another lane's algorithm.
Portable XLA masking may not save work. If the HSM retains separate 10/32
graphs, its batch-global width dispatch remains a separate performance risk;
this grounding redesign must not be credited with removing it.

## 9. Runtime and profiler use exactly the same masks

There must be no profiler-only belief computation. The exact `grounded[c]`
result above becomes the authoritative `Grounded:` row and the mask consumed by
runtime semantics.

For the agreed dynamic note projection:

```text
trash[v,c] = grounded[v,c] & current_trash_identity_mask[v]
good_touch[v,c] = grounded[v,c]
                & stored_good_touch_support[v,c]
                & ~current_trash_identity_mask[v]
```

Compute every note per active subject-observer variant first. Runtime rules
consume those same variant masks; the profiler only OR-reduces each already
computed row over exactly the active subject variants. It must not derive
Trash from an already-unioned Grounded mask or hide Good Touch because a Play
or Save note is also present. Those are current divergence hazards in
[`machine.py`](../../src/obl/obl_train/conventions/h_group/machine.py#L500-L543)
and
[`inspection.py`](../../src/obl/obl_train/conventions/h_group/profiler/inspection.py#L145-L183).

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

Play includes ready and delayed routes under one label. Other convention-note
masks likewise intersect current grounding. `Trash` may appear on unclued and
newly drawn cards. The physical card identity in parentheses remains a
host-side truth overlay and never enters grounding or classification.

## 10. Complexity

Let `F = B*V*P` be the safe-view frame count.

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

For five players, `H=4`, `N=8`, and:

```text
F(V=10) = 1024 * 10 * 5 = 51,200 frames
F(V=32) = 1024 * 32 * 5 = 163,840 frames
```

This illustrative source-level ledger assumes all listed values coexist; it is
not a compiler peak-memory prediction:

| Per-frame field (`N=8,I=25`) | Packed bytes | 32-bit-promoted bytes |
| --- | ---: | ---: |
| domains + grounded output | 64 | 64 |
| capacities + rebuilt loads | 50 | 200 |
| match | 8 | 32 |
| BFS layers + reach rows | 68 | 68 |
| valid/feasible/control allowance | 40 | 64 |
| **Assumed total** | **230** | **428** |

| Shape | Packed logical total if every frame scratch materializes |
| --- | ---: |
| `B=1024,V=10,P=5,N=8` | about 11.2 MiB |
| `B=1024,V=32,P=5,N=8` | about 35.9 MiB |

The promoted totals are 20.9 MiB and 66.9 MiB. The owner-hand grounded output
`[B,V,P,H]` alone is 0.78 MiB and 2.50 MiB.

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

Required-query domains/capacities are shared and do not acquire `P`. The
32-bit match/load subtotal is 5.16/16.50 MiB at five-player
`Q=4,N=8,V=10/32`; for two/three players, `Q=5,N=10`, it is
6.84/21.88 MiB. A literal plus five group lanes has a five-player match/load
subtotal of 7.73/24.75 MiB. These omit BFS layers and compiler temporaries;
measured allocation is authoritative.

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

## 14. Implementation stages

No stages should coexist as user-selectable semantic engines. Each replacement
must prove parity before the old internal implementation is removed.

1. **Fix revealed-card conditioning.** Add the focused variant-lifecycle test,
   then reject contradictory variants before compaction.
2. **Freeze exact oracles.** Extend the existing brute-force tiny assignment
   oracle in
   [`test_copy_grounding.py`](../../tests/obl/obl_train/conventions/h_group/test_copy_grounding.py#L23-L44)
   to cover capacities, padding, infeasibility, and all supported edges.
3. **Implement the packed frame core.** Keep helpers narrow: augmentation,
   closure/support, and the public batch wrapper. No helper or
   callable may exceed 100 physical lines; no source file may exceed 1,000.
4. **Vectorize safe-view owners.** Construct `[B,V,P,N]` inputs without the
   owner `fori_loop`; scatter grounded results once.
5. **Reuse transient witnesses.** Repair the actor semantic frame from the
   selected safe witness; replace the 25 required-identity solves and
   partition rebuilds with the same domain-deletion repair helper.
6. **Align note projection.** Make runtime and profiler consume the same
   Grounded/Good Touch/Trash and convention-reason masks.
7. **Fix Boundary Inspection compilation.** Share one selected-step compile
   helper with Selected Rollout, compile it once per process/prefix topology,
   reuse it for each causally ordered prefix transition, and time compilation
   separately from warm replay.
8. **Inspect lowering before custom code.** Record stable HLO, fusion, buffer
   assignment, kernel/dispatch count, and integer-width promotion.
9. **Use a custom lowering only if required.** Keep the exact algorithm and
   tests unchanged; compare one-thread/frame and one-warp/frame mappings.
10. **Remove superseded internals.** Do not retain a runtime algorithm switch,
    duplicate display projection, or unused cache.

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
- `V=10` and `V=32` semantic parity where only the first ten rows are live;
- hidden-physical-identity metamorphic tests preserving observer-visible
  information;
- actor/outer/owner combinations for all two- through five-player topologies;
- no multiplication of grounding work by candidate action count.

Lifecycle and notes:

- raw-present but unsupported reveal `A={x,y},B={x},C={x}` deletes its variant;
- surviving variants, Good Touch facts, and Routes retain exact membership;
- draw/reset/terminal transitions invalidate the right transient relation;
- profiler Grounded masks equal the runtime projection bit-for-bit;
- `Good Touch = Grounded & stored_support & ~TrashMask` and
  `Trash = Grounded & TrashMask`, including unclued drawn cards.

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
| latency statistic for `<20 ms` | **UNRESOLVED percentile** |
| warm-ups / measured samples | **UNRESOLVED** |
| peak-device-memory ceiling | **UNRESOLVED MiB or baseline percentage** |

Larger batches are scaling diagnostics, not the gate. CPU laptop results are
diagnostic only. Once the coordinate is named:

1. Compile once; report compilation separately and keep inputs/outputs resident.
2. Time only the synchronized whole-batch `step_selected` HSM call, excluding
   JAXMARL, transfers, prefix replay, host projection, and rendering.
3. Cover every topology and `V=10/32`, mixed/dense/sparse/Hall/literal/group
   cases, and equal-shaped early/mid/late boundaries; synchronize each sample.
4. Report p50/p95/p99/max, peak bytes, compiler buffer assignment, registers,
   spills, and dispatches. Gate `<20 ms` at the selected percentile and the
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
dimensions. Its correctness is argued by reduction above and still requires
oracle parity; its performance ranking is an empirical target-GPU question.
