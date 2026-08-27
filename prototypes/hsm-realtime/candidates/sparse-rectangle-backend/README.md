# Sparse rectangle-to-packed-mask backend

Status: isolated exact component prototype; **not an end-to-end HSM candidate and
not qualifying**. This directory does not modify production or the integrated
prototype.

## Question

Can historical Action-License boxes be compiled into exact packed physical-
world masks without paying the current dense grouped pair-matmul cost when a
root normally has zero to two live boxes, while still remaining bounded and
useful at the audited rank-42 maximum?

The source-shaped workload is derived in the independent
[rectangle-rank audit](../../evidence/reviews/rectangle-rank-source-audit.md):

- four identity axes of size 25;
- `A = 25^4 = 390625` complete assignments;
- `W = ceil(A/32) = 12208` little-endian `uint32` words;
- 18 groups, encoding two polarities by nine classifiers;
- at most 72 historical roots; and
- a fixed rank-42 Violation/Source primitive envelope per root, with observed
  useful sparse cases represented here by live ranks zero and two.

## Exact component contract

For canonical prefix inputs `valid[r]`, group IDs `group[r]`, and four 25-bit
axis masks `M[r,a]`, both alternatives return `words[g]` such that complete
assignment `x = (x0,x1,x2,x3)` is set exactly when

```text
exists r:
  valid[r]
  and group[r] == g
  and for every axis a, bit(x[a]) is set in M[r,a].
```

The compiler also returns the live prefix count and an input-validity bit. A
hole in the valid prefix, an out-of-range live group, or any live identity bit
above bit 24 makes the validity bit false and every output group zero. Empty
groups are all zero. Bit 0 is the first assignment in mixed-radix order and
unused bits in the final word are always zero.

This is a lossless rectangle-union primitive. It does not hash, approximate,
sample, or drop a row. Group separation preserves root, polarity, and
classifier distinctions: roots are separate map/vmap elements, while polarity
and classifier form the 18-way group ID.

## Compared algorithms

### Current pair matmul

[current_pair.py](current_pair.py) is a read-only wrapper around the unchanged
`dense-physical-mask/dense_mask.py::compile_rectangle_groups_matmul` used by
the integrated prototype. It constructs left and right 625-state membership
tables, performs a grouped integer matrix multiplication, thresholds, and
packs the 390625 assignments.

At fixed row capacity `R` and group count `G`, its logical dense join envelope
is `O(G * R * 625^2)`. One naively vmapped 72-root `int32` joined result would
have a logical size of

```text
72 * 18 * 625 * 625 * 4 = 2,025,000,000 bytes.
```

The benchmark therefore compares the current backend in the serial-root
`lax.map` topology and deliberately does not construct that vmapped join.

### Alternative 1: axis-bitset stream

[backend.py](backend.py) precomputes the packed assignment mask for every one
of the `4 * 25` axis/identity predicates. For each live rectangle it:

1. builds each axis predicate by OR-ing allowed identities or, when smaller,
   removing excluded identities from the all-worlds mask;
2. intersects the four axis predicates; and
3. immediately ORs the rectangle into its group.

Pseudocode:

```text
grouped[G,W] = 0
for r in device_live_prefix:
  rectangle = ALL_WORLDS
  for a in 0..3:
    if popcount(M[r,a]) <= 12:
      axis = OR(identity_words[a,i] for i in M[r,a])
    else:
      axis = ALL_WORLDS AND NOT OR(
          identity_words[a,i] for i outside M[r,a])
    rectangle &= axis
  grouped[group[r]] |= rectangle
canonicalize_last_word(grouped)
```

The smaller-side construction bounds the identity scans for one axis by 12,
including dense 24-of-25 masks. With live rank `r`, its explicit word-vector
work is

```text
O(GW + rW * (1 + 4 + sum_a min(popcount(Ma), 25-popcount(Ma)))).
```

Counting four rectangle intersections and the group OR, the rank-42 hard
envelope is at most `42 * 53 * 12208 = 27,175,008` packed-word operations,
plus validation and zero-initialization. This is linear in live rank and has no
pair-state matrix. The immutable axis masks occupy `4,883,200` bytes; one root
output occupies `878,976` bytes.

### Alternative 2: tiled assignment stream

The second backend evaluates each live rectangle directly over static tiles of
1024 words (32768 assignments), packs each tile immediately, and ORs it into
the destination group. It avoids a pair matrix and bounds transient storage,
but performs `O(r * 4A)` membership tests. At rank 42 that is 65,625,000 axis
membership tests per root, before packing and group OR. It is included as a
materially different exact control, not assumed to be competitive.

Both alternatives use device `lax.fori_loop`/`while_loop` control, fixed array
shapes, a static group count, and no Python loop or callback on the compiled
timed path. Both can be `jit` compiled and vmapped. Under heterogeneous vmap,
the dynamic loop can execute to the batch maximum live rank; the prototype
does not disguise that divergence cost.

## Correctness argument

For an axis `a`, the OR of the disjoint prepacked identity masks selected by
`M[r,a]` is true exactly for assignments whose `a` coordinate is allowed.
Starting from all worlds and removing the complement produces the identical
set. Intersecting the four results is therefore exactly rectangle `r`, and
OR-ing rectangles by group implements the existential definition above.

The tiled backend evaluates the same four membership predicates pointwise and
packs their conjunction. Its per-group OR is the same existential fold.
Consequently both algorithms implement the component contract if their
prepacked geometry and packing order are correct. The exhaustive reduced test
checks all `8^4 = 4096` rectangles over the complete `3^4` assignment universe
against a separate NumPy truth-table oracle; full-universe differentials then
check geometry and packing at base 25 against the current pair implementation.

## Modeled and unmodeled semantics

Modeled exactly:

- canonical fixed-capacity rectangle inputs;
- direct and normalized DNF boxes already assigned to the correct group;
- union within one root/polarity/classifier group;
- empty groups and the final-word padding invariant; and
- static JIT and vectorized root execution.

Not modeled here:

- Action-License normalization, Source activation, chronology, or retraction;
- construction of the all-false physical base and deck-copy constraints;
- Follow/Violation hierarchy and priority folds after mask compilation;
- current-action or Mistaken Action state transitions;
- convention rule generation; and
- the complete selected-action HSM path.

Those omissions make this a component experiment only. Agreement here cannot
establish HSM semantic parity or the project-wide sub-second gate.

## Validation

Run only the isolated prototype test file:

```bash
uv run pytest \
  prototypes/hsm-realtime/candidates/sparse-rectangle-backend/test_backend.py \
  -q
```

The fixed-seed suite covers:

- all 4096 four-axis subset rectangles over a reduced complete universe;
- full base-25 random differentials at live ranks 0, 1, 2, 7, 16, and 42;
- a rank-42 adversarial mixture of dense complements, full axes, singleton
  axes, empty axes, and colliding groups;
- malformed prefixes, groups, and identity masks;
- empty-group and last-word canonicality; and
- one compiled heterogeneous-rank `vmap` at ranks 0, 2, 16, and 42.

No protected H-Group test is run.

The corrected suite contains seven tests, including a regression that forbids
self-referenced benchmark differentials. Its final isolated execution on
2026-08-26 passed all seven tests (`....... [100%]`) in one pytest process.

## Benchmark method

[benchmark.py](benchmark.py) compiles each capacity/mode once, synchronizes
every first execution, warmup, and measured execution, and saves every raw
sample. The default clean run is:

```bash
uv run python \
  prototypes/hsm-realtime/candidates/sparse-rectangle-backend/benchmark.py \
  --root-count 72 \
  --single-warmups 3 --single-repetitions 20 \
  --root-warmups 1 --root-repetitions 5 \
  --output prototypes/hsm-realtime/candidates/sparse-rectangle-backend/results/benchmark.json
```

Workloads are fixed-seed rank 0 and rank 2 in capacity 16, plus rank-42
typical, dense-24 complement, and balanced-12 worst-scan masks in capacity 42.
Modes are one root, one game with 72 roots through serial `lax.map`, and the
two alternatives vmapped over those roots. Root cases use different masks and
groups. Whole 72-root makespan is reported; it is never divided by 72.

Geometry construction, lowering, compilation, first execution, warmed
samples, post-timing host materialization, XLA memory analysis, logical output
size, and process peak RSS are reported separately. Geometry is shape-only and
may be constructed before gameplay. Inputs are resident JAX CPU arrays before
each timed call; output materialization is outside the execution sample and
timed separately.

Raw results: [results/benchmark.json](results/benchmark.json).
The raw configuration records its original temporary capture path; that file
was copied into `results/benchmark.json` byte-for-byte after validation.

## Clean corrected run and verdict

**MEASURED, isolated component only.** The preserved corrected run executed in
one fresh process with no competing benchmark on an Apple M3 MacBook Pro
(`Mac15,3`, 8 CPU cores, 16 GB RAM), macOS 26.3.1, Python 3.11.15, JAX/jaxlib
0.4.33, one TFRT CPU device, and default thread/precision flags. A previous
overlapping diagnostic run is intentionally neither preserved nor cited.

The following are whole-call milliseconds. Single-root rows have 20 samples;
72-root rows have five, so their p99 is only the recorded five-sample empirical
interpolation, not a population-tail claim.

| Backend/mode | Workload | p50 ms | p99 ms | max ms |
| --- | --- | ---: | ---: | ---: |
| current pair, 72-root `lax.map` | rank 2 typical | 372.101 | 374.731 | 374.813 |
| axis bitset, one root | rank 2 typical | 0.124 | 0.128 | 0.128 |
| axis bitset, 72-root `lax.map` | rank 2 typical | 9.432 | 9.556 | 9.560 |
| axis bitset, 72-root `lax.map` | rank 42 typical | 137.912 | 138.966 | 139.007 |
| axis bitset, 72-root `lax.map` | rank 42 dense-24 | 153.281 | 153.916 | 153.924 |
| current pair, 72-root `lax.map` | rank 42 balanced-12 | 445.553 | 448.336 | 448.413 |
| axis bitset, 72-root `lax.map` | rank 42 balanced-12 | 785.261 | 794.118 | 794.426 |
| axis bitset, 72-root `vmap` | rank 42 typical | 213.811 | 214.812 | 214.840 |
| axis bitset, 72-root `vmap` | rank 42 balanced-12 | 349.539 | 349.702 | 349.708 |
| tiled stream, 72-root `lax.map` | rank 42 worst max | 2822.844 | 2827.068 | 2827.093 |
| tiled stream, 72-root `vmap` | rank 42 worst max | 1243.296 | 1278.341 | 1278.365 |

The 10 current-pair records are reference baselines and correctly have no
verdict. All 30 alternative records match an independent current-pair result
bit-for-bit: 20 scalar/serial records use pair matmul in the same mode, while
10 vmap records use the identical-input pair `lax.map` output and therefore do
not construct the pair vmap's 2.025-GB logical joined intermediate. The axis
backend reduced rank-2 72-root p50 by about 39x and typical rank-42 p50 by
about 3.2x relative to pair matmul. It is not uniformly faster: balanced-12
rank 42 makes its serial-root p50 about 1.77x slower than pair matmul. This
negative result is why the balanced workload is part of the contract.

For the axis backend, repeated fixed geometry construction took 17.652 ms.
At capacity 42, lowering/compilation took 16.790/75.012 ms for 72-root
`lax.map` and 26.421/102.051 ms for 72-root `vmap`. The first post-compilation
balanced-12 executions were 782.862 ms and 350.060 ms respectively. All
lowering, compilation, and first-execution values are separate from warmed
samples in the raw file.

XLA reported 1,026,768 bytes of temporary storage for the axis `lax.map`
capacity-42 executable, versus 31,905,352 bytes for pair matmul; the 72-root
result itself is 63,286,656 bytes including validity/count metadata. Axis
`vmap` uses 66,804,744 temporary bytes because roots are materialized in
parallel. The full benchmark process peaked at 2,121,154,560 bytes, but this is
not a backend execution footprint: the harness deliberately retains every
63-MiB host output until cross-backend differential comparison. Post-timing
host materialization ranged from 0.032 to 0.110 ms on the CPU backend.

**Verdict.** Retain `axis_bitset_stream` as a runnable exact component for
sparse or low identity-scan-cost roots. Reject `tiled_assignment_stream`: its
rank-42 72-root makespan exceeds one second in both tested topologies.

Do not replace pair matmul wholesale with axis streaming. A proposed exact
integration should compute the device-side cost
`sum(min(popcount(mask), 25-popcount(mask)))`, use axis streaming for the
low-cost path, and retain pair matmul as the high-cost fallback. In a serial
root map, `lax.cond` can choose one exact branch; a vmapped integration needs
explicit bucketing or evidence that the transform does not execute both
branches. That hybrid is an **unimplemented hypothesis**, not a result of this
prototype.

The measured 794.426-ms maximum is promising but cannot count as the HSM
sub-second gate: it is one isolated mask-construction component, leaves little
serial safety margin, and excludes every semantic stage listed above. The
349.708-ms vmapped root result demonstrates JAX transformability, not
simultaneous-game or end-to-end training performance.

The corrected checked-in raw file has SHA-256
`7f945c001cfdbec205506d8fd34dab11bcbfdf0e739b16a020caa18ee3981e86`.
The exact source hashes used by that run were:

```text
backend.py       e9b156885bb761e7995b7bfa87ff8ae16b41ae636b4d318c4cc3196b258cb995
current_pair.py  0a385ad0eda9cb0101958052f3c036c539d3d94ee719454f0c479fbc6b55eedf
benchmark.py     94b98e0901650a7b1f043476377c31337dd571d1966a6d4fc88a72e09842aff4
test_backend.py  f9b57817a60601aa56ea6042ac51906091eb6db17f84ac8b261adaf47c2e5eef
```

An earlier raw hash beginning `bb168789` is superseded and non-citable because
its baseline and axis-vmap differential flags included self-comparisons. It is
not present in this directory.

## Provenance and licence

The two alternatives and their tests are original prototype code written for
this repository. The baseline wrapper calls existing repository code
read-only. No third-party implementation was copied.
