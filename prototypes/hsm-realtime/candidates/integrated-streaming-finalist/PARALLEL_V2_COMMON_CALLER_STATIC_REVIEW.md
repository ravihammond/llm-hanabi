# Parallel-v2 common-caller independent static review

Date: 2026-08-27

Status: **core mechanics conditional PASS; evidence-source design PASS and ready
for isolated execution; empirical qualification NOT ESTABLISHED until the
declared nodes run.**

This review is bound to the revised author freeze below. It used read-only shell
inspection and hashing only. It did not import or run Python, JAX, pytest, or any
candidate code, and it did not modify the six reviewed files.

## Reviewed artifacts

| Artifact | SHA-256 | Lines |
|---|---|---:|
| `parallel_v2_common_caller.py` | `5ef7b550481216534d0aea8502aaa681865bce517e94d25632fb02beeadc07a2` | 749 |
| `parallel_v2_common_caller_test_support.py` | `b4cc78321173f91eff34586624367f558d09d2fd9cbeadc1f4198c9b8b037bca` | 231 |
| `test_parallel_v2_common_caller_source.py` | `dbd5a6dedb3dce1521fbee60f6c1ef00d02fb1e9eca01e862e513960e8216499` | 261 |
| `test_parallel_v2_common_caller_behavior.py` | `299c49e72447ceff065de840d70b79173a8a7451039fe5e9e83ae381ed1e316f` | 877 |
| `test_parallel_v2_common_caller_hlo.py` | `40dff47731baba9d9ea32ef63b25d1be97f86a41038800f2bc6f2f87557edcaf` | 258 |
| `PARALLEL_V2_COMMON_CALLER.md` | `0ce2a50432a13d9984110ca77a4ff96eaa137d55293bdf6eb2153525ac42910a` | 164 |

The earlier preliminary hashes are superseded by this explicit revised freeze.

## Static verdict

No deterministic Python syntax, name, callback-shape, lane-shape, or test-logic
defect was found in the frozen snapshot. The source gate itself is designed to
AST-parse every new common-caller Python artifact without importing JAX
(`test_parallel_v2_common_caller_source.py:117-122`). That gate was inspected,
not executed, in accordance with the review constraint. `git diff --check` was
clean.

The module is a coherent isolated integration candidate:

- `G=1..10` maps to the smallest reviewed `N in {1,2,4,8,16}` without a public
  width knob (`parallel_v2_common_caller.py:202-207`,
  `parallel_v2_common_caller.py:684-740`).
- Inactive and terminal authentic lanes are replaced by the first executing
  donor, and fixed false pad lanes are appended before v2 can perform pre-mask
  preparation (`parallel_v2_common_caller.py:246-288`). Returned retained state
  is sliced back to `G` and inactive public state is restored
  (`parallel_v2_common_caller.py:374-379`).
- One named `N`-wide v2 call is controlled by one ordered start callback and is
  followed by one ordered stop callback (`parallel_v2_common_caller.py:357-410`,
  `parallel_v2_common_caller.py:422-453`). There is no per-game semantic vmap at
  this seam.
- The stop has a value dependency on a fold over every proposed retained leaf
  (`parallel_v2_common_caller.py:311-320`,
  `parallel_v2_common_caller.py:394-407`). Active returned lanes must remain at
  the pre-transition coordinate (`parallel_v2_common_caller.py:377-388`).
- Callback action identity, semantic validity, accepted authority transition,
  archive consistency, and terminal chronology feed one per-lane commit mask.
  That identical mask owns authority, CanonicalReplay, RNG, and retained state
  (`parallel_v2_common_caller.py:554-603`). The terminal action is recorded and
  classified before the lane freezes.
- One scalar compiled `lax.while_loop` owns the finite rollout, with transition
  adoption after the Timed Turn stop (`parallel_v2_common_caller.py:606-681`).
  The public lifecycle creates one jit and delegates lowering, compilation, and
  execution to the production owner (`parallel_v2_common_caller.py:684-749`).
- HSM-off retains the callback instrumentation floor and has no v2 call
  (`parallel_v2_common_caller.py:456-507`). Both MCVP choices are static
  specializations of the same deep interface (`parallel_v2_common_caller.py:619-622`).

## Evidence-source coverage

The frozen tests meaningfully cover the requested integration mechanics:

- generic inactive/pad substitution, restoration, initialization, and all-leaf
  completion (`test_parallel_v2_common_caller_behavior.py:212-278`);
- shared four-owner commit, terminal commit/freeze, callback action identity,
  chronology faults, and transition/archive faults
  (`test_parallel_v2_common_caller_behavior.py:305-504`);
- exact G=10 HSM-off public-result, phase, callback, and timing parity with the
  production workflow (`test_parallel_v2_common_caller_behavior.py:669-704`);
- exactly one lowering, compilation, invocation, readiness wait, and effects
  barrier, with no later host compile path
  (`test_parallel_v2_common_caller_behavior.py:707-760`);
- authentic heterogeneous G=10/N=16 authority, CanonicalReplay, RNG, chronology,
  active-mask, Follow, Violation, and synchronized Timed Turn parity under both
  MCVP profiles, including a committed fresh B0 action
  (`test_parallel_v2_common_caller_behavior.py:763-814`);
- hash-pinned max-history G=10/N=16 peer stress under both profiles: every lane
  commits B71, no B72 measurement exists, all four candidate owners remain
  peer-isolated, and a separately initialized carry is clean at B0
  (`test_parallel_v2_common_caller_behavior.py:817-877`);
- retained-leaf-to-stop JAXPR ancestry, ordered callback topology, HSM-off
  exclusion, one scalar outer while, and one real N=16 v2 call site for each MCVP
  profile (`test_parallel_v2_common_caller_hlo.py:42-258`).

The public projected active-mask orientation is `(MAX_TRANSITIONS, G)`, while
the private carry orientation is `(G, MAX_TRANSITIONS)`. Consequently the public
indexing at `test_parallel_v2_common_caller_behavior.py:700-703` and the private
indexing at `test_parallel_v2_common_caller_behavior.py:43-52` are both correct.

## Provenance and bounds

Independent shell recomputation matched:

- all six frozen v2 module hashes declared in the source test;
- H-Group Python/JSON manifest
  `93eeb042ed19f6fd916368bb63f193c5c0c6fa42148952c5be721d8d9f0abb0b`;
- max-history corpus
  `f0a64496c6a22a2f9181db8636e0f9e4126dd326e7986bf08ecd516475b569e1`;
- the declared Game Seed files, `pyproject.toml`, and `uv.lock` hashes.

Every reviewed file is below 1,000 physical lines. The largest implementation
callable is 76 lines and the largest test callable is 61 lines, both below the
100-line repository limit.

## Remaining blockers and claim boundary

This is a static source pass, not executed evidence. The isolated source-first,
one-node-per-process campaign in `PARALLEL_V2_COMMON_CALLER.md:133-159` must run
before integration mechanics are empirically established. A synchronized M3/16
GB reference-host run is additionally required for any latency claim.

Even green mechanics tests do not authorize production promotion:

- ADR 0024 requires training and Selected Rollout Timing to share the canonical
  semantic implementation; this prototype is deliberately a second research
  implementation (`PARALLEL_V2_COMMON_CALLER.md:13-16`).
- Production has no independent retained-state oracle. The layered parity and
  that limitation are documented at `PARALLEL_V2_COMMON_CALLER.md:124-131`.
- The lifecycle evidence covers separate finite invocations and deliberately
  makes no same-executable generation-rollover claim
  (`PARALLEL_V2_COMMON_CALLER.md:114-122`).

Accordingly, the next gate may execute the isolated tests, but the production,
equivalence, common-caller qualification, and latency claims remain blocked.
