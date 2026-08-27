# Final changed-size blocker audit

## Verdict

The final-tree size check is not clean against the required fixed comparison
revision, `HEAD` (`b8cc6b2d1081167dc1232bfc49f4b9442cd52981`). It reports exactly ten
diagnostics:

- one file-size violation: the 4,595-line canonical runtime audit; and
- nine safe-classification failures, all for JSON Lines (`.jsonl`) evidence.

There are no changed Python callables above the 100-line limit. There are no
other files above the 1,000-line limit. In particular,
`benchmark_schema.py` is exactly 1,000 lines and therefore passes the stated
file limit.

The large Markdown document is demonstrably a pre-existing, protected,
user-owned worktree input. Its current SHA-256 is identical to the frozen
initial snapshot. The nine JSONL artifacts belong to the prototype wave. None
of the blockers is under protected H-Group source or tests.

## Scope and method

I ran the required checker exactly once:

```text
uv run python scripts/check_changed_size.py HEAD
```

The command exited 1 after 1.73 seconds. `HEAD`, `origin/hgroup-ravi`, and their
merge base all resolve to
`b8cc6b2d1081167dc1232bfc49f4b9442cd52981`. A direct Git diff against `HEAD`
contains zero tracked paths. Before this report was added, Git reported 323
non-ignored untracked files, including 132 Python/Python-interface files.
Consequently, every audited file was an addition relative to the fixed
revision; selecting another existing ancestor would not make an untracked path
part of the comparison tree.

The checker accumulates all file, classification, minification, disguised-code,
and changed-callable diagnostics before failing. Its output is therefore an
exhaustive failure list for the then-current non-ignored final tree, rather
than an early exit after the first blocker. This audit added only this Markdown
report afterward; it contains no Python callable and is below 1,000 lines.

No JAX, pytest, benchmark, or H-Group command was run.

## Exhaustive physical-file result

Exactly one changed/untracked final-tree file exceeds 1,000 physical lines:

| Path | Lines | Limit | Excess | Provenance |
| --- | ---: | ---: | ---: | --- |
| `docs/reference/hsm-runtime-complexity-audit.md` | 4,595 | 1,000 | 3,595 | Pre-existing, protected, user-owned, read-only |

No other changed/untracked file exceeds the limit. The next largest files seen
in the final tree were:

| Path | Lines | Result |
| --- | ---: | --- |
| `prototypes/hsm-realtime/candidates/integrated-streaming-finalist/benchmark_schema.py` | 1,000 | Passes exactly at limit |
| `prototypes/hsm-realtime/candidates/integrated-retained-factorized/benchmark_batch.py` | 999 | Passes |
| `prototypes/hsm-realtime/candidates/integrated-streaming-finalist/benchmark_contract.py` | 998 | Passes |

The initial snapshot at
`prototypes/hsm-realtime/evidence/initial-snapshot.json:8-14` records the large
audit as the sole pre-existing worktree entry, with:

```text
status: untracked
handling: protected, user-owned, read-only
sha256: ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c
```

The current file still hashes to
`ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c`.
That proves it was not changed during this prototype wave. Its filesystem
modification timestamp (`2026-08-25T14:44:05+0100`) also predates the frozen
snapshot (`2026-08-26T11:15:35Z`) and the JSONL wave artifacts. The candidate
comparison synthesis independently states that the audit was already present
in the worktree.

## Exhaustive callable result

There are no added or modified Python callables above 100 physical lines.

Because all non-ignored Python files are untracked relative to `HEAD`, the
checker treats every callable in those files as changed. It parses their ASTs,
uses decorator-inclusive source spans, and emitted no callable-size diagnostic.
Thus the exhaustive enumeration of over-limit changed callables is the empty
set.

This finding is narrower than saying every callable is small in every ignored
or committed file: it applies to the complete final changed inventory defined
by `check_changed_size.py` against the fixed revision.

## Exhaustive JSONL classification result

All nine safe-classification failures are below. Line count is not the problem.

| Path | Lines | Provenance |
| --- | ---: | --- |
| `prototypes/hsm-realtime/evidence/candidate-ledger.jsonl` | 29 | Prototype-wave candidate evidence |
| `prototypes/hsm-realtime/research/wave-1/w1-1-ledger.jsonl` | 45 | Prototype-wave research ledger |
| `prototypes/hsm-realtime/research/wave-1/w1-2-ledger.jsonl` | 56 | Prototype-wave research ledger |
| `prototypes/hsm-realtime/research/wave-1/w1-3-ledger.jsonl` | 47 | Prototype-wave research ledger |
| `prototypes/hsm-realtime/research/wave-2/w2-1-ledger.jsonl` | 45 | Prototype-wave research ledger |
| `prototypes/hsm-realtime/research/wave-2/w2-2-ledger.jsonl` | 45 | Prototype-wave research ledger |
| `prototypes/hsm-realtime/research/wave-2/w2-3-ledger.jsonl` | 47 | Prototype-wave research ledger |
| `prototypes/hsm-realtime/validation/integrated-final/capture-preset0-mcvp-off.json.progress.jsonl` | 12 | Prototype-wave preserved oracle progress |
| `prototypes/hsm-realtime/validation/integrated-final/capture-smoke-preset0-off.json.progress.jsonl` | 1 | Prototype-wave preserved oracle progress |

The frozen snapshot lists only the runtime audit as pre-existing and explicitly
permits prototype-wave writes under `prototypes/hsm-realtime/**`. This places
all nine artifacts on the prototype-wave side of the provenance boundary.

The failures are caused by suffix policy, not by a reported JSON syntax or
line-count defect:

1. `Path.suffix` returns `.jsonl` for both ordinary ledger names and the
   compound `.progress.jsonl` names.
2. `.jsonl` is absent from `NOMINAL_SUFFIXES`, `EXECUTABLE_SUFFIXES`,
   `ARTIFACT_SUFFIXES`, and `STRUCTURED_DATA_SUFFIXES`.
3. These files are UTF-8 text, do not take the binary/NUL escape, are not known
   special filenames, and do not start with a shebang.
4. `_classification_failure` therefore reaches its generic
   `cannot safely classify changed text` result.

The checker does not parse JSON or JSONL in this branch. Its diagnostic alone
does not establish that any row is malformed. Adding `.jsonl` only to
`NOMINAL_SUFFIXES` would silence classification, but would leave JSONL outside
the disguised-executable scan that already applies to `.json`, `.yaml`, CSV,
and related structured text.

## Smallest policy-compliant remediation

Two independent decisions are required.

### 1. Preserve the user-owned audit boundary

Under the current authority, do not edit, rename, ignore, remove, compress, or
stage the canonical runtime audit. The frozen snapshot explicitly says it is
protected, user-owned, and read-only. Adding it to `.gitignore`, changing the
checker to exempt its exact path, or choosing a convenient revision only to
hide it would contradict the complete-final-tree guardrail.

The least disruptive legitimate resolution is for the repository owner to
provide a genuine fixed baseline revision that already contains this exact
pre-existing document. No currently available revision does. Such a baseline
must be an explicit owner decision, not an agent-created after-the-fact
workaround.

If `HEAD` must remain the fixed comparison revision, the content-level remedy
requires explicit owner authorization: preserve all text by replacing the
canonical file with a short index and splitting its sections into companion
Markdown files. Natural section boundaries permit seven parts, each with ample
headroom below 1,000 lines:

| Proposed part | Existing line interval | Existing lines |
| --- | ---: | ---: |
| Scope, symptom, and terminology (sections 1-5) | 71-769 | 699 |
| Complete execution map (section 6) | 770-1402 | 633 |
| Pseudocode through current compilation (sections 7.1-7.5) | 1403-2193 | 791 |
| Solver pseudocode (sections 7.6-7.8) | 2194-2832 | 639 |
| Scalar and combined complexity (sections 8-9) | 2833-3593 | 761 |
| Capacity, memory, and retained state (sections 10-11) | 3594-4091 | 498 |
| Interpretation, findings, source map, conclusion (sections 12-15) | 4092-4595 | 504 |

The original path can retain the 70-line abstract plus an index. This is
content-preserving, but it changes the canonical SHA and invalidates existing
line-number citations and source manifests. Those references and hashes must
be refreshed as one coordinated documentation/evidence change. It must not be
performed silently during finalist validation.

### 2. Classify JSON Lines without rewriting evidence

The smallest lossless repository change is to teach the checker that `.jsonl`
is structured nominal data:

- add `.jsonl` to `NOMINAL_SUFFIXES`; and
- add `.jsonl` to `STRUCTURED_DATA_SUFFIXES` so the existing disguised-code
  safeguard is retained.

Focused checker tests should cover a valid JSONL file and a JSONL line carrying
the executable signatures the policy is designed to reject. This avoids
renaming nine evidence artifacts, changing append-oriented progress formats,
or invalidating their paths and hashes. Converting all nine artifacts to JSON
arrays would be more invasive and would require coordinated reference and
manifest updates.

After the owner resolves the protected audit boundary and the JSONL policy is
reviewed, rerun the same command against the same declared fixed revision:

```text
uv run python scripts/check_changed_size.py HEAD
```

Do not claim the final changed-size gate passed until that command exits zero
on a stable final tree.

## Conclusion

The blocker set is narrow and fully accounted for: one unchanged, pre-existing
user-owned Markdown input and nine prototype-wave JSONL artifacts. No H-Group
source/test file, finalist implementation file, or changed Python callable is
over its applicable size limit. The current gate remains failed; resolving it
needs one explicit owner decision about the protected audit and one small,
safety-preserving JSONL classification update.

## Superseding JSONL-policy result

The safety-preserving JSONL classification update was subsequently applied.
`.jsonl` is now present in both `NOMINAL_SUFFIXES` and
`STRUCTURED_DATA_SUFFIXES`, so JSON Lines participates in the same disguised-
executable scan as JSON rather than bypassing it. The focused valid/malicious
JSONL node passed 1/1, and the complete changed-size checker test module passed
7/7 in separate non-JAX runs. The frozen implementation coordinates are:

- `scripts/check_changed_size.py`:
  `938eb12c3df305710f3b80bfe2e8b70090f6be9813b98031ea8b3e8eb11b67b6`;
- `tests/test_changed_size_check.py`:
  `0890deda2b1fc9c8b49f5ca5fdcaea87df4eb2414efec0446134ca19c62c2715`.

The required complete-tree command was then rerun against the same fixed
revision:

```text
uv run python scripts/check_changed_size.py HEAD
```

It exited `1` after approximately 2.93 seconds and emitted exactly one
diagnostic:

```text
docs/reference/hsm-runtime-complexity-audit.md: file has 4595 lines (limit 1000)
```

Thus all nine JSONL classification blockers are closed, no new file or callable
limit appeared, and the sole remaining changed-size blocker is the exact
unchanged protected user-owned document described above. The final gate remains
failed until the repository owner supplies a containing baseline or authorizes
the content-preserving split.
