# Sandcastle Operations

Run the issue pipeline from the repository root:

```sh
npm run sandcastle -- --stdout
```

Sandcastle plans issue work, runs implementation and review in isolated
worktrees, integrates nested Git histories, runs the final merge, publishes the
parent branch, verifies it from a fresh remote clone, and only then closes
issues and removes temporary worktrees.

## Completion sequence

For a run that changes submodules, the host performs these operations in order:

1. The implementation and review agents commit inside each changed nested
   repository and then commit the corresponding parent gitlink.
2. Before either agent sandbox is removed, the exporter reads the complete
   recursive inventory from committed Git objects. It rejects hidden
   `.gitmodules` changes, missing or extra metadata, additions, and renames.
3. The exporter copies reachable base and result objects into durable bare
   repositories under `.sandcastle/submodule-handoffs/repositories/`, creates
   recovery bundles, and writes one manifest last.
4. The host independently verifies each manifest against the fixed-base
   inventory. It publishes nested repositories from deepest child to parent.
5. A deletion is represented by an exact tombstone. It never requires a fake
   result commit.
6. The merge agent runs in a worktree that remains open after the agent exits.
7. The host checks the merged inventory locally.
8. The host non-force pushes the current parent branch to its configured
   tracking branch.
9. The host makes a fresh clone from that remote. At each level it verifies the
   owner's complete fixed-base inventory, initializes only that owner's
   immediate children, and then descends. An unauthorized nested URL is
   rejected before Git can contact it.
10. The host removes only the refs, bundles, and manifests consumed by this
    verified plan. It then closes the merge sandbox and worktree, deletes issue
    branches, and closes issues.

The fresh remote clone happens even for deletion-only changes. This proves that
the deleted path is absent and that every remaining submodule can be obtained
without relying on objects left in a developer checkout.

## Supported submodule changes

Sandcastle currently supports:

- changing the commit recorded for an existing submodule;
- recursively changing commits in existing nested submodules; and
- deleting an existing submodule exactly.

It deliberately rejects:

- adding a submodule;
- renaming a submodule path or `.gitmodules` section;
- changing a committed submodule URL; and
- adding, removing, or changing other `.gitmodules` metadata while retaining
  the submodule.

Those operations change transport authority. They need a future, explicit
workflow rather than a hand-edited manifest. A manifest cannot make an
otherwise unauthorized inventory change valid.

## GitHub HTTPS authentication

Committed public submodule URLs remain HTTPS for anonymous checkout and fresh
verification. Sandcastle keeps host Git non-interactive and authenticates
GitHub HTTPS operations through `gh auth git-credential`. Set `GH_TOKEN` before
starting Sandcastle, or authenticate the host GitHub CLI with `gh auth login`.

The host Git runner clears other credential helpers only for
`https://github.com` before invoking `gh`. It does not write the token to Git
arguments or repository configuration, and it does not affect SSH or
non-GitHub remotes.

## Timeouts and concurrent runs

`--git-timeout <seconds>` sets the deadline for each Git, bundle, push, clone,
and recursive submodule command. It defaults to 300 seconds:

```sh
npm run sandcastle -- --stdout --git-timeout 600
```

On a deadline, Sandcastle terminates the Git process group and reports the
working directory, rendered command, and deadline. Do not set an unlimited
timeout: retained recovery state is preferable to a permanently hung worker.

Independent Sandcastle processes coordinate durable repository and cleanup
mutations with atomic filesystem locks. A lock records its owning process and a
random nonce; a later process can recover a lock whose owner is dead or whose
owner record was never completed. Multi-repository locks use one canonical
order. A repository-wide transaction lock also serializes parent merge,
publication, verification, cleanup, and worktree closure. Handoff IDs include
time, process identity, and cryptographic randomness, and same-tip exporters
publish manifests with atomic no-replace semantics so simultaneous runs cannot
silently overwrite one another.

## Failure and recovery

A failed transaction intentionally leaves evidence behind. The error report
names the retained container and worktree and prints the parent SHA before the
merge and the current parent SHA. Do not remove either until the cause is
understood.

The recovery artifacts are:

- `manifests/`: the content-addressed index of one attempted handoff;
- `bundles/`: portable copies of exported Git objects;
- `repositories/`: durable bare Git object stores and handoff refs; and
- the retained merge worktree: the exact parent state being verified.

If a failure occurs after the parent push, inspect both reported SHAs and the
configured remote branch. The issue remains open because publication is not
considered complete until fresh recursive verification succeeds.

After diagnosing the failure, rerun the normal pipeline when possible. The
consumer validates artifact hashes and exact refs before reuse. Remove a
retained container or worktree manually only after a successful remote-backed
verification or after making an explicit decision to abandon that transaction.

The automated cleanup never deletes a durable bare repository or an unrelated
bundle. It preflights the entire consumed batch before deleting anything, then
removes only the exact recorded base/result refs and exact bundle identities.
All verified manifests are removed last. If cleanup itself fails, the issue and
recovery state remain open.
