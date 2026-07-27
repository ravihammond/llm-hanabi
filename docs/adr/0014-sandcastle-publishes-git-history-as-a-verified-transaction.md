---
status: accepted
---

# Sandcastle Publishes Git History as a Verified Transaction

Sandcastle treats a completed issue as a transaction across the parent
repository and every changed submodule owner. An agent's completion signal is
necessary, but it is not publication authority and does not end the
transaction.

For each repository that owns an immediate submodule, the committed
`.gitmodules` file and all mode-`160000` gitlinks form one complete inventory.
The inventory at the branch's fixed base is authoritative. A result may change
an existing gitlink SHA or remove an existing entry exactly. It may not add or
rename a submodule, change its URL, rename its `.gitmodules` section, or change
other submodule metadata. Supporting one of those operations in the future
requires a separate, explicit authority workflow rather than weakening this
comparison.

Public submodule URLs remain HTTPS so anonymous checkouts and fresh
verification clones do not require developer SSH credentials. Host Git
processes authenticate `https://github.com` through the GitHub CLI credential
protocol. They clear inherited helpers for that URL before selecting
`gh auth git-credential`, allowing `GH_TOKEN` or the existing `gh` keyring
authentication to supply credentials without putting a token in arguments or
repository configuration. The helper is URL-scoped, so SSH and non-GitHub
remotes are unaffected.

Changed nested objects are exported into durable, repository-local handoff
storage before their sandbox disappears. The exporter validates the entire
recursive inventory before creating an artifact. The consumer independently
reconstructs the same inventory from Git objects, publishes child histories
before their owners, and gives the merge phase either an exact result SHA or an
exact deletion tombstone. Manifests are evidence, not authority.

The parent merge remains in a retained Sandcastle worktree until all of the
following succeed:

1. local recursive inventory verification;
2. non-force publication to the current branch's configured remote;
3. a fresh clone of that remote commit;
4. staged recursive submodule initialization in that clone, validating each
   owner's fixed-base inventory before contacting any of its child URLs; and
5. an exact recursive comparison with the integration plan.

Only then may Sandcastle remove the consumed refs, bundles, and manifests,
close the merge sandbox and worktree, delete issue branches, and close issues.
Cleanup is scoped to the verified plan and removes each manifest last. Durable
bare repositories and unrelated recovery artifacts remain available.

Every Git operation has a deadline. Durable-repository and artifact lifecycle
mutations use atomic filesystem locks with process identity, dead-owner
recovery, and collision-resistant handoff identifiers. These guarantees work
across independent Node processes, not merely concurrent promises in one
process. A Git-common-directory transaction lock serializes the parent merge
through publication, verification, cleanup, and worktree closure.

If any export, integration, merge, push, fresh-clone, recursive-update,
inventory, or cleanup check fails, Sandcastle leaves the issue open and
preserves the merge sandbox, worktree, and handoff evidence. A remote parent
push may already have succeeded before a later verification failure; the
reported pre-merge and current parent SHAs are therefore the recovery
coordinates.
