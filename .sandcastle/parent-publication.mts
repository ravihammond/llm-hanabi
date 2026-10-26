import {mkdtempSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';

import {gitOutput, runGitProcess} from './git-process.mts';
import {
  compareAuthoritativeSubmoduleInventories,
  readCommittedSubmoduleInventory,
} from './submodule-inventory.mts';
import type {
  SubmoduleAuthorityTransition,
  SubmoduleIntegrationPlan,
} from './submodule-integration.mts';

export interface ParentPublicationResult {
  readonly branch: string;
  readonly remoteName: string;
  readonly remoteUrl: string;
  readonly remoteRef: string;
  readonly sha: string;
}

function assertExpectedOwnerChanges(options: {
  readonly repositoryRoot: string;
  readonly baseRef: string;
  readonly resultRef: string;
  readonly expected: readonly SubmoduleAuthorityTransition[];
}): void {
  const actual = compareAuthoritativeSubmoduleInventories(options);
  const expectedByPath = new Map(
    options.expected.map((transition) => [
      transition.relativePath,
      transition,
    ]),
  );
  for (const change of actual) {
    const expected = expectedByPath.get(change.path);
    if (
      expected === undefined ||
      (change.deleted === true) !== expected.deleted ||
      change.baseSha !== expected.baseSha ||
      (change.deleted !== true && change.resultSha !== expected.resultSha)
    ) {
      throw new Error(
        `Fresh parent publication contains unauthorized submodule inventory change '${change.path}'.`,
      );
    }
    expectedByPath.delete(change.path);
  }
  if (expectedByPath.size > 0) {
    const missing = expectedByPath.keys().next().value as string;
    throw new Error(
      `Fresh parent publication is missing submodule inventory change '${missing}'.`,
    );
  }
}

function immediateSubmoduleCheckout(
  ownerCwd: string,
  relativePath: string,
): string {
  const checkout = path.resolve(ownerCwd, relativePath);
  const relative = path.relative(ownerCwd, checkout);
  if (
    relative === '..' ||
    relative.startsWith(`..${path.sep}`) ||
    path.isAbsolute(relative)
  ) {
    throw new Error(
      `Committed submodule path escapes its owner checkout: ${relativePath}`,
    );
  }
  return checkout;
}

/**
 * Validates one owner's inventory before allowing Git to contact its children.
 *
 * Recursion is deliberately implemented one level at a time. A result-side
 * URL is therefore proven identical to fixed-base authority before
 * `submodule update` can use it.
 */
function verifyRecursiveAuthority(
  parentPath: string | undefined,
  ownerCwd: string,
  ownerBaseRef: string,
  ownerResultRef: string,
  transitions: readonly SubmoduleAuthorityTransition[],
): void {
  const children = transitions.filter(
    (transition) => transition.parentPath === parentPath,
  );
  assertExpectedOwnerChanges({
    repositoryRoot: ownerCwd,
    baseRef: ownerBaseRef,
    resultRef: ownerResultRef,
    expected: children,
  });
  const baseInventory = readCommittedSubmoduleInventory({
    repositoryRoot: ownerCwd,
    ref: ownerBaseRef,
  });
  const resultInventory = readCommittedSubmoduleInventory({
    repositoryRoot: ownerCwd,
    ref: ownerResultRef,
  });
  gitOutput(ownerCwd, ['-c', 'submodule.recurse=false', 'submodule', 'sync'], {
    stdio: 'inherit',
  });
  gitOutput(
    ownerCwd,
    [
      '-c',
      'submodule.recurse=false',
      'submodule',
      'update',
      '--init',
      '--jobs',
      '4',
    ],
    {stdio: 'inherit'},
  );
  for (const [relativePath, resultEntry] of resultInventory) {
    const baseEntry = baseInventory.get(relativePath);
    if (baseEntry === undefined) {
      throw new Error(
        `Fresh recursive verification found unauthorized submodule '${relativePath}'.`,
      );
    }
    const childCwd = immediateSubmoduleCheckout(ownerCwd, relativePath);
    const checkedOut = gitOutput(childCwd, ['rev-parse', 'HEAD']);
    if (checkedOut !== resultEntry.sha) {
      throw new Error(
        `Fresh recursive checkout has '${relativePath}' at ${checkedOut}, expected ${resultEntry.sha}.`,
      );
    }
    const logicalPath =
      parentPath === undefined
        ? relativePath
        : `${parentPath}/${relativePath}`;
    verifyRecursiveAuthority(
      logicalPath,
      childCwd,
      baseEntry.sha,
      resultEntry.sha,
      transitions,
    );
  }
}

function configuredParentTarget(repositoryRoot: string) {
  const branch = gitOutput(repositoryRoot, [
    'rev-parse',
    '--abbrev-ref',
    'HEAD',
  ]);
  if (branch === 'HEAD') {
    throw new Error('Cannot publish a detached parent HEAD.');
  }
  const remoteNameResult = runGitProcess(
    repositoryRoot,
    ['config', '--get', `branch.${branch}.remote`],
    {allowExitCodes: [0, 1]},
  );
  const mergeRefResult = runGitProcess(
    repositoryRoot,
    ['config', '--get', `branch.${branch}.merge`],
    {allowExitCodes: [0, 1]},
  );
  if (
    remoteNameResult.status !== 0 ||
    remoteNameResult.stdout === '' ||
    mergeRefResult.status !== 0 ||
    !mergeRefResult.stdout.startsWith('refs/heads/')
  ) {
    throw new Error(
      `Parent branch '${branch}' has no configured remote tracking branch.`,
    );
  }
  const remoteName = remoteNameResult.stdout;
  const remoteRef = mergeRefResult.stdout;
  const remoteUrl = gitOutput(repositoryRoot, [
    'remote',
    'get-url',
    remoteName,
  ]);
  return {branch, remoteName, remoteRef, remoteUrl};
}

/**
 * Non-force publishes the parent branch, then verifies it from a fresh remote
 * clone including the complete recursive submodule authority inventory.
 */
export function publishAndVerifyParent(options: {
  readonly repositoryRoot: string;
  readonly expectedSha: string;
  readonly preMergeBaseSha: string;
  readonly plan: SubmoduleIntegrationPlan;
}): ParentPublicationResult {
  const target = configuredParentTarget(options.repositoryRoot);
  const localSha = gitOutput(options.repositoryRoot, ['rev-parse', 'HEAD']);
  if (localSha !== options.expectedSha) {
    throw new Error(
      `Parent HEAD changed before publication: expected ${options.expectedSha}, found ${localSha}.`,
    );
  }
  gitOutput(
    options.repositoryRoot,
    [
      'push',
      '--porcelain',
      target.remoteName,
      `HEAD:${target.remoteRef}`,
    ],
    {stdio: 'inherit'},
  );

  const verificationRoot = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-parent-remote-verification-'),
  );
  const checkout = path.join(verificationRoot, 'checkout');
  try {
    gitOutput(verificationRoot, [
      'clone',
      '--no-recurse-submodules',
      '--single-branch',
      '--branch',
      target.remoteRef.slice('refs/heads/'.length),
      target.remoteUrl,
      checkout,
    ]);
    const remoteSha = gitOutput(checkout, ['rev-parse', 'HEAD']);
    if (remoteSha !== options.expectedSha) {
      throw new Error(
        `Fresh parent clone resolved to ${remoteSha}, expected ${options.expectedSha}.`,
      );
    }
    verifyRecursiveAuthority(
      undefined,
      checkout,
      options.preMergeBaseSha,
      options.expectedSha,
      options.plan.authorityTransitions,
    );
  } finally {
    rmSync(verificationRoot, {recursive: true, force: true});
  }
  return {...target, sha: options.expectedSha};
}
