import {createHash} from 'node:crypto';
import {
  lstatSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  readdirSync,
  rmSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';

import {
  authoritativeSubmoduleUrl,
  decodeHandoffManifest,
  durableRepositoryName,
  encodedSubmodulePathIdentity,
  handoffPathIdentity,
  logicalSubmodulePath,
  parentSubmodulePath,
  relativeSubmodulePath,
  submodulePathDepth,
  type CanonicalHandoffDeletion,
  type CanonicalHandoffEntry,
  type CanonicalHandoffResult,
  type DecodedHandoffManifest,
} from './submodule-handoff-contract.mts';
import {compareAuthoritativeSubmoduleInventories} from './submodule-inventory.mts';
import {gitOutput, runGitProcess} from './git-process.mts';
import {
  acquireFilesystemLockSync,
  acquireFilesystemLocksSync,
} from './filesystem-lock.mts';

type HandoffResultEntry = CanonicalHandoffResult;
type HandoffDeletionEntry = CanonicalHandoffDeletion;
type HandoffEntry = CanonicalHandoffEntry;

type GitlinkChange =
  | {
      readonly path: string;
      readonly baseSha?: string;
      readonly resultSha: string;
      readonly deleted?: false;
    }
  | {
      readonly path: string;
      readonly baseSha: string;
      readonly deleted: true;
    };

type HandoffManifest = DecodedHandoffManifest;
type RecursiveHandoffManifest = Extract<HandoffManifest, {version: 2}>;

export interface PublishedSubmoduleIntegration {
  readonly path: string;
  readonly baseSha: string;
  readonly resultSha: string;
  readonly remoteUrl: string;
  readonly remoteRef: string;
  readonly deleted?: false;
}

export interface DeletedSubmoduleIntegration {
  readonly path: string;
  readonly baseSha: string;
  readonly deleted: true;
}

export type IntegratedSubmodule =
  | PublishedSubmoduleIntegration
  | DeletedSubmoduleIntegration;

export interface SubmoduleAuthorityTransition {
  readonly path: string;
  readonly pathChain: readonly string[];
  readonly relativePath: string;
  readonly parentPath?: string;
  readonly baseSha: string;
  readonly resultSha?: string;
  readonly deleted: boolean;
}

interface ConsumedHandoffManifest {
  readonly name: string;
  readonly contentHash: string;
  readonly handoffId?: string;
  readonly entries: readonly HandoffEntry[];
}

export interface SubmoduleIntegrationPlan {
  readonly instructions: readonly IntegratedSubmodule[];
  readonly authorityTransitions: readonly SubmoduleAuthorityTransition[];
  readonly consumedManifests: readonly ConsumedHandoffManifest[];
}

interface IntegrationOptions {
  readonly repositoryRoot: string;
  readonly branches: readonly string[];
  readonly baseRef: string;
  readonly integrationId: string;
}

function isDeletedHandoff(entry: HandoffEntry): entry is HandoffDeletionEntry {
  return entry.deleted === true;
}

function git(
  cwd: string,
  args: readonly string[],
  stdio: 'pipe' | 'inherit' = 'pipe',
) {
  return gitOutput(cwd, args, {stdio});
}

function submoduleMetadata(
  repositoryRoot: string,
  ref: string,
  submodulePath: string,
  gitDir?: string,
) {
  const blob = `${ref}:.gitmodules`;
  const repositoryArgs = gitDir === undefined ? [] : ['--git-dir', gitDir];
  const paths = git(repositoryRoot, [
    ...repositoryArgs,
    'config',
    '-z',
    '--blob',
    blob,
    '--get-regexp',
    '^submodule\\..*\\.path$',
  ]);
  const entry = paths
    .split('\0')
    .map((record) => {
      const separator = record.indexOf('\n');
      return separator < 0
        ? undefined
        : {
            key: record.slice(0, separator),
            value: record.slice(separator + 1),
          };
    })
    .find((candidate) => candidate?.value === submodulePath);
  if (entry === undefined) {
    throw new Error(
      `Changed submodule '${submodulePath}' has no .gitmodules entry at ${ref}.`,
    );
  }
  const name = entry.key.slice('submodule.'.length, -'.path'.length);
  const rawUrl = git(repositoryRoot, [
    ...repositoryArgs,
    'config',
    '--blob',
    blob,
    '--get',
    `submodule.${name}.url`,
  ]);
  return {rawUrl};
}

function changedGitlinks(
  cwd: string,
  baseRef: string,
  resultRef: string,
  gitDir?: string,
) {
  return compareAuthoritativeSubmoduleInventories({
    repositoryRoot: cwd,
    baseRef,
    resultRef,
    gitDir,
  }) satisfies readonly GitlinkChange[];
}

function existingCanonicalStorageDirectory(
  candidate: string,
  canonicalParent: string,
  label: string,
): string | undefined {
  let info;
  try {
    info = lstatSync(candidate);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
      return undefined;
    }
    throw error;
  }
  if (info.isSymbolicLink()) {
    throw new Error(`${label} handoff storage is a symbolic link: ${candidate}`);
  }
  if (!info.isDirectory()) {
    throw new Error(`${label} handoff storage is not a directory: ${candidate}`);
  }
  const canonicalCandidate = realpathSync(candidate);
  const relativePath = path.relative(canonicalParent, canonicalCandidate);
  if (
    relativePath === '..' ||
    relativePath.startsWith(`..${path.sep}`) ||
    path.isAbsolute(relativePath)
  ) {
    throw new Error(`${label} handoff storage escapes its repository: ${candidate}`);
  }
  return canonicalCandidate;
}

function validateHandoffStorageRoots(
  repositoryRoot: string,
  handoffRoot: string,
): void {
  const canonicalRepositoryRoot = realpathSync(repositoryRoot);
  const canonicalSandcastleRoot = existingCanonicalStorageDirectory(
    path.join(repositoryRoot, '.sandcastle'),
    canonicalRepositoryRoot,
    'Sandcastle',
  );
  if (canonicalSandcastleRoot === undefined) {
    return;
  }
  const canonicalHandoffRoot = existingCanonicalStorageDirectory(
    handoffRoot,
    canonicalSandcastleRoot,
    'Submodule handoff',
  );
  if (canonicalHandoffRoot === undefined) {
    return;
  }
  for (const [name, label] of [
    ['bundles', 'Bundle'],
    ['manifests', 'Manifest'],
    ['repositories', 'Repository'],
  ] as const) {
    existingCanonicalStorageDirectory(
      path.join(handoffRoot, name),
      canonicalHandoffRoot,
      label,
    );
  }
}

function validateHandoffUnlocked(
  repositoryRoot: string,
  repositoriesRoot: string,
  branch: string,
  rootBaseRef: string,
  entry: HandoffEntry,
  manifestVersion: 1 | 2,
  handoffId: string | undefined,
  pathChain: readonly string[],
  parent?: HandoffResultEntry,
): HandoffEntry {
  const logicalPath = logicalSubmodulePath(entry);
  const relativePath = relativeSubmodulePath(entry);
  const ownerGitDir = parent === undefined ? undefined : parent.durableRepo;
  const ownerResultRef = parent === undefined ? branch : parent.resultSha;
  const ownerBaseRef = parent === undefined ? rootBaseRef : parent.baseSha;
  if (isDeletedHandoff(entry) && ownerBaseRef === undefined) {
    throw new Error(`Deleted submodule '${logicalPath}' has no owner base ref.`);
  }
  if (ownerBaseRef === undefined) {
    throw new Error(
      `Changed submodule '${logicalPath}' has no authoritative owner base ref.`,
    );
  }
  const baseMetadata = submoduleMetadata(
    repositoryRoot,
    ownerBaseRef,
    relativePath,
    ownerGitDir,
  );
  if (baseMetadata.rawUrl !== entry.rawUrl) {
    throw new Error(
      `Submodule '${logicalPath}' has conflicting committed remotes between its manifest and authoritative base history on ${branch}.`,
    );
  }
  const authoritativeUrl = authoritativeSubmoduleUrl(
    parent?.configuredUrl,
    baseMetadata.rawUrl,
    logicalPath,
  );
  if (entry.configuredUrl !== authoritativeUrl) {
    throw new Error(
      `Manifest configured destination for '${logicalPath}' does not match authoritative base history.`,
    );
  }
  if (!isDeletedHandoff(entry)) {
    const resultMetadata = submoduleMetadata(
      repositoryRoot,
      ownerResultRef,
      relativePath,
      ownerGitDir,
    );
    if (resultMetadata.rawUrl !== baseMetadata.rawUrl) {
      throw new Error(
        `Submodule '${logicalPath}' has conflicting committed remotes between authoritative base and result history on ${branch}.`,
      );
    }
  }
  if (manifestVersion === 2) {
    if (!handoffId) {
      throw new Error(`Recursive handoff '${logicalPath}' has no handoff id.`);
    }
    if (!isDeletedHandoff(entry)) {
      const expectedDurableRepo = path.join(
        repositoriesRoot,
        durableRepositoryName(pathChain),
      );
      if (
        realpathSync(entry.durableRepo) !== realpathSync(expectedDurableRepo)
      ) {
        throw new Error(
          `Recursive handoff '${logicalPath}' does not use its derived durable repository.`,
        );
      }
      const expectedDurableRef = `refs/sandcastle/handoffs/${handoffId}/result`;
      const expectedDurableBaseRef = `refs/sandcastle/handoffs/${handoffId}/base`;
      if (
        entry.durableRef !== expectedDurableRef ||
        (entry.baseSha !== undefined &&
          entry.durableBaseRef !== expectedDurableBaseRef)
      ) {
        throw new Error(
          `Recursive handoff '${logicalPath}' does not use its derived durable refs.`,
        );
      }
    }
  }
  const ownerArgs = ownerGitDir === undefined ? [] : ['--git-dir', ownerGitDir];
  if (isDeletedHandoff(entry)) {
    const baseTreeEntry = git(repositoryRoot, [
      ...ownerArgs,
      'ls-tree',
      ownerBaseRef,
      '--',
      relativePath,
    ]);
    const resultTreeEntry = git(repositoryRoot, [
      ...ownerArgs,
      'ls-tree',
      ownerResultRef,
      '--',
      relativePath,
    ]);
    const [mode, type, sha] = baseTreeEntry.split(/\s+/, 3);
    if (
      mode !== '160000' ||
      type !== 'commit' ||
      sha !== entry.baseSha ||
      resultTreeEntry !== ''
    ) {
      throw new Error(`Deleted gitlink for '${logicalPath}' is not exact.`);
    }
    return {...entry, configuredUrl: authoritativeUrl};
  }
  const durableInfo = lstatSync(entry.durableRepo);
  if (durableInfo.isSymbolicLink()) {
    throw new Error(
      `Durable repository handoff storage is a symbolic link: ${entry.durableRepo}`,
    );
  }
  if (!durableInfo.isDirectory()) {
    throw new Error(
      `Durable repository handoff storage is not a directory: ${entry.durableRepo}`,
    );
  }
  const canonicalRepositoriesRoot = realpathSync(repositoriesRoot);
  const durableRepo = realpathSync(entry.durableRepo);
  const durableRelativePath = path.relative(
    canonicalRepositoriesRoot,
    durableRepo,
  );
  if (
    durableRelativePath === '..' ||
    durableRelativePath.startsWith(`..${path.sep}`) ||
    path.isAbsolute(durableRelativePath)
  ) {
    throw new Error(
      `Submodule handoff repository escapes durable storage: ${durableRepo}`,
    );
  }
  const durableSha = git(repositoryRoot, [
    '--git-dir',
    durableRepo,
    'rev-parse',
    entry.durableRef,
  ]);
  if (durableSha !== entry.resultSha) {
    throw new Error(
      `Durable ref for '${logicalPath}' does not contain its recorded gitlink.`,
    );
  }
  if (manifestVersion === 2 && entry.baseSha !== undefined) {
    if (entry.durableBaseRef === undefined) {
      throw new Error(
        `Recursive handoff '${logicalPath}' has no durable base ref.`,
      );
    }
    const durableBaseSha = git(repositoryRoot, [
      '--git-dir',
      durableRepo,
      'rev-parse',
      entry.durableBaseRef,
    ]);
    if (durableBaseSha !== entry.baseSha) {
      throw new Error(
        `Durable base ref for '${logicalPath}' does not contain its recorded base gitlink.`,
      );
    }
  }
  const treeEntry = git(repositoryRoot, [
    ...ownerArgs,
    'ls-tree',
    ownerResultRef,
    '--',
    relativePath,
  ]);
  const [mode, type, sha] = treeEntry.split(/\s+/, 3);
  if (mode !== '160000' || type !== 'commit' || sha !== entry.resultSha) {
    throw new Error(
      `Parent gitlink for '${logicalPath}' does not record ${entry.resultSha}.`,
    );
  }
  return {...entry, configuredUrl: authoritativeUrl, durableRepo};
}

function validateHandoff(
  repositoryRoot: string,
  repositoriesRoot: string,
  branch: string,
  rootBaseRef: string,
  entry: HandoffEntry,
  manifestVersion: 1 | 2,
  handoffId: string | undefined,
  pathChain: readonly string[],
  parent?: HandoffResultEntry,
): HandoffEntry {
  const lockTargets = [
    parent?.durableRepo,
    isDeletedHandoff(entry) ? undefined : entry.durableRepo,
  ].filter(
    (candidate, index, all): candidate is string =>
      candidate !== undefined && all.indexOf(candidate) === index,
  );
  const releaseLocks = acquireFilesystemLocksSync(lockTargets, {
    label: 'durable submodule repository',
  });
  try {
    return validateHandoffUnlocked(
      repositoryRoot,
      repositoriesRoot,
      branch,
      rootBaseRef,
      entry,
      manifestVersion,
      handoffId,
      pathChain,
      parent,
    );
  } finally {
    releaseLocks();
  }
}

function loadHandoffs(
  repositoryRoot: string,
  baseRef: string,
  branches: readonly string[],
) {
  const handoffRoot = path.join(repositoryRoot, '.sandcastle', 'submodule-handoffs');
  const manifestsRoot = path.join(handoffRoot, 'manifests');
  const repositoriesRoot = path.join(handoffRoot, 'repositories');
  validateHandoffStorageRoots(repositoryRoot, handoffRoot);
  const selectedBranches = new Set(branches);
  let manifestNames: string[];
  try {
    manifestNames = readdirSync(manifestsRoot).filter((name) => name.endsWith('.json'));
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === 'ENOENT') {
      manifestNames = [];
    } else {
      throw error;
    }
  }

  const manifestRecords = manifestNames.map((name) => {
    const contents = readFileSync(path.join(manifestsRoot, name), 'utf8');
    return {
      name,
      contents,
      manifest: decodeHandoffManifest(JSON.parse(contents)),
    };
  });
  const matchingRecursiveManifests = new Map<
    string,
    Array<{
      readonly name: string;
      readonly contents: string;
      readonly manifest: RecursiveHandoffManifest;
    }>
  >();
  for (const record of manifestRecords) {
    const {manifest} = record;
    if (manifest.version !== 2 || !selectedBranches.has(manifest.branch)) {
      continue;
    }
    const branchTip = git(repositoryRoot, ['rev-parse', manifest.branch]);
    if (manifest.root.resultSha !== branchTip) {
      continue;
    }
    const candidates = matchingRecursiveManifests.get(manifest.branch) ?? [];
    candidates.push({...record, manifest});
    matchingRecursiveManifests.set(manifest.branch, candidates);
  }
  for (const [branch, candidates] of matchingRecursiveManifests) {
    if (candidates.length !== 1) {
      throw new Error(
        `Branch '${branch}' has ${candidates.length} matching recursive handoff manifests.`,
      );
    }
  }

  const selected: HandoffEntry[] = [];
  const consumedRecords = new Set<(typeof manifestRecords)[number]>();
  const rootIdentity = '\0root';
  for (const [branch, [record]] of matchingRecursiveManifests) {
    const {manifest} = record;
    consumedRecords.add(record);
    if (
      manifest.root.baseSha !== git(repositoryRoot, ['rev-parse', baseRef])
    ) {
      throw new Error(
        `Recursive handoff manifest for '${branch}' does not match its integration base.`,
      );
    }
    const expectedByOwner = new Map<string, Map<string, GitlinkChange>>();
    expectedByOwner.set(
      rootIdentity,
      new Map(
        changedGitlinks(
          repositoryRoot,
          manifest.root.baseSha,
          manifest.root.resultSha,
        ).map((entry) => [entry.path, entry]),
      ),
    );
    const selectedByIdentity = new Map<string, HandoffEntry>();
    for (const entry of manifest.entries) {
      const logicalPath = logicalSubmodulePath(entry);
      const relativePath = relativeSubmodulePath(entry);
      const pathChain = entry.pathChain;
      const identity = handoffPathIdentity(pathChain);
      const parentIdentity =
        pathChain.length === 1
          ? rootIdentity
          : handoffPathIdentity(pathChain.slice(0, -1));
      const parentCandidate =
        parentIdentity === rootIdentity
          ? undefined
          : selectedByIdentity.get(parentIdentity);
      if (
        parentIdentity !== rootIdentity &&
        (parentCandidate === undefined || isDeletedHandoff(parentCandidate))
      ) {
        throw new Error(
          `Nested submodule '${logicalPath}' appears before or without its parent.`,
        );
      }
      const parent =
        parentCandidate === undefined || isDeletedHandoff(parentCandidate)
          ? undefined
          : parentCandidate;
      const expectedChanges = expectedByOwner.get(parentIdentity);
      const expectedChange = expectedChanges?.get(relativePath);
      if (
        expectedChange === undefined ||
        (expectedChange.deleted === true) !== isDeletedHandoff(entry) ||
        expectedChange.baseSha !== entry.baseSha ||
        (!isDeletedHandoff(entry) &&
          (expectedChange.deleted === true ||
            expectedChange.resultSha !== entry.resultSha))
      ) {
        throw new Error(
          `Recursive handoff '${logicalPath}' is not an exact changed gitlink.`,
        );
      }
      const validatedEntry = validateHandoff(
        repositoryRoot,
        repositoriesRoot,
        branch,
        manifest.root.baseSha,
        entry,
        2,
        manifest.handoffId,
        pathChain,
        parent,
      );
      expectedChanges?.delete(relativePath);
      selected.push(validatedEntry);
      selectedByIdentity.set(identity, validatedEntry);
      expectedByOwner.set(
        identity,
        isDeletedHandoff(validatedEntry)
          ? new Map()
          : new Map(
              changedGitlinks(
                repositoryRoot,
                validatedEntry.baseSha,
                validatedEntry.resultSha,
                validatedEntry.durableRepo,
              ).map((child) => [child.path, child]),
            ),
      );
    }
    for (const [ownerIdentity, missing] of expectedByOwner) {
      if (missing.size > 0) {
        const child = [...missing.values()][0];
        throw new Error(
          `Recursive handoff for '${branch}' is missing changed child ` +
            `'${child.path}' under ${ownerIdentity}.`,
        );
      }
    }
  }

  const expectedLegacy = new Map<
    string,
    {branch: string; path: string; resultSha: string}
  >();
  for (const branch of branches) {
    if (matchingRecursiveManifests.has(branch)) {
      continue;
    }
    for (const entry of changedGitlinks(repositoryRoot, baseRef, branch)) {
      if (entry.deleted === true) {
        continue;
      }
      const key = branch + '\0' + entry.path + '\0' + entry.resultSha;
      expectedLegacy.set(key, {
        branch,
        path: entry.path,
        resultSha: entry.resultSha,
      });
    }
  }
  for (const record of manifestRecords) {
    const {manifest} = record;
    if (
      manifest.version !== 1 ||
      matchingRecursiveManifests.has(manifest.branch) ||
      !selectedBranches.has(manifest.branch)
    ) {
      continue;
    }
    const selectedBefore = selected.length;
    for (const entry of manifest.entries) {
      if (isDeletedHandoff(entry)) {
        continue;
      }
      const logicalPath = logicalSubmodulePath(entry);
      const key =
        manifest.branch + '\0' + logicalPath + '\0' + entry.resultSha;
      if (!expectedLegacy.has(key)) {
        continue;
      }
      selected.push(
        validateHandoff(
          repositoryRoot,
          repositoriesRoot,
          manifest.branch,
          baseRef,
          entry,
          1,
          undefined,
          entry.pathChain,
        ),
      );
      expectedLegacy.delete(key);
    }
    if (selected.length > selectedBefore) consumedRecords.add(record);
  }
  if (expectedLegacy.size > 0) {
    const missing = [...expectedLegacy.values()][0];
    throw new Error(
      "Changed submodule '" +
        missing.path +
        "' on " +
        missing.branch +
        ' has no durable Sandcastle handoff for ' +
        missing.resultSha +
        '.',
    );
  }
  return {
    entries: selected,
    consumedManifests: [...consumedRecords].map((record) => ({
      name: record.name,
      contentHash: createHash('sha256').update(record.contents).digest('hex'),
      handoffId:
        record.manifest.version === 2
          ? record.manifest.handoffId
          : undefined,
      entries: record.manifest.entries,
    })),
  };
}

function verifyRemoteCommit(remoteUrl: string, remoteRef: string, sha: string) {
  const verificationRoot = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-submodule-reachability-'),
  );
  try {
    const advertised = git(verificationRoot, [
      'ls-remote',
      '--refs',
      remoteUrl,
      remoteRef,
    ]);
    if (advertised !== `${sha}\t${remoteRef}`) {
      throw new Error(
        `Published submodule ref '${remoteRef}' does not advertise ${sha}.`,
      );
    }
    git(verificationRoot, ['init', '--bare']);
    const verificationRef = 'refs/sandcastle/verified';
    git(verificationRoot, [
      'fetch',
      '--no-auto-maintenance',
      '--no-tags',
      remoteUrl,
      `${remoteRef}:${verificationRef}`,
    ]);
    if (git(verificationRoot, ['rev-parse', verificationRef]) !== sha) {
      throw new Error(
        `Fresh fetch of submodule ref '${remoteRef}' did not resolve to ${sha}.`,
      );
    }
  } finally {
    rmSync(verificationRoot, {
      recursive: true,
      force: true,
      maxRetries: 5,
      retryDelay: 100,
    });
  }
}

export function integrateSubmoduleHandoffs(
  options: IntegrationOptions,
): SubmoduleIntegrationPlan {
  const {entries, consumedManifests} = loadHandoffs(
    options.repositoryRoot,
    options.baseRef,
    options.branches,
  );
  const byIdentity = new Map<string, HandoffEntry[]>();
  for (const entry of entries) {
    const identity = handoffPathIdentity(entry.pathChain);
    const existing = byIdentity.get(identity) ?? [];
    existing.push(entry);
    byIdentity.set(identity, existing);
  }

  const ordered = [...byIdentity.entries()].sort(([, left], [, right]) => {
    const leftDepth = submodulePathDepth(left[0]);
    const rightDepth = submodulePathDepth(right[0]);
    return rightDepth - leftDepth;
  });
  const integratedByIdentity = new Map<
    string,
    | (PublishedSubmoduleIntegration & {
        readonly identity: string;
        readonly pathChain: readonly string[];
        readonly deleted?: false;
        readonly parentIdentity?: string;
        readonly parentPath?: string;
        readonly relativePath: string;
        readonly depth: number;
      })
    | {
        readonly identity: string;
        readonly pathChain: readonly string[];
        readonly deleted: true;
        readonly path: string;
        readonly baseSha: string;
        readonly parentIdentity?: string;
        readonly parentPath?: string;
        readonly relativePath: string;
        readonly depth: number;
      }
  >();
  for (const [identity, pathEntries] of ordered) {
    const submodulePath = logicalSubmodulePath(pathEntries[0]);
    const deletedEntries = pathEntries.filter(isDeletedHandoff);
    const resultEntries = pathEntries.filter(
      (entry): entry is HandoffResultEntry => !isDeletedHandoff(entry),
    );
    if (deletedEntries.length > 0 && resultEntries.length > 0) {
      throw new Error(
        `Changed submodule '${submodulePath}' has a delete/modify conflict.`,
      );
    }
    const configuredUrls = new Set(
      pathEntries.map((entry) => entry.configuredUrl),
    );
    if (configuredUrls.size !== 1) {
      throw new Error(`Changed submodule '${submodulePath}' has conflicting remotes.`);
    }
    const rawUrls = new Set(pathEntries.map((entry) => entry.rawUrl));
    if (rawUrls.size !== 1) {
      throw new Error(
        `Changed submodule '${submodulePath}' has conflicting committed remotes.`,
      );
    }
    if (deletedEntries.length > 0) {
      const representative = deletedEntries[0];
      const representativePathChain = representative.pathChain;
      integratedByIdentity.set(identity, {
        identity,
        pathChain: representativePathChain,
        deleted: true,
        path: logicalSubmodulePath(representative),
        baseSha: representative.baseSha,
        parentIdentity:
          representativePathChain.length === 1
            ? undefined
            : handoffPathIdentity(representativePathChain.slice(0, -1)),
        parentPath: parentSubmodulePath(representative),
        relativePath: relativeSubmodulePath(representative),
        depth: submodulePathDepth(representative),
      });
      continue;
    }
    const distinctEntries = resultEntries.filter(
      (entry, index) =>
        resultEntries.findIndex(
          (candidate) => candidate.resultSha === entry.resultSha,
        ) === index,
    );
    const baseShas = new Set(resultEntries.map((entry) => entry.baseSha));
    if (baseShas.size !== 1 || resultEntries[0].baseSha === undefined) {
      throw new Error(
        `Changed submodule '${submodulePath}' has conflicting fixed bases.`,
      );
    }
    const remoteUrl = resultEntries[0].configuredUrl;
    const integrationRoot = mkdtempSync(
      path.join(tmpdir(), 'sandcastle-submodule-merge-'),
    );
    const checkout = path.join(integrationRoot, 'repository');
    let releaseDurableRepositories: () => void = () => undefined;
    try {
      git(integrationRoot, ['clone', '--no-checkout', remoteUrl, checkout]);
      git(checkout, ['config', 'user.name', 'Sandcastle Merge']);
      git(checkout, ['config', 'user.email', 'sandcastle@localhost']);
      const durableRepositories = [
        ...new Set(distinctEntries.map((entry) => entry.durableRepo)),
      ];
      releaseDurableRepositories = acquireFilesystemLocksSync(
        durableRepositories,
        {label: 'durable submodule repository'},
      );
      distinctEntries.forEach((entry, index) => {
        git(checkout, [
          'fetch',
          entry.durableRepo,
          `${entry.durableRef}:refs/remotes/sandcastle/handoff-${index}`,
        ]);
      });
      const childIntegrations = [...integratedByIdentity.values()].filter(
        (entry) => entry.parentIdentity === identity,
      );
      const normalizedRefs: string[] = [];
      for (let index = 0; index < distinctEntries.length; index += 1) {
        git(checkout, [
          'checkout',
          '--detach',
          `refs/remotes/sandcastle/handoff-${index}`,
        ]);
        for (const child of childIntegrations) {
          if (child.deleted === true) {
            git(checkout, [
              'update-index',
              '--force-remove',
              '--',
              child.relativePath,
            ]);
          } else {
            git(checkout, [
              'update-index',
              '--cacheinfo',
              `160000,${child.resultSha},${child.relativePath}`,
            ]);
          }
        }
        if (childIntegrations.length > 0) {
          git(checkout, [
            'commit',
            '--allow-empty',
            '-m',
            'Sandcastle: record integrated nested submodules',
          ]);
        }
        const normalizedRef = `refs/remotes/sandcastle/normalized-${index}`;
        git(checkout, ['update-ref', normalizedRef, 'HEAD']);
        normalizedRefs.push(normalizedRef);
      }
      git(checkout, ['checkout', '--detach', normalizedRefs[0]]);
      for (let index = 1; index < normalizedRefs.length; index += 1) {
        git(checkout, ['merge', '--no-edit', normalizedRefs[index]], 'inherit');
      }
      const resultSha = git(checkout, ['rev-parse', 'HEAD']);
      const representative = distinctEntries[0];
      const representativePathChain = representative.pathChain;
      const usesRecursiveIdentity = pathEntries.some(
        (entry) => entry.manifestVersion === 2,
      );
      const remoteRef =
        `refs/heads/sandcastle/integration/${options.integrationId}/` +
        (usesRecursiveIdentity
          ? encodedSubmodulePathIdentity(representativePathChain)
          : encodeURIComponent(submodulePath));
      git(checkout, ['push', remoteUrl, `HEAD:${remoteRef}`], 'inherit');
      verifyRemoteCommit(remoteUrl, remoteRef, resultSha);
      const integrated = {
        identity,
        pathChain: representativePathChain,
        path: submodulePath,
        baseSha: resultEntries[0].baseSha,
        resultSha,
        remoteUrl,
        remoteRef,
        parentIdentity:
          representativePathChain.length === 1
            ? undefined
            : handoffPathIdentity(representativePathChain.slice(0, -1)),
        parentPath: parentSubmodulePath(representative),
        relativePath: relativeSubmodulePath(representative),
        depth: submodulePathDepth(representative),
      };
      integratedByIdentity.set(identity, integrated);
    } finally {
      releaseDurableRepositories();
      rmSync(integrationRoot, {recursive: true, force: true});
    }
  }
  const instructions = [...integratedByIdentity.values()]
    .filter((entry) => entry.parentIdentity === undefined)
    .map((entry): IntegratedSubmodule =>
      entry.deleted === true
        ? {
            path: entry.path,
            baseSha: entry.baseSha,
            deleted: true,
          }
        : {
            path: entry.path,
            baseSha: entry.baseSha,
            resultSha: entry.resultSha,
            remoteUrl: entry.remoteUrl,
            remoteRef: entry.remoteRef,
          },
    );
  const authorityTransitions = [...integratedByIdentity.values()]
    .sort((left, right) => left.depth - right.depth)
    .map(
      (entry): SubmoduleAuthorityTransition => ({
        path: entry.path,
        pathChain: entry.pathChain,
        relativePath: entry.relativePath,
        parentPath: entry.parentPath,
        baseSha: entry.baseSha,
        resultSha: entry.deleted === true ? undefined : entry.resultSha,
        deleted: entry.deleted === true,
      }),
    );
  return {instructions, authorityTransitions, consumedManifests};
}

/**
 * Removes only artifacts consumed by a verified integration plan.
 *
 * Call this after parent publication and fresh recursive verification. The
 * manifest is removed last so a failed cleanup retains its recovery index.
 */
export function cleanupConsumedSubmoduleHandoffs(
  repositoryRoot: string,
  plan: SubmoduleIntegrationPlan,
): void {
  if (plan.consumedManifests.length === 0) return;
  const handoffRoot = path.join(
    repositoryRoot,
    '.sandcastle',
    'submodule-handoffs',
  );
  const manifestsRoot = path.join(handoffRoot, 'manifests');
  const bundlesRoot = path.join(handoffRoot, 'bundles');
  const repositoriesRoot = path.join(handoffRoot, 'repositories');
  validateHandoffStorageRoots(repositoryRoot, handoffRoot);
  const releaseLifecycle = acquireFilesystemLockSync(
    path.join(handoffRoot, '.artifact-lifecycle'),
    {label: 'submodule handoff artifact lifecycle'},
  );
  let releaseDurableRepositories: () => void = () => undefined;
  try {
    const manifestNames = new Set<string>();
    const refDeletions = new Map<
      string,
      {readonly durableRepo: string; readonly ref: string; readonly sha: string}
    >();
    const preflight: Array<{
      readonly manifestPath: string;
      readonly manifestExists: boolean;
      readonly bundlePaths: readonly string[];
    }> = [];
    for (const consumed of plan.consumedManifests) {
      if (
        path.basename(consumed.name) !== consumed.name ||
        !consumed.name.endsWith('.json')
      ) {
        throw new Error(`Unsafe consumed handoff manifest name: ${consumed.name}`);
      }
      if (manifestNames.has(consumed.name)) {
        throw new Error(
          `Consumed handoff manifest appears more than once: ${consumed.name}`,
        );
      }
      manifestNames.add(consumed.name);
      const manifestPath = path.join(manifestsRoot, consumed.name);
      let manifestExists = true;
      try {
        const info = lstatSync(manifestPath);
        if (info.isSymbolicLink() || !info.isFile()) {
          throw new Error(
            `Consumed handoff manifest is not a regular file: ${manifestPath}`,
          );
        }
        const contents = readFileSync(manifestPath, 'utf8');
        const actualHash = createHash('sha256').update(contents).digest('hex');
        if (actualHash !== consumed.contentHash) {
          throw new Error(
            `Consumed handoff manifest changed after integration: ${manifestPath}`,
          );
        }
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
          manifestExists = false;
        } else {
          throw error;
        }
      }
      const bundlePaths: string[] = [];
      if (consumed.handoffId !== undefined) {
        if (!/^[A-Za-z0-9._-]+$/.test(consumed.handoffId)) {
          throw new Error(
            `Unsafe consumed handoff id: ${consumed.handoffId}`,
          );
        }
        for (const entry of consumed.entries) {
          if (isDeletedHandoff(entry)) continue;
          const encodedPath =
            entry.pathChain.length === 1
              ? encodeURIComponent(entry.pathChain[0])
              : encodedSubmodulePathIdentity(entry.pathChain);
          const bundlePath = path.join(
            bundlesRoot,
            `${consumed.handoffId}-${encodedPath}.bundle`,
          );
          try {
            const info = lstatSync(bundlePath);
            if (info.isSymbolicLink() || !info.isFile()) {
              throw new Error(
                `Consumed handoff bundle is not a regular file: ${bundlePath}`,
              );
            }
            bundlePaths.push(bundlePath);
          } catch (error) {
            if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
              throw error;
            }
          }
        }
      }
      for (const entry of consumed.entries) {
        if (isDeletedHandoff(entry)) continue;
        for (const [ref, sha] of [
          [entry.durableRef, entry.resultSha],
          [entry.durableBaseRef, entry.baseSha],
        ] as const) {
          if (ref === undefined || sha === undefined) continue;
          if (!ref.startsWith('refs/sandcastle/handoffs/')) {
            throw new Error(`Unsafe consumed durable ref: ${ref}`);
          }
          const key = `${entry.durableRepo}\0${ref}`;
          const existing = refDeletions.get(key);
          if (existing !== undefined && existing.sha !== sha) {
            throw new Error(`Consumed durable ref has conflicting SHAs: ${ref}`);
          }
          refDeletions.set(key, {
            durableRepo: entry.durableRepo,
            ref,
            sha,
          });
        }
      }
      preflight.push({manifestPath, manifestExists, bundlePaths});
    }

    const durableRepositories = [
      ...new Set([...refDeletions.values()].map((entry) => entry.durableRepo)),
    ].sort();
    releaseDurableRepositories = acquireFilesystemLocksSync(
      durableRepositories,
      {label: 'durable submodule repository'},
    );
    if (durableRepositories.length > 0) {
      const canonicalRepositoriesRoot = realpathSync(repositoriesRoot);
      for (const durableRepo of durableRepositories) {
        const durableInfo = lstatSync(durableRepo);
        if (durableInfo.isSymbolicLink() || !durableInfo.isDirectory()) {
          throw new Error(
            `Unsafe durable repository during cleanup: ${durableRepo}`,
          );
        }
        const canonicalDurable = realpathSync(durableRepo);
        const relativeDurable = path.relative(
          canonicalRepositoriesRoot,
          canonicalDurable,
        );
        if (
          relativeDurable === '..' ||
          relativeDurable.startsWith(`..${path.sep}`) ||
          path.isAbsolute(relativeDurable)
        ) {
          throw new Error(
            `Durable repository cleanup escapes handoff storage: ${canonicalDurable}`,
          );
        }
      }
    }
    for (const deletion of refDeletions.values()) {
      const current = runGitProcess(
        repositoryRoot,
        [
          '--git-dir',
          deletion.durableRepo,
          'rev-parse',
          '--verify',
          '--quiet',
          deletion.ref,
        ],
        {allowExitCodes: [0, 1, 128]},
      );
      if (current.status !== 0) continue;
      if (current.stdout !== deletion.sha) {
        throw new Error(
          `Consumed durable ref changed after integration: ${deletion.ref}`,
        );
      }
    }

    for (const deletion of refDeletions.values()) {
      const current = runGitProcess(
        repositoryRoot,
        [
          '--git-dir',
          deletion.durableRepo,
          'rev-parse',
          '--verify',
          '--quiet',
          deletion.ref,
        ],
        {allowExitCodes: [0, 1, 128]},
      );
      if (current.status === 0) {
        git(repositoryRoot, [
          '--git-dir',
          deletion.durableRepo,
          'update-ref',
          '-d',
          deletion.ref,
          deletion.sha,
        ]);
      }
    }
    for (const record of preflight) {
      for (const bundlePath of record.bundlePaths) rmSync(bundlePath);
    }
    for (const record of preflight) {
      if (record.manifestExists) rmSync(record.manifestPath);
    }
  } finally {
    releaseDurableRepositories();
    releaseLifecycle();
  }
}

export function verifyFreshSubmodules(repositoryRoot: string): void {
  const verificationRoot = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-superproject-verification-'),
  );
  const checkout = path.join(verificationRoot, 'checkout');
  try {
    git(verificationRoot, [
      'clone',
      '--local',
      '--no-hardlinks',
      '--no-recurse-submodules',
      repositoryRoot,
      checkout,
    ]);
    git(checkout, ['submodule', 'sync', '--recursive'], 'inherit');
    git(
      checkout,
      ['submodule', 'update', '--init', '--recursive', '--jobs', '4'],
      'inherit',
    );
  } finally {
    rmSync(verificationRoot, {recursive: true, force: true});
  }
}

export function verifyIntegratedGitlinks(
  repositoryRoot: string,
  integrations: readonly IntegratedSubmodule[],
  baseRef?: string,
): void {
  if (baseRef !== undefined) {
    const actualChanges = compareAuthoritativeSubmoduleInventories({
      repositoryRoot,
      baseRef,
      resultRef: 'HEAD',
    });
    const expectedByPath = new Map(
      integrations.map((integration) => [integration.path, integration]),
    );
    for (const change of actualChanges) {
      const expected = expectedByPath.get(change.path);
      if (
        expected === undefined ||
        (change.deleted === true) !== (expected.deleted === true) ||
        change.baseSha !== expected.baseSha ||
        (change.deleted !== true &&
          (expected.deleted === true ||
            change.resultSha !== expected.resultSha))
      ) {
        throw new Error(
          `Merged parent submodule inventory change for '${change.path}' was not authorized by the integration plan.`,
        );
      }
      expectedByPath.delete(change.path);
    }
    if (expectedByPath.size > 0) {
      const missing = expectedByPath.keys().next().value as string;
      throw new Error(
        `Merged parent is missing planned submodule inventory change for '${missing}'.`,
      );
    }
  }
  for (const integration of integrations) {
    const treeEntry = git(repositoryRoot, ['ls-tree', 'HEAD', '--', integration.path]);
    if (integration.deleted === true) {
      if (treeEntry !== '') {
        throw new Error(
          `Merged parent retained deleted submodule ${integration.path}.`,
        );
      }
      continue;
    }
    const [mode, type, sha] = treeEntry.split(/\s+/, 3);
    if (
      mode !== '160000' ||
      type !== 'commit' ||
      sha !== integration.resultSha
    ) {
      throw new Error(
        'Merged parent does not record published submodule ' +
          integration.path +
          ' at ' +
          integration.resultSha +
          '.',
      );
    }
  }
}
