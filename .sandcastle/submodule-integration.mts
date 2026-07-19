import {execFileSync} from 'node:child_process';
import {
  mkdtempSync,
  readFileSync,
  readdirSync,
  rmSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';

interface HandoffEntry {
  readonly path: string;
  readonly configuredUrl: string;
  readonly rawUrl: string;
  readonly baseSha?: string;
  readonly resultSha: string;
  readonly durableRepo: string;
  readonly durableRef: string;
}

interface HandoffManifest {
  readonly version: 1;
  readonly branch: string;
  readonly entries: readonly HandoffEntry[];
}

export interface IntegratedSubmodule {
  readonly path: string;
  readonly resultSha: string;
  readonly remoteUrl: string;
  readonly remoteRef: string;
}

interface IntegrationOptions {
  readonly repositoryRoot: string;
  readonly branches: readonly string[];
  readonly baseRef: string;
  readonly integrationId: string;
}

function git(cwd: string, args: readonly string[], stdio: 'pipe' | 'inherit' = 'pipe') {
  const output = execFileSync('git', args, {
    cwd,
    encoding: 'utf8',
    stdio,
    env: {...process.env, GIT_TERMINAL_PROMPT: '0'},
  });
  return output?.trim() ?? '';
}

function submoduleMetadata(repositoryRoot: string, branch: string, submodulePath: string) {
  const blob = `${branch}:.gitmodules`;
  const paths = git(repositoryRoot, [
    'config',
    '--blob',
    blob,
    '--get-regexp',
    '^submodule\\..*\\.path$',
  ]);
  const entry = paths
    .split('\n')
    .map((line) => {
      const separator = line.search(/\s/);
      return separator < 0
        ? undefined
        : {key: line.slice(0, separator), value: line.slice(separator).trimStart()};
    })
    .find((candidate) => candidate?.value === submodulePath);
  if (entry === undefined) {
    throw new Error(
      `Changed submodule '${submodulePath}' has no .gitmodules entry on ${branch}.`,
    );
  }
  const name = entry.key.slice('submodule.'.length, -'.path'.length);
  const rawUrl = git(repositoryRoot, [
    'config',
    '--blob',
    blob,
    '--get',
    `submodule.${name}.url`,
  ]);
  return {rawUrl};
}

function changedGitlinks(cwd: string, baseRef: string, resultRef: string) {
  const fields = git(cwd, [
    'diff',
    '--raw',
    '--no-abbrev',
    '-z',
    baseRef,
    resultRef,
    '--',
  ]).split('\0');
  const changed: Array<{path: string; baseSha?: string; resultSha: string}> = [];
  for (let index = 0; index < fields.length; index += 1) {
    const metadata = fields[index];
    if (!metadata?.startsWith(':')) {
      continue;
    }
    const match = metadata.match(
      /^:(\d{6}) (\d{6}) ([0-9a-f]+) ([0-9a-f]+) ([A-Z])\d*$/,
    );
    if (match === null) {
      continue;
    }
    let submodulePath = fields[++index];
    if (match[5] === 'R' || match[5] === 'C') {
      submodulePath = fields[++index];
    }
    if (match[2] === '160000' && submodulePath) {
      changed.push({
        path: submodulePath,
        baseSha: match[1] === '160000' ? match[3] : undefined,
        resultSha: match[4],
      });
    }
  }
  return changed;
}

function validateHandoff(
  repositoryRoot: string,
  repositoriesRoot: string,
  branch: string,
  entry: HandoffEntry,
) {
  const metadata = submoduleMetadata(repositoryRoot, branch, entry.path);
  if (metadata.rawUrl !== entry.rawUrl) {
    throw new Error(
      `Submodule remote changed during handoff for '${entry.path}' on ${branch}.`,
    );
  }
  const durableRepo = path.resolve(entry.durableRepo);
  const allowedRoot = `${path.resolve(repositoriesRoot)}${path.sep}`;
  if (!durableRepo.startsWith(allowedRoot)) {
    throw new Error(`Submodule handoff repository escapes durable storage: ${durableRepo}`);
  }
  const durableSha = git(repositoryRoot, [
    '--git-dir',
    durableRepo,
    'rev-parse',
    entry.durableRef,
  ]);
  if (durableSha !== entry.resultSha) {
    throw new Error(`Durable ref for '${entry.path}' does not contain its recorded gitlink.`);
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

  const expected = new Map<string, {branch: string; path: string; resultSha: string}>();
  for (const branch of branches) {
    for (const entry of changedGitlinks(repositoryRoot, baseRef, branch)) {
      const key = branch + '\0' + entry.path + '\0' + entry.resultSha;
      expected.set(key, {branch, path: entry.path, resultSha: entry.resultSha});
    }
  }
  const selected: HandoffEntry[] = [];
  for (const name of manifestNames) {
    const manifest = JSON.parse(
      readFileSync(path.join(manifestsRoot, name), 'utf8'),
    ) as HandoffManifest;
    if (manifest.version !== 1 || !selectedBranches.has(manifest.branch)) {
      continue;
    }
    for (const entry of manifest.entries) {
      const key = manifest.branch + '\0' + entry.path + '\0' + entry.resultSha;
      if (!expected.has(key)) {
        continue;
      }
      validateHandoff(repositoryRoot, repositoriesRoot, manifest.branch, entry);
      selected.push(entry);
      expected.delete(key);
    }
  }
  if (expected.size > 0) {
    const missing = [...expected.values()][0];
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
  return selected;
}

function verifyRemoteCommit(remoteUrl: string, sha: string) {
  const verificationRoot = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-submodule-reachability-'),
  );
  try {
    git(verificationRoot, ['init', '--bare']);
    git(verificationRoot, ['fetch', '--no-tags', remoteUrl, sha]);
  } finally {
    rmSync(verificationRoot, {recursive: true, force: true});
  }
}

export function integrateSubmoduleHandoffs(
  options: IntegrationOptions,
): readonly IntegratedSubmodule[] {
  const entries = loadHandoffs(
    options.repositoryRoot,
    options.baseRef,
    options.branches,
  );
  const byPath = new Map<string, HandoffEntry[]>();
  for (const entry of entries) {
    const existing = byPath.get(entry.path) ?? [];
    if (!existing.some((candidate) => candidate.resultSha === entry.resultSha)) {
      existing.push(entry);
    }
    byPath.set(entry.path, existing);
  }

  return [...byPath.entries()].map(([submodulePath, pathEntries]) => {
    const configuredUrls = new Set(pathEntries.map((entry) => entry.configuredUrl));
    if (configuredUrls.size !== 1) {
      throw new Error(`Changed submodule '${submodulePath}' has conflicting remotes.`);
    }
    const remoteUrl = pathEntries[0].configuredUrl;
    const integrationRoot = mkdtempSync(
      path.join(tmpdir(), 'sandcastle-submodule-merge-'),
    );
    const checkout = path.join(integrationRoot, 'repository');
    try {
      git(integrationRoot, ['clone', '--no-checkout', remoteUrl, checkout]);
      git(checkout, ['config', 'user.name', 'Sandcastle Merge']);
      git(checkout, ['config', 'user.email', 'sandcastle@localhost']);
      pathEntries.forEach((entry, index) => {
        git(checkout, [
          'fetch',
          entry.durableRepo,
          `${entry.durableRef}:refs/remotes/sandcastle/handoff-${index}`,
        ]);
      });
      git(checkout, ['checkout', '--detach', 'refs/remotes/sandcastle/handoff-0']);
      for (let index = 1; index < pathEntries.length; index += 1) {
        git(checkout, [
          'merge',
          '--no-edit',
          `refs/remotes/sandcastle/handoff-${index}`,
        ], 'inherit');
      }
      const resultSha = git(checkout, ['rev-parse', 'HEAD']);
      const remoteRef = `refs/heads/sandcastle/integration/${options.integrationId}/${encodeURIComponent(submodulePath)}`;
      git(checkout, ['push', remoteUrl, `HEAD:${remoteRef}`], 'inherit');
      verifyRemoteCommit(remoteUrl, resultSha);
      return {path: submodulePath, resultSha, remoteUrl, remoteRef};
    } finally {
      rmSync(integrationRoot, {recursive: true, force: true});
    }
  });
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
): void {
  for (const integration of integrations) {
    const treeEntry = git(repositoryRoot, ['ls-tree', 'HEAD', '--', integration.path]);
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
