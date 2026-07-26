import {gitOutput, runGitProcess} from './git-process.mts';

export interface CommittedSubmodule {
  readonly name: string;
  readonly path: string;
  readonly rawUrl: string;
  readonly sha: string;
  readonly metadata: readonly string[];
}

export type AuthoritativeSubmoduleChange =
  | {
      readonly path: string;
      readonly baseSha: string;
      readonly resultSha: string;
      readonly rawUrl: string;
      readonly deleted?: false;
    }
  | {
      readonly path: string;
      readonly baseSha: string;
      readonly rawUrl: string;
      readonly deleted: true;
    };

interface InventoryOptions {
  readonly repositoryRoot: string;
  readonly ref: string;
  readonly gitDir?: string;
  readonly timeoutMs?: number;
}

function repositoryArgs(gitDir: string | undefined): string[] {
  return gitDir === undefined ? [] : ['--git-dir', gitDir];
}

function parseConfigRecords(raw: string): Map<string, string[]> {
  const records = new Map<string, string[]>();
  for (const record of raw.split('\0')) {
    if (record === '') continue;
    const separator = record.indexOf('\n');
    if (separator < 1) {
      throw new Error('Committed .gitmodules contains an unreadable metadata record.');
    }
    const key = record.slice(0, separator);
    const value = record.slice(separator + 1);
    const values = records.get(key) ?? [];
    values.push(value);
    records.set(key, values);
  }
  return records;
}

function singleMetadataValue(
  records: ReadonlyMap<string, readonly string[]>,
  key: string,
  ref: string,
): string {
  const values = records.get(key) ?? [];
  if (values.length !== 1 || values[0] === '') {
    throw new Error(
      `Committed .gitmodules at ${ref} must define exactly one '${key}'.`,
    );
  }
  return values[0];
}

/**
 * Reads and validates the complete immediate submodule inventory at one commit.
 *
 * A valid owner has exactly one `.gitmodules` path and URL for every immediate
 * gitlink and no metadata-only or gitlink-only entries.
 */
export function readCommittedSubmoduleInventory(
  options: InventoryOptions,
): ReadonlyMap<string, CommittedSubmodule> {
  const repoArgs = repositoryArgs(options.gitDir);
  const tree = gitOutput(
    options.repositoryRoot,
    [...repoArgs, 'ls-tree', '-r', '-z', options.ref, '--'],
    {timeoutMs: options.timeoutMs},
  );
  const gitlinks = new Map<string, string>();
  for (const record of tree.split('\0')) {
    if (record === '') continue;
    const match = record.match(/^160000 commit ([0-9a-f]+)\t([\s\S]+)$/);
    if (match !== null) {
      gitlinks.set(match[2], match[1]);
    }
  }

  const blob = `${options.ref}:.gitmodules`;
  const blobExists = runGitProcess(
    options.repositoryRoot,
    [...repoArgs, 'cat-file', '-e', blob],
    {timeoutMs: options.timeoutMs, allowExitCodes: [0, 1, 128]},
  ).status;
  if (blobExists !== 0) {
    if (gitlinks.size === 0) return new Map();
    throw new Error(
      `Committed submodule inventory at ${options.ref} has gitlinks but no .gitmodules.`,
    );
  }

  const configResult = runGitProcess(
    options.repositoryRoot,
    [
      ...repoArgs,
      'config',
      '-z',
      '--blob',
      blob,
      '--get-regexp',
      '^submodule\\.',
    ],
    {timeoutMs: options.timeoutMs, allowExitCodes: [0, 1]},
  );
  const records =
    configResult.status === 1
      ? new Map<string, string[]>()
      : parseConfigRecords(configResult.stdout);
  const names = new Set<string>();
  for (const key of records.keys()) {
    const match = key.match(/^submodule\.(.+)\.([^.]+)$/);
    if (match === null) {
      throw new Error(
        `Committed .gitmodules at ${options.ref} has unsupported key '${key}'.`,
      );
    }
    names.add(match[1]);
  }

  const inventory = new Map<string, CommittedSubmodule>();
  for (const name of names) {
    const submodulePath = singleMetadataValue(
      records,
      `submodule.${name}.path`,
      options.ref,
    );
    const rawUrl = singleMetadataValue(
      records,
      `submodule.${name}.url`,
      options.ref,
    );
    const sha = gitlinks.get(submodulePath);
    if (sha === undefined) {
      throw new Error(
        `Committed .gitmodules at ${options.ref} has extra metadata for '${submodulePath}'.`,
      );
    }
    if (inventory.has(submodulePath)) {
      throw new Error(
        `Committed .gitmodules at ${options.ref} defines '${submodulePath}' more than once.`,
      );
    }
    const metadata = [...records.entries()]
      .filter(([key]) => key.startsWith(`submodule.${name}.`))
      .flatMap(([key, values]) => values.map((value) => `${key}\0${value}`))
      .sort();
    inventory.set(submodulePath, {
      name,
      path: submodulePath,
      rawUrl,
      sha,
      metadata,
    });
  }
  for (const submodulePath of gitlinks.keys()) {
    if (!inventory.has(submodulePath)) {
      throw new Error(
        `Committed submodule inventory at ${options.ref} has gitlink '${submodulePath}' without .gitmodules metadata.`,
      );
    }
  }
  return inventory;
}

/**
 * Compares a result inventory to its fixed-base transport authority.
 *
 * Existing gitlinks may change SHA or disappear exactly. New paths, renamed
 * paths, URL changes, section renames, and other metadata changes are rejected.
 */
export function compareAuthoritativeSubmoduleInventories(options: {
  readonly repositoryRoot: string;
  readonly baseRef: string;
  readonly resultRef: string;
  readonly gitDir?: string;
  readonly timeoutMs?: number;
}): readonly AuthoritativeSubmoduleChange[] {
  const base = readCommittedSubmoduleInventory({
    ...options,
    ref: options.baseRef,
  });
  const result = readCommittedSubmoduleInventory({
    ...options,
    ref: options.resultRef,
  });
  const changes: AuthoritativeSubmoduleChange[] = [];
  for (const [submodulePath, resultEntry] of result) {
    const baseEntry = base.get(submodulePath);
    if (baseEntry === undefined) {
      throw new Error(
        `Submodule inventory at ${options.resultRef} adds or renames '${submodulePath}' without fixed-base authority.`,
      );
    }
    if (
      resultEntry.name !== baseEntry.name ||
      resultEntry.rawUrl !== baseEntry.rawUrl ||
      JSON.stringify(resultEntry.metadata) !== JSON.stringify(baseEntry.metadata)
    ) {
      throw new Error(
        `Submodule inventory has conflicting committed remotes or metadata authority for '${submodulePath}' between ${options.baseRef} and ${options.resultRef}.`,
      );
    }
    if (resultEntry.sha !== baseEntry.sha) {
      changes.push({
        path: submodulePath,
        baseSha: baseEntry.sha,
        resultSha: resultEntry.sha,
        rawUrl: baseEntry.rawUrl,
      });
    }
  }
  for (const [submodulePath, baseEntry] of base) {
    if (!result.has(submodulePath)) {
      changes.push({
        path: submodulePath,
        baseSha: baseEntry.sha,
        rawUrl: baseEntry.rawUrl,
        deleted: true,
      });
    }
  }
  return changes.sort((left, right) => left.path.localeCompare(right.path));
}
