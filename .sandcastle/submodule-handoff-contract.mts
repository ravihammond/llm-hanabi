import {createHash} from 'node:crypto';
import path from 'node:path';

/**
 * Canonical host-side contract for Sandcastle submodule handoffs.
 *
 * The patched exporter runs inside the installed Sandcastle package and cannot
 * import repository-local modules. Its wire-format compatibility is therefore
 * locked by tests that decode real exporter manifests through this module.
 */

interface CanonicalHandoffIdentity {
  readonly manifestVersion: 1 | 2;
  readonly pathChain: readonly string[];
  readonly configuredUrl: string;
  readonly rawUrl: string;
}

export interface CanonicalHandoffResult extends CanonicalHandoffIdentity {
  readonly deleted: false;
  readonly baseSha?: string;
  readonly resultSha: string;
  readonly durableRepo: string;
  readonly durableRef: string;
  readonly durableBaseRef?: string;
}

export interface CanonicalHandoffDeletion extends CanonicalHandoffIdentity {
  readonly deleted: true;
  readonly baseSha: string;
}

export type CanonicalHandoffEntry =
  | CanonicalHandoffResult
  | CanonicalHandoffDeletion;

interface DecodedManifestBase {
  readonly branch: string;
  readonly entries: readonly CanonicalHandoffEntry[];
}

export interface DecodedLegacyHandoffManifest extends DecodedManifestBase {
  readonly version: 1;
}

export interface DecodedRecursiveHandoffManifest extends DecodedManifestBase {
  readonly version: 2;
  readonly handoffId: string;
  readonly root: {
    readonly baseSha: string;
    readonly resultSha: string;
  };
}

export type DecodedHandoffManifest =
  | DecodedLegacyHandoffManifest
  | DecodedRecursiveHandoffManifest;

type UnknownRecord = Record<string, unknown>;

function objectValue(value: unknown, label: string): UnknownRecord {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new Error(`${label} must be an object.`);
  }
  return value as UnknownRecord;
}

function requiredString(
  value: UnknownRecord,
  field: string,
  label: string,
): string {
  const candidate = value[field];
  if (typeof candidate !== 'string' || candidate.length === 0) {
    throw new Error(`${label} has no valid ${field}.`);
  }
  return candidate;
}

function optionalString(
  value: UnknownRecord,
  field: string,
  label: string,
): string | undefined {
  const candidate = value[field];
  if (candidate === undefined) {
    return undefined;
  }
  if (typeof candidate !== 'string' || candidate.length === 0) {
    throw new Error(`${label} has no valid ${field}.`);
  }
  return candidate;
}

function recursivePathChain(
  rawEntry: UnknownRecord,
  logicalPath: string,
  label: string,
): readonly string[] {
  const rawPathChain = rawEntry.pathChain;
  if (
    !Array.isArray(rawPathChain) ||
    rawPathChain.length === 0 ||
    rawPathChain.some(
      (component) => typeof component !== 'string' || component.length === 0,
    )
  ) {
    throw new Error(`${label} has no valid path chain.`);
  }
  const pathChain = rawPathChain as string[];
  const relativePath = requiredString(rawEntry, 'relativePath', label);
  const expectedParentPath =
    pathChain.length === 1 ? undefined : pathChain.slice(0, -1).join('/');
  const parentPath = optionalString(rawEntry, 'parentPath', label);
  if (
    pathChain.join('/') !== logicalPath ||
    pathChain.at(-1) !== relativePath ||
    parentPath !== expectedParentPath ||
    rawEntry.depth !== pathChain.length
  ) {
    throw new Error(`${label} has inconsistent path identity.`);
  }
  return [...pathChain];
}

function decodeEntry(
  rawValue: unknown,
  version: 1 | 2,
  index: number,
): CanonicalHandoffEntry {
  const label = `Handoff entry ${index}`;
  const rawEntry = objectValue(rawValue, label);
  const logicalPath = requiredString(rawEntry, 'path', label);
  const pathChain =
    version === 1
      ? [logicalPath]
      : recursivePathChain(rawEntry, logicalPath, label);
  const configuredUrl = requiredString(rawEntry, 'configuredUrl', label);
  const rawUrl = requiredString(rawEntry, 'rawUrl', label);

  if (rawEntry.deleted === true) {
    return {
      manifestVersion: version,
      pathChain,
      configuredUrl,
      rawUrl,
      baseSha: requiredString(rawEntry, 'baseSha', label),
      deleted: true,
    };
  }
  if (rawEntry.deleted !== undefined && rawEntry.deleted !== false) {
    throw new Error(`${label} has no valid deleted discriminator.`);
  }
  return {
    manifestVersion: version,
    pathChain,
    configuredUrl,
    rawUrl,
    baseSha: optionalString(rawEntry, 'baseSha', label),
    resultSha: requiredString(rawEntry, 'resultSha', label),
    durableRepo: requiredString(rawEntry, 'durableRepo', label),
    durableRef: requiredString(rawEntry, 'durableRef', label),
    durableBaseRef: optionalString(rawEntry, 'durableBaseRef', label),
    deleted: false,
  };
}

export function decodeHandoffManifest(value: unknown): DecodedHandoffManifest {
  const rawManifest = objectValue(value, 'Handoff manifest');
  const version = rawManifest.version;
  if (version !== 1 && version !== 2) {
    throw new Error('Handoff manifest has no supported version.');
  }
  const branch = requiredString(rawManifest, 'branch', 'Handoff manifest');
  if (!Array.isArray(rawManifest.entries)) {
    throw new Error('Handoff manifest entries must be an array.');
  }
  const entries = rawManifest.entries.map((entry, index) =>
    decodeEntry(entry, version, index),
  );
  if (version === 1) {
    return {version, branch, entries};
  }
  const root = objectValue(rawManifest.root, 'Recursive handoff root');
  const handoffId = requiredString(
    rawManifest,
    'handoffId',
    'Recursive handoff manifest',
  );
  if (!/^[A-Za-z0-9._-]+$/.test(handoffId)) {
    throw new Error('Recursive handoff manifest has no valid handoffId.');
  }
  return {
    version,
    handoffId,
    branch,
    root: {
      baseSha: requiredString(root, 'baseSha', 'Recursive handoff root'),
      resultSha: requiredString(root, 'resultSha', 'Recursive handoff root'),
    },
    entries,
  };
}

export function handoffPathIdentity(pathChain: readonly string[]): string {
  return JSON.stringify(pathChain);
}

export function logicalSubmodulePath(path: CanonicalHandoffIdentity): string {
  return path.pathChain.join('/');
}

export function relativeSubmodulePath(path: CanonicalHandoffIdentity): string {
  return path.pathChain.at(-1) ?? '';
}

export function parentSubmodulePath(
  path: CanonicalHandoffIdentity,
): string | undefined {
  return path.pathChain.length === 1
    ? undefined
    : path.pathChain.slice(0, -1).join('/');
}

export function submodulePathDepth(path: CanonicalHandoffIdentity): number {
  return path.pathChain.length;
}

export function encodedSubmodulePathIdentity(
  pathChain: readonly string[],
): string {
  return createHash('sha256')
    .update(handoffPathIdentity(pathChain))
    .digest('hex');
}

export function durableRepositoryName(pathChain: readonly string[]): string {
  return pathChain.length === 1
    ? `${encodeURIComponent(pathChain[0])}.git`
    : `${encodedSubmodulePathIdentity(pathChain)}.git`;
}

export function authoritativeSubmoduleUrl(
  parentUrl: string | undefined,
  rawUrl: string,
  logicalPath: string,
): string {
  if (!rawUrl.startsWith('./') && !rawUrl.startsWith('../')) {
    return rawUrl;
  }
  if (parentUrl === undefined) {
    throw new Error(
      `Top-level submodule '${logicalPath}' has a relative URL with no authoritative parent remote.`,
    );
  }
  if (parentUrl.includes('://')) {
    const baseUrl = parentUrl.endsWith('/') ? parentUrl : `${parentUrl}/`;
    return new URL(rawUrl, baseUrl).toString();
  }
  const scpLike = parentUrl.match(/^([^/]+@[^:]+:)(.*)$/);
  if (scpLike !== null) {
    return `${scpLike[1]}${path.posix.normalize(
      path.posix.join(scpLike[2], rawUrl),
    )}`;
  }
  return path.resolve(parentUrl, rawUrl);
}
