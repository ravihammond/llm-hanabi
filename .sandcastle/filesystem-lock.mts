import {randomBytes} from 'node:crypto';
import {
  lstatSync,
  mkdirSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import path from 'node:path';

import {configuredGitTimeoutMs} from './git-process.mts';

const LOCK_INITIALIZATION_GRACE_MS = 2_000;

interface LockOwner {
  readonly pid: number;
  readonly createdAt: string;
  readonly nonce: string;
}

function processIsAlive(pid: number): boolean {
  if (!Number.isSafeInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === 'EPERM';
  }
}

function removeAbandonedLock(lockPath: string): boolean {
  let info;
  try {
    info = lstatSync(lockPath);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return true;
    throw error;
  }
  if (info.isSymbolicLink() || !info.isDirectory()) {
    throw new Error(`Sandcastle lock path is not a real directory: ${lockPath}`);
  }
  let owner: LockOwner;
  try {
    owner = JSON.parse(
      readFileSync(path.join(lockPath, 'owner.json'), 'utf8'),
    ) as LockOwner;
  } catch {
    if (Date.now() - info.mtimeMs < LOCK_INITIALIZATION_GRACE_MS) {
      return false;
    }
    owner = {pid: -1, createdAt: '', nonce: ''};
  }
  if (processIsAlive(owner.pid)) return false;
  const stalePath =
    `${lockPath}.stale-${process.pid}-` + randomBytes(8).toString('hex');
  try {
    renameSync(lockPath, stalePath);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return true;
    return false;
  }
  rmSync(stalePath, {recursive: true, force: true});
  return true;
}

/**
 * Acquires an inter-process lock using an atomic directory creation.
 *
 * The returned release function removes only the directory carrying this
 * process's nonce. Dead-owner locks are recovered through an atomic rename.
 */
export function acquireFilesystemLockSync(
  resourcePath: string,
  options: {readonly timeoutMs?: number; readonly label?: string} = {},
): () => void {
  const timeoutMs = configuredGitTimeoutMs(options.timeoutMs);
  const label = options.label ?? resourcePath;
  const lockPath = `${resourcePath}.sandcastle-lock`;
  mkdirSync(path.dirname(lockPath), {recursive: true});
  const nonce = `${process.pid}-${randomBytes(16).toString('hex')}`;
  const deadline = Date.now() + timeoutMs;
  const waiter = new Int32Array(new SharedArrayBuffer(4));

  while (true) {
    try {
      mkdirSync(lockPath);
      const owner: LockOwner = {
        pid: process.pid,
        createdAt: new Date().toISOString(),
        nonce,
      };
      writeFileSync(
        path.join(lockPath, 'owner.json'),
        JSON.stringify(owner) + '\n',
        {encoding: 'utf8', flag: 'wx'},
      );
      let released = false;
      return () => {
        if (released) return;
        released = true;
        let current: LockOwner | undefined;
        try {
          current = JSON.parse(
            readFileSync(path.join(lockPath, 'owner.json'), 'utf8'),
          ) as LockOwner;
        } catch {
          return;
        }
        if (current.nonce === nonce) {
          rmSync(lockPath, {recursive: true, force: true});
        }
      };
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
      if (removeAbandonedLock(lockPath)) continue;
      if (Date.now() >= deadline) {
        throw new Error(
          `Timed out after ${timeoutMs}ms waiting for Sandcastle filesystem lock for ${label}: ${lockPath}`,
        );
      }
      Atomics.wait(waiter, 0, 0, Math.min(25, deadline - Date.now()));
    }
  }
}

/**
 * Acquires several locks in one canonical order.
 *
 * Every multi-resource caller must use this helper so independent processes
 * cannot deadlock by requesting the same repositories in opposite orders.
 */
export function acquireFilesystemLocksSync(
  resourcePaths: readonly string[],
  options: {readonly timeoutMs?: number; readonly label?: string} = {},
): () => void {
  const resources = [
    ...new Set(resourcePaths.map((resourcePath) => path.resolve(resourcePath))),
  ].sort();
  const releases: Array<() => void> = [];
  try {
    for (const resource of resources) {
      releases.push(
        acquireFilesystemLockSync(resource, {
          timeoutMs: options.timeoutMs,
          label:
            options.label === undefined
              ? resource
              : `${options.label} '${resource}'`,
        }),
      );
    }
  } catch (error) {
    for (const release of releases.reverse()) release();
    throw error;
  }
  let released = false;
  return () => {
    if (released) return;
    released = true;
    for (const release of releases.reverse()) release();
  };
}
