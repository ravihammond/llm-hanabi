import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  utimesSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {test} from 'node:test';

import {acquireFilesystemLockSync} from './filesystem-lock.mts';

function waitForFile(filename: string, timeoutMs = 5_000): Promise<void> {
  return new Promise((resolve, reject) => {
    const deadline = Date.now() + timeoutMs;
    const poll = () => {
      if (existsSync(filename)) {
        resolve();
      } else if (Date.now() >= deadline) {
        reject(new Error(`Timed out waiting for ${filename}`));
      } else {
        setTimeout(poll, 20);
      }
    };
    poll();
  });
}

function lockChild(
  resource: string,
  readyPath: string,
  acquiredPath: string,
  holdMs: number,
) {
  const moduleUrl = new URL('./filesystem-lock.mts', import.meta.url).href;
  const source = `
import {writeFileSync} from "node:fs";
import {acquireFilesystemLockSync} from ${JSON.stringify(moduleUrl)};
const release = acquireFilesystemLockSync(${JSON.stringify(resource)}, {timeoutMs: 5000});
writeFileSync(${JSON.stringify(acquiredPath)}, String(Date.now()) + "\\n");
writeFileSync(${JSON.stringify(readyPath)}, "ready\\n");
setTimeout(() => { release(); process.exit(0); }, ${holdMs});
`;
  return spawn(process.execPath, ['--import', 'tsx', '--input-type=module', '-e', source], {
    cwd: process.cwd(),
    stdio: ['ignore', 'pipe', 'pipe'],
  });
}

function completion(child: ReturnType<typeof lockChild>): Promise<void> {
  return new Promise((resolve, reject) => {
    let stderr = '';
    child.stderr.on('data', (chunk) => {
      stderr += String(chunk);
    });
    child.once('error', reject);
    child.once('close', (code) => {
      if (code === 0) resolve();
      else reject(new Error(`lock child exited ${code}: ${stderr}`));
    });
  });
}

function multiLockChild(
  resources: readonly string[],
  startedPath: string,
  acquiredPath: string,
) {
  const moduleUrl = new URL('./filesystem-lock.mts', import.meta.url).href;
  const source = `
import {writeFileSync} from "node:fs";
import {acquireFilesystemLocksSync} from ${JSON.stringify(moduleUrl)};
writeFileSync(${JSON.stringify(startedPath)}, "started\\n");
const release = acquireFilesystemLocksSync(${JSON.stringify(resources)}, {timeoutMs: 5000});
writeFileSync(${JSON.stringify(acquiredPath)}, "acquired\\n");
release();
`;
  return spawn(
    process.execPath,
    ['--import', 'tsx', '--input-type=module', '-e', source],
    {
      cwd: process.cwd(),
      stdio: ['ignore', 'pipe', 'pipe'],
    },
  );
}

test('filesystem lock serializes independent Node processes', async (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-process-lock-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const resource = path.join(root, 'durable.git');
  const firstReady = path.join(root, 'first-ready');
  const firstAcquired = path.join(root, 'first-acquired');
  const secondReady = path.join(root, 'second-ready');
  const secondAcquired = path.join(root, 'second-acquired');

  const first = lockChild(resource, firstReady, firstAcquired, 600);
  await waitForFile(firstReady);
  const second = lockChild(resource, secondReady, secondAcquired, 0);
  await Promise.all([completion(first), completion(second)]);

  const firstTime = Number(readFileSync(firstAcquired, 'utf8').trim());
  const secondTime = Number(readFileSync(secondAcquired, 'utf8').trim());
  assert.ok(
    secondTime - firstTime >= 500,
    `second process acquired after only ${secondTime - firstTime}ms`,
  );
  assert.equal(existsSync(`${resource}.sandcastle-lock`), false);
});

test('filesystem lock recovers an abandoned ownerless initialization directory', (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-ownerless-lock-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const resource = path.join(root, 'durable.git');
  const lockPath = `${resource}.sandcastle-lock`;
  mkdirSync(lockPath);
  const abandonedAt = new Date(Date.now() - 60_000);
  utimesSync(lockPath, abandonedAt, abandonedAt);

  const release = acquireFilesystemLockSync(resource, {timeoutMs: 500});
  release();

  assert.equal(existsSync(lockPath), false);
});

test('multi-resource locks use one canonical acquisition order across processes', async (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-lock-order-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const first = path.join(root, 'a.git');
  const second = path.join(root, 'b.git');
  const releaseFirst = acquireFilesystemLockSync(first);
  t.after(releaseFirst);
  const started = path.join(root, 'started');
  const acquired = path.join(root, 'acquired');
  const child = multiLockChild([second, first], started, acquired);
  await waitForFile(started);
  await new Promise((resolve) => setTimeout(resolve, 250));

  assert.equal(
    existsSync(`${second}.sandcastle-lock`),
    false,
    'reverse input order acquired the second resource before waiting on the first',
  );
  releaseFirst();
  await completion(child);
  assert.equal(existsSync(acquired), true);
});
