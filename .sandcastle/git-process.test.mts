import assert from 'node:assert/strict';
import {
  chmodSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {test} from 'node:test';

import {gitOutput} from './git-process.mts';

function processExists(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

test('host Git processes use gh for GitHub HTTPS credentials', () => {
  const configuredHelpers = gitOutput(process.cwd(), [
    'config',
    '--null',
    '--get-all',
    'credential.https://github.com.helper',
  ]).split('\0');

  assert.deepEqual(configuredHelpers.slice(-3), [
    '',
    '!gh auth git-credential',
    '',
  ]);
});

test('bounded Git runner flushes successful output larger than 64 KiB', (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-large-git-output-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));

  const wrapper = path.join(root, 'git');
  const expectedBytes = 70 * 1024;

  writeFileSync(
    wrapper,
    `#!/bin/sh
"${process.execPath}" -e 'process.stdout.write("x".repeat(${expectedBytes}))'
`,
    'utf8',
  );
  chmodSync(wrapper, 0o755);

  const previousPath = process.env.PATH;
  process.env.PATH = `${root}${path.delimiter}${previousPath ?? ''}`;
  t.after(() => {
    if (previousPath === undefined) delete process.env.PATH;
    else process.env.PATH = previousPath;
  });

  const output = gitOutput(root, ['status']);

  assert.equal(Buffer.byteLength(output), expectedBytes);
  assert.equal(output.at(-1), 'x');
});

test('bounded Git runner terminates a sleeping process and reports deadline context', (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-git-timeout-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const wrapper = path.join(root, 'git');
  const pidPath = path.join(root, 'pid');
  writeFileSync(
    wrapper,
    `#!/bin/sh
printf '%s\\n' "$$" > "${pidPath}"
exec sleep 30
`,
    'utf8',
  );
  chmodSync(wrapper, 0o755);
  const previousPath = process.env.PATH;
  process.env.PATH = `${root}${path.delimiter}${previousPath ?? ''}`;
  t.after(() => {
    if (previousPath === undefined) delete process.env.PATH;
    else process.env.PATH = previousPath;
  });

  const startedAt = Date.now();
  assert.throws(
    () => gitOutput(root, ['status'], {timeoutMs: 750}),
    /750ms deadline.*terminated.*git.*status/i,
  );
  assert.ok(Date.now() - startedAt < 3_000);
  const pid = Number(readFileSync(pidPath, 'utf8').trim());
  assert.equal(processExists(pid), false, `sleeping Git process ${pid} survived`);
});

test('bounded Git runner escalates to kill a SIGTERM-ignoring process group', (t) => {
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-stubborn-git-timeout-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const wrapper = path.join(root, 'git');
  const gitPidPath = path.join(root, 'git-pid');
  const childPidPath = path.join(root, 'child-pid');
  writeFileSync(
    wrapper,
    `#!/bin/sh
trap '' TERM
printf '%s\\n' "$$" > "${gitPidPath}"
sleep 4 &
printf '%s\\n' "$!" > "${childPidPath}"
wait
`,
    'utf8',
  );
  chmodSync(wrapper, 0o755);
  const previousPath = process.env.PATH;
  process.env.PATH = `${root}${path.delimiter}${previousPath ?? ''}`;
  t.after(() => {
    if (previousPath === undefined) delete process.env.PATH;
    else process.env.PATH = previousPath;
    for (const pidPath of [gitPidPath, childPidPath]) {
      try {
        const pid = Number(readFileSync(pidPath, 'utf8').trim());
        if (processExists(pid)) process.kill(pid, 'SIGKILL');
      } catch {
        // The bounded runner may fail before the fixture records its process.
      }
    }
  });

  const startedAt = Date.now();
  assert.throws(
    () => gitOutput(root, ['fetch'], {timeoutMs: 750}),
    /750ms deadline.*terminated.*git.*fetch/i,
  );
  assert.ok(
    Date.now() - startedAt < 2_500,
    'deadline waited for the SIGTERM-ignoring command to exit naturally',
  );
  for (const pidPath of [gitPidPath, childPidPath]) {
    const pid = Number(readFileSync(pidPath, 'utf8').trim());
    assert.equal(processExists(pid), false, `Git process-group member ${pid} survived`);
  }
});
