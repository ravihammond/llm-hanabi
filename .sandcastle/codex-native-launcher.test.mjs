import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import {
  chmodSync,
  cpSync,
  mkdirSync,
  mkdtempSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';

const REPO_ROOT = path.resolve(import.meta.dirname, '..');

test('Linux ARM64 Codex crashes remain native process signals', (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-codex-native-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));

  const binDir = path.join(root, 'bin');
  const packageDir = path.join(
    root,
    'lib',
    'node_modules',
    '@openai',
    'codex',
  );
  const nativeDir = path.join(
    packageDir,
    'node_modules',
    '@openai',
    'codex-linux-arm64',
    'vendor',
    'aarch64-unknown-linux-musl',
    'bin',
  );
  mkdirSync(path.join(packageDir, 'bin'), { recursive: true });
  mkdirSync(nativeDir, { recursive: true });
  mkdirSync(binDir, { recursive: true });

  const wrapper = path.join(binDir, 'codex');
  const nodeLauncher = path.join(packageDir, 'bin', 'codex.js');
  const nativeCodex = path.join(nativeDir, 'codex');
  const launcherMarker = path.join(root, 'node-launcher-ran');

  cpSync(path.join(REPO_ROOT, '.sandcastle', 'codex-native-launcher'), wrapper);
  writeFileSync(
    nodeLauncher,
    `#!/bin/sh\ntouch "${launcherMarker}"\nexit 70\n`,
  );
  writeFileSync(nativeCodex, '#!/bin/sh\nkill -SEGV $$\n');
  chmodSync(nodeLauncher, 0o755);
  chmodSync(nativeCodex, 0o755);
  chmodSync(wrapper, 0o755);
  symlinkSync(nodeLauncher, path.join(binDir, 'codex-node-launcher'));

  const fakeOsBin = path.join(root, 'fake-os-bin');
  mkdirSync(fakeOsBin);
  writeFileSync(path.join(fakeOsBin, 'uname'), '#!/bin/sh\necho aarch64\n');
  chmodSync(path.join(fakeOsBin, 'uname'), 0o755);

  const result = spawnSync(wrapper, [], {
    cwd: root,
    env: { ...process.env, PATH: `${fakeOsBin}:${process.env.PATH}` },
  });

  assert.equal(result.signal, 'SIGSEGV');
  assert.equal(result.status, null);
});

test('Linux ARM64 Codex receives its CLI protocol with core dumps enabled', (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-codex-protocol-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));

  const binDir = path.join(root, 'bin');
  const packageDir = path.join(
    root,
    'lib',
    'node_modules',
    '@openai',
    'codex',
  );
  const nativeDir = path.join(
    packageDir,
    'node_modules',
    '@openai',
    'codex-linux-arm64',
    'vendor',
    'aarch64-unknown-linux-musl',
    'bin',
  );
  mkdirSync(path.join(packageDir, 'bin'), { recursive: true });
  mkdirSync(nativeDir, { recursive: true });
  mkdirSync(binDir, { recursive: true });

  const wrapper = path.join(binDir, 'codex');
  const nodeLauncher = path.join(packageDir, 'bin', 'codex.js');
  const nativeCodex = path.join(nativeDir, 'codex');
  cpSync(path.join(REPO_ROOT, '.sandcastle', 'codex-native-launcher'), wrapper);
  writeFileSync(nodeLauncher, '#!/bin/sh\nexit 70\n');
  writeFileSync(
    nativeCodex,
    '#!/bin/sh\nprintf "limit:%s\\n" "$(ulimit -c)"\n' +
      'printf "args:%s\\n" "$*"\n' +
      'IFS= read -r line\nprintf "stdin:%s\\n" "$line"\n',
  );
  chmodSync(nodeLauncher, 0o755);
  chmodSync(nativeCodex, 0o755);
  chmodSync(wrapper, 0o755);
  symlinkSync(nodeLauncher, path.join(binDir, 'codex-node-launcher'));

  const fakeOsBin = path.join(root, 'fake-os-bin');
  mkdirSync(fakeOsBin);
  writeFileSync(path.join(fakeOsBin, 'uname'), '#!/bin/sh\necho aarch64\n');
  chmodSync(path.join(fakeOsBin, 'uname'), 0o755);

  const result = spawnSync(wrapper, ['exec', '--json'], {
    cwd: root,
    env: { ...process.env, PATH: `${fakeOsBin}:${process.env.PATH}` },
    encoding: 'utf8',
    input: 'planner prompt\n',
  });

  assert.equal(result.status, 0, result.stderr);
  assert.equal(
    result.stdout,
    'limit:unlimited\nargs:exec --json\nstdin:planner prompt\n',
  );
});

test('non-ARM64 Codex keeps using the Node launcher', (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-codex-node-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));

  const binDir = path.join(root, 'bin');
  mkdirSync(binDir);
  const wrapper = path.join(binDir, 'codex');
  const nodeLauncher = path.join(binDir, 'codex-node-launcher');
  cpSync(path.join(REPO_ROOT, '.sandcastle', 'codex-native-launcher'), wrapper);
  writeFileSync(
    nodeLauncher,
    '#!/bin/sh\nprintf "args:%s\\n" "$*"\n' +
      'IFS= read -r line\nprintf "stdin:%s\\n" "$line"\nexit 23\n',
  );
  chmodSync(wrapper, 0o755);
  chmodSync(nodeLauncher, 0o755);

  const fakeOsBin = path.join(root, 'fake-os-bin');
  mkdirSync(fakeOsBin);
  writeFileSync(path.join(fakeOsBin, 'uname'), '#!/bin/sh\necho x86_64\n');
  chmodSync(path.join(fakeOsBin, 'uname'), 0o755);

  const result = spawnSync(wrapper, ['exec', '--json'], {
    env: { ...process.env, PATH: `${fakeOsBin}:${process.env.PATH}` },
    encoding: 'utf8',
    input: 'planner prompt\n',
  });

  assert.equal(result.status, 23);
  assert.equal(result.stdout, 'args:exec --json\nstdin:planner prompt\n');
});
