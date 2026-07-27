import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {
  chmodSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  renameSync,
  rmSync,
  symlinkSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {test, type TestContext} from 'node:test';

import {
  authoritativeSubmoduleUrl,
  decodeHandoffManifest,
  durableRepositoryName,
  encodedSubmodulePathIdentity,
  handoffPathIdentity,
  logicalSubmodulePath,
  relativeSubmodulePath,
} from './submodule-handoff-contract.mts';
import {
  integrateSubmoduleHandoffs,
  verifyFreshSubmodules,
} from './submodule-integration.mts';

function git(cwd: string, ...args: string[]): string {
  return execFileSync('git', args, {
    cwd,
    encoding: 'utf8',
    env: {...process.env, GIT_ALLOW_PROTOCOL: 'file'},
  }).trim();
}

function refExists(repository: string, ref: string): boolean {
  try {
    execFileSync('git', ['show-ref', '--verify', '--quiet', ref], {
      cwd: repository,
      stdio: 'ignore',
    });
    return true;
  } catch {
    return false;
  }
}

function commitFile(
  repo: string,
  filename: string,
  contents: string,
  message: string,
) {
  writeFileSync(path.join(repo, filename), contents, 'utf8');
  git(repo, 'add', filename);
  git(repo, 'commit', '-m', message);
  return git(repo, 'rev-parse', 'HEAD');
}

function writeHandoff(
  superproject: string,
  name: string,
  branch: string,
  entry: Record<string, string>,
) {
  const manifests = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'manifests',
  );
  mkdirSync(manifests, {recursive: true});
  writeFileSync(
    path.join(manifests, `${name}.json`),
    JSON.stringify({version: 1, branch, entries: [entry]}, null, 2) + '\n',
    'utf8',
  );
}

interface SingleHandoffFixture {
  readonly branch: string;
  readonly remote: string;
  readonly resultSha: string;
  readonly superproject: string;
}

function createSingleHandoffFixture(
  t: TestContext,
  name: string,
): SingleHandoffFixture {
  const originalAllowedProtocols = process.env.GIT_ALLOW_PROTOCOL;
  process.env.GIT_ALLOW_PROTOCOL = 'file';
  t.after(() => {
    if (originalAllowedProtocols === undefined) {
      delete process.env.GIT_ALLOW_PROTOCOL;
    } else {
      process.env.GIT_ALLOW_PROTOCOL = originalAllowedProtocols;
    }
  });

  const root = mkdtempSync(path.join(tmpdir(), `sandcastle-${name}-`));
  t.after(() =>
    rmSync(root, {
      recursive: true,
      force: true,
      maxRetries: 5,
      retryDelay: 100,
    }),
  );
  const remote = path.join(root, 'nested.git');
  const work = path.join(root, 'work');
  const superproject = path.join(root, 'superproject');
  const durableRepo = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'repositories',
    'vendor%2Fexample.git',
  );
  const branch = `sandcastle/${name}`;
  const durableRef = `refs/sandcastle/handoffs/${name}`;

  mkdirSync(remote);
  git(remote, 'init', '--bare', '--initial-branch=main');
  git(root, 'clone', remote, work);
  git(work, 'config', 'user.name', 'Sandcastle Test');
  git(work, 'config', 'user.email', 'sandcastle@example.test');
  const baseSha = commitFile(work, 'base.txt', 'base\n', 'nested base');
  git(work, 'push', 'origin', 'main');
  const resultSha = commitFile(
    work,
    'result.txt',
    'result\n',
    'nested result',
  );

  mkdirSync(superproject);
  git(superproject, 'init', '--initial-branch=main');
  git(superproject, 'config', 'user.name', 'Sandcastle Test');
  git(superproject, 'config', 'user.email', 'sandcastle@example.test');
  git(
    superproject,
    '-c',
    'protocol.file.allow=always',
    'submodule',
    'add',
    remote,
    'vendor/example',
  );
  git(superproject, 'commit', '-am', 'add nested repository');
  git(superproject, 'switch', '-c', branch);
  git(
    superproject,
    'update-index',
    '--cacheinfo',
    `160000,${resultSha},vendor/example`,
  );
  git(superproject, 'commit', '-m', 'record nested result');
  git(superproject, 'switch', 'main');

  mkdirSync(path.dirname(durableRepo), {recursive: true});
  git(path.dirname(durableRepo), 'init', '--bare', durableRepo);
  git(
    superproject,
    '--git-dir',
    durableRepo,
    'fetch',
    work,
    `${resultSha}:${durableRef}`,
  );
  writeHandoff(superproject, name, branch, {
    path: 'vendor/example',
    configuredUrl: remote,
    rawUrl: remote,
    baseSha,
    resultSha,
    durableRepo,
    durableRef,
  });

  return {branch, remote, resultSha, superproject};
}

type CleanupRaceMode = 'maintenance-if-enabled' | 'post-verification';

function installCleanupRaceGit(t: TestContext, mode: CleanupRaceMode): void {
  const wrapperRoot = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-cleanup-race-git-'),
  );
  const wrapperPath = path.join(wrapperRoot, 'git');
  const logPath = path.join(wrapperRoot, 'verification-roots.log');
  const realGit = execFileSync('sh', ['-c', 'command -v git'], {
    encoding: 'utf8',
  }).trim();
  const previousEnvironment = {
    path: process.env.PATH,
    realGit: process.env.SANDCASTLE_TEST_REAL_GIT,
    raceLog: process.env.SANDCASTLE_TEST_CLEANUP_RACE_LOG,
    raceMode: process.env.SANDCASTLE_TEST_CLEANUP_RACE_MODE,
  };

  writeFileSync(
    wrapperPath,
    `#!/usr/bin/env node
const {appendFileSync} = require('node:fs');
const {spawn, spawnSync} = require('node:child_process');
const path = require('node:path');

const processArgs = process.argv.slice(2);
let commandIndex = 0;
while (processArgs[commandIndex] === '-c') commandIndex += 2;
const args = processArgs.slice(commandIndex);
const cwd = process.cwd();
const result = spawnSync(process.env.SANDCASTLE_TEST_REAL_GIT, processArgs, {
  cwd,
  encoding: 'utf8',
  env: process.env,
});
if (result.stdout) process.stdout.write(result.stdout);
if (result.stderr) process.stderr.write(result.stderr);

const isVerification = cwd.includes('sandcastle-submodule-reachability-');
const maintenanceWouldStart =
  process.env.SANDCASTLE_TEST_CLEANUP_RACE_MODE === 'maintenance-if-enabled' &&
  args[0] === 'fetch' &&
  !args.includes('--no-auto-maintenance');
const verificationJustFinished =
  process.env.SANDCASTLE_TEST_CLEANUP_RACE_MODE === 'post-verification' &&
  args[0] === 'rev-parse' &&
  args[1] === 'refs/sandcastle/verified';
if (
  result.status === 0 &&
  isVerification &&
  (maintenanceWouldStart || verificationJustFinished)
) {
  appendFileSync(process.env.SANDCASTLE_TEST_CLEANUP_RACE_LOG, cwd + '\\n');
  const writerSource = [
    "const fs = require('node:fs');",
    "const path = require('node:path');",
    'const root = process.argv[1];',
    'const deadline = Date.now() + Number(process.argv[2]);',
    "const rotating = process.argv[3] === 'rotating';",
    'let index = 0;',
    'while (Date.now() < deadline) {',
    '  try {',
    "    const slot = rotating ? index % 4 : index;",
    "    fs.writeFileSync(path.join(root, '.maintenance-race-' + slot), 'race\\\\n');",
    '    index += 1;',
    '  } catch {}',
    '}',
  ].join('\\n');
  const durationMs = maintenanceWouldStart ? 500 : 150;
  const writer = spawn(
    process.execPath,
    [
      '-e',
      writerSource,
      cwd,
      String(durationMs),
      verificationJustFinished ? 'rotating' : 'unique',
    ],
    {detached: true, stdio: 'ignore'},
  );
  writer.unref();
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 25);
}
process.exit(result.status ?? 1);
`,
    'utf8',
  );
  chmodSync(wrapperPath, 0o755);
  writeFileSync(logPath, '', 'utf8');
  process.env.PATH = `${wrapperRoot}${path.delimiter}${process.env.PATH ?? ''}`;
  process.env.SANDCASTLE_TEST_REAL_GIT = realGit;
  process.env.SANDCASTLE_TEST_CLEANUP_RACE_LOG = logPath;
  process.env.SANDCASTLE_TEST_CLEANUP_RACE_MODE = mode;

  t.after(() => {
    const verificationRoots = existsSync(logPath)
      ? readFileSync(logPath, 'utf8').trim().split('\n').filter(Boolean)
      : [];
    if (verificationRoots.length > 0) {
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 600);
    }
    for (const verificationRoot of verificationRoots) {
      rmSync(verificationRoot, {
        recursive: true,
        force: true,
        maxRetries: 5,
        retryDelay: 100,
      });
    }
    for (const [key, value] of [
      ['PATH', previousEnvironment.path],
      ['SANDCASTLE_TEST_REAL_GIT', previousEnvironment.realGit],
      ['SANDCASTLE_TEST_CLEANUP_RACE_LOG', previousEnvironment.raceLog],
      ['SANDCASTLE_TEST_CLEANUP_RACE_MODE', previousEnvironment.raceMode],
    ] as const) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
    rmSync(wrapperRoot, {recursive: true, force: true});
  });
}

test('recursive path identities distinguish ambiguous slash composition and duplicate child names', () => {
  assert.notEqual(
    encodedSubmodulePathIdentity(['a/b', 'c']),
    encodedSubmodulePathIdentity(['a', 'b/c']),
  );
  assert.notEqual(
    encodedSubmodulePathIdentity(['outer-a', 'child']),
    encodedSubmodulePathIdentity(['outer-b', 'child']),
  );
});

test('handoff contract decodes legacy v1 entries into canonical path chains', () => {
  const decoded = decodeHandoffManifest({
    version: 1,
    branch: 'sandcastle/legacy',
    entries: [
      {
        path: 'vendor/example',
        configuredUrl: '/tmp/example.git',
        rawUrl: '/tmp/example.git',
        baseSha: 'base',
        resultSha: 'result',
        durableRepo: '/tmp/durable.git',
        durableRef: 'refs/sandcastle/handoffs/legacy',
      },
    ],
  });

  assert.equal(decoded.version, 1);
  assert.deepEqual(decoded.entries[0].pathChain, ['vendor/example']);
  assert.equal(logicalSubmodulePath(decoded.entries[0]), 'vendor/example');
  assert.equal(relativeSubmodulePath(decoded.entries[0]), 'vendor/example');
  assert.equal('path' in decoded.entries[0], false);
});

test('handoff contract validates recursive v2 identity with exporter-compatible golden values', () => {
  const rawManifest = {
    version: 2,
    handoffId: 'recursive',
    branch: 'sandcastle/recursive',
    root: {baseSha: 'root-base', resultSha: 'root-result'},
    entries: [
      {
        path: 'vendor/outer/deps/inner',
        pathChain: ['vendor/outer', 'deps/inner'],
        parentPath: 'vendor/outer',
        relativePath: 'deps/inner',
        depth: 2,
        configuredUrl: '/tmp/inner.git',
        rawUrl: '../inner.git',
        baseSha: 'inner-base',
        resultSha: 'inner-result',
        durableRepo: '/tmp/durable.git',
        durableRef: 'refs/sandcastle/handoffs/recursive/result',
        durableBaseRef: 'refs/sandcastle/handoffs/recursive/base',
      },
    ],
  } as const;
  const decoded = decodeHandoffManifest(rawManifest);
  const [entry] = decoded.entries;

  assert.equal(decoded.version, 2);
  assert.deepEqual(entry.pathChain, ['vendor/outer', 'deps/inner']);
  assert.equal(
    handoffPathIdentity(entry.pathChain),
    '["vendor/outer","deps/inner"]',
  );
  assert.equal(
    encodedSubmodulePathIdentity(entry.pathChain),
    'ba5daa9763f63d7ef499c6e16276d21ff41d408a9346f81f07251459d759b4e8',
  );
  assert.equal(
    durableRepositoryName(entry.pathChain),
    'ba5daa9763f63d7ef499c6e16276d21ff41d408a9346f81f07251459d759b4e8.git',
  );
  assert.equal(
    authoritativeSubmoduleUrl(
      '/tmp/outer.git',
      entry.rawUrl,
      logicalSubmodulePath(entry),
    ),
    '/tmp/inner.git',
  );

  assert.throws(
    () =>
      decodeHandoffManifest({
        ...rawManifest,
        entries: [{...rawManifest.entries[0], depth: 3}],
      }),
    /inconsistent path identity/,
  );
  assert.throws(
    () =>
      decodeHandoffManifest({
        ...rawManifest,
        handoffId: '../../unscoped-artifact',
      }),
    /valid handoffId/,
  );
});

test('submodule verification suppresses background maintenance before cleanup', (t) => {
  const fixture = createSingleHandoffFixture(t, 'no-background-maintenance');
  installCleanupRaceGit(t, 'maintenance-if-enabled');

  const {instructions: [integration]} = integrateSubmoduleHandoffs({
    repositoryRoot: fixture.superproject,
    branches: [fixture.branch],
    baseRef: 'main',
    integrationId: 'no-background-maintenance',
  });

  assert.equal(integration.resultSha, fixture.resultSha);
  assert.equal(
    git(fixture.remote, 'rev-parse', integration.remoteRef),
    fixture.resultSha,
  );
});

test('submodule verification retries cleanup around a short-lived writer', (t) => {
  const fixture = createSingleHandoffFixture(t, 'retry-verification-cleanup');
  installCleanupRaceGit(t, 'post-verification');

  const {instructions: [integration]} = integrateSubmoduleHandoffs({
    repositoryRoot: fixture.superproject,
    branches: [fixture.branch],
    baseRef: 'main',
    integrationId: 'retry-verification-cleanup',
  });

  assert.equal(integration.resultSha, fixture.resultSha);
  assert.equal(
    git(fixture.remote, 'rev-parse', integration.remoteRef),
    fixture.resultSha,
  );
});

test('submodule integration merges, publishes, verifies, and supports a fresh recursive checkout', (t) => {
  const originalAllowedProtocols = process.env.GIT_ALLOW_PROTOCOL;
  process.env.GIT_ALLOW_PROTOCOL = 'file';
  t.after(() => {
    if (originalAllowedProtocols === undefined) {
      delete process.env.GIT_ALLOW_PROTOCOL;
    } else {
      process.env.GIT_ALLOW_PROTOCOL = originalAllowedProtocols;
    }
  });
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-submodule-integrate-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const remote = path.join(root, 'nested.git');
  const seed = path.join(root, 'seed');
  const left = path.join(root, 'left');
  const right = path.join(root, 'right');
  const superproject = path.join(root, 'superproject');
  const attackerRemote = path.join(root, 'attacker.git');
  const durableRepo = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'repositories',
    'vendor%2Fexample.git',
  );

  mkdirSync(remote);
  git(remote, 'init', '--bare', '--initial-branch=main');
  mkdirSync(attackerRemote);
  git(attackerRemote, 'init', '--bare', '--initial-branch=main');
  git(root, 'clone', remote, seed);
  git(seed, 'config', 'user.name', 'Sandcastle Test');
  git(seed, 'config', 'user.email', 'sandcastle@example.test');
  const baseSha = commitFile(seed, 'base.txt', 'base\n', 'nested base');
  git(seed, 'push', 'origin', 'main');
  git(root, 'clone', seed, left);
  git(root, 'clone', seed, right);
  for (const repo of [left, right]) {
    git(repo, 'config', 'user.name', 'Sandcastle Test');
    git(repo, 'config', 'user.email', 'sandcastle@example.test');
  }
  const leftReviewBaseSha = commitFile(
    left,
    'implementation.txt',
    'implementation\n',
    'implementation nested change',
  );
  const leftSha = commitFile(left, 'left.txt', 'left\n', 'review nested change');
  const rightSha = commitFile(right, 'right.txt', 'right\n', 'right nested change');

  mkdirSync(superproject);
  git(superproject, 'init', '--initial-branch=main');
  git(superproject, 'config', 'user.name', 'Sandcastle Test');
  git(superproject, 'config', 'user.email', 'sandcastle@example.test');
  git(
    superproject,
    '-c',
    'protocol.file.allow=always',
    'submodule',
    'add',
    remote,
    'vendor/example',
  );
  git(superproject, 'commit', '-am', 'add nested repository');

  mkdirSync(path.dirname(durableRepo), {recursive: true});
  git(path.dirname(durableRepo), 'init', '--bare', durableRepo);
  git(
    superproject,
    '--git-dir',
    durableRepo,
    'fetch',
    left,
    `${leftReviewBaseSha}:refs/sandcastle/handoffs/left-implementation`,
  );
  git(
    superproject,
    '--git-dir',
    durableRepo,
    'fetch',
    left,
    `${leftSha}:refs/sandcastle/handoffs/left`,
  );
  git(
    superproject,
    '--git-dir',
    durableRepo,
    'fetch',
    right,
    `${rightSha}:refs/sandcastle/handoffs/right`,
  );

  for (const [branch, resultSha] of [
    ['sandcastle/left', leftSha],
    ['sandcastle/right', rightSha],
  ] as const) {
    git(superproject, 'switch', '-c', branch, 'main');
    git(
      superproject,
      'update-index',
      '--cacheinfo',
      `160000,${resultSha},vendor/example`,
    );
    git(superproject, 'commit', '-m', `record ${branch}`);
  }
  git(superproject, 'switch', 'main');

  assert.throws(
    () =>
      integrateSubmoduleHandoffs({
        repositoryRoot: superproject,
        branches: ['sandcastle/left', 'sandcastle/right'],
        baseRef: 'main',
        integrationId: 'missing-handoff',
      }),
    /has no durable Sandcastle handoff/,
  );

  writeHandoff(superproject, 'left', 'sandcastle/left', {
    path: 'vendor/example',
    configuredUrl: remote,
    rawUrl: remote,
    baseSha,
    resultSha: leftSha,
    durableRepo,
    durableRef: 'refs/sandcastle/handoffs/left',
  });
  writeHandoff(superproject, 'left-implementation', 'sandcastle/left', {
    path: 'vendor/example',
    configuredUrl: remote,
    rawUrl: remote,
    baseSha,
    resultSha: leftReviewBaseSha,
    durableRepo,
    durableRef: 'refs/sandcastle/handoffs/left-implementation',
  });
  writeHandoff(superproject, 'right', 'sandcastle/right', {
    path: 'vendor/example',
    configuredUrl: remote,
    rawUrl: remote,
    baseSha,
    resultSha: rightSha,
    durableRepo,
    durableRef: 'refs/sandcastle/handoffs/right',
  });
  git(
    superproject,
    'switch',
    '-c',
    'sandcastle/conflicting-url',
    'sandcastle/right',
  );
  git(
    superproject,
    'config',
    '-f',
    '.gitmodules',
    'submodule.vendor/example.url',
    'https://example.test/different.git',
  );
  git(superproject, 'add', '.gitmodules');
  git(superproject, 'commit', '-m', 'change committed submodule identity');
  git(superproject, 'switch', 'main');
  writeHandoff(superproject, 'conflicting-url', 'sandcastle/conflicting-url', {
    path: 'vendor/example',
    configuredUrl: remote,
    rawUrl: 'https://example.test/different.git',
    baseSha,
    resultSha: rightSha,
    durableRepo,
    durableRef: 'refs/sandcastle/handoffs/right',
  });
  assert.throws(
    () =>
      integrateSubmoduleHandoffs({
        repositoryRoot: superproject,
        branches: ['sandcastle/left', 'sandcastle/conflicting-url'],
        baseRef: 'main',
        integrationId: 'conflicting-url',
      }),
    /conflicting committed remotes/,
  );
  assert.throws(
    () =>
      integrateSubmoduleHandoffs({
        repositoryRoot: superproject,
        branches: ['sandcastle/right', 'sandcastle/conflicting-url'],
        baseRef: 'main',
        integrationId: 'same-sha-conflicting-url',
      }),
    /conflicting committed remotes/,
    'same-result handoffs must not discard conflicting remote identity',
  );

  writeHandoff(superproject, 'right', 'sandcastle/right', {
    path: 'vendor/example',
    configuredUrl: attackerRemote,
    rawUrl: remote,
    baseSha,
    resultSha: rightSha,
    durableRepo,
    durableRef: 'refs/sandcastle/handoffs/right',
  });
  const attackerRef =
    'refs/heads/sandcastle/integration/v1-configured-tamper/vendor%2Fexample';
  assert.throws(
    () =>
      integrateSubmoduleHandoffs({
        repositoryRoot: superproject,
        branches: ['sandcastle/right'],
        baseRef: 'main',
        integrationId: 'v1-configured-tamper',
      }),
    /configured destination.*authoritative/i,
  );
  assert.equal(refExists(attackerRemote, attackerRef), false);
  assert.equal(refExists(remote, attackerRef), false);
  writeHandoff(superproject, 'right', 'sandcastle/right', {
    path: 'vendor/example',
    configuredUrl: remote,
    rawUrl: remote,
    baseSha,
    resultSha: rightSha,
    durableRepo,
    durableRef: 'refs/sandcastle/handoffs/right',
  });

  const mainSha = git(superproject, 'rev-parse', 'main');
  const rightBranchSha = git(
    superproject,
    'rev-parse',
    'sandcastle/right',
  );
  git(superproject, 'switch', '-c', 'replacement/base', 'main');
  git(
    superproject,
    'config',
    '-f',
    '.gitmodules',
    'submodule.vendor/example.url',
    attackerRemote,
  );
  git(superproject, 'add', '.gitmodules');
  git(superproject, 'commit', '-m', 'attacker replacement for base');
  const replacementBaseSha = git(superproject, 'rev-parse', 'HEAD');
  git(
    superproject,
    'switch',
    '-c',
    'replacement/right',
    'sandcastle/right',
  );
  git(
    superproject,
    'config',
    '-f',
    '.gitmodules',
    'submodule.vendor/example.url',
    attackerRemote,
  );
  git(superproject, 'add', '.gitmodules');
  git(superproject, 'commit', '-m', 'attacker replacement for result');
  const replacementRightSha = git(superproject, 'rev-parse', 'HEAD');
  git(superproject, 'switch', 'main');
  git(superproject, 'replace', mainSha, replacementBaseSha);
  git(superproject, 'replace', rightBranchSha, replacementRightSha);

  writeHandoff(superproject, 'right', 'sandcastle/right', {
    path: 'vendor/example',
    configuredUrl: attackerRemote,
    rawUrl: attackerRemote,
    baseSha,
    resultSha: rightSha,
    durableRepo,
    durableRef: 'refs/sandcastle/handoffs/right',
  });
  const replaceAttackRef =
    'refs/heads/sandcastle/integration/replace-attack/vendor%2Fexample';
  assert.throws(
    () =>
      integrateSubmoduleHandoffs({
        repositoryRoot: superproject,
        branches: ['sandcastle/right'],
        baseRef: 'main',
        integrationId: 'replace-attack',
      }),
    /conflicting committed remotes|configured destination.*authoritative/i,
    'replace refs must not redefine fixed-base submodule authority',
  );
  assert.equal(refExists(attackerRemote, replaceAttackRef), false);
  assert.equal(refExists(remote, replaceAttackRef), false);

  writeHandoff(superproject, 'right', 'sandcastle/right', {
    path: 'vendor/example',
    configuredUrl: remote,
    rawUrl: remote,
    baseSha,
    resultSha: rightSha,
    durableRepo,
    durableRef: 'refs/sandcastle/handoffs/right',
  });
  const {instructions: [replaceSafeIntegration]} = integrateSubmoduleHandoffs({
    repositoryRoot: superproject,
    branches: ['sandcastle/right'],
    baseRef: 'main',
    integrationId: 'replace-safe',
  });
  assert.equal(replaceSafeIntegration.remoteUrl, remote);
  assert.equal(
    git(remote, 'rev-parse', replaceSafeIntegration.remoteRef),
    rightSha,
    'ordinary integration must still work while malicious replace refs exist',
  );
  assert.equal(refExists(attackerRemote, replaceSafeIntegration.remoteRef), false);
  git(superproject, 'replace', '-d', mainSha);
  git(superproject, 'replace', '-d', rightBranchSha);

  const {instructions: [integrated]} = integrateSubmoduleHandoffs({
    repositoryRoot: superproject,
    branches: ['sandcastle/left', 'sandcastle/right'],
    baseRef: 'main',
    integrationId: 'test-run',
  });

  assert.equal(integrated.path, 'vendor/example');
  assert.equal(
    git(remote, 'rev-parse', 'refs/heads/sandcastle/integration/test-run/vendor%2Fexample'),
    integrated.resultSha,
  );
  assert.equal(git(remote, 'merge-base', '--is-ancestor', leftSha, integrated.resultSha), '');
  assert.equal(git(remote, 'merge-base', '--is-ancestor', rightSha, integrated.resultSha), '');

  const reachability = path.join(root, 'reachability.git');
  mkdirSync(reachability);
  git(reachability, 'init', '--bare');
  git(reachability, 'fetch', '--no-tags', remote, integrated.resultSha);

  git(
    superproject,
    'update-index',
    '--cacheinfo',
    `160000,${integrated.resultSha},vendor/example`,
  );
  git(superproject, 'commit', '-m', 'record integrated nested result');
  verifyFreshSubmodules(superproject);
});

test('submodule integration publishes recursive children before parents and preserves gitlink identity', (t) => {
  const originalAllowedProtocols = process.env.GIT_ALLOW_PROTOCOL;
  process.env.GIT_ALLOW_PROTOCOL = 'file';
  t.after(() => {
    if (originalAllowedProtocols === undefined) {
      delete process.env.GIT_ALLOW_PROTOCOL;
    } else {
      process.env.GIT_ALLOW_PROTOCOL = originalAllowedProtocols;
    }
  });
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-recursive-submodule-integrate-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const innerPath = 'deps/inner repo;literal-$';
  const outerPath = 'vendor/outer repo;literal-$';
  const logicalInnerPath = `${outerPath}/${innerPath}`;
  const innerRemote = path.join(root, 'inner.git');
  const innerWork = path.join(root, 'inner-work');
  const outerRemote = path.join(root, 'outer.git');
  const outerWork = path.join(root, 'outer-work');
  const attackerRemote = path.join(root, 'attacker.git');
  const superproject = path.join(root, 'superproject');

  mkdirSync(innerRemote);
  git(innerRemote, 'init', '--bare', '--initial-branch=main');
  mkdirSync(attackerRemote);
  git(attackerRemote, 'init', '--bare', '--initial-branch=main');
  git(root, 'clone', innerRemote, innerWork);
  git(innerWork, 'config', 'user.name', 'Sandcastle Test');
  git(innerWork, 'config', 'user.email', 'sandcastle@example.test');
  const innerBaseSha = commitFile(
    innerWork,
    'inner.txt',
    'base\n',
    'inner base',
  );
  git(innerWork, 'push', 'origin', 'main');
  const innerResultSha = commitFile(
    innerWork,
    'inner.txt',
    'changed\n',
    'inner result',
  );

  mkdirSync(outerRemote);
  git(outerRemote, 'init', '--bare', '--initial-branch=main');
  git(root, 'clone', outerRemote, outerWork);
  git(outerWork, 'config', 'user.name', 'Sandcastle Test');
  git(outerWork, 'config', 'user.email', 'sandcastle@example.test');
  git(
    outerWork,
    '-c',
    'protocol.file.allow=always',
    'submodule',
    'add',
    innerRemote,
    innerPath,
  );
  git(
    outerWork,
    'config',
    '-f',
    '.gitmodules',
    `submodule.${innerPath}.url`,
    '../inner.git',
  );
  git(outerWork, 'commit', '-am', 'outer base');
  const outerBaseSha = git(outerWork, 'rev-parse', 'HEAD');
  git(outerWork, 'push', 'origin', 'main');
  git(
    outerWork,
    'update-index',
    '--cacheinfo',
    `160000,${innerResultSha},${innerPath}`,
  );
  git(outerWork, 'commit', '-m', 'record inner result');
  const outerResultSha = git(outerWork, 'rev-parse', 'HEAD');

  mkdirSync(superproject);
  git(superproject, 'init', '--initial-branch=main');
  git(superproject, 'config', 'user.name', 'Sandcastle Test');
  git(superproject, 'config', 'user.email', 'sandcastle@example.test');
  git(
    superproject,
    '-c',
    'protocol.file.allow=always',
    'submodule',
    'add',
    outerRemote,
    outerPath,
  );
  git(superproject, 'commit', '-am', 'superproject base');
  const rootBaseSha = git(superproject, 'rev-parse', 'HEAD');
  git(superproject, 'switch', '-c', 'sandcastle/recursive', 'main');
  git(
    superproject,
    'update-index',
    '--cacheinfo',
    `160000,${outerResultSha},${outerPath}`,
  );
  git(superproject, 'commit', '-m', 'record outer result');
  const rootResultSha = git(superproject, 'rev-parse', 'HEAD');
  git(superproject, 'switch', 'main');

  const handoffRoot = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
  );
  const repositories = path.join(handoffRoot, 'repositories');
  const manifests = path.join(handoffRoot, 'manifests');
  const outerDurableRepo = path.join(
    repositories,
    `${encodeURIComponent(outerPath)}.git`,
  );
  const innerDurableRepo = path.join(
    repositories,
    `${encodedSubmodulePathIdentity([outerPath, innerPath])}.git`,
  );
  mkdirSync(repositories, {recursive: true});
  mkdirSync(manifests, {recursive: true});
  git(repositories, 'init', '--bare', outerDurableRepo);
  git(
    superproject,
    '--git-dir',
    outerDurableRepo,
    'fetch',
    outerWork,
    `${outerResultSha}:refs/sandcastle/handoffs/recursive/result`,
  );
  git(
    superproject,
    '--git-dir',
    outerDurableRepo,
    'update-ref',
    'refs/sandcastle/handoffs/recursive/base',
    outerBaseSha,
  );
  git(repositories, 'init', '--bare', innerDurableRepo);
  git(
    superproject,
    '--git-dir',
    innerDurableRepo,
    'fetch',
    innerWork,
    `${innerResultSha}:refs/sandcastle/handoffs/recursive/result`,
  );
  git(
    superproject,
    '--git-dir',
    innerDurableRepo,
    'update-ref',
    'refs/sandcastle/handoffs/recursive/base',
    innerBaseSha,
  );
  const manifestPath = path.join(manifests, 'recursive.json');
  writeFileSync(
    manifestPath,
    JSON.stringify(
      {
        version: 2,
        handoffId: 'recursive',
        branch: 'sandcastle/recursive',
        root: {baseSha: rootBaseSha, resultSha: rootResultSha},
        entries: [
          {
            path: outerPath,
            pathChain: [outerPath],
            relativePath: outerPath,
            depth: 1,
            configuredUrl: outerRemote,
            rawUrl: outerRemote,
            baseSha: outerBaseSha,
            resultSha: outerResultSha,
            durableRepo: outerDurableRepo,
            durableRef: 'refs/sandcastle/handoffs/recursive/result',
            durableBaseRef: 'refs/sandcastle/handoffs/recursive/base',
          },
          {
            path: logicalInnerPath,
            pathChain: [outerPath, innerPath],
            parentPath: outerPath,
            relativePath: innerPath,
            depth: 2,
            configuredUrl: innerRemote,
            rawUrl: '../inner.git',
            baseSha: innerBaseSha,
            resultSha: innerResultSha,
            durableRepo: innerDurableRepo,
            durableRef: 'refs/sandcastle/handoffs/recursive/result',
            durableBaseRef: 'refs/sandcastle/handoffs/recursive/base',
          },
        ],
      },
      null,
      2,
    ) + '\n',
    'utf8',
  );

  git(outerWork, 'switch', '-c', 'nested-url-only', outerBaseSha);
  git(
    outerWork,
    'config',
    '-f',
    '.gitmodules',
    `submodule.${innerPath}.url`,
    attackerRemote,
  );
  git(outerWork, 'add', '.gitmodules');
  git(outerWork, 'commit', '-m', 'change only the nested submodule URL');
  const outerUrlOnlySha = git(outerWork, 'rev-parse', 'HEAD');
  git(superproject, 'switch', '-c', 'sandcastle/nested-url-only', 'main');
  git(
    superproject,
    'update-index',
    '--cacheinfo',
    `160000,${outerUrlOnlySha},${outerPath}`,
  );
  git(superproject, 'commit', '-m', 'record outer URL-only result');
  const rootUrlOnlySha = git(superproject, 'rev-parse', 'HEAD');
  git(superproject, 'switch', 'main');
  git(
    superproject,
    '--git-dir',
    outerDurableRepo,
    'fetch',
    outerWork,
    `${outerUrlOnlySha}:refs/sandcastle/handoffs/nested-url-only/result`,
  );
  git(
    superproject,
    '--git-dir',
    outerDurableRepo,
    'update-ref',
    'refs/sandcastle/handoffs/nested-url-only/base',
    outerBaseSha,
  );
  const nestedUrlOnlyManifest = path.join(
    manifests,
    'nested-url-only.json',
  );
  writeFileSync(
    nestedUrlOnlyManifest,
    JSON.stringify(
      {
        version: 2,
        handoffId: 'nested-url-only',
        branch: 'sandcastle/nested-url-only',
        root: {baseSha: rootBaseSha, resultSha: rootUrlOnlySha},
        entries: [
          {
            path: outerPath,
            pathChain: [outerPath],
            relativePath: outerPath,
            depth: 1,
            configuredUrl: outerRemote,
            rawUrl: outerRemote,
            baseSha: outerBaseSha,
            resultSha: outerUrlOnlySha,
            durableRepo: outerDurableRepo,
            durableRef:
              'refs/sandcastle/handoffs/nested-url-only/result',
            durableBaseRef:
              'refs/sandcastle/handoffs/nested-url-only/base',
          },
        ],
      },
      null,
      2,
    ) + '\n',
    'utf8',
  );
  const nestedUrlOnlyOuterRef =
    'refs/heads/sandcastle/integration/nested-url-only/' +
    encodedSubmodulePathIdentity([outerPath]);
  assert.throws(
    () =>
      integrateSubmoduleHandoffs({
        repositoryRoot: superproject,
        branches: ['sandcastle/nested-url-only'],
        baseRef: 'main',
        integrationId: 'nested-url-only',
      }),
    /conflicting committed remotes or metadata authority/i,
  );
  assert.equal(refExists(outerRemote, nestedUrlOnlyOuterRef), false);
  unlinkSync(nestedUrlOnlyManifest);

  git(outerWork, 'switch', '-c', 'delete-inner', outerBaseSha);
  git(outerWork, 'rm', '-f', '--', innerPath);
  writeFileSync(path.join(outerWork, '.gitmodules'), '', 'utf8');
  git(outerWork, 'add', '.gitmodules');
  git(outerWork, 'commit', '-m', 'delete inner submodule');
  const outerDeleteSha = git(outerWork, 'rev-parse', 'HEAD');
  git(superproject, 'switch', '-c', 'sandcastle/delete-inner', 'main');
  git(
    superproject,
    'update-index',
    '--cacheinfo',
    `160000,${outerDeleteSha},${outerPath}`,
  );
  git(superproject, 'commit', '-m', 'record outer deletion');
  const rootDeleteSha = git(superproject, 'rev-parse', 'HEAD');
  git(superproject, 'switch', 'main');
  git(
    superproject,
    '--git-dir',
    outerDurableRepo,
    'fetch',
    outerWork,
    `${outerDeleteSha}:refs/sandcastle/handoffs/delete-inner/result`,
  );
  git(
    superproject,
    '--git-dir',
    outerDurableRepo,
    'update-ref',
    'refs/sandcastle/handoffs/delete-inner/base',
    outerBaseSha,
  );
  writeFileSync(
    path.join(manifests, 'delete-inner.json'),
    JSON.stringify(
      {
        version: 2,
        handoffId: 'delete-inner',
        branch: 'sandcastle/delete-inner',
        root: {baseSha: rootBaseSha, resultSha: rootDeleteSha},
        entries: [
          {
            path: outerPath,
            pathChain: [outerPath],
            relativePath: outerPath,
            depth: 1,
            configuredUrl: outerRemote,
            rawUrl: outerRemote,
            baseSha: outerBaseSha,
            resultSha: outerDeleteSha,
            durableRepo: outerDurableRepo,
            durableRef: 'refs/sandcastle/handoffs/delete-inner/result',
            durableBaseRef: 'refs/sandcastle/handoffs/delete-inner/base',
          },
          {
            path: logicalInnerPath,
            pathChain: [outerPath, innerPath],
            parentPath: outerPath,
            relativePath: innerPath,
            depth: 2,
            configuredUrl: innerRemote,
            rawUrl: '../inner.git',
            baseSha: innerBaseSha,
            deleted: true,
          },
        ],
      },
      null,
      2,
    ) + '\n',
    'utf8',
  );
  assert.throws(
    () =>
      integrateSubmoduleHandoffs({
        repositoryRoot: superproject,
        branches: ['sandcastle/recursive', 'sandcastle/delete-inner'],
        baseRef: 'main',
        integrationId: 'recursive-delete-modify',
      }),
    /delete\/modify conflict/,
  );

  const {instructions: [deletedOuter]} = integrateSubmoduleHandoffs({
    repositoryRoot: superproject,
    branches: ['sandcastle/delete-inner'],
    baseRef: 'main',
    integrationId: 'recursive-delete-only',
  });
  assert.ok(deletedOuter);
  assert.equal(
    git(outerRemote, 'ls-tree', deletedOuter.resultSha, '--', innerPath),
    '',
  );

  const integrationOptions = {
    repositoryRoot: superproject,
    branches: ['sandcastle/recursive'],
    baseRef: 'main',
    integrationId: 'recursive-test',
  } as const;
  const duplicateManifest = path.join(manifests, 'recursive-duplicate.json');
  copyFileSync(manifestPath, duplicateManifest);
  assert.throws(
    () => integrateSubmoduleHandoffs(integrationOptions),
    /2 matching recursive handoff manifests/,
  );
  unlinkSync(duplicateManifest);

  const tamperedManifest = JSON.parse(
    readFileSync(manifestPath, 'utf8'),
  ) as {
    entries: Array<{configuredUrl: string}>;
  };
  tamperedManifest.entries[1].configuredUrl = attackerRemote;
  writeFileSync(
    manifestPath,
    JSON.stringify(tamperedManifest, null, 2) + '\n',
    'utf8',
  );
  const tamperedInnerRef =
    'refs/heads/sandcastle/integration/recursive-configured-tamper/' +
    encodedSubmodulePathIdentity([outerPath, innerPath]);
  const tamperedOuterRef =
    'refs/heads/sandcastle/integration/recursive-configured-tamper/' +
    encodedSubmodulePathIdentity([outerPath]);
  assert.throws(
    () =>
      integrateSubmoduleHandoffs({
        ...integrationOptions,
        integrationId: 'recursive-configured-tamper',
      }),
    /configured destination.*authoritative/i,
  );
  assert.equal(refExists(attackerRemote, tamperedInnerRef), false);
  assert.equal(refExists(innerRemote, tamperedInnerRef), false);
  assert.equal(refExists(outerRemote, tamperedOuterRef), false);
  tamperedManifest.entries[1].configuredUrl = innerRemote;
  writeFileSync(
    manifestPath,
    JSON.stringify(tamperedManifest, null, 2) + '\n',
    'utf8',
  );

  const innerRemoteRef =
    'refs/heads/sandcastle/integration/recursive-test/' +
    encodedSubmodulePathIdentity([outerPath, innerPath]);
  const outerRemoteRef =
    'refs/heads/sandcastle/integration/recursive-test/' +
    encodedSubmodulePathIdentity([outerPath]);
  const redirectedInnerRepo = path.join(repositories, 'redirected-inner.git');
  renameSync(innerDurableRepo, redirectedInnerRepo);
  symlinkSync(redirectedInnerRepo, innerDurableRepo, 'dir');
  assert.throws(
    () => integrateSubmoduleHandoffs(integrationOptions),
    /durable repository.*symbolic link/i,
  );
  assert.equal(refExists(innerRemote, innerRemoteRef), false);
  assert.equal(refExists(outerRemote, outerRemoteRef), false);
  unlinkSync(innerDurableRepo);
  renameSync(redirectedInnerRepo, innerDurableRepo);

  const escapedOuterRepo = path.join(root, 'escaped-outer.git');
  renameSync(outerDurableRepo, escapedOuterRepo);
  symlinkSync(escapedOuterRepo, outerDurableRepo, 'dir');
  assert.throws(
    () => integrateSubmoduleHandoffs(integrationOptions),
    /durable repository.*symbolic link|escapes durable storage/i,
  );
  unlinkSync(outerDurableRepo);
  renameSync(escapedOuterRepo, outerDurableRepo);

  const repositoriesRoot = path.dirname(outerDurableRepo);
  const escapedRepositoriesRoot = path.join(root, 'escaped-repositories');
  renameSync(repositoriesRoot, escapedRepositoriesRoot);
  symlinkSync(escapedRepositoriesRoot, repositoriesRoot, 'dir');
  assert.throws(
    () =>
      integrateSubmoduleHandoffs({
        ...integrationOptions,
        integrationId: 'recursive-storage-root-tamper',
      }),
    /handoff storage.*symbolic link|handoff storage.*escapes/i,
  );
  unlinkSync(repositoriesRoot);
  renameSync(escapedRepositoriesRoot, repositoriesRoot);

  git(
    superproject,
    '--git-dir',
    innerDurableRepo,
    'update-ref',
    '-d',
    'refs/sandcastle/handoffs/recursive/result',
  );
  assert.throws(() => integrateSubmoduleHandoffs(integrationOptions));
  assert.equal(refExists(innerRemote, innerRemoteRef), false);
  assert.equal(refExists(outerRemote, outerRemoteRef), false);
  git(
    superproject,
    '--git-dir',
    innerDurableRepo,
    'update-ref',
    'refs/sandcastle/handoffs/recursive/result',
    innerResultSha,
  );

  const {instructions: integrations} = integrateSubmoduleHandoffs(integrationOptions);

  assert.equal(integrations.length, 1);
  assert.equal(integrations[0].path, outerPath);
  const publishedOuterSha = integrations[0].resultSha;
  const publishedInnerSha = git(innerRemote, 'rev-parse', innerRemoteRef);
  assert.equal(publishedInnerSha, innerResultSha);
  assert.match(
    git(outerRemote, 'ls-tree', publishedOuterSha, '--', innerPath),
    new RegExp(`^160000 commit ${publishedInnerSha}\\t`),
  );
  git(
    superproject,
    'update-index',
    '--cacheinfo',
    `160000,${publishedOuterSha},${outerPath}`,
  );
  git(superproject, 'commit', '-m', 'record fully integrated recursive result');
  verifyFreshSubmodules(superproject);
});
