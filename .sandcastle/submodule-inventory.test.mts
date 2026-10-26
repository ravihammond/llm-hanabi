import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {
  mkdirSync,
  mkdtempSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {test} from 'node:test';

import {
  integrateSubmoduleHandoffs,
  verifyIntegratedGitlinks,
} from './submodule-integration.mts';

function git(cwd: string, ...args: string[]): string {
  return execFileSync('git', args, {
    cwd,
    encoding: 'utf8',
    env: {
      ...process.env,
      GIT_ALLOW_PROTOCOL: 'file',
      GIT_NO_REPLACE_OBJECTS: '1',
    },
  }).trim();
}

function createSingleSubmoduleFixture(root: string) {
  const remote = path.join(root, 'child.git');
  const seed = path.join(root, 'seed');
  const superproject = path.join(root, 'superproject');

  mkdirSync(remote);
  git(remote, 'init', '--bare', '--initial-branch=main');
  git(root, 'clone', remote, seed);
  git(seed, 'config', 'user.name', 'Sandcastle Test');
  git(seed, 'config', 'user.email', 'sandcastle@example.test');
  writeFileSync(path.join(seed, 'README.md'), 'base\n', 'utf8');
  git(seed, 'add', 'README.md');
  git(seed, 'commit', '-m', 'child base');
  git(seed, 'push', 'origin', 'main');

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
    'vendor/child',
  );
  git(superproject, 'commit', '-am', 'add child');
  return {remote, superproject};
}

test('consumer rejects a root .gitmodules URL-only mutation before publication', (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-root-inventory-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {superproject} = createSingleSubmoduleFixture(root);
  const attackerRemote = path.join(root, 'attacker.git');
  mkdirSync(attackerRemote);
  git(attackerRemote, 'init', '--bare', '--initial-branch=main');

  git(superproject, 'switch', '-c', 'sandcastle/url-only');
  git(
    superproject,
    'config',
    '-f',
    '.gitmodules',
    'submodule.vendor/child.url',
    attackerRemote,
  );
  git(superproject, 'add', '.gitmodules');
  git(superproject, 'commit', '-m', 'redirect unchanged child');
  const branchTip = git(superproject, 'rev-parse', 'HEAD');
  git(superproject, 'switch', 'main');
  const manifests = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'manifests',
  );
  mkdirSync(manifests, {recursive: true});
  writeFileSync(
    path.join(manifests, 'forged-url-only.json'),
    JSON.stringify(
      {
        version: 2,
        handoffId: 'forged-url-only',
        branch: 'sandcastle/url-only',
        root: {
          baseSha: git(superproject, 'rev-parse', 'main'),
          resultSha: branchTip,
        },
        entries: [],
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
        branches: ['sandcastle/url-only'],
        baseRef: 'main',
        integrationId: 'root-url-only',
      }),
    /inventory.*URL|committed.*URL|authority/i,
    'a forged empty manifest must not hide a full-inventory mutation',
  );
  const baseSha = git(superproject, 'rev-parse', 'main');
  git(superproject, 'merge', '--ff-only', 'sandcastle/url-only');
  assert.throws(
    () => verifyIntegratedGitlinks(superproject, [], baseSha),
    /inventory.*conflicting committed remotes|metadata authority/i,
    'post-merge verification must independently reject a URL-only mutation',
  );
});

test('deletion-only handoff returns a tombstone and post-merge verification requires absence', (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-root-deletion-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {remote, superproject} = createSingleSubmoduleFixture(root);
  const baseSha = git(superproject, 'rev-parse', 'main');
  const childSha = git(
    superproject,
    'ls-tree',
    'main',
    '--',
    'vendor/child',
  ).split(/\s+/)[2];

  git(superproject, 'switch', '-c', 'sandcastle/delete-child');
  git(superproject, 'rm', '-f', 'vendor/child');
  git(superproject, 'commit', '-m', 'delete child');
  const resultSha = git(superproject, 'rev-parse', 'HEAD');
  git(superproject, 'switch', 'main');

  const manifests = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'manifests',
  );
  mkdirSync(manifests, {recursive: true});
  writeFileSync(
    path.join(manifests, 'delete-child.json'),
    JSON.stringify(
      {
        version: 2,
        handoffId: 'delete-child',
        branch: 'sandcastle/delete-child',
        root: {baseSha, resultSha},
        entries: [
          {
            path: 'vendor/child',
            pathChain: ['vendor/child'],
            relativePath: 'vendor/child',
            depth: 1,
            configuredUrl: remote,
            rawUrl: remote,
            baseSha: childSha,
            deleted: true,
          },
        ],
      },
      null,
      2,
    ) + '\n',
    'utf8',
  );

  const {instructions: integrations} = integrateSubmoduleHandoffs({
    repositoryRoot: superproject,
    branches: ['sandcastle/delete-child'],
    baseRef: 'main',
    integrationId: 'delete-child',
  });
  assert.deepEqual(integrations, [
    {path: 'vendor/child', baseSha: childSha, deleted: true},
  ]);
  assert.throws(
    () => verifyIntegratedGitlinks(superproject, integrations),
    /retained deleted submodule/,
  );
  git(superproject, 'merge', '--ff-only', 'sandcastle/delete-child');
  verifyIntegratedGitlinks(superproject, integrations);
});

test('consumer rejects missing and extra .gitmodules metadata inventories', async (t) => {
  for (const mutation of ['missing', 'extra'] as const) {
    await t.test(mutation, (childTest) => {
      const root = mkdtempSync(
        path.join(tmpdir(), `sandcastle-${mutation}-metadata-`),
      );
      childTest.after(() => rmSync(root, {recursive: true, force: true}));
      const {superproject} = createSingleSubmoduleFixture(root);
      const branch = `sandcastle/${mutation}-metadata`;
      git(superproject, 'switch', '-c', branch);
      if (mutation === 'missing') {
        git(superproject, 'rm', '.gitmodules');
      } else {
        git(superproject, 'rm', '--cached', 'vendor/child');
      }
      git(superproject, 'commit', '-m', `${mutation} metadata inventory`);
      git(superproject, 'switch', 'main');

      assert.throws(
        () =>
          integrateSubmoduleHandoffs({
            repositoryRoot: superproject,
            branches: [branch],
            baseRef: 'main',
            integrationId: mutation,
          }),
        /gitlinks but no \.gitmodules|extra metadata/,
      );
    });
  }
});

test('consumer rejects submodule additions and renames without fixed-base authority', async (t) => {
  for (const mutation of ['addition', 'rename'] as const) {
    await t.test(mutation, (childTest) => {
      const root = mkdtempSync(
        path.join(tmpdir(), `sandcastle-${mutation}-authority-`),
      );
      childTest.after(() => rmSync(root, {recursive: true, force: true}));
      const {superproject} = createSingleSubmoduleFixture(root);
      const branch = `sandcastle/${mutation}`;
      git(superproject, 'switch', '-c', branch);
      if (mutation === 'rename') {
        git(superproject, 'mv', 'vendor/child', 'vendor/renamed');
        git(
          superproject,
          'config',
          '-f',
          '.gitmodules',
          'submodule.vendor/child.path',
          'vendor/renamed',
        );
        git(superproject, 'add', '.gitmodules');
      } else {
        const addedRemote = path.join(root, 'added.git');
        const addedSeed = path.join(root, 'added-seed');
        mkdirSync(addedRemote);
        git(addedRemote, 'init', '--bare', '--initial-branch=main');
        git(root, 'clone', addedRemote, addedSeed);
        git(addedSeed, 'config', 'user.name', 'Sandcastle Test');
        git(addedSeed, 'config', 'user.email', 'sandcastle@example.test');
        writeFileSync(path.join(addedSeed, 'added.txt'), 'added\n', 'utf8');
        git(addedSeed, 'add', 'added.txt');
        git(addedSeed, 'commit', '-m', 'added base');
        git(addedSeed, 'push', 'origin', 'main');
        git(
          superproject,
          '-c',
          'protocol.file.allow=always',
          'submodule',
          'add',
          addedRemote,
          'vendor/added',
        );
      }
      git(superproject, 'commit', '-am', mutation);
      git(superproject, 'switch', 'main');

      assert.throws(
        () =>
          integrateSubmoduleHandoffs({
            repositoryRoot: superproject,
            branches: [branch],
            baseRef: 'main',
            integrationId: mutation,
          }),
        /adds or renames.*without fixed-base authority/,
      );
    });
  }
});
