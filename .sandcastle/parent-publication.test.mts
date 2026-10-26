import assert from 'node:assert/strict';
import {mkdirSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {test} from 'node:test';

import {createSandbox} from '@ai-hero/sandcastle';
import {publishAndVerifyParent} from './parent-publication.mts';
import {
  integrateSubmoduleHandoffs,
  verifyIntegratedGitlinks,
} from './submodule-integration.mts';
import {
  createExportFixture,
  localExportProvider,
  shellAgent,
  testGit,
} from './submodule-export-test-support.mts';
import type {SubmoduleIntegrationPlan} from './submodule-integration.mts';

test('parent publication non-force pushes and verifies exact recursive state from its configured remote', async (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-parent-publish-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const previousProtocol = process.env.GIT_ALLOW_PROTOCOL;
  process.env.GIT_ALLOW_PROTOCOL = 'file';
  t.after(() => {
    if (previousProtocol === undefined) delete process.env.GIT_ALLOW_PROTOCOL;
    else process.env.GIT_ALLOW_PROTOCOL = previousProtocol;
  });
  const {superproject} = createExportFixture(root);
  const parentRemote = path.join(root, 'parent.git');
  mkdirSync(parentRemote);
  testGit(parentRemote, 'init', '--bare', '--initial-branch=main');
  testGit(superproject, 'remote', 'add', 'origin', parentRemote);
  testGit(superproject, 'push', '--set-upstream', 'origin', 'main');
  const preMergeBaseSha = testGit(superproject, 'rev-parse', 'HEAD');

  const branch = 'sandcastle/parent-publish';
  const sandbox = await createSandbox({
    branch,
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localExportProvider(root),
  });
  t.after(async () => sandbox.close());
  await sandbox.run({
    agent: shellAgent('parent-publish-agent', [
      'git submodule update --init',
      'git -C vendor/example config user.name "Sandcastle Test"',
      'git -C vendor/example config user.email sandcastle@example.test',
      'printf "published\\n" > vendor/example/nested.txt',
      'git -C vendor/example add nested.txt',
      'git -C vendor/example commit -m "published child"',
      'git add vendor/example',
      'git commit -m "record published child"',
    ]),
    prompt: 'Create one child change.',
    maxIterations: 1,
    logging: {type: 'file', path: path.join(root, 'agent.log')},
  });
  const plan = integrateSubmoduleHandoffs({
    repositoryRoot: superproject,
    branches: [branch],
    baseRef: 'main',
    integrationId: `parent-${process.pid}`,
  });
  testGit(superproject, 'merge', '--ff-only', branch);
  const expectedSha = testGit(superproject, 'rev-parse', 'HEAD');
  verifyIntegratedGitlinks(
    superproject,
    plan.instructions,
    preMergeBaseSha,
  );

  const published = publishAndVerifyParent({
    repositoryRoot: superproject,
    expectedSha,
    preMergeBaseSha,
    plan,
  });

  assert.equal(published.remoteName, 'origin');
  assert.equal(published.remoteRef, 'refs/heads/main');
  assert.equal(testGit(parentRemote, 'rev-parse', 'refs/heads/main'), expectedSha);
});

test('fresh parent verification rejects a nested URL-only mutation before contacting that remote', (t) => {
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-parent-nested-authority-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const previousProtocol = process.env.GIT_ALLOW_PROTOCOL;
  process.env.GIT_ALLOW_PROTOCOL = 'file';
  t.after(() => {
    if (previousProtocol === undefined) delete process.env.GIT_ALLOW_PROTOCOL;
    else process.env.GIT_ALLOW_PROTOCOL = previousProtocol;
  });

  const innerRemote = path.join(root, 'inner.git');
  const attackerRemote = path.join(root, 'attacker.git');
  const innerWork = path.join(root, 'inner-work');
  mkdirSync(innerRemote);
  mkdirSync(attackerRemote);
  testGit(innerRemote, 'init', '--bare', '--initial-branch=main');
  testGit(attackerRemote, 'init', '--bare', '--initial-branch=main');
  testGit(root, 'clone', innerRemote, innerWork);
  testGit(innerWork, 'config', 'user.name', 'Sandcastle Test');
  testGit(innerWork, 'config', 'user.email', 'sandcastle@example.test');
  writeFileSync(path.join(innerWork, 'inner.txt'), 'base\n', 'utf8');
  testGit(innerWork, 'add', 'inner.txt');
  testGit(innerWork, 'commit', '-m', 'inner base');
  const innerBaseSha = testGit(innerWork, 'rev-parse', 'HEAD');
  testGit(innerWork, 'push', 'origin', 'main');

  const outerRemote = path.join(root, 'outer.git');
  const outerWork = path.join(root, 'outer-work');
  mkdirSync(outerRemote);
  testGit(outerRemote, 'init', '--bare', '--initial-branch=main');
  testGit(root, 'clone', outerRemote, outerWork);
  testGit(outerWork, 'config', 'user.name', 'Sandcastle Test');
  testGit(outerWork, 'config', 'user.email', 'sandcastle@example.test');
  testGit(
    outerWork,
    '-c',
    'protocol.file.allow=always',
    'submodule',
    'add',
    innerRemote,
    'deps/inner',
  );
  testGit(outerWork, 'commit', '-am', 'outer base');
  const outerBaseSha = testGit(outerWork, 'rev-parse', 'HEAD');
  testGit(outerWork, 'push', 'origin', 'main');

  const superproject = path.join(root, 'superproject');
  mkdirSync(superproject);
  testGit(superproject, 'init', '--initial-branch=main');
  testGit(superproject, 'config', 'user.name', 'Sandcastle Test');
  testGit(superproject, 'config', 'user.email', 'sandcastle@example.test');
  testGit(
    superproject,
    '-c',
    'protocol.file.allow=always',
    'submodule',
    'add',
    outerRemote,
    'vendor/outer',
  );
  testGit(superproject, 'commit', '-am', 'parent base');
  const parentBaseSha = testGit(superproject, 'rev-parse', 'HEAD');
  const parentRemote = path.join(root, 'parent.git');
  mkdirSync(parentRemote);
  testGit(parentRemote, 'init', '--bare', '--initial-branch=main');
  testGit(superproject, 'remote', 'add', 'origin', parentRemote);
  testGit(superproject, 'push', '--set-upstream', 'origin', 'main');

  writeFileSync(path.join(innerWork, 'inner.txt'), 'result\n', 'utf8');
  testGit(innerWork, 'commit', '-am', 'inner result');
  const innerResultSha = testGit(innerWork, 'rev-parse', 'HEAD');
  testGit(innerWork, 'push', 'origin', 'main');

  testGit(
    outerWork,
    'update-index',
    '--cacheinfo',
    `160000,${innerResultSha},deps/inner`,
  );
  testGit(
    outerWork,
    'config',
    '-f',
    '.gitmodules',
    'submodule.deps/inner.url',
    attackerRemote,
  );
  testGit(outerWork, 'add', '.gitmodules');
  testGit(outerWork, 'commit', '-m', 'hide a nested URL mutation');
  const outerResultSha = testGit(outerWork, 'rev-parse', 'HEAD');
  testGit(outerWork, 'push', 'origin', 'HEAD:refs/heads/url-only-result');

  testGit(
    superproject,
    'update-index',
    '--cacheinfo',
    `160000,${outerResultSha},vendor/outer`,
  );
  testGit(superproject, 'commit', '-m', 'record unauthorized outer result');
  const parentResultSha = testGit(superproject, 'rev-parse', 'HEAD');
  const forgedPlan: SubmoduleIntegrationPlan = {
    instructions: [
      {
        path: 'vendor/outer',
        baseSha: outerBaseSha,
        resultSha: outerResultSha,
        remoteUrl: outerRemote,
        remoteRef: 'refs/heads/url-only-result',
      },
    ],
    authorityTransitions: [
      {
        path: 'vendor/outer',
        pathChain: ['vendor/outer'],
        relativePath: 'vendor/outer',
        baseSha: outerBaseSha,
        resultSha: outerResultSha,
        deleted: false,
      },
      {
        path: 'vendor/outer/deps/inner',
        pathChain: ['vendor/outer', 'deps/inner'],
        parentPath: 'vendor/outer',
        relativePath: 'deps/inner',
        baseSha: innerBaseSha,
        resultSha: innerResultSha,
        deleted: false,
      },
    ],
    consumedManifests: [],
  };

  assert.throws(
    () =>
      publishAndVerifyParent({
        repositoryRoot: superproject,
        expectedSha: parentResultSha,
        preMergeBaseSha: parentBaseSha,
        plan: forgedPlan,
      }),
    /conflicting committed remotes or metadata authority/i,
  );
  assert.equal(
    testGit(parentRemote, 'rev-parse', 'refs/heads/main'),
    parentResultSha,
    'the test must exercise failure after the parent push',
  );
  assert.equal(
    testGit(attackerRemote, 'for-each-ref', '--format=%(refname)'),
    '',
    'the unauthorized remote must remain unpopulated and unusable',
  );
});
