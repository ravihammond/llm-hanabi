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
  verifyFreshSubmodules,
} from './submodule-integration.mts';

function git(cwd: string, ...args: string[]): string {
  return execFileSync('git', args, {
    cwd,
    encoding: 'utf8',
    env: {...process.env, GIT_ALLOW_PROTOCOL: 'file'},
  }).trim();
}

function commitFile(repo: string, filename: string, contents: string, message: string) {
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
  const durableRepo = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'repositories',
    'vendor%2Fexample.git',
  );

  mkdirSync(remote);
  git(remote, 'init', '--bare', '--initial-branch=main');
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

  const [integrated] = integrateSubmoduleHandoffs({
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
