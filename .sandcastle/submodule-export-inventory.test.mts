import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {test} from 'node:test';

import {createSandbox} from '@ai-hero/sandcastle';
import {
  createExportFixture,
  createRecursiveExportFixture,
  localExportProvider,
  shellAgent,
  testGit,
} from './submodule-export-test-support.mts';

test('exporter rejects a root .gitmodules URL-only mutation before creating artifacts', async (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-export-inventory-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {superproject} = createExportFixture(root);
  const attackerRemote = path.join(root, 'attacker.git');
  mkdirSync(attackerRemote);
  testGit(attackerRemote, 'init', '--bare', '--initial-branch=main');
  const sandbox = await createSandbox({
    branch: 'sandcastle/url-only-export',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localExportProvider(root),
  });
  t.after(async () => sandbox.close());

  await assert.rejects(
    sandbox.run({
      agent: shellAgent('url-only-export-agent', [
        `git config -f .gitmodules submodule.vendor/example.url '${attackerRemote}'`,
        'git add .gitmodules',
        'git commit -m "redirect unchanged submodule"',
      ]),
      prompt: 'Change only the committed submodule URL.',
      maxIterations: 1,
      logging: {type: 'file', path: path.join(root, 'agent.log')},
    }),
    /inventory.*conflicting committed remotes|metadata authority/i,
  );
});

test('exporter preflights nested URL-only mutations before creating any handoff artifacts', async (t) => {
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-nested-export-inventory-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {superproject} = createRecursiveExportFixture(root);
  const attackerRemote = path.join(root, 'attacker.git');
  mkdirSync(attackerRemote);
  testGit(attackerRemote, 'init', '--bare', '--initial-branch=main');
  const sandbox = await createSandbox({
    branch: 'sandcastle/nested-url-only-export',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localExportProvider(root),
  });
  t.after(async () => sandbox.close());

  await assert.rejects(
    sandbox.run({
      agent: shellAgent('nested-url-only-export-agent', [
        'git submodule update --init --recursive',
        'git -C vendor/outer config user.name "Sandcastle Test"',
        'git -C vendor/outer config user.email sandcastle@example.test',
        `git -C vendor/outer config -f .gitmodules submodule.deps/inner.url '${attackerRemote}'`,
        'git -C vendor/outer add .gitmodules',
        'git -C vendor/outer commit -m "redirect unchanged inner"',
        'git add vendor/outer',
        'git commit -m "record outer metadata change"',
      ]),
      prompt: 'Redirect an unchanged nested submodule.',
      maxIterations: 1,
      logging: {type: 'file', path: path.join(root, 'nested-agent.log')},
    }),
    /inventory.*conflicting committed remotes|metadata authority/i,
  );
  assert.equal(
    existsSync(
      path.join(superproject, '.sandcastle', 'submodule-handoffs', 'bundles'),
    ),
    false,
    'the complete recursive authority check must run before bundle creation',
  );
});

test('exporter terminates a sleeping inventory Git process at the configured deadline', async (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-export-timeout-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {superproject} = createExportFixture(root);
  const wrapperRoot = path.join(root, 'git-wrapper');
  const wrapper = path.join(wrapperRoot, 'git');
  const pidPath = path.join(root, 'sleeping-git-pid');
  mkdirSync(wrapperRoot);
  const realGit = execFileSync('sh', ['-c', 'command -v git'], {
    encoding: 'utf8',
  }).trim();
  writeFileSync(
    wrapper,
    `#!/usr/bin/env node
const {writeFileSync} = require('node:fs');
const {spawnSync} = require('node:child_process');
const args = process.argv.slice(2);
if (args[0] === 'ls-tree' && args.includes('-r') && args.includes('-z')) {
  writeFileSync(${JSON.stringify(pidPath)}, String(process.pid) + '\\n');
  const result = spawnSync('sleep', ['30'], {stdio: 'inherit'});
  process.exit(result.status ?? 1);
}
const result = spawnSync(${JSON.stringify(realGit)}, args, {
  stdio: 'inherit',
  env: process.env,
});
process.exit(result.status ?? 1);
`,
    'utf8',
  );
  chmodSync(wrapper, 0o755);
  const previousPath = process.env.PATH;
  const previousTimeout = process.env.SANDCASTLE_GIT_TIMEOUT_MS;
  process.env.PATH = `${wrapperRoot}${path.delimiter}${previousPath ?? ''}`;
  process.env.SANDCASTLE_GIT_TIMEOUT_MS = '750';
  t.after(() => {
    if (previousPath === undefined) delete process.env.PATH;
    else process.env.PATH = previousPath;
    if (previousTimeout === undefined) {
      delete process.env.SANDCASTLE_GIT_TIMEOUT_MS;
    } else {
      process.env.SANDCASTLE_GIT_TIMEOUT_MS = previousTimeout;
    }
  });

  const sandbox = await createSandbox({
    branch: 'sandcastle/export-timeout',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localExportProvider(root),
  });
  t.after(async () => sandbox.close());
  const startedAt = Date.now();
  await assert.rejects(
    sandbox.run({
      agent: shellAgent('export-timeout-agent', [
        'git submodule update --init',
        'git -C vendor/example config user.name "Sandcastle Test"',
        'git -C vendor/example config user.email sandcastle@example.test',
        'printf "timeout\\n" > vendor/example/nested.txt',
        'git -C vendor/example add nested.txt',
        'git -C vendor/example commit -m "timeout child"',
        'git add vendor/example',
        'git commit -m "record timeout child"',
      ]),
      prompt: 'Trigger a bounded exporter command.',
      maxIterations: 1,
      logging: {type: 'file', path: path.join(root, 'timeout-agent.log')},
    }),
    /750ms deadline.*terminated|exceeded its 750ms deadline/i,
  );
  assert.ok(Date.now() - startedAt < 4_000);
  const sleepingPid = Number(readFileSync(pidPath, 'utf8').trim());
  assert.throws(() => process.kill(sleepingPid, 0));
});
