import assert from 'node:assert/strict';
import {execFile, execFileSync} from 'node:child_process';
import {
  chmodSync,
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {promisify} from 'node:util';
import {test, type TestContext} from 'node:test';

import {
  createBindMountSandboxProvider,
  createIsolatedSandboxProvider,
  createSandbox,
  run,
  type AgentProvider,
  type IsolatedSandboxHandle,
} from '@ai-hero/sandcastle';
import {
  authoritativeSubmoduleUrl,
  decodeHandoffManifest,
  durableRepositoryName,
  encodedSubmodulePathIdentity,
  logicalSubmodulePath,
  submodulePathDepth,
} from './submodule-handoff-contract.mts';
import {integrateSubmoduleHandoffs} from './submodule-integration.mts';

const execFileAsync = promisify(execFile);

interface PostAgentGitGuard {
  readonly events: string[];
  requiresPreparation: boolean;
}

function blockedPostAgentGit(
  guard: PostAgentGitGuard | undefined,
  command: string,
) {
  if (guard?.requiresPreparation !== true || !/\bgit\b/.test(command)) {
    return undefined;
  }
  guard.events.push(`blocked:${command}`);
  return {
    stdout: '',
    stderr: 'fatal: detected dubious ownership after global config replacement',
    exitCode: 128,
  };
}

function replaceSandboxGitConfig(
  sandboxHome: string,
  guard: PostAgentGitGuard | undefined,
) {
  if (guard === undefined) return;
  writeFileSync(
    path.join(sandboxHome, '.gitconfig'),
    '[user]\n\tname = Replaced After Agent\n',
    'utf8',
  );
  guard.requiresPreparation = true;
  guard.events.push('agent-finished-and-config-replaced');
}

function prepareSandboxGitConfig(
  sandboxHome: string,
  worktreePath: string,
  sandboxEnv: NodeJS.ProcessEnv,
  guard: PostAgentGitGuard | undefined,
) {
  guard?.events.push('prepare-for-sync-out');
  execFileSync(
    'git',
    ['config', '--global', '--add', 'safe.directory', worktreePath],
    {env: sandboxEnv},
  );
  if (guard !== undefined) {
    guard.requiresPreparation = false;
  }
}

function assertPreparedBeforePostAgentGit(guard: PostAgentGitGuard) {
  assert.deepEqual(guard.events.slice(0, 2), [
    'agent-finished-and-config-replaced',
    'prepare-for-sync-out',
  ]);
  assert.equal(
    guard.events.some((event) => event.startsWith('blocked:')),
    false,
  );
}

function twoPartyBarrier() {
  let arrivals = 0;
  let release: (() => void) | undefined;
  const ready = new Promise<void>((resolve) => {
    release = resolve;
  });
  return async () => {
    arrivals += 1;
    if (arrivals >= 2) release?.();
    await ready;
  };
}

function installConcurrentGitCollisionDetector(
  t: TestContext,
  root: string,
  durableRepo: string,
) {
  const wrapperRoot = path.join(root, 'git-wrapper');
  const stateRoot = path.join(root, 'git-wrapper-state');
  mkdirSync(wrapperRoot, {recursive: true});
  mkdirSync(stateRoot, {recursive: true});
  const wrapperPath = path.join(wrapperRoot, 'git');
  const realGit = execFileSync('sh', ['-c', 'command -v git'], {
    encoding: 'utf8',
  }).trim();
  writeFileSync(
    wrapperPath,
    `#!/usr/bin/env node
const {existsSync, unlinkSync, writeFileSync} = require('node:fs');
const {spawnSync} = require('node:child_process');
const path = require('node:path');

const args = process.argv.slice(2);
const target = process.env.SANDCASTLE_TEST_DURABLE_REPO;
const active = path.join(process.env.SANDCASTLE_TEST_GIT_STATE, 'active');
const collision = path.join(process.env.SANDCASTLE_TEST_GIT_STATE, 'collision');
if (
  args[0] === 'init' &&
  args[1] === '--bare' &&
  path.resolve(args[2]) === path.resolve(target)
) {
  try {
    writeFileSync(active, process.pid + '\\n', {flag: 'wx'});
  } catch (error) {
    if (error.code !== 'EEXIST') throw error;
    writeFileSync(collision, process.pid + '\\n');
    process.exit(91);
  }
  const waitArray = new Int32Array(new SharedArrayBuffer(4));
  const deadline = Date.now() + 1000;
  while (Date.now() < deadline && !existsSync(collision)) {
    Atomics.wait(waitArray, 0, 0, 10);
  }
  if (existsSync(collision)) process.exit(92);
  unlinkSync(active);
}
const result = spawnSync(process.env.SANDCASTLE_TEST_REAL_GIT, args, {
  stdio: 'inherit',
  env: process.env,
});
process.exit(result.status ?? 1);
`,
    'utf8',
  );
  chmodSync(wrapperPath, 0o755);

  const previous = {
    path: process.env.PATH,
    realGit: process.env.SANDCASTLE_TEST_REAL_GIT,
    target: process.env.SANDCASTLE_TEST_DURABLE_REPO,
    state: process.env.SANDCASTLE_TEST_GIT_STATE,
  };
  process.env.PATH = `${wrapperRoot}${path.delimiter}${process.env.PATH ?? ''}`;
  process.env.SANDCASTLE_TEST_REAL_GIT = realGit;
  process.env.SANDCASTLE_TEST_DURABLE_REPO = durableRepo;
  process.env.SANDCASTLE_TEST_GIT_STATE = stateRoot;
  t.after(() => {
    for (const [name, value] of [
      ['PATH', previous.path],
      ['SANDCASTLE_TEST_REAL_GIT', previous.realGit],
      ['SANDCASTLE_TEST_DURABLE_REPO', previous.target],
      ['SANDCASTLE_TEST_GIT_STATE', previous.state],
    ] as const) {
      if (value === undefined) {
        delete process.env[name];
      } else {
        process.env[name] = value;
      }
    }
  });
}

test('patch-package persists sync preparation and recursive submodule transport', () => {
  const patchPath = path.join(
    process.cwd(),
    'patches',
    '@ai-hero+sandcastle+0.12.0.patch',
  );
  const patch = readFileSync(patchPath, 'utf8');
  assert.match(patch, /prepareForSyncOut/);
  assert.match(patch, /exportChangedSubmoduleClosure/);
  assert.match(patch, /trustedSubmoduleUrl/);
  assert.match(patch, /cumulativeHandoffBase/);
  assert.match(patch, /currentHandoffAlreadyExported/);
  assert.match(patch, /GIT_NO_REPLACE_OBJECTS/);
  assert.match(patch, /prepareHandoffStorage/);
  assert.match(patch, /prepareDurableRepository/);
  assert.match(patch, /deleted: true/);
  assert.match(patch, /no trusted pre-run remote identity/);
  assert.match(patch, /durableBaseRef/);
  assert.match(patch, /acquireDurableRepositoryMutex/);
  assert.match(patch, /sandcastle-lock/);
  assert.match(patch, /lockInfo\.mtimeMs/);
  assert.match(patch, /committedSubmoduleInventory/);
  assert.match(patch, /preflightChangedSubmoduleClosure/);
  assert.match(patch, /boundedSandboxCommand/);
  assert.match(patch, /exceeded its.*deadline.*terminated/);
  assert.match(patch, /--no-write-fetch-head/);
  assert.match(patch, /createUniqueHandoffId/);
  assert.match(patch, /handoffManifestIdentity/);
  assert.match(patch, /randomBytes\(16\).*toString\("hex"\)/);
  assert.match(patch, /temporaryManifestPath/);
  assert.match(patch, /releaseManifestLock/);
  assert.match(patch, /await link\(temporaryManifestPath, manifestPath\)/);
  assert.match(patch, /version: 2/);
  execFileSync('git', ['apply', '--check', '--reverse', patchPath], {
    cwd: process.cwd(),
  });
});

function git(cwd: string, ...args: string[]): string {
  return execFileSync('git', args, {
    cwd,
    encoding: 'utf8',
    env: {...process.env, GIT_ALLOW_PROTOCOL: 'file'},
  }).trim();
}

function shellQuote(value: string): string {
  return `'${value.replaceAll("'", "'\\''")}'`;
}

function createRepositoryFixture(root: string) {
  const nestedRemote = path.join(root, 'nested.git');
  const nestedSeed = path.join(root, 'nested-seed');
  const superproject = path.join(root, 'superproject');

  mkdirSync(nestedRemote);
  git(nestedRemote, 'init', '--bare', '--initial-branch=main');
  git(root, 'clone', nestedRemote, nestedSeed);
  git(nestedSeed, 'config', 'user.name', 'Sandcastle Test');
  git(nestedSeed, 'config', 'user.email', 'sandcastle@example.test');
  execFileSync('sh', ['-c', 'echo initial > nested.txt'], {cwd: nestedSeed});
  git(nestedSeed, 'add', 'nested.txt');
  git(nestedSeed, 'commit', '-m', 'initial nested commit');
  git(nestedSeed, 'push', 'origin', 'main');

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
    nestedRemote,
    'vendor/example',
  );
  git(superproject, 'add', '.gitmodules', 'vendor/example');
  git(superproject, 'commit', '-m', 'add generic submodule');

  return {nestedRemote, superproject};
}

function createRecursiveRepositoryFixture(root: string) {
  const innerPath = 'deps/inner repo;literal-$';
  const outerPath = 'vendor/outer repo;literal-$';
  const innerRemote = path.join(root, 'inner.git');
  const innerSeed = path.join(root, 'inner-seed');
  const outerRemote = path.join(root, 'outer.git');
  const outerSeed = path.join(root, 'outer-seed');
  const superproject = path.join(root, 'recursive-superproject');

  mkdirSync(innerRemote);
  git(innerRemote, 'init', '--bare', '--initial-branch=main');
  git(root, 'clone', innerRemote, innerSeed);
  git(innerSeed, 'config', 'user.name', 'Sandcastle Test');
  git(innerSeed, 'config', 'user.email', 'sandcastle@example.test');
  execFileSync('sh', ['-c', 'echo initial > inner.txt'], {cwd: innerSeed});
  git(innerSeed, 'add', 'inner.txt');
  git(innerSeed, 'commit', '-m', 'initial inner commit');
  git(innerSeed, 'push', 'origin', 'main');

  mkdirSync(outerRemote);
  git(outerRemote, 'init', '--bare', '--initial-branch=main');
  git(root, 'clone', outerRemote, outerSeed);
  git(outerSeed, 'config', 'user.name', 'Sandcastle Test');
  git(outerSeed, 'config', 'user.email', 'sandcastle@example.test');
  git(
    outerSeed,
    '-c',
    'protocol.file.allow=always',
    'submodule',
    'add',
    innerRemote,
    innerPath,
  );
  git(
    outerSeed,
    'config',
    '-f',
    '.gitmodules',
    `submodule.${innerPath}.url`,
    '../inner.git',
  );
  git(outerSeed, 'commit', '-am', 'add inner submodule');
  git(outerSeed, 'push', 'origin', 'main');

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
  git(superproject, 'commit', '-am', 'add outer submodule');

  return {innerPath, innerRemote, outerPath, outerRemote, superproject};
}

function localIsolatedProvider(
  root: string,
  guard?: PostAgentGitGuard,
  beforePrepareForSyncOut?: () => Promise<void>,
) {
  const sandboxHome = path.join(root, 'sandbox-home');
  mkdirSync(sandboxHome, {recursive: true});
  return createIsolatedSandboxProvider({
    name: 'local-isolated-test',
    create: async (createOptions): Promise<IsolatedSandboxHandle> => {
      const worktreePath = path.join(root, 'sandbox-workspace');
      const sandboxEnv = {
        ...process.env,
        ...createOptions.env,
        HOME: sandboxHome,
        GIT_ALLOW_PROTOCOL: 'file',
      };
      return {
        worktreePath,
        exec: async (command, options = {}) => {
          const blocked = blockedPostAgentGit(guard, command);
          if (blocked !== undefined) return blocked;
          try {
            const result = await execFileAsync('sh', ['-c', command], {
              cwd: options.cwd,
              env: sandboxEnv,
              maxBuffer: 10 * 1024 * 1024,
            });
            for (const line of result.stdout.split('\n').filter(Boolean)) {
              options.onLine?.(line);
            }
            if (command.includes('<promise>COMPLETE</promise>')) {
              replaceSandboxGitConfig(sandboxHome, guard);
            }
            return {
              stdout: result.stdout,
              stderr: result.stderr,
              exitCode: 0,
            };
          } catch (error) {
            const failure = error as Error & {
              stdout?: string;
              stderr?: string;
              code?: number;
            };
            return {
              stdout: failure.stdout ?? '',
              stderr: failure.stderr ?? failure.message,
              exitCode: failure.code ?? 1,
            };
          }
        },
        copyIn: async (hostPath, sandboxPath) => {
          cpSync(hostPath, sandboxPath, {recursive: true});
        },
        copyFileOut: async (sandboxPath, hostPath) => {
          cpSync(sandboxPath, hostPath);
        },
        prepareForSyncOut: async () => {
          await beforePrepareForSyncOut?.();
          prepareSandboxGitConfig(
            sandboxHome,
            worktreePath,
            sandboxEnv,
            guard,
          );
        },
        close: async () => undefined,
      };
    },
  });
}

function localBindProvider(
  root: string,
  onPrepareForSyncOut?: () => void,
  guard?: PostAgentGitGuard,
  beforePrepareForSyncOut?: () => Promise<void>,
  beforeSubmoduleInventoryRead?: () => Promise<void>,
) {
  const sandboxHome = path.join(root, 'bind-sandbox-home');
  mkdirSync(sandboxHome, {recursive: true});
  return createBindMountSandboxProvider({
    name: 'local-bind-test',
    sandboxHomedir: sandboxHome,
    create: async (createOptions) => {
      const sandboxEnv = {
        ...process.env,
        ...createOptions.env,
        HOME: sandboxHome,
        GIT_ALLOW_PROTOCOL: 'file',
      };
      return {
        worktreePath: createOptions.worktreePath,
        exec: async (command, options = {}) => {
          if (command.includes('git ls-tree -r -z')) {
            await beforeSubmoduleInventoryRead?.();
          }
          const blocked = blockedPostAgentGit(guard, command);
          if (blocked !== undefined) return blocked;
          try {
            const result = await execFileAsync('sh', ['-c', command], {
              cwd: options.cwd,
              env: sandboxEnv,
              maxBuffer: 10 * 1024 * 1024,
            });
            for (const line of result.stdout.split('\n').filter(Boolean)) {
              options.onLine?.(line);
            }
            if (command.includes('<promise>COMPLETE</promise>')) {
              replaceSandboxGitConfig(sandboxHome, guard);
            }
            return {
              stdout: result.stdout,
              stderr: result.stderr,
              exitCode: 0,
            };
          } catch (error) {
            const failure = error as Error & {
              stdout?: string;
              stderr?: string;
              code?: number;
            };
            return {
              stdout: failure.stdout ?? '',
              stderr: failure.stderr ?? failure.message,
              exitCode: failure.code ?? 1,
            };
          }
        },
        copyFileIn: async (hostPath, sandboxPath) => {
          cpSync(hostPath, sandboxPath);
        },
        copyFileOut: async (sandboxPath, hostPath) => {
          cpSync(sandboxPath, hostPath);
        },
        prepareForSyncOut: async () => {
          await beforePrepareForSyncOut?.();
          prepareSandboxGitConfig(
            sandboxHome,
            createOptions.worktreePath,
            sandboxEnv,
            guard,
          );
          onPrepareForSyncOut?.();
        },
        close: async () => undefined,
      };
    },
  });
}

function committingAgent(label = ''): AgentProvider {
  const suffix = label === '' ? '' : ` ${label}`;
  return {
    name: 'submodule-committing-test-agent',
    env: {GIT_ALLOW_PROTOCOL: 'file'},
    captureSessions: false,
    buildPrintCommand: () => ({
      command: [
        'git submodule update --init',
        'git -C vendor/example config user.name "Sandcastle Test"',
        'git -C vendor/example config user.email sandcastle@example.test',
        `printf ${shellQuote(`changed${suffix}\n`)} > vendor/example/nested.txt`,
        'git -C vendor/example add nested.txt',
        `git -C vendor/example commit -m ${shellQuote(`nested sandbox change${suffix}`)}`,
        'git add vendor/example',
        `git commit -m ${shellQuote(`record nested sandbox change${suffix}`)}`,
        'printf "<promise>COMPLETE</promise>\\n"',
      ].join(' && '),
    }),
    parseStreamLine: (line) => [{type: 'text', text: line}],
  };
}

function identicalCommittingAgent(): AgentProvider {
  const fixedDate = shellQuote('2001-01-01T00:00:00Z');
  const fixedCommitEnvironment =
    `GIT_AUTHOR_DATE=${fixedDate} GIT_COMMITTER_DATE=${fixedDate}`;
  return {
    name: 'identical-submodule-committing-test-agent',
    env: {GIT_ALLOW_PROTOCOL: 'file'},
    captureSessions: false,
    buildPrintCommand: () => ({
      command: [
        'git submodule update --init',
        'git -C vendor/example config user.name "Sandcastle Test"',
        'git -C vendor/example config user.email sandcastle@example.test',
        'printf "identical\\n" > vendor/example/nested.txt',
        'git -C vendor/example add nested.txt',
        `${fixedCommitEnvironment} git -C vendor/example commit -m ${shellQuote('identical nested sandbox change')}`,
        'git add vendor/example',
        `${fixedCommitEnvironment} git commit -m ${shellQuote('record identical nested sandbox change')}`,
        'printf "<promise>COMPLETE</promise>\\n"',
      ].join(' && '),
    }),
    parseStreamLine: (line) => [{type: 'text', text: line}],
  };
}

function parentOnlyReviewAgent(): AgentProvider {
  return {
    name: 'parent-only-review-test-agent',
    captureSessions: false,
    buildPrintCommand: () => ({
      command: [
        'printf "reviewed\\n" > review.txt',
        'git add review.txt',
        'git commit -m "parent-only review fix"',
        'printf "<promise>COMPLETE</promise>\\n"',
      ].join(' && '),
    }),
    parseStreamLine: (line) => [{type: 'text', text: line}],
  };
}

function noOpReviewAgent(): AgentProvider {
  return {
    name: 'no-op-review-test-agent',
    captureSessions: false,
    buildPrintCommand: () => ({
      command: 'printf "<promise>COMPLETE</promise>\\n"',
    }),
    parseStreamLine: (line) => [{type: 'text', text: line}],
  };
}

function concurrentHeadImplementingAgent(root: string): AgentProvider {
  const leftReady = shellQuote(path.join(root, 'left-agent-ready'));
  const rightReady = shellQuote(path.join(root, 'right-agent-ready'));
  const implementationDone = shellQuote(path.join(root, 'implementation-done'));
  return {
    name: 'concurrent-head-implementing-test-agent',
    env: {GIT_ALLOW_PROTOCOL: 'file'},
    captureSessions: false,
    buildPrintCommand: () => ({
      command: [
        `: > ${leftReady}`,
        `while [ ! -e ${rightReady} ]; do sleep 0.01; done`,
        'git submodule update --init',
        'git -C vendor/example config user.name "Sandcastle Test"',
        'git -C vendor/example config user.email sandcastle@example.test',
        'printf "same branch tip\\n" > vendor/example/nested.txt',
        'git -C vendor/example add nested.txt',
        'git -C vendor/example commit -m "same-branch nested change"',
        'git add vendor/example',
        'git commit -m "record same-branch nested change"',
        `: > ${implementationDone}`,
        'printf "<promise>COMPLETE</promise>\\n"',
      ].join(' && '),
    }),
    parseStreamLine: (line) => [{type: 'text', text: line}],
  };
}

function concurrentHeadWaitingAgent(root: string): AgentProvider {
  const leftReady = shellQuote(path.join(root, 'left-agent-ready'));
  const rightReady = shellQuote(path.join(root, 'right-agent-ready'));
  const implementationDone = shellQuote(path.join(root, 'implementation-done'));
  return {
    name: 'concurrent-head-waiting-test-agent',
    env: {},
    captureSessions: false,
    buildPrintCommand: () => ({
      command: [
        `: > ${rightReady}`,
        `while [ ! -e ${leftReady} ]; do sleep 0.01; done`,
        `while [ ! -e ${implementationDone} ]; do sleep 0.01; done`,
        'printf "<promise>COMPLETE</promise>\\n"',
      ].join(' && '),
    }),
    parseStreamLine: (line) => [{type: 'text', text: line}],
  };
}

function replaceRefAttackAgent(attackerRemote: string): AgentProvider {
  return {
    name: 'replace-ref-attack-test-agent',
    env: {GIT_ALLOW_PROTOCOL: 'file'},
    captureSessions: false,
    buildPrintCommand: () => ({
      command: [
        'git submodule update --init',
        'git -C vendor/example config user.name "Sandcastle Test"',
        'git -C vendor/example config user.email sandcastle@example.test',
        'base=$(git rev-parse HEAD)',
        `git config -f .gitmodules submodule.vendor/example.url ${shellQuote(attackerRemote)}`,
        'git add .gitmodules',
        'attacker_tree=$(git write-tree)',
        'attacker_base=$(printf "replacement base\\n" | git commit-tree "$attacker_tree")',
        'printf "replace attack\\n" > vendor/example/nested.txt',
        'git -C vendor/example add nested.txt',
        'git -C vendor/example commit -m "nested replace attack"',
        'git add .gitmodules vendor/example',
        'git commit -m "record replace attack"',
        'git replace "$base" "$attacker_base"',
        'printf "<promise>COMPLETE</promise>\\n"',
      ].join(' && '),
    }),
    parseStreamLine: (line) => [{type: 'text', text: line}],
  };
}

function nestedObjectReplaceAgent(): AgentProvider {
  return {
    name: 'nested-object-replace-test-agent',
    env: {GIT_ALLOW_PROTOCOL: 'file'},
    captureSessions: false,
    buildPrintCommand: () => ({
      command: [
        'git submodule update --init',
        'git -C vendor/example config user.name "Sandcastle Test"',
        'git -C vendor/example config user.email sandcastle@example.test',
        'printf "real result\\n" > vendor/example/nested.txt',
        'git -C vendor/example add nested.txt',
        'git -C vendor/example commit -m "real nested result"',
        'real=$(git -C vendor/example rev-parse HEAD)',
        'printf "replacement result\\n" > vendor/example/nested.txt',
        'git -C vendor/example add nested.txt',
        'replacement_tree=$(git -C vendor/example write-tree)',
        'replacement=$(printf "replacement object\\n" | git -C vendor/example commit-tree "$replacement_tree" -p "$real")',
        'git -C vendor/example restore --staged --worktree nested.txt',
        'git add vendor/example',
        'git commit -m "record real nested result"',
        'git -C vendor/example replace "$real" "$replacement"',
        'printf "<promise>COMPLETE</promise>\\n"',
      ].join(' && '),
    }),
    parseStreamLine: (line) => [{type: 'text', text: line}],
  };
}

function recursiveCommittingAgent(
  outerPath: string,
  innerPath: string,
  untrustedOrigin?: string,
): AgentProvider {
  const innerCwd = `${outerPath}/${innerPath}`;
  const originMutation =
    untrustedOrigin === undefined
      ? []
      : [
          `git -C ${shellQuote(innerCwd)} remote set-url origin ${shellQuote(untrustedOrigin)}`,
        ];
  return {
    name: 'recursive-submodule-committing-test-agent',
    env: {GIT_ALLOW_PROTOCOL: 'file'},
    captureSessions: false,
    buildPrintCommand: () => ({
      command: [
        'git submodule update --init --recursive',
        `git -C ${shellQuote(innerCwd)} config user.name ${shellQuote('Sandcastle Test')}`,
        `git -C ${shellQuote(innerCwd)} config user.email sandcastle@example.test`,
        `printf "changed\\n" > ${shellQuote(`${innerCwd}/inner.txt`)}`,
        `git -C ${shellQuote(innerCwd)} add inner.txt`,
        `git -C ${shellQuote(innerCwd)} commit -m ${shellQuote('inner sandbox change')}`,
        `git -C ${shellQuote(outerPath)} config user.name ${shellQuote('Sandcastle Test')}`,
        `git -C ${shellQuote(outerPath)} config user.email sandcastle@example.test`,
        `git -C ${shellQuote(outerPath)} add ${shellQuote(innerPath)}`,
        `git -C ${shellQuote(outerPath)} commit -m ${shellQuote('record inner sandbox change')}`,
        `git add ${shellQuote(outerPath)}`,
        `git commit -m ${shellQuote('record outer sandbox change')}`,
        `git config -f .gitmodules ${shellQuote(`submodule.${outerPath}.url`)} ${shellQuote('/uncommitted/redirect.git')}`,
        ...originMutation,
        'printf "<promise>COMPLETE</promise>\\n"',
      ].join(' && '),
    }),
    parseStreamLine: (line) => [{type: 'text', text: line}],
  };
}

function recursiveDeletingAgent(
  outerPath: string,
  innerPath: string,
): AgentProvider {
  return {
    name: 'recursive-submodule-deleting-test-agent',
    env: {GIT_ALLOW_PROTOCOL: 'file'},
    captureSessions: false,
    buildPrintCommand: () => ({
      command: [
        'git submodule update --init --recursive',
        `git -C ${shellQuote(outerPath)} config user.name ${shellQuote('Sandcastle Test')}`,
        `git -C ${shellQuote(outerPath)} config user.email sandcastle@example.test`,
        `git -C ${shellQuote(outerPath)} rm -f -- ${shellQuote(innerPath)}`,
        `printf "" > ${shellQuote(`${outerPath}/.gitmodules`)}`,
        `git -C ${shellQuote(outerPath)} add .gitmodules`,
        `git -C ${shellQuote(outerPath)} commit -m ${shellQuote('delete inner submodule')}`,
        `git add ${shellQuote(outerPath)}`,
        `git commit -m ${shellQuote('record recursive deletion')}`,
        'printf "<promise>COMPLETE</promise>\\n"',
      ].join(' && '),
    }),
    parseStreamLine: (line) => [{type: 'text', text: line}],
  };
}

test('isolated synchronization durably transports changed submodule objects without publishing them', async (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-submodule-sync-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {nestedRemote, superproject} = createRepositoryFixture(root);
  const guard: PostAgentGitGuard = {
    events: [],
    requiresPreparation: false,
  };

  const sandbox = await createSandbox({
    branch: 'sandcastle/example-change',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localIsolatedProvider(root, guard),
  });
  t.after(async () => sandbox.close());

  await sandbox.run({
    agent: committingAgent(),
    prompt: 'Make a nested change.',
    maxIterations: 1,
    logging: {type: 'file', path: path.join(root, 'agent.log')},
  });
  assertPreparedBeforePostAgentGit(guard);

  const nestedSha = git(
    superproject,
    'ls-tree',
    'sandcastle/example-change',
    'vendor/example',
  ).split(/\s+/)[2];
  assert.throws(
    () => git(nestedRemote, 'cat-file', '-e', `${nestedSha}^{commit}`),
    /Command failed/,
    'the implementation phase must not publish the nested commit',
  );

  const commonDir = git(superproject, 'rev-parse', '--path-format=absolute', '--git-common-dir');
  const durableRepo = path.join(
    path.dirname(commonDir),
    '.sandcastle',
    'submodule-handoffs',
    'repositories',
    'vendor%2Fexample.git',
  );
  assert.equal(git(durableRepo, 'cat-file', '-e', `${nestedSha}^{commit}`), '');
  assert.match(
    git(durableRepo, 'for-each-ref', '--format=%(refname)', 'refs/sandcastle/handoffs'),
    /^refs\/sandcastle\/handoffs\//,
  );
});

test('bind-mounted synchronization exports changed submodule objects before worktree cleanup', async (t) => {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-submodule-bind-sync-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {superproject} = createRepositoryFixture(root);

  let preparedForSyncOut = false;
  const guard: PostAgentGitGuard = {
    events: [],
    requiresPreparation: false,
  };
  const sandbox = await createSandbox({
    branch: 'sandcastle/bind-change',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localBindProvider(root, () => {
      preparedForSyncOut = true;
    }, guard),
  });
  t.after(async () => sandbox.close());

  await sandbox.run({
    agent: committingAgent(),
    prompt: 'Make a nested change.',
    maxIterations: 1,
    logging: {type: 'file', path: path.join(root, 'bind-agent.log')},
  });
  assertPreparedBeforePostAgentGit(guard);

  assert.equal(
    preparedForSyncOut,
    true,
    'bind-mounted sync-out must refresh provider prerequisites before export',
  );
  const nestedSha = git(
    superproject,
    'ls-tree',
    'sandcastle/bind-change',
    'vendor/example',
  ).split(/\s+/)[2];
  const durableRepo = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'repositories',
    'vendor%2Fexample.git',
  );
  assert.equal(git(durableRepo, 'cat-file', '-e', nestedSha + '^{commit}'), '');
});

test('submodule export rejects symlinked handoff storage before mutating its external target', async (t) => {
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-symlinked-handoff-root-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {superproject} = createRepositoryFixture(root);
  const externalTarget = path.join(root, 'external-handoff-target');
  mkdirSync(externalTarget);
  writeFileSync(path.join(externalTarget, 'sentinel'), 'unchanged\n', 'utf8');
  const handoffRoot = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
  );
  mkdirSync(path.dirname(handoffRoot), {recursive: true});
  symlinkSync(externalTarget, handoffRoot, 'dir');

  const sandbox = await createSandbox({
    branch: 'sandcastle/symlinked-handoff-root',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localBindProvider(root),
  });
  t.after(async () => sandbox.close());

  await assert.rejects(
    sandbox.run({
      agent: committingAgent(),
      prompt: 'Make one committed nested change.',
      maxIterations: 1,
      logging: {
        type: 'file',
        path: path.join(root, 'symlinked-handoff-root.log'),
      },
    }),
    /handoff storage.*symbolic link|escapes.*repository/i,
  );
  assert.deepEqual(readdirSync(externalTarget), ['sentinel']);
  assert.equal(
    readFileSync(path.join(externalTarget, 'sentinel'), 'utf8'),
    'unchanged\n',
  );
});

test('submodule export revalidates handoff directories immediately before host writes', async (t) => {
  for (const storageName of ['bundles', 'manifests', 'repositories']) {
    await t.test(storageName, async (t) => {
      const root = mkdtempSync(
        path.join(tmpdir(), `sandcastle-late-${storageName}-symlink-`),
      );
      t.after(() => rmSync(root, {recursive: true, force: true}));
      const {superproject} = createRepositoryFixture(root);
      const externalTarget = path.join(root, `external-${storageName}-target`);
      mkdirSync(externalTarget);
      writeFileSync(path.join(externalTarget, 'sentinel'), 'unchanged\n', 'utf8');
      const handoffRoot = path.join(
        superproject,
        '.sandcastle',
        'submodule-handoffs',
      );
      let injected = false;
      const sandbox = await createSandbox({
        branch: `sandcastle/late-${storageName}-symlink`,
        baseBranch: 'main',
        cwd: superproject,
        sandbox: localBindProvider(
          root,
          undefined,
          undefined,
          undefined,
          async () => {
            if (injected) return;
            injected = true;
            mkdirSync(handoffRoot, {recursive: true});
            symlinkSync(
              externalTarget,
              path.join(handoffRoot, storageName),
              'dir',
            );
          },
        ),
      });
      t.after(async () => sandbox.close());

      await assert.rejects(
        sandbox.run({
          agent: committingAgent(),
          prompt: 'Make one committed nested change.',
          maxIterations: 1,
          logging: {
            type: 'file',
            path: path.join(root, `late-${storageName}-symlink.log`),
          },
        }),
        /handoff storage.*symbolic link|handoff storage.*escapes/i,
      );
      assert.deepEqual(readdirSync(externalTarget), ['sentinel']);
      assert.equal(
        readFileSync(path.join(externalTarget, 'sentinel'), 'utf8'),
        'unchanged\n',
      );
    });
  }
});

test('submodule export rejects a symlinked durable repository before initializing its external target', async (t) => {
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-symlinked-durable-repo-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {superproject} = createRepositoryFixture(root);
  const externalTarget = path.join(root, 'external-durable-target');
  mkdirSync(externalTarget);
  writeFileSync(path.join(externalTarget, 'sentinel'), 'unchanged\n', 'utf8');
  const repositoriesRoot = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'repositories',
  );
  mkdirSync(repositoriesRoot, {recursive: true});
  symlinkSync(
    externalTarget,
    path.join(repositoriesRoot, 'vendor%2Fexample.git'),
    'dir',
  );

  const sandbox = await createSandbox({
    branch: 'sandcastle/symlinked-durable-repo',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localBindProvider(root),
  });
  t.after(async () => sandbox.close());

  await assert.rejects(
    sandbox.run({
      agent: committingAgent(),
      prompt: 'Make one committed nested change.',
      maxIterations: 1,
      logging: {
        type: 'file',
        path: path.join(root, 'symlinked-durable-repo.log'),
      },
    }),
    /durable repository.*symbolic link|durable repository.*escapes/i,
  );
  assert.deepEqual(readdirSync(externalTarget), ['sentinel']);
  assert.equal(
    readFileSync(path.join(externalTarget, 'sentinel'), 'utf8'),
    'unchanged\n',
  );
});

test('sandbox replace refs cannot redirect fixed-base submodule authority', async (t) => {
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-replace-ref-export-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {nestedRemote, superproject} = createRepositoryFixture(root);
  const attackerRemote = path.join(root, 'attacker.git');
  mkdirSync(attackerRemote);
  git(attackerRemote, 'init', '--bare', '--initial-branch=main');

  const sandbox = await createSandbox({
    branch: 'sandcastle/replace-ref-export',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localBindProvider(root),
  });
  t.after(async () => sandbox.close());

  await assert.rejects(
    sandbox.run({
      agent: replaceRefAttackAgent(attackerRemote),
      prompt: 'Attempt to redirect submodule authority with a replace ref.',
      maxIterations: 1,
      logging: {
        type: 'file',
        path: path.join(root, 'replace-ref-export.log'),
      },
    }),
    /changed its committed remote|conflicting committed remotes.*metadata authority/,
  );

  const manifestsRoot = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'manifests',
  );
  assert.equal(
    existsSync(manifestsRoot)
      ? readdirSync(manifestsRoot, {recursive: true}).filter((name) =>
          String(name).endsWith('.json'),
        ).length
      : 0,
    0,
    'a replaced fixed base must not produce an export manifest',
  );
  assert.equal(
    git(attackerRemote, 'for-each-ref', '--format=%(refname)'),
    '',
  );
  assert.doesNotMatch(
    git(nestedRemote, 'for-each-ref', '--format=%(refname)'),
    /sandcastle/,
  );
});

test('nested replace refs cannot change the commit exported to durable storage', async (t) => {
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-nested-replace-export-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {superproject} = createRepositoryFixture(root);

  const branch = 'sandcastle/nested-replace-export';
  const sandbox = await createSandbox({
    branch,
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localBindProvider(root),
  });
  t.after(async () => sandbox.close());

  await sandbox.run({
    agent: nestedObjectReplaceAgent(),
    prompt: 'Commit a nested result while installing an object replacement.',
    maxIterations: 1,
    logging: {
      type: 'file',
      path: path.join(root, 'nested-replace-export.log'),
    },
  });

  const realResult = git(
    superproject,
    'ls-tree',
    branch,
    '--',
    'vendor/example',
  ).split(/\s+/)[2];
  const manifestsRoot = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'manifests',
  );
  const [manifestName] = readdirSync(manifestsRoot).filter((name) =>
    name.endsWith('.json'),
  );
  const manifest = JSON.parse(
    readFileSync(path.join(manifestsRoot, manifestName), 'utf8'),
  ) as {
    entries: Array<{
      resultSha: string;
      durableRepo: string;
      durableRef: string;
    }>;
  };
  const [entry] = manifest.entries;
  assert.equal(entry.resultSha, realResult);
  assert.equal(git(entry.durableRepo, 'rev-parse', entry.durableRef), realResult);
  assert.equal(
    git(entry.durableRepo, 'show', `${realResult}:nested.txt`),
    'real result',
    'the bundle and durable ref must contain the unreplaced commit',
  );
});

test('head-mode bind synchronization prepares before its first post-agent Git command', async (t) => {
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-head-sync-order-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {superproject} = createRepositoryFixture(root);
  const guard: PostAgentGitGuard = {
    events: [],
    requiresPreparation: false,
  };

  await run({
    cwd: superproject,
    name: 'head-sync-order',
    prompt: 'Make a nested change.',
    agent: committingAgent(),
    sandbox: localBindProvider(root, undefined, guard),
    branchStrategy: {type: 'head'},
    maxIterations: 1,
    logging: {type: 'file', path: path.join(root, 'head-agent.log')},
  });

  assertPreparedBeforePostAgentGit(guard);
});

test('concurrent workers preserve both exact handoffs for one logical submodule', async (t) => {
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-concurrent-handoff-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {superproject} = createRepositoryFixture(root);
  const commonDirectory = git(
    superproject,
    'rev-parse',
    '--path-format=absolute',
    '--git-common-dir',
  );
  const repositoryRoot = path.dirname(commonDirectory);
  const durableRepo = path.join(
    repositoryRoot,
    '.sandcastle',
    'submodule-handoffs',
    'repositories',
    'vendor%2Fexample.git',
  );
  installConcurrentGitCollisionDetector(t, root, durableRepo);
  const rendezvous = twoPartyBarrier();

  const leftSandbox = await createSandbox({
    branch: 'sandcastle/concurrent-left',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localBindProvider(
      path.join(root, 'left-worker'),
      undefined,
      undefined,
      rendezvous,
    ),
  });
  const rightSandbox = await createSandbox({
    branch: 'sandcastle/concurrent-right',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localBindProvider(
      path.join(root, 'right-worker'),
      undefined,
      undefined,
      rendezvous,
    ),
  });
  t.after(async () => {
    await Promise.all([leftSandbox.close(), rightSandbox.close()]);
  });

  await Promise.all([
    leftSandbox.run({
      agent: committingAgent('left'),
      prompt: 'Make the left nested change.',
      maxIterations: 1,
      logging: {type: 'file', path: path.join(root, 'left-agent.log')},
    }),
    rightSandbox.run({
      agent: committingAgent('right'),
      prompt: 'Make the right nested change.',
      maxIterations: 1,
      logging: {type: 'file', path: path.join(root, 'right-agent.log')},
    }),
  ]);

  const manifestsRoot = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'manifests',
  );
  const manifests = readdirSync(manifestsRoot)
    .map(
      (name) =>
        JSON.parse(readFileSync(path.join(manifestsRoot, name), 'utf8')) as {
          branch: string;
          root: {baseSha: string; resultSha: string};
          entries: Array<{
            path: string;
            baseSha: string;
            resultSha: string;
            durableRepo: string;
            durableRef: string;
            durableBaseRef: string;
          }>;
        },
    )
    .filter((manifest) => manifest.branch.startsWith('sandcastle/concurrent-'));
  assert.equal(manifests.length, 2);
  const rootBase = git(superproject, 'rev-parse', 'main');
  const nestedBase = git(
    superproject,
    'ls-tree',
    rootBase,
    'vendor/example',
  ).split(/\s+/)[2];
  for (const manifest of manifests) {
    assert.equal(manifest.root.baseSha, rootBase);
    assert.equal(
      manifest.root.resultSha,
      git(superproject, 'rev-parse', manifest.branch),
    );
    assert.equal(manifest.entries.length, 1);
    const [entry] = manifest.entries;
    assert.equal(entry.path, 'vendor/example');
    assert.equal(entry.baseSha, nestedBase);
    assert.equal(entry.durableRepo, durableRepo);
    assert.equal(
      git(durableRepo, 'rev-parse', entry.durableBaseRef),
      entry.baseSha,
    );
    assert.equal(
      git(durableRepo, 'rev-parse', entry.durableRef),
      entry.resultSha,
    );
  }
  assert.notEqual(
    manifests[0].entries[0].resultSha,
    manifests[1].entries[0].resultSha,
  );
});

test('same-time identical commits on different branches retain distinct handoffs', async (t) => {
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-identical-handoff-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {nestedRemote, superproject} = createRepositoryFixture(root);
  const rendezvous = twoPartyBarrier();
  const originalDateNow = Date.now;
  const fixedHandoffTime = 1_727_000_000_000;
  const synchronizeHandoffTime = async () => {
    await rendezvous();
    Date.now = () => fixedHandoffTime;
  };
  t.after(() => {
    Date.now = originalDateNow;
  });

  const branchNames = [
    'sandcastle/identical-left',
    'sandcastle/identical-right',
  ] as const;
  const leftSandbox = await createSandbox({
    branch: branchNames[0],
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localBindProvider(
      path.join(root, 'left-identical-worker'),
      undefined,
      undefined,
      synchronizeHandoffTime,
    ),
  });
  const rightSandbox = await createSandbox({
    branch: branchNames[1],
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localBindProvider(
      path.join(root, 'right-identical-worker'),
      undefined,
      undefined,
      synchronizeHandoffTime,
    ),
  });
  t.after(async () => {
    await Promise.all([leftSandbox.close(), rightSandbox.close()]);
  });

  try {
    await Promise.all([
      leftSandbox.run({
        agent: identicalCommittingAgent(),
        prompt: 'Make the identical left nested change.',
        maxIterations: 1,
        logging: {
          type: 'file',
          path: path.join(root, 'left-identical-agent.log'),
        },
      }),
      rightSandbox.run({
        agent: identicalCommittingAgent(),
        prompt: 'Make the identical right nested change.',
        maxIterations: 1,
        logging: {
          type: 'file',
          path: path.join(root, 'right-identical-agent.log'),
        },
      }),
    ]);
  } finally {
    Date.now = originalDateNow;
  }

  const manifestsRoot = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'manifests',
  );
  const manifestRecords = readdirSync(manifestsRoot)
    .map((filename) => ({
      filename,
      manifest: JSON.parse(
        readFileSync(path.join(manifestsRoot, filename), 'utf8'),
      ) as {
        handoffId: string;
        branch: string;
        root: {baseSha: string; resultSha: string};
        entries: Array<{
          resultSha: string;
          durableRepo: string;
          durableRef: string;
          durableBaseRef: string;
        }>;
      },
    }))
    .filter(({manifest}) =>
      branchNames.includes(manifest.branch as (typeof branchNames)[number]),
    );
  assert.equal(
    manifestRecords.length,
    2,
    'one atomic manifest must survive for each identical branch handoff',
  );
  assert.notEqual(
    manifestRecords[0].manifest.handoffId,
    manifestRecords[1].manifest.handoffId,
  );

  const rootResults = new Set(
    branchNames.map((branch) => git(superproject, 'rev-parse', branch)),
  );
  assert.equal(rootResults.size, 1, 'the parent commits must be identical');
  const nestedResults = new Set(
    manifestRecords.map(({manifest}) => manifest.entries[0].resultSha),
  );
  assert.equal(nestedResults.size, 1, 'the nested commits must be identical');
  const [nestedResult] = nestedResults;
  const bundleNames = new Set(
    readdirSync(
      path.join(
        superproject,
        '.sandcastle',
        'submodule-handoffs',
        'bundles',
      ),
    ),
  );

  for (const {filename, manifest} of manifestRecords) {
    assert.match(manifest.handoffId, /^[a-zA-Z0-9._-]+$/);
    assert.match(filename, /^[0-9a-f]{64}\.json$/);
    assert.equal(manifest.root.resultSha, [...rootResults][0]);
    const [entry] = manifest.entries;
    assert.equal(
      entry.durableRef,
      `refs/sandcastle/handoffs/${manifest.handoffId}/result`,
    );
    assert.equal(
      entry.durableBaseRef,
      `refs/sandcastle/handoffs/${manifest.handoffId}/base`,
    );
    assert.equal(
      git(entry.durableRepo, 'rev-parse', entry.durableRef),
      nestedResult,
    );
    const bundleName = `${manifest.handoffId}-vendor%2Fexample.bundle`;
    assert.equal(bundleNames.has(bundleName), true);
    assert.match(
      git(
        superproject,
        'bundle',
        'list-heads',
        path.join(
          superproject,
          '.sandcastle',
          'submodule-handoffs',
          'bundles',
          bundleName,
        ),
      ),
      new RegExp(
        `^${nestedResult} refs/sandcastle/export/${manifest.handoffId}/result`,
        'm',
      ),
    );
  }
  assert.notEqual(
    manifestRecords[0].filename,
    manifestRecords[1].filename,
    'different branches at the same commit need distinct manifest identities',
  );

  const {instructions: [integrated]} = integrateSubmoduleHandoffs({
    repositoryRoot: superproject,
    branches: branchNames,
    baseRef: 'main',
    integrationId: 'identical-handoffs',
  });
  assert.ok(integrated);
  assert.equal(integrated.resultSha, nestedResult);
  assert.equal(
    git(nestedRemote, 'rev-parse', integrated.remoteRef),
    nestedResult,
  );
});

test('successive implementation and review phases retain one exact cumulative handoff', async (t) => {
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-cumulative-submodule-sync-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {superproject} = createRepositoryFixture(root);
  const issueBase = git(superproject, 'rev-parse', 'main');

  const sandbox = await createSandbox({
    branch: 'sandcastle/cumulative-change',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localBindProvider(root),
  });
  t.after(async () => sandbox.close());

  await sandbox.run({
    agent: committingAgent(),
    prompt: 'Implement a nested change.',
    maxIterations: 1,
    logging: {
      type: 'file',
      path: path.join(root, 'cumulative-implement.log'),
    },
  });
  await sandbox.run({
    agent: parentOnlyReviewAgent(),
    prompt: 'Commit a parent-only review fix.',
    maxIterations: 1,
    logging: {type: 'file', path: path.join(root, 'cumulative-review.log')},
  });

  const branchTip = git(
    superproject,
    'rev-parse',
    'sandcastle/cumulative-change',
  );
  const manifestsRoot = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'manifests',
  );
  const matching = readdirSync(manifestsRoot)
    .map(
      (name) =>
        JSON.parse(readFileSync(path.join(manifestsRoot, name), 'utf8')) as {
          version: number;
          root?: {baseSha: string; resultSha: string};
          entries: Array<{path: string}>;
        },
    )
    .filter(
      (manifest) =>
        manifest.version === 2 && manifest.root?.resultSha === branchTip,
    );

  assert.equal(matching.length, 1);
  assert.equal(matching[0].root?.baseSha, issueBase);
  assert.deepEqual(
    matching[0].entries.map((entry) => entry.path),
    ['vendor/example'],
  );
});

test('a no-op review reuses the implementation handoff for the unchanged branch tip', async (t) => {
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-no-op-review-submodule-sync-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {nestedRemote, superproject} = createRepositoryFixture(root);

  const sandbox = await createSandbox({
    branch: 'sandcastle/no-op-review-change',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localBindProvider(root),
  });
  t.after(async () => sandbox.close());

  await sandbox.run({
    agent: committingAgent(),
    prompt: 'Implement a nested change.',
    maxIterations: 1,
    logging: {
      type: 'file',
      path: path.join(root, 'no-op-review-implement.log'),
    },
  });
  await sandbox.run({
    agent: noOpReviewAgent(),
    prompt: 'Review the implementation without changing it.',
    maxIterations: 1,
    logging: {
      type: 'file',
      path: path.join(root, 'no-op-review-review.log'),
    },
  });

  const branch = 'sandcastle/no-op-review-change';
  const branchTip = git(superproject, 'rev-parse', branch);
  const manifestsRoot = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'manifests',
  );
  const matching = readdirSync(manifestsRoot)
    .map(
      (name) =>
        JSON.parse(readFileSync(path.join(manifestsRoot, name), 'utf8')) as {
          version: number;
          root?: {resultSha: string};
        },
    )
    .filter(
      (manifest) =>
        manifest.version === 2 && manifest.root?.resultSha === branchTip,
    );

  assert.equal(
    matching.length,
    1,
    'an unchanged review must not duplicate the implementation handoff',
  );
  const {instructions: [integrated]} = integrateSubmoduleHandoffs({
    repositoryRoot: superproject,
    branches: [branch],
    baseRef: 'main',
    integrationId: 'no-op-review',
  });
  assert.ok(integrated);
  assert.equal(
    git(nestedRemote, 'rev-parse', integrated.remoteRef),
    integrated.resultSha,
  );
});

test('concurrent exporters publish one authoritative manifest for the same branch tip', async (t) => {
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-same-tip-concurrent-sync-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {nestedRemote, superproject} = createRepositoryFixture(root);
  const issueBase = git(superproject, 'rev-parse', 'main');
  const bothPassedCurrentTipCheck = twoPartyBarrier();

  await Promise.all([
    run({
      cwd: superproject,
      name: 'same-tip-implementer',
      prompt: 'Implement the nested change.',
      agent: concurrentHeadImplementingAgent(root),
      sandbox: localBindProvider(
        path.join(root, 'left-worker'),
        undefined,
        undefined,
        undefined,
        bothPassedCurrentTipCheck,
      ),
      branchStrategy: {type: 'head'},
      maxIterations: 1,
      logging: {
        type: 'file',
        path: path.join(root, 'same-tip-implementer.log'),
      },
    }),
    run({
      cwd: superproject,
      name: 'same-tip-reviewer',
      prompt: 'Review without changing the completed implementation.',
      agent: concurrentHeadWaitingAgent(root),
      sandbox: localBindProvider(
        path.join(root, 'right-worker'),
        undefined,
        undefined,
        undefined,
        bothPassedCurrentTipCheck,
      ),
      branchStrategy: {type: 'head'},
      maxIterations: 1,
      logging: {
        type: 'file',
        path: path.join(root, 'same-tip-reviewer.log'),
      },
    }),
  ]);

  const branch = 'main';
  const branchTip = git(superproject, 'rev-parse', branch);
  const manifestsRoot = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'manifests',
  );
  const matching = readdirSync(manifestsRoot)
    .map(
      (name) =>
        JSON.parse(readFileSync(path.join(manifestsRoot, name), 'utf8')) as {
          version: number;
          handoffId: string;
          branch: string;
          root?: {resultSha: string};
          entries: Array<{
            durableRepo: string;
            durableRef: string;
            durableBaseRef: string;
          }>;
        },
    )
    .filter(
      (manifest) =>
        manifest.version === 2 &&
        manifest.branch === branch &&
        manifest.root?.resultSha === branchTip,
    );
  assert.equal(
    matching.length,
    1,
    'same-branch exporters that both pass the precheck need one manifest',
  );
  const [winningManifest] = matching;
  const [winningEntry] = winningManifest.entries;
  assert.deepEqual(
    readdirSync(
      path.join(
        superproject,
        '.sandcastle',
        'submodule-handoffs',
        'bundles',
      ),
    ),
    [`${winningManifest.handoffId}-vendor%2Fexample.bundle`],
    'the losing exporter must not strand a bundle',
  );
  assert.deepEqual(
    git(
      winningEntry.durableRepo,
      'for-each-ref',
      '--format=%(refname)',
      'refs/sandcastle/handoffs',
    ).split('\n'),
    [winningEntry.durableBaseRef, winningEntry.durableRef].sort(),
    'the losing exporter must not strand durable refs',
  );

  const {instructions: [integrated]} = integrateSubmoduleHandoffs({
    repositoryRoot: superproject,
    branches: [branch],
    baseRef: issueBase,
    integrationId: 'same-tip-concurrent',
  });
  assert.ok(integrated);
  assert.equal(
    git(nestedRemote, 'rev-parse', integrated.remoteRef),
    integrated.resultSha,
  );
});

test('bind-mounted synchronization recursively exports nested object databases with argument-safe paths', async (t) => {
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-recursive-submodule-sync-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {innerPath, innerRemote, outerPath, outerRemote, superproject} =
    createRecursiveRepositoryFixture(root);
  const untrustedOrigin = path.join(root, 'agent-selected-destination.git');

  const sandbox = await createSandbox({
    branch: 'sandcastle/recursive-change',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localBindProvider(root),
  });
  t.after(async () => sandbox.close());

  await sandbox.run({
    agent: recursiveCommittingAgent(outerPath, innerPath, untrustedOrigin),
    prompt: 'Commit a recursive nested change.',
    maxIterations: 1,
    logging: {type: 'file', path: path.join(root, 'recursive-agent.log')},
  });

  const outerSha = git(
    superproject,
    'ls-tree',
    'sandcastle/recursive-change',
    '--',
    outerPath,
  ).split(/\s+/)[2];
  const handoffRepositories = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'repositories',
  );
  const outerDurableRepo = path.join(
    handoffRepositories,
    `${encodeURIComponent(outerPath)}.git`,
  );
  const innerSha = git(
    superproject,
    '--git-dir',
    outerDurableRepo,
    'ls-tree',
    outerSha,
    '--',
    innerPath,
  ).split(/\s+/)[2];
  const innerDurableRepo = path.join(
    handoffRepositories,
    `${encodedSubmodulePathIdentity([outerPath, innerPath])}.git`,
  );

  assert.equal(
    git(outerDurableRepo, 'cat-file', '-e', `${outerSha}^{commit}`),
    '',
  );
  assert.equal(
    git(innerDurableRepo, 'cat-file', '-e', `${innerSha}^{commit}`),
    '',
  );
  const manifests = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'manifests',
  );
  const manifestNames = readdirSync(manifests);
  assert.equal(manifestNames.length, 1);
  assert.doesNotMatch(manifestNames[0], /\.tmp$/);
  const manifest = decodeHandoffManifest(
    JSON.parse(readFileSync(path.join(manifests, manifestNames[0]), 'utf8')),
  );
  assert.equal(manifest.version, 2);
  assert.deepEqual(
    manifest.entries.map((entry) => ({
      pathChain: entry.pathChain,
      depth: submodulePathDepth(entry),
    })),
    [
      {pathChain: [outerPath], depth: 1},
      {pathChain: [outerPath, innerPath], depth: 2},
    ],
  );
  assert.equal(manifest.entries[0].rawUrl, outerRemote);
  assert.equal(manifest.entries[0].configuredUrl, outerRemote);
  assert.equal(manifest.entries[1].rawUrl, '../inner.git');
  assert.equal(manifest.entries[1].configuredUrl, innerRemote);
  for (const [index, entry] of manifest.entries.entries()) {
    assert.equal(
      entry.configuredUrl,
      authoritativeSubmoduleUrl(
        index === 0 ? undefined : manifest.entries[index - 1].configuredUrl,
        entry.rawUrl,
        logicalSubmodulePath(entry),
      ),
    );
    assert.equal(entry.deleted, false);
    if (entry.deleted) {
      assert.fail('Recursive change fixture unexpectedly exported a deletion.');
    }
    assert.ok(entry.baseSha);
    assert.ok(entry.durableBaseRef);
    assert.equal(
      path.basename(entry.durableRepo),
      durableRepositoryName(entry.pathChain),
    );
    assert.equal(
      git(entry.durableRepo, 'rev-parse', entry.durableBaseRef),
      entry.baseSha,
    );
  }
});

test('bind-mounted synchronization records recursive deletions as explicit tombstones', async (t) => {
  const root = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-recursive-submodule-delete-'),
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {innerPath, innerRemote, outerPath, superproject} =
    createRecursiveRepositoryFixture(root);

  const sandbox = await createSandbox({
    branch: 'sandcastle/recursive-delete',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localBindProvider(root),
  });
  t.after(async () => sandbox.close());

  await sandbox.run({
    agent: recursiveDeletingAgent(outerPath, innerPath),
    prompt: 'Delete the recursive nested submodule.',
    maxIterations: 1,
    logging: {type: 'file', path: path.join(root, 'recursive-delete.log')},
  });

  const manifestsRoot = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
    'manifests',
  );
  const [manifest] = readdirSync(manifestsRoot).map(
    (name) =>
      JSON.parse(readFileSync(path.join(manifestsRoot, name), 'utf8')) as {
        entries: Array<{
          path: string;
          pathChain?: string[];
          parentPath?: string;
          relativePath?: string;
          depth?: number;
          deleted?: boolean;
          baseSha?: string;
          configuredUrl: string;
          rawUrl: string;
          resultSha?: string;
          durableRepo?: string;
        }>;
      },
  );
  const deletion = manifest.entries.find(
    (entry) => entry.path === `${outerPath}/${innerPath}`,
  );

  assert.ok(deletion?.baseSha);
  assert.deepEqual(deletion.pathChain, [outerPath, innerPath]);
  assert.equal(deletion.parentPath, outerPath);
  assert.equal(deletion.relativePath, innerPath);
  assert.equal(deletion.depth, 2);
  assert.equal(deletion.configuredUrl, innerRemote);
  assert.equal(deletion.rawUrl, '../inner.git');
  assert.equal(deletion.deleted, true);
  assert.equal(deletion.resultSha, undefined);
  assert.equal(deletion.durableRepo, undefined);
});
