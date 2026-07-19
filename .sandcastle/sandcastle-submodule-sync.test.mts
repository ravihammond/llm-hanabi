import assert from 'node:assert/strict';
import {execFile, execFileSync} from 'node:child_process';
import {
  cpSync,
  mkdirSync,
  mkdtempSync,
  rmSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {promisify} from 'node:util';
import {test} from 'node:test';

import {
  createBindMountSandboxProvider,
  createIsolatedSandboxProvider,
  createSandbox,
  type AgentProvider,
  type IsolatedSandboxHandle,
} from '@ai-hero/sandcastle';

const execFileAsync = promisify(execFile);

function git(cwd: string, ...args: string[]): string {
  return execFileSync('git', args, {
    cwd,
    encoding: 'utf8',
    env: {...process.env, GIT_ALLOW_PROTOCOL: 'file'},
  }).trim();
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

function localIsolatedProvider(root: string) {
  const sandboxHome = path.join(root, 'sandbox-home');
  mkdirSync(sandboxHome);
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
          try {
            const result = await execFileAsync('sh', ['-c', command], {
              cwd: options.cwd,
              env: sandboxEnv,
              maxBuffer: 10 * 1024 * 1024,
            });
            for (const line of result.stdout.split('\n').filter(Boolean)) {
              options.onLine?.(line);
            }
            return {stdout: result.stdout, stderr: result.stderr, exitCode: 0};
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
        close: async () => undefined,
      };
    },
  });
}

function localBindProvider(root: string) {
  const sandboxHome = path.join(root, 'bind-sandbox-home');
  mkdirSync(sandboxHome);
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
          try {
            const result = await execFileAsync('sh', ['-c', command], {
              cwd: options.cwd,
              env: sandboxEnv,
              maxBuffer: 10 * 1024 * 1024,
            });
            for (const line of result.stdout.split('\n').filter(Boolean)) {
              options.onLine?.(line);
            }
            return {stdout: result.stdout, stderr: result.stderr, exitCode: 0};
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
        close: async () => undefined,
      };
    },
  });
}

function committingAgent(): AgentProvider {
  return {
    name: 'submodule-committing-test-agent',
    env: {GIT_ALLOW_PROTOCOL: 'file'},
    captureSessions: false,
    buildPrintCommand: () => ({
      command: [
        'git submodule update --init',
        'git -C vendor/example config user.name "Sandcastle Test"',
        'git -C vendor/example config user.email sandcastle@example.test',
        'echo changed > vendor/example/nested.txt',
        'git -C vendor/example add nested.txt',
        'git -C vendor/example commit -m "nested sandbox change"',
        'git add vendor/example',
        'git commit -m "record nested sandbox change"',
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

  const sandbox = await createSandbox({
    branch: 'sandcastle/example-change',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localIsolatedProvider(root),
  });
  t.after(async () => sandbox.close());

  await sandbox.run({
    agent: committingAgent(),
    prompt: 'Make a nested change.',
    maxIterations: 1,
    logging: {type: 'file', path: path.join(root, 'agent.log')},
  });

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

  const sandbox = await createSandbox({
    branch: 'sandcastle/bind-change',
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localBindProvider(root),
  });
  t.after(async () => sandbox.close());

  await sandbox.run({
    agent: committingAgent(),
    prompt: 'Make a nested change.',
    maxIterations: 1,
    logging: {type: 'file', path: path.join(root, 'bind-agent.log')},
  });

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
