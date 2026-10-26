import {execFile, execFileSync} from 'node:child_process';
import {
  cpSync,
  mkdirSync,
  writeFileSync,
} from 'node:fs';
import path from 'node:path';
import {promisify} from 'node:util';

import {
  createBindMountSandboxProvider,
  type AgentProvider,
} from '@ai-hero/sandcastle';

const execFileAsync = promisify(execFile);

export function testGit(cwd: string, ...args: string[]): string {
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

export function createExportFixture(root: string) {
  const nestedRemote = path.join(root, 'nested.git');
  const nestedSeed = path.join(root, 'nested-seed');
  const superproject = path.join(root, 'superproject');

  mkdirSync(nestedRemote);
  testGit(nestedRemote, 'init', '--bare', '--initial-branch=main');
  testGit(root, 'clone', nestedRemote, nestedSeed);
  testGit(nestedSeed, 'config', 'user.name', 'Sandcastle Test');
  testGit(nestedSeed, 'config', 'user.email', 'sandcastle@example.test');
  writeFileSync(path.join(nestedSeed, 'nested.txt'), 'initial\n', 'utf8');
  testGit(nestedSeed, 'add', 'nested.txt');
  testGit(nestedSeed, 'commit', '-m', 'initial nested commit');
  testGit(nestedSeed, 'push', 'origin', 'main');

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
    nestedRemote,
    'vendor/example',
  );
  testGit(superproject, 'commit', '-am', 'add nested repository');
  return {nestedRemote, superproject};
}

export function createRecursiveExportFixture(root: string) {
  const innerRemote = path.join(root, 'inner.git');
  const innerSeed = path.join(root, 'inner-seed');
  const outerRemote = path.join(root, 'outer.git');
  const outerSeed = path.join(root, 'outer-seed');
  const superproject = path.join(root, 'superproject');

  mkdirSync(innerRemote);
  testGit(innerRemote, 'init', '--bare', '--initial-branch=main');
  testGit(root, 'clone', innerRemote, innerSeed);
  testGit(innerSeed, 'config', 'user.name', 'Sandcastle Test');
  testGit(innerSeed, 'config', 'user.email', 'sandcastle@example.test');
  writeFileSync(path.join(innerSeed, 'inner.txt'), 'inner\n', 'utf8');
  testGit(innerSeed, 'add', 'inner.txt');
  testGit(innerSeed, 'commit', '-m', 'inner base');
  testGit(innerSeed, 'push', 'origin', 'main');

  mkdirSync(outerRemote);
  testGit(outerRemote, 'init', '--bare', '--initial-branch=main');
  testGit(root, 'clone', outerRemote, outerSeed);
  testGit(outerSeed, 'config', 'user.name', 'Sandcastle Test');
  testGit(outerSeed, 'config', 'user.email', 'sandcastle@example.test');
  testGit(
    outerSeed,
    '-c',
    'protocol.file.allow=always',
    'submodule',
    'add',
    innerRemote,
    'deps/inner',
  );
  testGit(outerSeed, 'commit', '-am', 'add inner');
  testGit(outerSeed, 'push', 'origin', 'main');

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
  testGit(superproject, 'commit', '-am', 'add outer');
  return {innerRemote, outerRemote, superproject};
}

export function localExportProvider(root: string) {
  const sandboxHome = path.join(root, 'sandbox-home');
  mkdirSync(sandboxHome, {recursive: true});
  return createBindMountSandboxProvider({
    name: 'inventory-bind-test',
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
          execFileSync(
            'git',
            [
              'config',
              '--global',
              '--add',
              'safe.directory',
              createOptions.worktreePath,
            ],
            {env: sandboxEnv},
          );
        },
        close: async () => undefined,
      };
    },
  });
}

export function shellAgent(
  name: string,
  commands: readonly string[],
): AgentProvider {
  return {
    name,
    env: {GIT_ALLOW_PROTOCOL: 'file'},
    captureSessions: false,
    buildPrintCommand: () => ({
      command: [...commands, 'printf "<promise>COMPLETE</promise>\\n"'].join(
        ' && ',
      ),
    }),
    parseStreamLine: (line) => [{type: 'text', text: line}],
  };
}
