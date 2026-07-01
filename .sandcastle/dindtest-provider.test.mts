import assert from 'node:assert/strict';
import {test} from 'node:test';

import {type DockerComposeDriver} from './provider.mts';
import {buildDindtestProvider} from './dindtest.mts';

function createDriver() {
  const execCalls: {
    command: string;
    args: readonly string[];
    env?: NodeJS.ProcessEnv;
  }[] = [];

  const driver: DockerComposeDriver = {
    exec: async (command, args, options) => {
      execCalls.push({command, args, env: options?.env});
      if (
        args[0] === 'image' &&
        args[1] === 'inspect' &&
        args.includes('docker:dind')
      ) {
        const error = new Error('No such image: docker:dind') as Error & {
          stderr: string;
        };
        error.stderr = 'Error response from daemon: No such image: docker:dind';
        throw error;
      }
      if (args[0] === 'context' && args[1] === 'inspect') {
        return {
          stdout: '"unix:///Users/ravi/.colima/default/docker.sock"\n',
          stderr: '',
        };
      }
      if (
        args[0] === 'ps' &&
        args.includes('-a') &&
        args.includes('--format')
      ) {
        return {stdout: '', stderr: ''};
      }
      if (
        args[0] === 'compose' &&
        args.includes('ps') &&
        args.includes('--quiet')
      ) {
        return {stdout: 'agent-container\n', stderr: ''};
      }
      return {stdout: '', stderr: ''};
    },
    execSync: (command, args, options) => {
      execCalls.push({command, args, env: options?.env});
    },
    spawn: () => {
      throw new Error('spawn is not used by this test');
    },
  };

  return {driver, execCalls};
}

test('dindtest Docker provider pre-pulls the public DinD sidecar image without host credential helpers', async (t) => {
  const originalDockerConfig = process.env.DOCKER_CONFIG;
  const originalDockerHost = process.env.DOCKER_HOST;
  process.env.DOCKER_CONFIG = '/Users/ravi/.docker';
  delete process.env.DOCKER_HOST;
  t.after(() => {
    if (originalDockerConfig === undefined) {
      delete process.env.DOCKER_CONFIG;
    } else {
      process.env.DOCKER_CONFIG = originalDockerConfig;
    }
    if (originalDockerHost === undefined) {
      delete process.env.DOCKER_HOST;
    } else {
      process.env.DOCKER_HOST = originalDockerHost;
    }
  });

  const {driver, execCalls} = createDriver();
  const provider = buildDindtestProvider({
    withDocker: true,
    githubToken: 'gh-token',
    dockerComposeDriver: driver,
  }) as any;

  const handle = await provider.create({
    worktreePath: '/tmp/sandcastle-worktree',
    hostRepoPath: '/repo',
    mounts: [
      {
        hostPath: '/tmp/sandcastle-worktree',
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });
  try {
    const pullCall = execCalls.find(
      (call) => call.command === 'docker' && call.args[0] === 'pull',
    );
    assert.ok(pullCall);
    assert.equal(pullCall.args[1], 'docker:dind');
    assert.equal(
      pullCall.env?.DOCKER_HOST,
      'unix:///Users/ravi/.colima/default/docker.sock',
    );
    assert.match(
      pullCall.env?.DOCKER_CONFIG ?? '',
      /sandcastle-public-docker-config$/,
    );
    assert.notEqual(pullCall.env?.DOCKER_CONFIG, '/Users/ravi/.docker');
  } finally {
    await handle.close();
  }
});
