import { execFileSync } from 'node:child_process';
import { resolve as resolvePath } from 'node:path';
import process from 'node:process';

import {
  codex,
  createSandbox,
  run,
} from '@ai-hero/sandcastle';
import {
  Command,
  CommanderError,
  InvalidArgumentError,
} from '@commander-js/extra-typings';

import { dockerCompose } from './docker-compose.ts';

const WORKER_PROJECT_PREFIX = 'sandcastle-llm-hanabi-worker';
const SANDCASTLE_IMAGE_NAME = 'sandcastle:llm-hanabi';
const SANDCASTLE_DOCKERFILE = '.sandcastle/Dockerfile';
const SANDCASTLE_AGENT_START = '.sandcastle/sandcastle-agent-start';
const SANDCASTLE_DOCKER_SOCKET_SHIM = '.sandcastle/docker-socket-shim.mjs';
const DOCKER_SHIM_SOCKET = '/run/sandcastle/docker.sock';
const HOST_DOCKER_SOCKET_GROUP = 991;
const IMAGE_READY_CHECK = [
  'test -x /usr/local/bin/sandcastle-agent-start',
  'test -f /usr/local/lib/sandcastle-docker-socket-shim.mjs',
  'cmp -s /usr/local/bin/sandcastle-agent-start /tmp/sandcastle-agent-start',
  'cmp -s /usr/local/lib/sandcastle-docker-socket-shim.mjs /tmp/docker-socket-shim.mjs',
].join(' && ');

interface Options {
  readonly config: string;
  readonly exec: boolean;
  readonly parallelWorkers: number;
}

function positiveInteger(value: string): number {
  const parsed = Number.parseInt(value, 10);
  if (!Number.isFinite(parsed) || parsed < 1) {
    throw new InvalidArgumentError('Expected a positive integer.');
  }
  return parsed;
}

function workerProjectName(workerIndex: number): string {
  return `${WORKER_PROJECT_PREFIX}-${workerIndex}`;
}

function createHanabiLiveSandbox(workerIndex: number) {
  const projectName = workerProjectName(workerIndex);
  const containerName = `${projectName}-agent`;

  return dockerCompose({
    projectName,
    containerName,
    mountWorktreeAtHostPath: true,
    submodules: 'recursive',
    groups: [HOST_DOCKER_SOCKET_GROUP],
    env: {
      COMPOSE_PROJECT_NAME: projectName,
      DOCKER_HOST: `unix://${DOCKER_SHIM_SOCKET}`,
      GIT_NO_REPLACE_OBJECTS: '1',
      SANDCASTLE_AGENT_CONTAINER_NAME: containerName,
    },
    mounts: [
      {
        hostPath: '~/.codex/auth.json',
        sandboxPath: '/home/agent/.codex/auth.json',
        readonly: true,
      },
      {
        hostPath: '~/.agents',
        sandboxPath: '/home/agent/.agents',
        readonly: true,
      },
    ],
  });
}

function sandcastleImageIsReady(): boolean {
  try {
    execFileSync(
      'docker',
      [
        'run',
        '--rm',
        '-v',
        `${resolvePath(SANDCASTLE_AGENT_START)}:/tmp/sandcastle-agent-start:ro`,
        '-v',
        `${resolvePath(SANDCASTLE_DOCKER_SOCKET_SHIM)}:/tmp/docker-socket-shim.mjs:ro`,
        '--entrypoint',
        'sh',
        SANDCASTLE_IMAGE_NAME,
        '-c',
        IMAGE_READY_CHECK,
      ],
      { stdio: 'ignore' },
    );
    return true;
  } catch {
    return false;
  }
}

function ensureSandcastleImage(): void {
  if (sandcastleImageIsReady()) {
    return;
  }

  execFileSync(
    'sandcastle',
    [
      'docker',
      'build-image',
      '--image-name',
      SANDCASTLE_IMAGE_NAME,
      '--dockerfile',
      SANDCASTLE_DOCKERFILE,
    ],
    { stdio: 'inherit' },
  );
}

async function runDirectExec(
  command: string,
  workerIndex: number,
): Promise<void> {
  const branch = `sandcastle/hanabi-live-worker-${workerIndex}-${Date.now()}`;
  const sandbox = await createSandbox({
    branch,
    sandbox: createHanabiLiveSandbox(workerIndex),
  });

  try {
    let streamedStdout = false;
    const result = await sandbox.exec(command, {
      onLine: (line) => {
        streamedStdout = true;
        process.stdout.write(`${line}\n`);
      },
    });
    if (!streamedStdout) {
      process.stdout.write(result.stdout);
    }
    process.stderr.write(result.stderr);
    if (result.exitCode !== 0) {
      throw new Error(`sandbox.exec failed with exit code ${result.exitCode}`);
    }
  } finally {
    await sandbox.close();
  }
}

async function runViaAgentPrompt(
  command: string,
  workerIndex: number,
): Promise<void> {
  const completionSignal = 'COMPLETE';
  const prompt = `
  Run this command: \`${command}\`.
  When the game is ready, print the join link for me to see, and I'll play. Then, wait around for me to play the game. 
  When the game is finished, print exactly: ${completionSignal}.
  `;

  await run({
    name: 'hanabi-live',
    sandbox: createHanabiLiveSandbox(workerIndex),
    agent: codex('gpt-5.6-sol', {
      effort: 'medium',
      env: { CODEX_HOME: '/home/agent/.codex' },
    }),
    prompt,
    maxIterations: 1,
    branchStrategy: { type: 'head' },
    logging: { type: 'stdout' },
  });
}

function parseOptions(): Options {
  const command = new Command()
    .requiredOption(
      '--config <path-to-yaml>',
      '--config is required; requires a value.',
    )
    .option(
      '--exec',
      'Run the Hanabi live command directly via sandbox.exec().',
      false,
    )
    .option(
      '--parallel-workers <count>',
      'Number of isolated Hanabi.live Sandcastle workers to run at once.',
      positiveInteger,
      1,
    )
    .exitOverride()
    .parse(process.argv.slice(2), { from: 'user' });
  return command.opts();
}

async function main() {
  const options = parseOptions();
  const command = `uv run hanabi-live --config ${options.config}`;
  ensureSandcastleImage();

  await Promise.all(
    Array.from({ length: options.parallelWorkers }, async (_, index) => {
      const workerIndex = index + 1;
      if (options.exec) {
        await runDirectExec(command, workerIndex);
        return;
      }
      await runViaAgentPrompt(command, workerIndex);
    }),
  );
}

if (import.meta.main) {
  try {
    await main();
  } catch (error) {
    if (error instanceof CommanderError) {
      process.exit(error.exitCode);
    }
    throw error;
  }
}
