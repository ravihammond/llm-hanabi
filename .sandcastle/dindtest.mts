import process from 'node:process';

import {
  codex,
  createSandbox,
  run,
} from '@ai-hero/sandcastle';
import { Command, CommanderError } from '@commander-js/extra-typings';

import { dockerCompose } from './docker-compose.ts';

const DINDTEST_PROJECT_NAME = 'sandcastle-llm-hanabi-dindtest';
const DINDTEST_AGENT_CONTAINER_NAME = `${DINDTEST_PROJECT_NAME}-agent`;
const DOCKER_SHIM_SOCKET = '/run/sandcastle/docker.sock';

function createDindtestSandbox() {
  return dockerCompose({
    projectName: DINDTEST_PROJECT_NAME,
    containerName: DINDTEST_AGENT_CONTAINER_NAME,
    mountWorktreeAtHostPath: true,
    submodules: 'recursive',
    env: {
      COMPOSE_PROJECT_NAME: DINDTEST_PROJECT_NAME,
      DOCKER_HOST: `unix://${DOCKER_SHIM_SOCKET}`,
      SANDCASTLE_AGENT_CONTAINER_NAME: DINDTEST_AGENT_CONTAINER_NAME,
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

async function runDirectExec(command: string): Promise<void> {
  const branch = `sandcastle/dindtest-exec-${Date.now()}`;
  const sandbox = await createSandbox({
    branch,
    sandbox: createDindtestSandbox(),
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

async function runViaAgentPrompt(command: string): Promise<void> {
  const completionSignal = 'COMPLETE';
  const prompt = `
  Run this command: \`${command}\`.
  When the game is ready, print the join link for me to see, and I'll play. Then, wait around for me to play the game. 
  When the game is finished, print exactly: ${completionSignal}.
  `;

  await run({
    name: 'hanabi-live',
    sandbox: createDindtestSandbox(),
    agent: codex('gpt-5.5', {
      effort: 'xhigh',
      env: { CODEX_HOME: '/home/agent/.codex' },
    }),
    prompt,
    maxIterations: 1,
    branchStrategy: { type: 'head' },
    logging: { type: 'stdout' },
  });
}

function parseOptions() {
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
    .exitOverride()
    .parse(process.argv.slice(2), { from: 'user' });
  return command.opts();
}

async function main() {
  const options = parseOptions();
  const command = `uv run hanabi-live --config ${options.config}`;

  if (options.exec) {
    await runDirectExec(command);
    return;
  }

  await runViaAgentPrompt(command);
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
